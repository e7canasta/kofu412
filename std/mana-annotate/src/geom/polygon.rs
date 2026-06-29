//! Mask polygonization and scanline fill (mechanism).
//!
//! [`mask_to_polygons`] turns a probability mask into simplified normalized
//! polygons (contour following + Ramer-Douglas-Peucker). The crate-internal
//! scanline fill rasterizes polygons back onto an overlay buffer for the
//! segmentation policy.

use image::{Rgb, RgbImage};
use image::GrayImage;
use image::Luma;
use imageproc::contours::find_contours;
use imageproc::geometry::approximate_polygon_dp;
use imageproc::point::Point;

/// Extract simplified polygons from a binary mask using contour detection.
///
/// Uses Suzuki-Abe border following (`imageproc::contours::find_contours`),
/// Ramer-Douglas-Peucker simplification with iterative epsilon search,
/// and optional area filtering. `min_area` / `max_area` are fractions of the
/// total mask area; vertices are returned normalized to 0..1.
///
/// # Example
///
/// ```
/// use mana_annotate::mask_to_polygons;
///
/// // A solid 6x6 block inside an 8x8 probability mask.
/// let mut mask = vec![0.0f32; 8 * 8];
/// for y in 1..7 {
///     for x in 1..7 {
///         mask[y * 8 + x] = 1.0;
///     }
/// }
/// let polys = mask_to_polygons(&mask, 8, 8, 0.5, 0.0, None, None);
/// assert!(!polys.is_empty());
/// ```
pub fn mask_to_polygons(
    mask: &[f32],
    w: usize,
    h: usize,
    mask_threshold: f32,
    approximation_percentage: f64,
    min_area: Option<f32>,
    max_area: Option<f32>,
) -> Vec<Vec<[f32; 2]>> {
    if mask.is_empty() || w == 0 || h == 0 {
        return Vec::new();
    }

    let mut gray = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if idx < mask.len() && mask[idx] > mask_threshold {
                gray.put_pixel(x as u32, y as u32, Luma([255u8]));
            }
        }
    }

    let contours: Vec<_> = find_contours::<i32>(&gray);

    let total_area = (w * h) as f32;
    let min_px = min_area.map(|pct| (pct * total_area) as f64);
    let max_px = max_area.map(|pct| (pct * total_area) as f64);
    let pct = approximation_percentage.clamp(0.0, 0.99);

    let mut polygons: Vec<Vec<[f32; 2]>> = Vec::new();

    for contour in &contours {
        if contour.points.len() < 3 {
            continue;
        }

        let simplified = simplify_contour(&contour.points, pct);
        if simplified.len() < 3 {
            continue;
        }

        if min_px.is_some() || max_px.is_some() {
            let area = polygon_area(&simplified);
            if let Some(min_a) = min_px {
                if area < min_a {
                    continue;
                }
            }
            if let Some(max_a) = max_px {
                if area > max_a {
                    continue;
                }
            }
        }

        let wf = w as f32;
        let hf = h as f32;
        let norm: Vec<[f32; 2]> = simplified
            .iter()
            .map(|p| [p.x as f32 / wf, p.y as f32 / hf])
            .collect();
        polygons.push(norm);
    }

    polygons
}

/// Fill polygons onto an RGB image buffer using per-class color.
///
/// Each polygon is rasterized via a simple scanline fill.
/// Returns true if any pixels were drawn.
pub(crate) fn fill_polygons_into_image(
    img: &mut RgbImage,
    polygons: &[Vec<[f32; 2]>],
    mask_dims: (usize, usize),
    color: &Rgb<u8>,
) -> bool {
    let (mw, mh) = mask_dims;
    let raw = img.as_mut();
    let mut drawn = false;

    for poly in polygons {
        if poly.len() < 3 {
            continue;
        }
        let pts: Vec<(i32, i32)> = poly
            .iter()
            .map(|p| {
                let px = (p[0] * mw as f32).round() as i32;
                let py = (p[1] * mh as f32).round() as i32;
                (px, py)
            })
            .collect();

        let ys: Vec<i32> = pts.iter().map(|p| p.1).collect();
        let min_y = *ys.iter().min().unwrap_or(&0).max(&0) as usize;
        let max_y = (*ys.iter().max().unwrap_or(&0).min(&(mh as i32 - 1))) as usize;

        for y in min_y..=max_y {
            let mut xs: Vec<i32> = Vec::new();
            for i in 0..pts.len() {
                let j = (i + 1) % pts.len();
                let yi = pts[i].1;
                let yj = pts[j].1;
                if (yi <= y as i32 && yj > y as i32) || (yj <= y as i32 && yi > y as i32) {
                    let xi = pts[i].0;
                    let xj = pts[j].0;
                    let t = (y as i32 - yi) as f32 / (yj - yi) as f32;
                    xs.push((xi as f32 + t * (xj - xi) as f32).round() as i32);
                }
            }
            xs.sort_unstable();
            for chunk in xs.chunks(2) {
                if chunk.len() == 2 {
                    let x0 = chunk[0].max(0).min(mw as i32 - 1) as usize;
                    let x1 = chunk[1].max(0).min(mw as i32 - 1) as usize;
                    for x in x0..=x1 {
                        let off = (y * mw + x) * 3;
                        raw[off] = color[0];
                        raw[off + 1] = color[1];
                        raw[off + 2] = color[2];
                        drawn = true;
                    }
                }
            }
        }
    }
    drawn
}

/// Iterative Ramer-Douglas-Peucker: binary search for epsilon to hit target point count.
fn simplify_contour(points: &[Point<i32>], percentage: f64) -> Vec<Point<i32>> {
    let target = (points.len() as f64 * (1.0 - percentage)).max(3.0) as usize;
    if points.len() <= target {
        return points.to_vec();
    }

    let min_x = points.iter().map(|p| p.x).min().unwrap_or(0) as f64;
    let max_x = points.iter().map(|p| p.x).max().unwrap_or(0) as f64;
    let min_y = points.iter().map(|p| p.y).min().unwrap_or(0) as f64;
    let max_y = points.iter().map(|p| p.y).max().unwrap_or(0) as f64;
    let diagonal = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt();
    let mut lo = 0.0;
    let mut hi = diagonal;
    let mut best = points.to_vec();

    for _ in 0..20 {
        let mid = (lo + hi) * 0.5;
        let approx = approximate_polygon_dp(points, mid, true);
        if approx.len() < 3 {
            hi = mid;
        } else if approx.len() <= target {
            best = approx;
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo < 0.125 {
            break;
        }
    }
    if best.len() >= 3 { best } else { points.to_vec() }
}

fn polygon_area(pts: &[Point<i32>]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        area += pts[i].x as f64 * pts[j].y as f64;
        area -= pts[j].x as f64 * pts[i].y as f64;
    }
    (area * 0.5).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplify_contour_binary_search_respects_target() {
        let points: Vec<Point<i32>> = (0..100)
            .map(|i| {
                let x = if (i / 5) % 2 == 0 {
                    i * 2
                } else {
                    200 - i * 2
                };
                Point::new(x, i * 3)
            })
            .collect();
        assert_eq!(points.len(), 100);

        let result = simplify_contour(&points, 0.5);
        assert!(
            result.len() >= 3,
            "must have at least 3 vertices, got {}",
            result.len()
        );
        assert!(
            result.len() <= 50,
            "must respect 50% target, got {}",
            result.len()
        );

        let result = simplify_contour(&points, 0.75);
        assert!(result.len() >= 3);
        assert!(
            result.len() <= 25,
            "must respect 75% target, got {}",
            result.len()
        );

        let result = simplify_contour(&points, 0.95);
        assert!(result.len() >= 3);
        assert!(result.len() <= 5, "extreme simplification, got {}", result.len());
    }

    #[test]
    fn simplify_contour_already_small() {
        let pts = vec![Point::new(0, 0), Point::new(10, 0), Point::new(10, 10)];
        let result = simplify_contour(&pts, 0.5);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], Point::new(0, 0));
    }

    #[test]
    fn simplify_contour_rectangle() {
        let pts = vec![
            Point::new(0, 0),
            Point::new(100, 0),
            Point::new(100, 100),
            Point::new(0, 100),
        ];
        let result = simplify_contour(&pts, 0.0);
        assert!(
            result.len() <= 5,
            "rect corners should simplify, got {}",
            result.len()
        );
        assert!(
            result.len() >= 4,
            "must keep at least 4 corners, got {}",
            result.len()
        );
    }
}

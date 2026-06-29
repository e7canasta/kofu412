//! Binary-mask connected components and polygon rasterization.

use image::{GrayImage, Luma};

/// The largest 8-connected foreground component in a binary mask.
#[derive(Debug, Clone)]
pub struct ConnectedComponent {
    /// Binary image containing only the selected component.
    pub mask: GrayImage,
    /// Number of foreground pixels in the component.
    pub area: u64,
    /// Top-left offset of `mask` relative to the source image.
    ///
    /// (0, 0) when `mask` matches the source dimensions byte-for-byte.
    /// Non-zero when the mask was cropped to the component's bounding box.
    pub crop_offset: (u32, u32),
}

/// Count non-zero pixels in a binary mask.
///
/// # Examples
/// ```
/// use image::{GrayImage, Luma};
/// use mana_image::count_foreground;
/// let mut mask = GrayImage::new(4, 4);
/// mask.put_pixel(0, 0, Luma([255]));
/// mask.put_pixel(1, 1, Luma([200]));
/// assert_eq!(count_foreground(&mask), 2);
/// ```
#[must_use]
pub fn count_foreground(mask: &GrayImage) -> u64 {
    mask.as_raw().iter().filter(|&&v| v != 0).count() as u64
}

/// Axis-aligned bounding box of a component, in source pixel coordinates.
struct Bounds {
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

/// 8-connected component labeling (MECHANISM).
///
/// Scans `raw` in scanline order and invokes `visit(component, bounds)` once per
/// foreground component, where `component` holds the pixel indices (flattened
/// `y * w + x`). Iteration order is deterministic: components surface in the
/// order their first pixel is encountered. Both public extractors are thin
/// policies over this single flood-fill pass.
fn for_each_component(
    raw: &[u8],
    w: usize,
    h: usize,
    mut visit: impl FnMut(&[usize], &Bounds),
) {
    const NEIGHBORS: [(i32, i32); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];

    let mut visited = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut component: Vec<usize> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if visited[start] || raw[start] == 0 {
                continue;
            }

            component.clear();
            let mut bounds = Bounds {
                min_x: x,
                max_x: x,
                min_y: y,
                max_y: y,
            };
            stack.push(start);
            visited[start] = true;

            while let Some(index) = stack.pop() {
                let cx = index % w;
                let cy = index / w;
                bounds.min_x = bounds.min_x.min(cx);
                bounds.max_x = bounds.max_x.max(cx);
                bounds.min_y = bounds.min_y.min(cy);
                bounds.max_y = bounds.max_y.max(cy);
                component.push(index);

                let cxi = cx as i32;
                let cyi = cy as i32;
                for &(dx, dy) in &NEIGHBORS {
                    let nx = cxi + dx;
                    let ny = cyi + dy;
                    if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    let next = ny as usize * w + nx as usize;
                    if !visited[next] && raw[next] != 0 {
                        visited[next] = true;
                        stack.push(next);
                    }
                }
            }

            visit(&component, &bounds);
        }
    }
}

/// Extract all 8-connected foreground components with area ≥ `min_area`.
///
/// Components are returned in scanline order (the order their first pixel is
/// encountered), making the result deterministic.
///
/// # Examples
/// ```
/// use image::{GrayImage, Luma};
/// use mana_image::all_connected_components;
/// let mut mask = GrayImage::new(16, 16);
/// for y in 1..3 { for x in 1..3 { mask.put_pixel(x, y, Luma([255])); } } // area 4
/// mask.put_pixel(10, 10, Luma([255])); // area 1, filtered out
/// let comps = all_connected_components(&mask, 2);
/// assert_eq!(comps.len(), 1);
/// assert_eq!(comps[0].area, 4);
/// ```
#[must_use]
pub fn all_connected_components(mask: &GrayImage, min_area: u64) -> Vec<ConnectedComponent> {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let w = width as usize;
    let h = height as usize;
    let mut components = Vec::new();

    for_each_component(mask.as_raw(), w, h, |component, bounds| {
        let area = component.len() as u64;
        if area < min_area {
            return;
        }

        const MARGIN: u32 = 1;
        let crop_x = (bounds.min_x as u32).saturating_sub(MARGIN);
        let crop_y = (bounds.min_y as u32).saturating_sub(MARGIN);
        let crop_w = (bounds.max_x as u32 + MARGIN).min(width - 1) - crop_x + 1;
        let crop_h = (bounds.max_y as u32 + MARGIN).min(height - 1) - crop_y + 1;

        let mut output = GrayImage::new(crop_w, crop_h);
        for index in component {
            let px = (*index % w) as u32;
            let py = (*index / w) as u32;
            output.put_pixel(px - crop_x, py - crop_y, Luma([255]));
        }

        components.push(ConnectedComponent {
            mask: output,
            area,
            crop_offset: (crop_x, crop_y),
        });
    });

    components
}

/// Extract the largest 8-connected foreground component.
///
/// Ties are resolved in scanline order, making the result deterministic.
///
/// # Examples
/// ```
/// use image::{GrayImage, Luma};
/// use mana_image::largest_connected_component;
/// let mut mask = GrayImage::new(8, 6);
/// mask.put_pixel(0, 0, Luma([255])); // tiny blob
/// for y in 2..5 { for x in 3..7 { mask.put_pixel(x, y, Luma([255])); } } // 4x3 = 12
/// let largest = largest_connected_component(&mask).unwrap();
/// assert_eq!(largest.area, 12);
/// ```
#[must_use]
pub fn largest_connected_component(mask: &GrayImage) -> Option<ConnectedComponent> {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return None;
    }

    let w = width as usize;
    let h = height as usize;
    let mut largest: Vec<usize> = Vec::new();

    for_each_component(mask.as_raw(), w, h, |component, _bounds| {
        // Strict `>` keeps the first-encountered (scanline-order) winner on ties.
        if component.len() > largest.len() {
            largest = component.to_vec();
        }
    });

    if largest.is_empty() {
        return None;
    }

    let mut output = GrayImage::new(width, height);
    for index in &largest {
        let x = (*index % w) as u32;
        let y = (*index / w) as u32;
        output.put_pixel(x, y, Luma([255]));
    }

    Some(ConnectedComponent {
        mask: output,
        area: largest.len() as u64,
        crop_offset: (0, 0),
    })
}

/// Rasterize a polygon into a binary mask using the even-odd fill rule.
///
/// Pixel centres are tested and points on polygon edges count as inside.
///
/// # Examples
/// ```
/// use mana_image::{count_foreground, rasterize_polygon};
/// let square = [(2.0, 1.0), (5.0, 1.0), (5.0, 4.0), (2.0, 4.0)];
/// let mask = rasterize_polygon(8, 6, &square);
/// assert_eq!(count_foreground(&mask), 9);
/// ```
#[must_use]
pub fn rasterize_polygon(width: u32, height: u32, points: &[(f32, f32)]) -> GrayImage {
    let mut output = GrayImage::new(width, height);
    if points.len() < 3 || width == 0 || height == 0 {
        return output;
    }

    let min_x = points
        .iter()
        .map(|p| p.0)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as u32;
    let max_x = points
        .iter()
        .map(|p| p.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(width.saturating_sub(1) as f32) as u32;
    let min_y = points
        .iter()
        .map(|p| p.1)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as u32;
    let max_y = points
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(height.saturating_sub(1) as f32) as u32;

    if min_x > max_x || min_y > max_y {
        return output;
    }

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            if point_in_polygon(px, py, points) {
                output.put_pixel(x, y, Luma([255]));
            }
        }
    }

    output
}

fn point_in_polygon(px: f32, py: f32, points: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let mut previous = points.len() - 1;

    for current in 0..points.len() {
        let (ax, ay) = points[previous];
        let (bx, by) = points[current];

        if point_on_segment(px, py, ax, ay, bx, by) {
            return true;
        }

        if (ay > py) != (by > py) {
            let intersection_x = (bx - ax) * (py - ay) / (by - ay) + ax;
            if px < intersection_x {
                inside = !inside;
            }
        }
        previous = current;
    }

    inside
}

fn point_on_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    let cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    if cross.abs() > 1e-4 {
        return false;
    }
    let dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay);
    if dot < 0.0 {
        return false;
    }
    let length_sq = (bx - ax).powi(2) + (by - ay).powi(2);
    dot <= length_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_components_returns_all_disconnected_blobs() {
        let mut mask = GrayImage::new(16, 16);
        // Blob A: 2x2 at (1, 1)
        for y in 1..3 {
            for x in 1..3 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Blob B: 4x2 at (10, 10)
        for y in 10..12 {
            for x in 10..14 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Blob C: 1x1 at (5, 5) — below min_area=2
        mask.put_pixel(5, 5, Luma([255]));

        let components = all_connected_components(&mask, 2);
        assert_eq!(components.len(), 2);
        assert_eq!(components[0].area, 4);
        assert_eq!(components[1].area, 8);
    }

    #[test]
    fn all_components_empty_mask() {
        let mask = GrayImage::new(8, 8);
        assert!(all_connected_components(&mask, 1).is_empty());
    }

    #[test]
    fn largest_component_uses_area_not_scan_order() {
        let mut mask = GrayImage::new(8, 6);
        mask.put_pixel(0, 0, Luma([255]));
        for y in 2..5 {
            for x in 3..7 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }

        let component = largest_connected_component(&mask).unwrap();
        assert_eq!(component.area, 12);
        assert_eq!(count_foreground(&component.mask), 12);
        assert_eq!(component.mask.get_pixel(0, 0)[0], 0);
    }

    #[test]
    fn rasterized_integer_rectangle_matches_pixel_extent() {
        let polygon = [(2.0, 1.0), (5.0, 1.0), (5.0, 4.0), (2.0, 4.0)];
        let mask = rasterize_polygon(8, 6, &polygon);
        assert_eq!(count_foreground(&mask), 9);
        for y in 1..4 {
            for x in 2..5 {
                assert_eq!(mask.get_pixel(x, y)[0], 255);
            }
        }
    }

    #[test]
    fn rasterize_empty_polygon_is_empty() {
        let mask = rasterize_polygon(5, 5, &[]);
        assert_eq!(count_foreground(&mask), 0);
    }
}

//! Zone and line annotators (supervision-style facilitators).
//!
//! These visualize the *output* of the pipeline's zone/line logic (which lives
//! in `mana-scene`: `PolygonZone`, `LineZone`). To keep `mana-annotate` a
//! dependency-free leaf, they are **decoupled**: they take plain geometry
//! (normalized vertices / endpoints) and counters (`u32` / `u64`), never the
//! pipeline structs. The caller wires `zone.current_count()` /
//! `line.in_count()` into the annotator.
//!
//! ```
//! use image::{Rgb, RgbImage};
//! use mana_annotate::{LineZoneAnnotator, PolygonZoneAnnotator};
//!
//! let mut scene = RgbImage::from_pixel(320, 240, Rgb([20, 20, 24]));
//!
//! // A triangular zone currently holding 3 objects.
//! let zone = [[0.2, 0.2], [0.8, 0.3], [0.5, 0.9]];
//! PolygonZoneAnnotator::new(Rgb([0, 200, 255]))
//!     .with_fill_opacity(0.2)
//!     .annotate(&mut scene, &zone, Some(3));
//!
//! // A counting line with running in/out totals.
//! LineZoneAnnotator::new(Rgb([255, 200, 0]))
//!     .annotate(&mut scene, (0.1, 0.5), (0.9, 0.5), 12, 7);
//! ```

use image::{Rgb, RgbImage};
use imageproc::drawing::draw_filled_circle_mut;

use crate::geom::polygon::fill_polygons_into_image;
use crate::palette::get_text_color;
use crate::primitives::{blend_overlay_masked, draw_line};
use crate::text::draw_text_with_background;

/// Draw a thick polyline segment by stacking offset 1px lines along the normal.
fn thick_line(scene: &mut RgbImage, a: (f32, f32), b: (f32, f32), color: Rgb<u8>, thickness: i32) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt();
    let (nx, ny) = if len > 0.0 {
        (-dy / len, dx / len)
    } else {
        (0.0, 0.0)
    };
    let t = thickness.max(1);
    for k in 0..t {
        let off = (k - t / 2) as f32;
        draw_line(
            scene,
            (a.0 + nx * off).round() as i32,
            (a.1 + ny * off).round() as i32,
            (b.0 + nx * off).round() as i32,
            (b.1 + ny * off).round() as i32,
            color,
        );
    }
}

/// Draws a polygon zone outline, optional translucent fill, and a count label.
pub struct PolygonZoneAnnotator {
    color: Rgb<u8>,
    thickness: i32,
    fill_opacity: f32,
    text_scale: Option<f32>,
}

impl PolygonZoneAnnotator {
    /// Create with the given outline color (no fill by default).
    pub fn new(color: Rgb<u8>) -> Self {
        Self {
            color,
            thickness: 3,
            fill_opacity: 0.0,
            text_scale: None,
        }
    }

    /// Set the outline thickness in pixels.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = thickness.max(1);
        self
    }

    /// Set the translucent fill opacity in `0..=1` (0 disables fill).
    pub fn with_fill_opacity(mut self, opacity: f32) -> Self {
        self.fill_opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Pin the count-label text scale in pixels.
    pub fn with_text_scale(mut self, text_scale: f32) -> Self {
        self.text_scale = Some(text_scale);
        self
    }

    /// Draw the zone. `vertices` are normalized `0..1`; `count`, if present,
    /// is rendered as a label at the polygon centroid.
    pub fn annotate(&self, scene: &mut RgbImage, vertices: &[[f32; 2]], count: Option<u32>) {
        if vertices.len() < 2 {
            return;
        }
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);

        if self.fill_opacity > 0.0 && vertices.len() >= 3 {
            let mut overlay = RgbImage::new(w, h);
            let polys = [vertices.to_vec()];
            if fill_polygons_into_image(&mut overlay, &polys, (w as usize, h as usize), &self.color)
            {
                blend_overlay_masked(scene, &overlay, self.fill_opacity);
            }
        }

        for i in 0..vertices.len() {
            let a = vertices[i];
            let b = vertices[(i + 1) % vertices.len()];
            thick_line(
                scene,
                (a[0] * fw, a[1] * fh),
                (b[0] * fw, b[1] * fh),
                self.color,
                self.thickness,
            );
        }

        if let Some(count) = count {
            let cx = vertices.iter().map(|v| v[0]).sum::<f32>() / vertices.len() as f32;
            let cy = vertices.iter().map(|v| v[1]).sum::<f32>() / vertices.len() as f32;
            let scale = self
                .text_scale
                .unwrap_or_else(|| (w.min(h) as f32 * 0.03).max(14.0));
            draw_text_with_background(
                scene,
                &count.to_string(),
                (cx * fw) as i32,
                (cy * fh) as i32,
                scale,
                get_text_color(self.color),
                Some(self.color),
                5,
            );
        }
    }
}

/// Draws a directed counting line with endpoint dots and in/out totals.
pub struct LineZoneAnnotator {
    color: Rgb<u8>,
    thickness: i32,
    text_scale: Option<f32>,
}

impl LineZoneAnnotator {
    /// Create with the given line color.
    pub fn new(color: Rgb<u8>) -> Self {
        Self {
            color,
            thickness: 3,
            text_scale: None,
        }
    }

    /// Set the line thickness in pixels.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = thickness.max(1);
        self
    }

    /// Pin the count-label text scale in pixels.
    pub fn with_text_scale(mut self, text_scale: f32) -> Self {
        self.text_scale = Some(text_scale);
        self
    }

    /// Draw the line. `start`/`end` are normalized `0..1`; `in_count` and
    /// `out_count` are rendered on opposite sides of the line midpoint.
    pub fn annotate(
        &self,
        scene: &mut RgbImage,
        start: (f32, f32),
        end: (f32, f32),
        in_count: u64,
        out_count: u64,
    ) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        let a = (start.0 * fw, start.1 * fh);
        let b = (end.0 * fw, end.1 * fh);

        thick_line(scene, a, b, self.color, self.thickness);
        let dot = (self.thickness + 2).max(3);
        draw_filled_circle_mut(scene, (a.0 as i32, a.1 as i32), dot, self.color);
        draw_filled_circle_mut(scene, (b.0 as i32, b.1 as i32), dot, self.color);

        let mid = ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        let (nx, ny) = (-dy / len, dx / len);
        let scale = self
            .text_scale
            .unwrap_or_else(|| (w.min(h) as f32 * 0.03).max(14.0));
        let text_color = get_text_color(self.color);
        let pad = 22.0;

        draw_text_with_background(
            scene,
            &format!("in {in_count}"),
            (mid.0 + nx * pad) as i32,
            (mid.1 + ny * pad) as i32,
            scale,
            text_color,
            Some(self.color),
            5,
        );
        draw_text_with_background(
            scene,
            &format!("out {out_count}"),
            (mid.0 - nx * pad) as i32,
            (mid.1 - ny * pad) as i32,
            scale,
            text_color,
            Some(self.color),
            5,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_zone_draws_outline() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let zone = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        PolygonZoneAnnotator::new(Rgb([0, 200, 255]))
            .with_thickness(2)
            .annotate(&mut scene, &zone, None);
        // Top edge (y≈16) should have colored pixels.
        assert_ne!(scene.get_pixel(40, 16).0, [0, 0, 0]);
        // Center should remain empty without fill.
        assert_eq!(scene.get_pixel(40, 40).0, [0, 0, 0]);
    }

    #[test]
    fn polygon_zone_fill_paints_interior() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let zone = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        PolygonZoneAnnotator::new(Rgb([0, 200, 255]))
            .with_fill_opacity(1.0)
            .annotate(&mut scene, &zone, None);
        assert_ne!(scene.get_pixel(40, 40).0, [0, 0, 0]);
    }

    #[test]
    fn line_zone_draws_line() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        LineZoneAnnotator::new(Rgb([255, 200, 0])).annotate(
            &mut scene,
            (0.1, 0.5),
            (0.9, 0.5),
            3,
            1,
        );
        assert_ne!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }
}

//! Composable, configurable annotators (supervision-style API).
//!
//! Each annotator is a small configurable value with a uniform
//! [`Annotator::annotate`] method that writes onto the scene **in place**
//! (zero-copy) and can be chained: box, then label, then mask. This is the
//! policy layer; annotators drive the mechanism modules (`primitives`,
//! `text`, `geom`, `palette`).
//!
//! # Styling
//!
//! Every annotator exposes a builder API: a [`ColorPalette`] (built-in or
//! custom), a [`ColorLookup`] (color by index / class / track) and style knobs
//! (thickness, opacity, radius, [`Position`]).
//!
//! ## Outlines
//! [`BoxAnnotator`], [`RoundBoxAnnotator`], [`BoxCornerAnnotator`],
//! [`CircleAnnotator`], [`EllipseAnnotator`], [`OrientedBoxAnnotator`].
//!
//! ## Shading
//! [`ColorAnnotator`] (translucent fill), [`MaskAnnotator`] (segmentation).
//!
//! ## Markers & labels
//! [`DotAnnotator`], [`TriangleAnnotator`], [`LabelAnnotator`].
//!
//! ```
//! use image::{Rgb, RgbImage};
//! use mana_annotate::{Annotator, BoxAnnotator, LabelAnnotator, Detections};
//!
//! let mut scene = RgbImage::from_pixel(320, 240, Rgb([30, 30, 30]));
//! let boxes = [(0.5, 0.5, 0.4, 0.4, 0.9, 0u16)];
//! let det = Detections::new(&boxes);
//!
//! BoxAnnotator::new().annotate(&mut scene, &det);
//! LabelAnnotator::new().annotate(&mut scene, &det);
//! ```

use std::collections::HashMap;

use image::{imageops, Rgb, RgbImage};
use imageproc::drawing::{
    draw_filled_circle_mut, draw_filled_rect_mut, draw_hollow_circle_mut, draw_hollow_ellipse_mut,
    draw_polygon_mut,
};
use imageproc::filter::gaussian_blur_f32;
use imageproc::point::Point;
use imageproc::rect::Rect;

use crate::data::{DetectionTuple, Detections};
use crate::geom::obb::compute_polygon_obb;
use crate::geom::polygon::fill_polygons_into_image;
use crate::palette::{get_class_color, get_text_color, ColorPalette};
use crate::primitives::{
    blend_overlay_masked, draw_box_corners, draw_box_outline, draw_filled_rect_alpha, draw_line,
    draw_obb, draw_rounded_box_outline,
};
use crate::render::calculate_optimal_line_thickness;
use crate::style::{ColorLookup, Position};
use crate::text::draw_text_with_background;

pub mod keypoint;
pub mod temporal;
pub mod zone;
pub use keypoint::{EdgeAnnotator, KeyPointAnnotator, VertexAnnotator};
pub use temporal::{HeatMapAnnotator, TemporalAnnotator, TraceAnnotator};
pub use zone::{LineZoneAnnotator, PolygonZoneAnnotator};

/// Uniform, chainable contract for detection annotators.
pub trait Annotator {
    /// Draw onto `scene` in place from the given detections.
    fn annotate(&self, scene: &mut RgbImage, detections: &Detections<'_>);
}

/// Pixel-space box `(x1, y1, x2, y2)` plus `(confidence, class_id)`, or `None`
/// if the detection is degenerate (zero confidence/size or empty area).
#[inline]
fn pixel_box(t: &DetectionTuple, fw: f32, fh: f32) -> Option<(i32, i32, i32, i32, f32, u16)> {
    let (cx, cy, bw, bh, conf, class_id) = *t;
    if conf <= 0.0 || bw <= 0.0 || bh <= 0.0 {
        return None;
    }
    let x1 = ((cx - bw * 0.5) * fw).round().max(0.0) as i32;
    let y1 = ((cy - bh * 0.5) * fh).round().max(0.0) as i32;
    let x2 = ((cx + bw * 0.5) * fw).round().min(fw - 1.0) as i32;
    let y2 = ((cy + bh * 0.5) * fh).round().min(fh - 1.0) as i32;
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some((x1, y1, x2, y2, conf, class_id))
}

/// Draws a hollow, class-colored box per detection.
pub struct BoxAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    thickness: Option<i32>,
}

impl Default for BoxAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            thickness: None,
        }
    }
}

impl BoxAnnotator {
    /// Create with defaults (palette by class, resolution-aware thickness).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Pin the line thickness (otherwise derived from the frame resolution).
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = Some(thickness);
        self
    }
}

impl Annotator for BoxAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let thickness = self
            .thickness
            .unwrap_or_else(|| calculate_optimal_line_thickness((w, h)));
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            if pixel_box(&det.boxes()[i], fw, fh).is_none() {
                continue;
            }
            let (cx, cy, bw, bh, _, _) = det.boxes()[i];
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            draw_box_outline(scene, cx, cy, bw, bh, color, thickness);
        }
    }
}

/// Draws a rounded-corner hollow box per detection.
pub struct RoundBoxAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    thickness: Option<i32>,
    roundness: f32,
}

impl Default for RoundBoxAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            thickness: None,
            roundness: 0.3,
        }
    }
}

impl RoundBoxAnnotator {
    /// Create with defaults (30% corner roundness).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Pin the line thickness (otherwise derived from the frame resolution).
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = Some(thickness);
        self
    }

    /// Corner roundness in `0..=1` (fraction of the shorter side's half).
    pub fn with_roundness(mut self, roundness: f32) -> Self {
        self.roundness = roundness.clamp(0.0, 1.0);
        self
    }
}

impl Annotator for RoundBoxAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let thickness = self
            .thickness
            .unwrap_or_else(|| calculate_optimal_line_thickness((w, h)));
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let short = (x2 - x1).min(y2 - y1) as f32;
            let radius = self.roundness * short * 0.5;
            for t in 0..thickness.max(1) {
                draw_rounded_box_outline(
                    scene,
                    x1 + t,
                    y1 + t,
                    x2 - t,
                    y2 - t,
                    (radius - t as f32).max(0.0),
                    color,
                );
            }
        }
    }
}

/// Draws only the corner brackets of each box (lighter than a full outline).
pub struct BoxCornerAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    thickness: Option<i32>,
    corner_len: Option<i32>,
}

impl Default for BoxCornerAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            thickness: None,
            corner_len: None,
        }
    }
}

impl BoxCornerAnnotator {
    /// Create with defaults (resolution-aware thickness, auto corner length).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Pin the bracket thickness.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = Some(thickness);
        self
    }

    /// Pin the bracket arm length in pixels (otherwise 25% of the shorter side).
    pub fn with_corner_length(mut self, corner_len: i32) -> Self {
        self.corner_len = Some(corner_len);
        self
    }
}

impl Annotator for BoxCornerAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let thickness = self
            .thickness
            .unwrap_or_else(|| calculate_optimal_line_thickness((w, h)));
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let corner_len = self
                .corner_len
                .unwrap_or(((x2 - x1).min(y2 - y1) as f32 * 0.25) as i32);
            draw_box_corners(scene, (x1, y1, x2, y2), color, thickness, corner_len);
        }
    }
}

/// Draws a circle enclosing each box (centered, radius = half the diagonal).
pub struct CircleAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    thickness: Option<i32>,
}

impl Default for CircleAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            thickness: None,
        }
    }
}

impl CircleAnnotator {
    /// Create with defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Pin the line thickness.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = Some(thickness);
        self
    }
}

impl Annotator for CircleAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let thickness = self
            .thickness
            .unwrap_or_else(|| calculate_optimal_line_thickness((w, h)));
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let cx = (x1 + x2) / 2;
            let cy = (y1 + y2) / 2;
            let dx = (x2 - x1) as f32;
            let dy = (y2 - y1) as f32;
            let radius = ((dx * dx + dy * dy).sqrt() * 0.5) as i32;
            for t in 0..thickness.max(1) {
                let r = radius - t;
                if r > 0 {
                    draw_hollow_circle_mut(scene, (cx, cy), r, color);
                }
            }
        }
    }
}

/// Draws a broadcast-style ellipse under each box (centered on the bottom edge).
pub struct EllipseAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    thickness: Option<i32>,
}

impl Default for EllipseAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            thickness: None,
        }
    }
}

impl EllipseAnnotator {
    /// Create with defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Pin the line thickness.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = Some(thickness);
        self
    }
}

impl Annotator for EllipseAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let thickness = self
            .thickness
            .unwrap_or_else(|| calculate_optimal_line_thickness((w, h)));
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, _y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let cx = (x1 + x2) / 2;
            let wr = ((x2 - x1) as f32 * 0.5) as i32;
            let hr = ((x2 - x1) as f32 * 0.2) as i32;
            for t in 0..thickness.max(1) {
                let ww = wr - t;
                let hh = hr - t;
                if ww > 0 && hh > 0 {
                    draw_hollow_ellipse_mut(scene, (cx, y2), ww, hh, color);
                }
            }
        }
    }
}

/// Fills each box with a translucent class color (shading).
pub struct ColorAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    opacity: f32,
}

impl Default for ColorAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            opacity: 0.5,
        }
    }
}

impl ColorAnnotator {
    /// Create with the default opacity (0.5).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set the fill opacity in `0..=1`.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }
}

impl Annotator for ColorAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            draw_filled_rect_alpha(
                scene,
                x1,
                y1,
                (x2 - x1) as u32,
                (y2 - y1) as u32,
                color,
                self.opacity,
            );
        }
    }
}

/// Draws a filled dot at a chosen anchor of each box.
pub struct DotAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    position: Position,
    radius: i32,
}

impl Default for DotAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            position: Position::BottomCenter,
            radius: 4,
        }
    }
}

impl DotAnnotator {
    /// Create with defaults (radius 4, bottom-center).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set where the dot is anchored.
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// Set the dot radius in pixels.
    pub fn with_radius(mut self, radius: i32) -> Self {
        self.radius = radius;
        self
    }
}

impl Annotator for DotAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let (ax, ay) = self.position.anchor(x1, y1, x2, y2);
            draw_filled_circle_mut(scene, (ax, ay), self.radius, color);
        }
    }
}

/// Draws a downward-pointing filled triangle marker at a chosen anchor.
pub struct TriangleAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    position: Position,
    base: i32,
    height: i32,
}

impl Default for TriangleAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            position: Position::TopCenter,
            base: 16,
            height: 14,
        }
    }
}

impl TriangleAnnotator {
    /// Create with defaults (base 16, height 14, anchored top-center).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set where the triangle's tip is anchored.
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// Set the triangle base width and height in pixels.
    pub fn with_size(mut self, base: i32, height: i32) -> Self {
        self.base = base;
        self.height = height;
        self
    }
}

impl Annotator for TriangleAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        let half = self.base / 2;
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let (tx, ty) = self.position.anchor(x1, y1, x2, y2);
            // Tip at the anchor, pointing down; base sits `height` px above it.
            let poly = [
                Point::new(tx, ty),
                Point::new(tx - half, ty - self.height),
                Point::new(tx + half, ty - self.height),
            ];
            // draw_polygon_mut requires the polygon to not repeat the first point.
            draw_polygon_mut(scene, &poly, color);
        }
    }
}

/// Draws a `class confidence%` label per detection.
///
/// By default labels read `"{class_id} {conf}%"`. Supply names with
/// [`LabelAnnotator::with_class_names`], or fully custom strings with
/// [`LabelAnnotator::with_labels`].
pub struct LabelAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    position: Position,
    text_scale: Option<f32>,
    class_names: HashMap<u16, String>,
    labels: Option<Vec<String>>,
}

impl Default for LabelAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            position: Position::TopLeft,
            text_scale: None,
            class_names: HashMap::new(),
            labels: None,
        }
    }
}

impl LabelAnnotator {
    /// Create with defaults (color by class, label at the top-left).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set where the label is anchored relative to its box.
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// Pin the text scale in pixels (otherwise derived from resolution).
    pub fn with_text_scale(mut self, text_scale: f32) -> Self {
        self.text_scale = Some(text_scale);
        self
    }

    /// Provide class-id to name mappings used to build label text.
    pub fn with_class_names(mut self, class_names: HashMap<u16, String>) -> Self {
        self.class_names = class_names;
        self
    }

    /// Provide fully custom per-detection label strings (one per detection).
    ///
    /// When the count does not match the batch, labels fall back to names/ids.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = Some(labels);
        self
    }

    fn label_text(&self, i: usize, conf: f32, class_id: u16) -> String {
        if let Some(labels) = &self.labels {
            if labels.len() > i {
                return labels[i].clone();
            }
        }
        match self.class_names.get(&class_id) {
            Some(name) => format!("{name} {:.0}%", conf * 100.0),
            None => format!("{class_id} {:.0}%", conf * 100.0),
        }
    }
}

impl Annotator for LabelAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        // Readable default: ~2% of the smallest side, floored at 12 px.
        let scale = self
            .text_scale
            .unwrap_or_else(|| (w.min(h) as f32 * 0.02).max(12.0));

        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, conf, class_id)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let text_color = get_text_color(color);
            let label = self.label_text(i, conf, class_id);

            let (ax, ay) = self.position.anchor(x1, y1, x2, y2);
            // Nudge the label just outside the box for top/bottom anchors.
            let ay = if self.position.is_bottom() {
                ay + 8
            } else {
                ay - 4
            };

            draw_text_with_background(scene, &label, ax, ay, scale, text_color, Some(color), 4);
        }
    }
}

/// Overlays per-instance segmentation masks at a fixed opacity.
///
/// Requires masks attached via [`Detections::with_segments`]; otherwise it is
/// a no-op. Polygons are normalized, so the overlay is rasterized at the scene
/// resolution (independent of the source mask size).
pub struct MaskAnnotator {
    opacity: f32,
}

impl Default for MaskAnnotator {
    fn default() -> Self {
        Self { opacity: 0.5 }
    }
}

impl MaskAnnotator {
    /// Create with the default opacity (0.5).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the overlay opacity in `0..=1`.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }
}

impl Annotator for MaskAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let Some(segments) = det.segments() else {
            return;
        };
        if segments.is_empty() {
            return;
        }

        let (sw, sh) = scene.dimensions();
        let scene_dims = (sw as usize, sh as usize);
        let mut overlay = scene.clone();
        let mut drawn = false;
        for seg in segments {
            let color = get_class_color(seg.class_id as usize);
            if fill_polygons_into_image(&mut overlay, seg.polygons, scene_dims, &color) {
                drawn = true;
            }
        }

        if drawn {
            blend_overlay_masked(scene, &overlay, self.opacity);
        }
    }
}

/// Draws an oriented bounding box per segmentation instance.
///
/// The OBB is recovered by PCA over the instance's largest polygon
/// ([`compute_polygon_obb`]). Requires masks attached via
/// [`Detections::with_segments`]; otherwise it is a no-op.
pub struct OrientedBoxAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
}

impl Default for OrientedBoxAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
        }
    }
}

impl OrientedBoxAnnotator {
    /// Create with defaults (color by class).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }
}

impl Annotator for OrientedBoxAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let Some(segments) = det.segments() else {
            return;
        };
        for (i, seg) in segments.iter().enumerate() {
            let Some(polygon) = seg.polygons.iter().max_by_key(|p| p.len()) else {
                continue;
            };
            let Some(obb) = compute_polygon_obb(polygon) else {
                continue;
            };
            let idx = match self.color_lookup {
                ColorLookup::Class => seg.class_id as usize,
                ColorLookup::Index => i,
                ColorLookup::Track => det.color_index(i, ColorLookup::Track),
            };
            draw_obb(
                scene,
                obb.cx,
                obb.cy,
                obb.w,
                obb.h,
                obb.rotation,
                self.palette.color(idx),
            );
        }
    }
}

/// Blurs the interior of each box (privacy / de-identification).
pub struct BlurAnnotator {
    sigma: f32,
}

impl Default for BlurAnnotator {
    fn default() -> Self {
        Self { sigma: 8.0 }
    }
}

impl BlurAnnotator {
    /// Create with the default Gaussian sigma (8.0).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the Gaussian blur sigma (higher is blurrier).
    pub fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = sigma.max(0.1);
        self
    }
}

impl Annotator for BlurAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let region = imageops::crop_imm(scene, x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32)
                .to_image();
            let blurred = gaussian_blur_f32(&region, self.sigma);
            imageops::overlay(scene, &blurred, x1 as i64, y1 as i64);
        }
    }
}

/// Pixelates the interior of each box (mosaic de-identification).
pub struct PixelateAnnotator {
    block: u32,
}

impl Default for PixelateAnnotator {
    fn default() -> Self {
        Self { block: 12 }
    }
}

impl PixelateAnnotator {
    /// Create with the default block size (12 px).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the mosaic block size in pixels (larger is coarser).
    pub fn with_block_size(mut self, block: u32) -> Self {
        self.block = block.max(1);
        self
    }
}

impl Annotator for PixelateAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let (bw, bh) = ((x2 - x1) as u32, (y2 - y1) as u32);
            let region = imageops::crop_imm(scene, x1 as u32, y1 as u32, bw, bh).to_image();
            let small = imageops::resize(
                &region,
                (bw / self.block).max(1),
                (bh / self.block).max(1),
                imageops::FilterType::Triangle,
            );
            let mosaic = imageops::resize(&small, bw, bh, imageops::FilterType::Nearest);
            imageops::overlay(scene, &mosaic, x1 as i64, y1 as i64);
        }
    }
}

/// Draws a horizontal confidence bar above each box.
pub struct PercentageBarAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    height: i32,
}

impl Default for PercentageBarAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            height: 8,
        }
    }
}

impl PercentageBarAnnotator {
    /// Create with the default bar height (8 px).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set the bar height in pixels.
    pub fn with_height(mut self, height: i32) -> Self {
        self.height = height.max(1);
        self
    }
}

impl Annotator for PercentageBarAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for i in 0..det.len() {
            let Some((x1, y1, x2, _y2, conf, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let color = self.palette.color(det.color_index(i, self.color_lookup));
            let bar_w = (x2 - x1).max(1);
            let bar_y = (y1 - self.height - 2).max(0);
            // Track background, then filled portion proportional to confidence.
            draw_filled_rect_mut(
                scene,
                Rect::at(x1, bar_y).of_size(bar_w as u32, self.height as u32),
                Rgb([40, 40, 40]),
            );
            let fill_w = (bar_w as f32 * conf.clamp(0.0, 1.0)) as u32;
            if fill_w > 0 {
                draw_filled_rect_mut(
                    scene,
                    Rect::at(x1, bar_y).of_size(fill_w, self.height as u32),
                    color,
                );
            }
        }
    }
}

/// Draws the outline of each segmentation polygon.
///
/// Requires masks attached via [`Detections::with_segments`]; otherwise it is
/// a no-op.
pub struct PolygonAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
}

impl Default for PolygonAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
        }
    }
}

impl PolygonAnnotator {
    /// Create with defaults (color by class).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }
}

impl Annotator for PolygonAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let Some(segments) = det.segments() else {
            return;
        };
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        for (i, seg) in segments.iter().enumerate() {
            let idx = match self.color_lookup {
                ColorLookup::Class => seg.class_id as usize,
                ColorLookup::Index => i,
                ColorLookup::Track => det.color_index(i, ColorLookup::Track),
            };
            let color = self.palette.color(idx);
            for poly in seg.polygons {
                if poly.len() < 2 {
                    continue;
                }
                for j in 0..poly.len() {
                    let a = poly[j];
                    let b = poly[(j + 1) % poly.len()];
                    draw_line(
                        scene,
                        (a[0] * fw) as i32,
                        (a[1] * fh) as i32,
                        (b[0] * fw) as i32,
                        (b[1] * fh) as i32,
                        color,
                    );
                }
            }
        }
    }
}

/// Draws a soft colored glow (halo) around each segmentation instance.
///
/// Requires masks attached via [`Detections::with_segments`]; otherwise it is
/// a no-op.
pub struct HaloAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    sigma: f32,
    opacity: f32,
}

impl Default for HaloAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Class,
            sigma: 6.0,
            opacity: 0.7,
        }
    }
}

impl HaloAnnotator {
    /// Create with defaults (sigma 6, opacity 0.7).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the color palette.
    pub fn with_palette(mut self, palette: ColorPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Set the color lookup policy.
    pub fn with_color_lookup(mut self, lookup: ColorLookup) -> Self {
        self.color_lookup = lookup;
        self
    }

    /// Set the glow softness (Gaussian sigma).
    pub fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = sigma.max(0.1);
        self
    }

    /// Set the glow opacity in `0..=1`.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }
}

impl Annotator for HaloAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let Some(segments) = det.segments() else {
            return;
        };
        if segments.is_empty() {
            return;
        }
        let (w, h) = scene.dimensions();
        let scene_dims = (w as usize, h as usize);
        // Rasterize masks onto a black canvas, blur into a glow, then blend.
        let mut glow = RgbImage::new(w, h);
        let mut drawn = false;
        for (i, seg) in segments.iter().enumerate() {
            let idx = match self.color_lookup {
                ColorLookup::Class => seg.class_id as usize,
                ColorLookup::Index => i,
                ColorLookup::Track => det.color_index(i, ColorLookup::Track),
            };
            let color = self.palette.color(idx);
            if fill_polygons_into_image(&mut glow, seg.polygons, scene_dims, &color) {
                drawn = true;
            }
        }
        if drawn {
            let blurred = gaussian_blur_f32(&glow, self.sigma);
            blend_overlay_masked(scene, &blurred, self.opacity);
        }
    }
}

/// Dims the whole scene except the detection boxes (spotlight effect).
pub struct BackgroundOverlayAnnotator {
    color: Rgb<u8>,
    opacity: f32,
}

impl Default for BackgroundOverlayAnnotator {
    fn default() -> Self {
        Self {
            color: Rgb([0, 0, 0]),
            opacity: 0.5,
        }
    }
}

impl BackgroundOverlayAnnotator {
    /// Create with defaults (dim to black at 0.5 opacity).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the overlay color the background is blended toward.
    pub fn with_color(mut self, color: Rgb<u8>) -> Self {
        self.color = color;
        self
    }

    /// Set the dimming opacity in `0..=1`.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }
}

impl Annotator for BackgroundOverlayAnnotator {
    fn annotate(&self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);
        // Keep a copy of the foreground regions, dim everything, restore boxes.
        let original = scene.clone();
        let alpha = self.opacity.clamp(0.0, 1.0);
        for px in scene.pixels_mut() {
            for c in 0..3 {
                px.0[c] = (px.0[c] as f32 * (1.0 - alpha) + self.color.0[c] as f32 * alpha) as u8;
            }
        }
        for i in 0..det.len() {
            let Some((x1, y1, x2, y2, _, _)) = pixel_box(&det.boxes()[i], fw, fh) else {
                continue;
            };
            let region = imageops::crop_imm(&original, x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32)
                .to_image();
            imageops::overlay(scene, &region, x1 as i64, y1 as i64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotate::segment::SegmentOverlay;
    use crate::palette::ColorPalette;
    use image::Rgb;

    fn one_box() -> [DetectionTuple; 1] {
        [(0.5, 0.5, 0.5, 0.5, 0.9, 0u16)]
    }

    #[test]
    fn box_annotator_draws_border() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([50u8, 50, 50]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        BoxAnnotator::new().annotate(&mut scene, &det);
        assert_ne!(scene.get_pixel(16, 32).0, [50, 50, 50]);
        assert_eq!(scene.get_pixel(0, 0).0, [50, 50, 50]);
    }

    #[test]
    fn box_annotator_skips_zero_conf() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([50u8, 50, 50]));
        let boxes = [(0.5, 0.5, 0.5, 0.5, 0.0, 0u16)];
        let det = Detections::new(&boxes);
        BoxAnnotator::new().annotate(&mut scene, &det);
        assert_eq!(scene.get_pixel(16, 32).0, [50, 50, 50]);
    }

    #[test]
    fn custom_palette_overrides_color() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        let pal = ColorPalette::custom(vec![Rgb([7, 8, 9])]);
        ColorAnnotator::new()
            .with_palette(pal)
            .with_opacity(1.0)
            .annotate(&mut scene, &det);
        assert_eq!(scene.get_pixel(32, 32).0, [7, 8, 9]);
    }

    #[test]
    fn color_annotator_fills_interior() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        ColorAnnotator::new().with_opacity(1.0).annotate(&mut scene, &det);
        assert_ne!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }

    #[test]
    fn dot_annotator_marks_anchor() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        DotAnnotator::new()
            .with_position(Position::Center)
            .with_radius(3)
            .annotate(&mut scene, &det);
        assert_ne!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }

    #[test]
    fn corner_annotator_draws_corners_not_edges() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        BoxCornerAnnotator::new()
            .with_thickness(2)
            .annotate(&mut scene, &det);
        // Corner region near top-left of the box (box spans 16..48).
        assert_ne!(scene.get_pixel(16, 16).0, [0, 0, 0]);
        // Mid-edge bottom should stay clear of brackets.
        assert_eq!(scene.get_pixel(32, 48).0, [0, 0, 0]);
    }

    #[test]
    fn label_custom_labels_used() {
        let mut scene = RgbImage::from_pixel(128, 128, Rgb([0u8, 0, 0]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        // Just ensure it draws something without panicking.
        LabelAnnotator::new()
            .with_labels(vec!["hello".to_string()])
            .with_position(Position::Center)
            .annotate(&mut scene, &det);
    }

    #[test]
    fn mask_annotator_noop_without_segments() {
        let mut scene = RgbImage::from_pixel(8, 8, Rgb([10u8, 20, 30]));
        let boxes = one_box();
        let det = Detections::new(&boxes);
        MaskAnnotator::new().annotate(&mut scene, &det);
        assert_eq!(scene.get_pixel(4, 4).0, [10, 20, 30]);
    }

    #[test]
    fn mask_annotator_blends_with_segments() {
        let mut scene = RgbImage::from_pixel(4, 4, Rgb([100u8, 100, 100]));
        let polygons = vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]];
        let segments = [SegmentOverlay {
            class_id: 0,
            mask_w: 4,
            mask_h: 4,
            polygons: &polygons,
        }];
        let boxes = [(0.5, 0.5, 1.0, 1.0, 0.9, 0u16)];
        let det = Detections::new(&boxes).with_segments(&segments);
        MaskAnnotator::new().annotate(&mut scene, &det);
        assert_ne!(scene.get_pixel(0, 0).0, [100, 100, 100]);
    }
}

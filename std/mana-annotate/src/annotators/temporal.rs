//! Stateful annotators that accumulate across video frames.
//!
//! Unlike the per-frame [`Annotator`](crate::Annotator) trait, these keep
//! internal state between calls, so they take `&mut self`. This is the
//! idiomatic Rust equivalent of supervision's stateful annotators.
//!
//! - [`TraceAnnotator`] draws each tracked object's recent path (requires
//!   tracker ids via [`Detections::with_tracker_ids`]).
//! - [`HeatMapAnnotator`] accumulates a detection-density heat map.

use std::collections::HashMap;

use image::RgbImage;

use crate::data::Detections;
use crate::palette::ColorPalette;
use crate::primitives::draw_line;
use crate::style::ColorLookup;

/// Uniform contract for annotators with cross-frame state.
pub trait TemporalAnnotator {
    /// Update internal state from this frame's detections and draw in place.
    fn annotate(&mut self, scene: &mut RgbImage, detections: &Detections<'_>);

    /// Clear accumulated state (e.g. between videos).
    fn reset(&mut self);
}

/// Draws each tracked object's recent trajectory as a polyline.
///
/// Requires per-detection tracker ids ([`Detections::with_tracker_ids`]);
/// detections without ids are ignored.
pub struct TraceAnnotator {
    palette: ColorPalette,
    color_lookup: ColorLookup,
    max_len: usize,
    thickness: i32,
    history: HashMap<u32, Vec<(f32, f32)>>,
}

impl Default for TraceAnnotator {
    fn default() -> Self {
        Self {
            palette: ColorPalette::Default,
            color_lookup: ColorLookup::Track,
            max_len: 30,
            thickness: 2,
            history: HashMap::new(),
        }
    }
}

impl TraceAnnotator {
    /// Create with defaults (last 30 positions, color by track).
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

    /// Set how many recent positions to keep per track.
    pub fn with_trace_length(mut self, max_len: usize) -> Self {
        self.max_len = max_len.max(1);
        self
    }

    /// Set the trace line thickness in pixels.
    pub fn with_thickness(mut self, thickness: i32) -> Self {
        self.thickness = thickness.max(1);
        self
    }
}

impl TemporalAnnotator for TraceAnnotator {
    fn annotate(&mut self, scene: &mut RgbImage, det: &Detections<'_>) {
        let Some(ids) = det.tracker_ids() else {
            return;
        };
        let (w, h) = scene.dimensions();
        let (fw, fh) = (w as f32, h as f32);

        for i in 0..det.len() {
            let Some(&id) = ids.get(i) else { continue };
            let (cx, cy, _, _, _, _) = det.boxes()[i];
            let track = self.history.entry(id).or_default();
            track.push((cx, cy));
            if track.len() > self.max_len {
                let overflow = track.len() - self.max_len;
                track.drain(0..overflow);
            }

            let color = self.palette.color(det.color_index(i, self.color_lookup));
            for seg in track.windows(2) {
                let (ax, ay) = (seg[0].0 * fw, seg[0].1 * fh);
                let (bx, by) = (seg[1].0 * fw, seg[1].1 * fh);
                for t in 0..self.thickness {
                    let off = t - self.thickness / 2;
                    draw_line(
                        scene,
                        ax as i32,
                        ay as i32 + off,
                        bx as i32,
                        by as i32 + off,
                        color,
                    );
                }
            }
        }
    }

    fn reset(&mut self) {
        self.history.clear();
    }
}

/// Accumulates a detection-density heat map over frames and overlays it.
pub struct HeatMapAnnotator {
    grid: Vec<f32>,
    dims: Option<(u32, u32)>,
    radius_frac: f32,
    decay: f32,
    opacity: f32,
}

impl Default for HeatMapAnnotator {
    fn default() -> Self {
        Self {
            grid: Vec::new(),
            dims: None,
            radius_frac: 0.08,
            decay: 0.98,
            opacity: 0.6,
        }
    }
}

impl HeatMapAnnotator {
    /// Create with defaults (radius 8% of the frame, slow decay).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the contribution radius as a fraction of the smaller frame side.
    pub fn with_radius(mut self, radius_frac: f32) -> Self {
        self.radius_frac = radius_frac.clamp(0.005, 1.0);
        self
    }

    /// Set the per-frame decay multiplier in `0..=1` (1.0 = never fade).
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.clamp(0.0, 1.0);
        self
    }

    /// Set the overlay opacity in `0..=1`.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }
}

/// Map a normalized intensity `0..1` to a blue->green->red heat color.
fn heat_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    // Piecewise blue -> cyan -> green -> yellow -> red.
    let (r, g, b) = if t < 0.25 {
        (0.0, t / 0.25, 1.0)
    } else if t < 0.5 {
        (0.0, 1.0, 1.0 - (t - 0.25) / 0.25)
    } else if t < 0.75 {
        ((t - 0.5) / 0.25, 1.0, 0.0)
    } else {
        (1.0, 1.0 - (t - 0.75) / 0.25, 0.0)
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

impl TemporalAnnotator for HeatMapAnnotator {
    fn annotate(&mut self, scene: &mut RgbImage, det: &Detections<'_>) {
        let (w, h) = scene.dimensions();
        if self.dims != Some((w, h)) {
            self.grid = vec![0.0; (w * h) as usize];
            self.dims = Some((w, h));
        }

        // Fade previous accumulation.
        if self.decay < 1.0 {
            for v in &mut self.grid {
                *v *= self.decay;
            }
        }

        let radius = (w.min(h) as f32 * self.radius_frac).max(1.0);
        let r2 = radius * radius;
        let ri = radius.ceil() as i32;
        for &(cx, cy, bw, bh, conf, _) in det.boxes() {
            if conf <= 0.0 || bw <= 0.0 || bh <= 0.0 {
                continue;
            }
            let px = (cx * w as f32) as i32;
            let py = (cy * h as f32) as i32;
            for dy in -ri..=ri {
                let y = py + dy;
                if y < 0 || y >= h as i32 {
                    continue;
                }
                for dx in -ri..=ri {
                    let x = px + dx;
                    if x < 0 || x >= w as i32 {
                        continue;
                    }
                    let d2 = (dx * dx + dy * dy) as f32;
                    if d2 <= r2 {
                        // Linear falloff from the center.
                        let weight = 1.0 - (d2 / r2).sqrt();
                        self.grid[(y as u32 * w + x as u32) as usize] += weight;
                    }
                }
            }
        }

        // Render: normalize by the running max and blend a heat color in.
        let max = self.grid.iter().copied().fold(0.0_f32, f32::max);
        if max <= 0.0 {
            return;
        }
        let buf: &mut [u8] = scene;
        for (px, &acc) in buf.chunks_exact_mut(3).zip(self.grid.iter()) {
            if acc <= 0.0 {
                continue;
            }
            let t = acc / max;
            let color = heat_color(t);
            let a = self.opacity * t;
            for c in 0..3 {
                px[c] = (color[c] as f32 * a + px[c] as f32 * (1.0 - a)) as u8;
            }
        }
    }

    fn reset(&mut self) {
        self.grid.clear();
        self.dims = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn trace_requires_tracker_ids() {
        let mut scene = RgbImage::from_pixel(32, 32, Rgb([0u8, 0, 0]));
        let boxes = [(0.5, 0.5, 0.2, 0.2, 0.9, 0u16)];
        let det = Detections::new(&boxes);
        TraceAnnotator::new().annotate(&mut scene, &det);
        assert_eq!(scene.get_pixel(16, 16).0, [0, 0, 0]);
    }

    #[test]
    fn trace_draws_after_two_frames() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let ids = [7u32];
        let mut trace = TraceAnnotator::new();
        let b1 = [(0.2, 0.5, 0.1, 0.1, 0.9, 0u16)];
        let b2 = [(0.8, 0.5, 0.1, 0.1, 0.9, 0u16)];
        trace.annotate(&mut scene, &Detections::new(&b1).with_tracker_ids(&ids));
        trace.annotate(&mut scene, &Detections::new(&b2).with_tracker_ids(&ids));
        // A line should now cross the middle row.
        assert_ne!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }

    #[test]
    fn heatmap_accumulates_and_renders() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let boxes = [(0.5, 0.5, 0.2, 0.2, 0.9, 0u16)];
        let det = Detections::new(&boxes);
        let mut heat = HeatMapAnnotator::new().with_opacity(1.0);
        heat.annotate(&mut scene, &det);
        // Center should be hottest (red-ish), clearly non-black.
        assert_ne!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }

    #[test]
    fn heatmap_reset_clears() {
        let mut heat = HeatMapAnnotator::new();
        let mut scene = RgbImage::from_pixel(16, 16, Rgb([0u8, 0, 0]));
        let boxes = [(0.5, 0.5, 0.2, 0.2, 0.9, 0u16)];
        heat.annotate(&mut scene, &Detections::new(&boxes));
        heat.reset();
        assert!(heat.dims.is_none());
        assert!(heat.grid.is_empty());
    }
}

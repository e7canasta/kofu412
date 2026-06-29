// mana-runtime/src/roi.rs — Inference ROI focus and letterbox geometry.
// ======================================================================
// MECHANISM vs POLICY (see crate docs): the inference ROI focus is POLICY (from
// TOML), captured by [`InferenceRoi`]. The crop + the geometry handed to a
// dialect so boxes map back to the FULL frame is MECHANISM, captured by
// [`RoiGeom`].

/// Inference ROI focus (POLICY): which region of the frame is cropped and fed
/// to the model. `Full` = whole frame (default, unchanged behavior).
#[derive(Debug, Clone, Copy)]
pub enum InferenceRoi {
    Full,
    /// Square crop from the image center, side = min(width, height).
    CenterSquare,
    /// Explicit rect in normalized top-left coords (0..1).
    Rect { x: f32, y: f32, w: f32, h: f32 },
}

impl InferenceRoi {
    /// Resolve to a pixel rect `(ox, oy, rw, rh)`, clamped inside the frame.
    pub fn resolve(&self, fw: u32, fh: u32) -> (u32, u32, u32, u32) {
        match *self {
            InferenceRoi::Full => (0, 0, fw, fh),
            InferenceRoi::CenterSquare => {
                let side = fw.min(fh);
                ((fw - side) / 2, (fh - side) / 2, side, side)
            }
            InferenceRoi::Rect { x, y, w, h } => {
                let (fwi, fhi) = (fw as i64, fh as i64);
                let ox = ((x * fw as f32).round() as i64).clamp(0, fwi - 1);
                let oy = ((y * fh as f32).round() as i64).clamp(0, fhi - 1);
                let rw = ((w * fw as f32).round() as i64).clamp(1, fwi - ox);
                let rh = ((h * fh as f32).round() as i64).clamp(1, fhi - oy);
                (ox as u32, oy as u32, rw as u32, rh as u32)
            }
        }
    }
}

/// Geometry handed to a decoder so it can map boxes from model-input space all
/// the way back to FULL-frame normalized coords (MECHANISM).
#[derive(Debug, Clone, Copy)]
pub struct RoiGeom {
    /// Full frame dimensions.
    pub frame_w: u32,
    pub frame_h: u32,
    /// ROI crop origin + size in full-frame pixels.
    pub ox: u32,
    pub oy: u32,
    pub rw: u32,
    pub rh: u32,
    /// Model input dimensions the crop was letterboxed into.
    pub input_w: u32,
    pub input_h: u32,
}

impl RoiGeom {
    /// Returns `(scale, pad_left, pad_top)` — the letterbox parameters used
    /// to scale and pad the ROI into the model input dimensions.
    ///
    /// `scale` is the uniform scale (aspect-ratio preserving fit).
    /// `pad_left` and `pad_top` are the horizontal/vertical offsets of the
    /// letterbox within the model input.
    #[must_use]
    pub fn letterbox_params(&self) -> (f32, f32, f32) {
        let iw = self.input_w as f32;
        let ih = self.input_h as f32;
        let rw = self.rw as f32;
        let rh = self.rh as f32;
        let scale = (iw / rw).min(ih / rh);
        let pad_left = (iw - rw * scale) / 2.0;
        let pad_top = (ih - rh * scale) / 2.0;
        (scale, pad_left, pad_top)
    }
}

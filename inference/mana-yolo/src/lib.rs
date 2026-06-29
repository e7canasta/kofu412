// mana-yolo — Classic YOLO decode for detect, pose, and segment.
// ================================================================
#![forbid(unsafe_code)]

pub mod config;
pub mod detect;
pub mod dialect;
pub mod pose;
pub mod segment;

// Re-exports from mana-geometry — the canonical home for shared geometry
// functions. Retained here for backward compatibility; new code should
// import directly from `mana_geometry`.
pub use mana_geometry::compact_mask::bilinear_resize_mask;
pub use mana_geometry::transform::unletterbox;

// Re-exports from mana-decode-common — shared standalone utilities
// extracted from mana-yolo so rfdetr and yolo26 don't need a yolo dep.
pub use mana_decode_common::{
    annotate_and_save_segments, compute_segment_obbs, load_class_names,
    parse_kpt_shape, parse_roi, segment_results_to_json, SegmentResult,
};

/// Transpose YOLO ONNX output from [channels, proposals] to [proposals, channels].
///
/// Ultralytics ONNX export produces `[1, stride, num_proposals]`, but our
/// decoders expect interleaved `[proposals, stride]` layout.
///
/// Allocates a new buffer. Prefer [`transpose_into`] on the hot path — it writes
/// into a caller-provided slice that can be reused across frames.
pub fn transpose_output(output: &[f32], stride: usize) -> Vec<f32> {
    let mut buf = vec![0.0_f32; output.len()];
    transpose_into(output, stride, &mut buf);
    buf
}

/// Same as [`transpose_output`], but writes into `dst` without allocating.
///
/// # Panics
/// Panics if `dst.len() < output.len()`.
pub fn transpose_into(output: &[f32], stride: usize, dst: &mut [f32]) {
    assert!(dst.len() >= output.len(), "dst buffer too small");
    let num_proposals = output.len() / stride;
    let n = output.len();
    for (p, chunk) in dst[..n].chunks_exact_mut(stride).enumerate() {
        for (c, d) in chunk.iter_mut().enumerate() {
            *d = output[c * num_proposals + p];
        }
    }
}

/// Compute proto crop region from letterbox geometry.
///
/// Convenience wrapper around [`mana_geometry::transform::proto_crop_region`]
/// that extracts fields from [`mana_runtime::RoiGeom`]. Prefer the raw version
/// in `mana_geometry` for new code.
pub fn proto_crop_region(geom: &mana_runtime::RoiGeom, proto_w: u32, proto_h: u32) -> (usize, usize, usize, usize) {
    mana_geometry::transform::proto_crop_region(
        geom.input_w, geom.input_h, geom.rw, geom.rh, proto_w, proto_h,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_geom_full() -> mana_runtime::RoiGeom {
        mana_runtime::RoiGeom {
            frame_w: 640,
            frame_h: 640,
            ox: 0,
            oy: 0,
            rw: 640,
            rh: 640,
            input_w: 640,
            input_h: 640,
        }
    }

    #[test]
    fn proto_crop_region_full_frame() {
        let (cx, cy, cw, ch) = proto_crop_region(&test_geom_full(), 160, 160);
        assert_eq!(cx, 0);
        assert_eq!(cy, 0);
        assert_eq!(cw, 160);
        assert_eq!(ch, 160);
    }

    #[test]
    fn proto_crop_region_letterboxed() {
        let geom = mana_runtime::RoiGeom {
            frame_w: 1920,
            frame_h: 1080,
            ox: 0, oy: 0,
            rw: 1920,
            rh: 1080,
            input_w: 640,
            input_h: 640,
        };
        let (cx, cy, cw, ch) = proto_crop_region(&geom, 160, 160);
        assert_eq!(cx, 0, "no horizontal pad");
        assert_eq!(cy, 35, "vertical letterbox cropping");
        assert_eq!(cw, 160);
        assert!(ch < 160, "cropped height should be less than 160, got {ch}");
    }
}

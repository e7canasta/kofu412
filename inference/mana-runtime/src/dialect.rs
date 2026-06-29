// mana-runtime/src/dialect.rs — The Dialect plane traits.
// ========================================================
// A Dialect owns pre/post for one family × task (YOLO / YOLO26 / RF-DETR ×
// det/pose/seg). MECHANISM only (output layout, letterbox scale-back, whether
// NMS is needed); POLICY (classes, thresholds) lives inside the concrete dialect,
// sourced from the stream TOML. A new family is a new `Dialect`; the Engine loop
// never changes.

use std::fmt::Debug;

use mana_types::frame::RawFrameV1;
use mana_types::segmentation::SegmentationBatchV1;

use crate::roi::RoiGeom;

/// The Dialect plane: family + task. How to feed the model and read it back.
pub trait Dialect {
    /// The typed bus message this dialect publishes (`DetectionBatchV1`, …).
    /// `NoUninit` is required because the output is published via zero-copy byte
    /// slice — any padding bytes must be deterministic.
    type Output: Debug + Default + bytemuck::NoUninit + 'static;

    /// Number of model output heads the dialect consumes (1 for single-head,
    /// 2 for e.g. RF-DETR boxes+logits or YOLO-seg detection+protos).
    fn output_heads(&self) -> usize {
        1
    }

    /// Preprocess a (already ROI-cropped) RGB frame, writing the flat NCHW `f32`
    /// tensor into `tensor` (cleared and resized). Family-specific (YOLO letterbox
    /// vs RF-DETR ImageNet normalization).
    ///
    /// After warm-up, `tensor` maintains capacity across frames — zero allocations
    /// in the steady state.
    fn preprocess_into(
        &mut self,
        tensor: &mut Vec<f32>,
        src: &[u8],
        cw: u32,
        ch: u32,
        input_w: u32,
        input_h: u32,
    );

    /// Decode the model's output heads into the typed batch. `outputs` holds at
    /// least `output_heads()` flat tensors; `geom` maps boxes back to the full frame.
    fn decode(&mut self, outputs: &[Vec<f32>], header: &RawFrameV1, geom: &RoiGeom) -> Self::Output;
}

/// Extended [`Dialect`] for segmentation: carries compact mask payload bytes
/// alongside the header so the runtime can pack them inline in the iceoryx2 chunk.
///
/// After each `decode()` call, [`take_payloads`](SegmentDialect::take_payloads)
/// returns the compact mask wire-format payloads produced for the current frame.
pub trait SegmentDialect: Dialect<Output = SegmentationBatchV1> {
    /// After `decode()`, returns the compact mask payload bytes for each
    /// segment produced in the last decode call. These are packed inline
    /// after the `SegmentationBatchV1` header in the iceoryx2 chunk.
    fn take_payloads(&mut self) -> Vec<Vec<u8>>;
}

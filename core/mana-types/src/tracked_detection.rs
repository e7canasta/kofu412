// TrackedDetectionV1 — a single persistent-identity detection.
//
// Each detection extends DetectionV1 with a monotonically-increasing
// track_id that persists across frames for the same physical entity.
//
// This is the tracker's internal output type (used by `mana-track`'s
// tracker/smoother/eval/standalone). The former `/TrackedDetection` wire
// channel and its `TrackedDetectionBatchV1` batch wrapper were removed in
// BC-007 — the canonical perception output is `/Entity` (`EntityBatchV1`).

#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct TrackedDetectionV1 {
    /// Persistent entity id — stable across frames
    pub track_id: u64,
    /// Center x (normalized 0..1)
    pub x: f32,
    /// Center y (normalized 0..1)
    pub y: f32,
    /// Width (normalized 0..1)
    pub w: f32,
    /// Height (normalized 0..1)
    pub h: f32,
    /// Confidence score (smoothed via EMA across frames)
    pub confidence: f32,
    /// Class ID (e.g. 0 = person in COCO)
    pub class_id: u16,
    #[doc(hidden)]
    pub _pad: u16,
}
const _TD_SZ: [(); 32] = [(); core::mem::size_of::<TrackedDetectionV1>()];

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for TrackedDetectionV1 {}

impl Default for TrackedDetectionV1 {
    fn default() -> Self {
        Self {
            track_id: 0,
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            confidence: 0.0,
            class_id: 0,
            _pad: 0,
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    #[test]
    fn layout_tracked_detection_v1() {
        assert_eq!(mem::size_of::<TrackedDetectionV1>(), 32, "ABI BREAK: TrackedDetectionV1 size changed");
        assert_eq!(mem::align_of::<TrackedDetectionV1>(), 8);
    }
}

// PoseBatchV1 — A batch of YOLO pose keypoints published on "Pose" service.
//
// Each pose is an array of up to MAX_KEYPOINTS keypoints, each with (x, y, confidence).
// The batch holds up to MAX_POSES poses, bounded for predictable SHM sizing.

pub const MAX_POSES: usize = 32;
pub const MAX_KEYPOINTS: usize = 17; // COCO 17-keypoint skeleton

/// A single keypoint: (x, y) normalized 0..1, confidence 0..1.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct KeypointV1 {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

/// A single pose: array of keypoints + overall confidence.
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct PoseV1 {
    pub keypoints: [KeypointV1; MAX_KEYPOINTS],
    pub confidence: f32,
    /// Number of valid keypoints (0..MAX_KEYPOINTS)
    pub count: u32,
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct PoseBatchV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// Wire schema version (currently 1). Bumped on append-only ABI changes.
    pub schema_version: u32,
    pub count: u32,
    pub poses: [PoseV1; MAX_POSES],
    #[doc(hidden)]
    pub _trailing_pad: u64,
}

impl PoseBatchV1 {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;
}

// Compile-time ABI guard (P0 layout doctrine: every wire type gets a static
// size assert). Padding-free: size_of == Σ field sizes for each type.
const _: () = {
    assert!(core::mem::size_of::<KeypointV1>() == 12, "KeypointV1 size");
    assert!(core::mem::size_of::<PoseV1>() == 17 * 12 + 8, "PoseV1 size");
    assert!(
        core::mem::size_of::<PoseBatchV1>() == 8 + 8 + 4 + 4 + MAX_POSES * (17 * 12 + 8) + 8,
        "PoseBatchV1 size",
    );
};


impl PoseBatchV1 {
    pub fn valid(&self) -> &[PoseV1] {
        let count = self.count.min(MAX_POSES as u32) as usize;
        &self.poses[..count]
    }
}

impl crate::SchemaVersioned for PoseBatchV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

impl Default for KeypointV1 {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, confidence: 0.0 }
    }
}

impl Default for PoseV1 {
    fn default() -> Self {
        Self { keypoints: [KeypointV1::default(); MAX_KEYPOINTS], confidence: 0.0, count: 0 }
    }
}

impl Default for PoseBatchV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            count: 0,
            poses: [PoseV1::default(); MAX_POSES],
            _trailing_pad: 0,
        }
    }
}

// ── iceoryx2 ZeroCopySend ─────────────────────────────────

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for KeypointV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for PoseV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for PoseBatchV1 {}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    #[test]
    fn layout_keypoint() {
        assert_eq!(mem::size_of::<KeypointV1>(), 12);
        assert_eq!(mem::align_of::<KeypointV1>(), 4);
    }

    #[test]
    fn layout_pose_v1() {
        // 17 keypoints * 12 bytes each = 204, confidence=4, count=4 = 212
        let expected = MAX_KEYPOINTS * 12 + 8;
        assert_eq!(
            mem::size_of::<PoseV1>(),
            expected,
            "ABI BREAK: PoseV1 size = {}",
            mem::size_of::<PoseV1>()
        );
    }

    #[test]
    fn layout_batch() {
        // frame_id=8 + timestamp_ns=8 + schema_version=4 + count=4 + poses=32*212 + _trailing_pad=8 = 6816
        let expected = 8 + 8 + 4 + 4 + MAX_POSES * mem::size_of::<PoseV1>() + 8;
        assert_eq!(mem::size_of::<PoseBatchV1>(), expected);
    }
}

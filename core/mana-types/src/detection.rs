// DetectionBatchV1 — A batch of YOLO detections published on "Detection" service.
//
// Each detection is a bounding box with class and confidence. The batch
// is bounded to MAX_DETECTIONS to ensure predictable SHM chunk sizing.
//
// ## Layout — DetectionV1
//   offset  0: x: f32          (4 bytes, align 4)
//   offset  4: y: f32          (4)
//   offset  8: w: f32          (4)
//   offset 12: h: f32          (4)
//   offset 16: confidence: f32 (4)
//   offset 20: class_id: u16   (2, align 2)
//   offset 22: _pad: u16       (2)  ← explicit inter-field pad
//   Total: 24 bytes, align 4
//
// ## Layout — DetectionBatchV1
//   offset  0: frame_id: u64             (8 bytes, align 8)
//   offset  8: timestamp_ns: i64         (8)
//   offset 16: count: u32                (4)
//   offset 20: detections: [DetectionV1; MAX_DETECTIONS]  (128 × 24)
//   offset 3092: _trailing_pad: u32      (4)  ← absorbs struct-alignment tail
//   Total: 3096 bytes, align 8

pub const MAX_DETECTIONS: usize = 128;

/// A single detection: bounding box + class + confidence.
/// Coordinates are **centre-format** (cx, cy) in normalised 0..1.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct DetectionV1 {
    /// Center x (normalized 0..1)
    pub cx: f32,
    /// Center y (normalized 0..1)
    pub cy: f32,
    /// Width (normalized 0..1)
    pub w: f32,
    /// Height (normalized 0..1)
    pub h: f32,
    /// Confidence score 0..1
    pub confidence: f32,
    /// Class ID (e.g. 0 = person in COCO, but map depends on model)
    pub class_id: u16,
    #[doc(hidden)]
    pub _pad: u16,
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct DetectionBatchV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// Wire schema version. Bumped on any append-only ABI change (new fields
    /// after the existing ones, never removed or reordered). Consumers MUST
    /// reject batches with an unknown version.
    pub schema_version: u32,
    /// Number of valid entries in `detections` (0..MAX_DETECTIONS)
    pub count: u32,
    /// Fixed-size array for zero-copy SHM. Only first `count` entries are valid.
    pub detections: [DetectionV1; MAX_DETECTIONS],
    #[doc(hidden)]
    pub _trailing_pad: u64,
}

impl DetectionBatchV1 {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;
}


// ── iceoryx2 ZeroCopySend ─────────────────────────────────

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for DetectionV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for DetectionBatchV1 {}

impl DetectionBatchV1 {
    /// View valid detections as a slice.
    pub fn valid(&self) -> &[DetectionV1] {
        let count = self.count.min(MAX_DETECTIONS as u32) as usize;
        &self.detections[..count]
    }
}

impl crate::SchemaVersioned for DetectionBatchV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

impl Default for DetectionV1 {
    fn default() -> Self {
        Self { cx: 0.0, cy: 0.0, w: 0.0, h: 0.0, confidence: 0.0, class_id: 0, _pad: 0 }
    }
}

impl Default for DetectionBatchV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            count: 0,
            detections: [DetectionV1::default(); MAX_DETECTIONS],
            _trailing_pad: 0,
        }
    }
}

// ── Const size asserts (ABI guard) ────────────────────────────

#[allow(dead_code)] // Compile-time ABI guard — asserts run during const evaluation, not at call site.
const _: () = {
    assert!(core::mem::size_of::<DetectionV1>() == 24, "DetectionV1 size");
    assert!(core::mem::size_of::<DetectionBatchV1>() == 3104, "DetectionBatchV1 size");
};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    #[test]
    fn offsets_detection_v1() {
        let d = DetectionV1 {
            cx: 0.0,
            cy: 0.0,
            w: 0.0,
            h: 0.0,
            confidence: 0.0,
            class_id: 0,
            _pad: 0,
        };
        let p = &d as *const DetectionV1;

        assert_eq!(offset_of(p, &d.cx as *const f32 as *const u8), 0, "cx");
        assert_eq!(offset_of(p, &d.cy as *const f32 as *const u8), 4, "cy");
        assert_eq!(offset_of(p, &d.w as *const f32 as *const u8), 8, "w");
        assert_eq!(offset_of(p, &d.h as *const f32 as *const u8), 12, "h");
        assert_eq!(offset_of(p, &d.confidence as *const f32 as *const u8), 16, "confidence");
        assert_eq!(offset_of(p, &d.class_id as *const u16 as *const u8), 20, "class_id");
        assert_eq!(offset_of(p, &d._pad as *const u16 as *const u8), 22, "_pad");
    }

    #[test]
    fn layout_detection_v1() {
        assert_eq!(mem::size_of::<DetectionV1>(), 24, "ABI BREAK: DetectionV1 size changed");
        assert_eq!(mem::align_of::<DetectionV1>(), 4);
    }

    #[test]
    fn layout_batch_header() {
        assert_eq!(mem::size_of::<DetectionBatchV1>(), 3104,
            "ABI BREAK: DetectionBatchV1 layout changed");
    }

    #[test]
    fn detection_v1_is_pod() {
        let d = DetectionV1 { cx: 0.5, cy: 0.3, w: 0.1, h: 0.2, confidence: 0.9, class_id: 0, _pad: 0 };
        let bytes = bytemuck::bytes_of(&d);
        let d2: &DetectionV1 = bytemuck::from_bytes(bytes);
        assert_eq!(d2.cx, 0.5);
        assert_eq!(d2.class_id, 0);
    }

    #[test]
    fn valid_returns_correct_count() {
        let mut batch = DetectionBatchV1 {
            frame_id: 42,
            timestamp_ns: 1000,
            schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
            count: 3,
            detections: [DetectionV1::default(); MAX_DETECTIONS],
            _trailing_pad: 0,
        };
        batch.detections[0] =
            DetectionV1 { cx: 0.5, cy: 0.5, w: 0.1, h: 0.2, confidence: 0.9, class_id: 0, _pad: 0 };
        assert_eq!(batch.valid().len(), 3);
    }

    #[test]
    fn valid_clamped_to_max() {
        let batch = DetectionBatchV1 {
            frame_id: 0,
            timestamp_ns: 0,
            schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
            count: 999, // over MAX
            detections: [DetectionV1::default(); MAX_DETECTIONS],
            _trailing_pad: 0,
        };
        assert_eq!(batch.valid().len(), MAX_DETECTIONS);
    }
}

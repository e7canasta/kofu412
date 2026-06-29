// EntityV1 + EntityBatchV1 — Consolidated entity wire format (ADR-001, ADR-005, ADR-006).
//
// EntityV1 is role-free. The entity_role lives in SceneEntityV1 (scene_msg.rs),
// assigned by scene₀ (ADR-005). EntityV1 carries pure perception mechanism:
// Kalman-smoothed bbox/velocity, keypoints, and mask metadata.
//
// Transport (ADR-006): EntityBatchV1 travels as a Slice<u8>, NOT a typed Pod topic.
//   [EntityBatchV1 header (fixed)][entity_0 mask bytes]...[entity_n mask bytes]
// The header is cast from the front; masks are the variable tail. mana-bus
// wraps the cast in HeaderTail<EntityBatchV1> — consumers never do manual layout.
//
// Layout discipline:
//   - Fields ordered by descending alignment → no implicit padding.
//   - const size asserts for every wire type.
//   - Pod + Zeroable derive verifies padding-free at compile time.

pub const MAX_ENTITIES: usize = 16;
pub const MAX_KEYPOINTS: usize = 17; // COCO-17

// ── Mask encoding constants (mirrors segmentation::MaskEncoding) ─
// Stored as raw u8 in EntityV1.mask_encoding. The MaskEncoding enum
// lives in segmentation.rs; these constants avoid a cross-module dep.

/// No mask data present.
pub const MASK_ENCODING_NONE: u8 = 0;
/// Reserved — previously allocated for a raw-RLE format removed during
/// consolidation.  Reject at the reader if seen in the wild.
pub const MASK_ENCODING_RESERVED: u8 = 1;
/// CompactMask RLE (vernier-mask column-major). Mask bytes in tail.
pub const MASK_ENCODING_COMPACT_MASK: u8 = 2;

// ── Track status constants ────────────────────────────────────

/// Track is not yet confirmed (M-de-N not satisfied).
pub const TRACK_STATUS_TENTATIVE: u8 = 0;
/// Track is confirmed (M-de-N passed, actively tracking).
pub const TRACK_STATUS_CONFIRMED: u8 = 1;
/// Track is coasting (missed frames, predicting forward on Kalman).
pub const TRACK_STATUS_COASTING: u8 = 2;

// ── KeypointWireV1 ────────────────────────────────────────────

/// Normalized keypoint on the wire — (x, y, confidence) in [0, 1].
///
/// Layout-identical to `pose::KeypointV1` but namespaced for the Entity contract.
/// 3 × f32 = 12 bytes, align 4.
#[derive(Copy, Clone, Debug, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct KeypointWireV1 {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

// ── EntityV1 ──────────────────────────────────────────────────
//
// Field order by descending alignment (u64/i64 → f32 → u32 → u16 → u8 → pad → array → pad):
//
//   offset   0: track_id: u64             (8, align 8)
//   offset   8: pose_timestamp_ns: i64    (8, align 8)
//   offset  16: mask_timestamp_ns: i64    (8, align 8)
//   offset  24: cx: f32                   (4, align 4)
//   offset  28: cy: f32                   (4)
//   offset  32: w: f32                    (4)
//   offset  36: h: f32                    (4)
//   offset  40: confidence: f32           (4)
//   offset  44: vx: f32                   (4)
//   offset  48: vy: f32                   (4)
//   offset  52: mask_offset_x: u32        (4)
//   offset  56: mask_offset_y: u32        (4)
//   offset  60: mask_offset: u32          (4)
//   offset  64: mask_num_counts: u32      (4)
//   offset  68: age_frames: u32           (4)
//   offset  72: missed_frames: u32        (4)
//   offset  76: class_id: u16             (2, align 2)
//   offset  78: mask_width: u16           (2)
//   offset  80: mask_height: u16          (2)
//   offset  82: status: u8                (1, align 1) — see TRACK_STATUS_*
//   offset  83: keypoint_count: u8        (1)
//   offset  84: mask_encoding: u8         (1) — see MASK_ENCODING_*
//   offset  85: _pad1: [u8; 3]            (3)  ← gap to align 4 for keypoints
//   offset  88: keypoints: [KeypointWireV1; 17]  (204)
//   offset 292: _pad2: [u8; 4]            (4)  ← trailing pad to align 8
//
// Total: 296 bytes, align 8.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct EntityV1 {
    pub track_id: u64,
    pub pose_timestamp_ns: i64,
    pub mask_timestamp_ns: i64,

    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
    pub vx: f32,
    pub vy: f32,

    pub mask_offset_x: u32,
    pub mask_offset_y: u32,
    pub mask_offset: u32,
    pub mask_num_counts: u32,
    pub age_frames: u32,
    pub missed_frames: u32,

    pub class_id: u16,
    pub mask_width: u16,
    pub mask_height: u16,

    pub status: u8,
    pub keypoint_count: u8,
    pub mask_encoding: u8,

    #[doc(hidden)]
    pub _pad1: [u8; 3],
    pub keypoints: [KeypointWireV1; MAX_KEYPOINTS],
    #[doc(hidden)]
    pub _pad2: [u8; 4],
}

// ── EntityBatchV1 ─────────────────────────────────────────────
//
// Field order by descending alignment:
//
//   offset   0: frame_id: u64            (8, align 8)
//   offset   8: timestamp_ns: i64        (8)
//   offset  16: source_id: [u8; 48]      (48, align 1)
//   offset  64: schema_version: u32      (4, align 4)
//   offset  68: frame_w: u32             (4)
//   offset  72: frame_h: u32             (4)
//   offset  76: entity_count: u32        (4)
//   offset  80: pipeline_ms: f32         (4)
//   offset  84: dropped: u16             (2, align 2)
//   offset  86: _pad1: [u8; 2]           (2)  ← gap to align 8 for entities
//   offset  88: entities: [EntityV1; 16] (16 × 296 = 4736)
//
// Total: 88 + 4736 = 4824 bytes, align 8.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct EntityBatchV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub source_id: [u8; 48],

    pub schema_version: u32,
    pub frame_w: u32,
    pub frame_h: u32,
    pub entity_count: u32,
    pub pipeline_ms: f32,

    pub dropped: u16,
    #[doc(hidden)]
    pub _pad1: [u8; 2],

    pub entities: [EntityV1; MAX_ENTITIES],
}

impl From<crate::pose::KeypointV1> for KeypointWireV1 {
    fn from(kp: crate::pose::KeypointV1) -> Self {
        Self { x: kp.x, y: kp.y, confidence: kp.confidence }
    }
}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for KeypointWireV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for EntityV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for EntityBatchV1 {}

// ── Default impls ─────────────────────────────────────────────

impl Default for EntityV1 {
    fn default() -> Self {
        Self {
            track_id: 0,
            pose_timestamp_ns: 0,
            mask_timestamp_ns: 0,
            cx: 0.0,
            cy: 0.0,
            w: 0.0,
            h: 0.0,
            confidence: 0.0,
            vx: 0.0,
            vy: 0.0,
            mask_offset_x: 0,
            mask_offset_y: 0,
            mask_offset: 0,
            mask_num_counts: 0,
            age_frames: 0,
            missed_frames: 0,
            class_id: 0,
            mask_width: 0,
            mask_height: 0,
            status: 0,
            keypoint_count: 0,
            mask_encoding: 0,
            _pad1: [0; 3],
            keypoints: [KeypointWireV1::default(); MAX_KEYPOINTS],
            _pad2: [0; 4],
        }
    }
}

impl Default for EntityBatchV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            source_id: [0; 48],
            schema_version: EntityBatchV1::CURRENT_SCHEMA_VERSION,
            frame_w: 0,
            frame_h: 0,
            entity_count: 0,
            pipeline_ms: 0.0,
            dropped: 0,
            _pad1: [0; 2],
            entities: [EntityV1::default(); MAX_ENTITIES],
        }
    }
}

impl EntityBatchV1 {
    /// Current wire format version.  Bump on breaking layout changes.
    /// Consumers check this against `HeaderTail::verify_schema_version`.
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    /// View valid entities as a slice.
    pub fn valid(&self) -> &[EntityV1] {
        let count = (self.entity_count as usize).min(MAX_ENTITIES);
        &self.entities[..count]
    }
}

impl crate::SchemaVersioned for EntityBatchV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

// ── Const size asserts (ABI guard) ────────────────────────────

#[allow(dead_code)] // Compile-time ABI guard — asserts run during const evaluation, not at call site.
const _: () = {
    assert!(core::mem::size_of::<KeypointWireV1>() == 12, "KeypointWireV1 size");
    assert!(core::mem::size_of::<EntityV1>() == 296, "EntityV1 size");
    assert!(core::mem::size_of::<EntityBatchV1>() == 4824, "EntityBatchV1 size");
};

// ── Tests ─────────────────────────────────────────────────────

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    // ── KeypointWireV1 layout ──────────────────────────────────

    #[test]
    fn layout_keypoint_wire() {
        assert_eq!(mem::size_of::<KeypointWireV1>(), 12);
        assert_eq!(mem::align_of::<KeypointWireV1>(), 4);
    }

    // ── EntityV1 offset audit ──────────────────────────────────

    #[test]
    fn offsets_entity_v1() {
        let e = EntityV1::default();
        let p = &e as *const EntityV1;

        assert_eq!(offset_of(p, &e.track_id as *const u64 as *const u8), 0);
        assert_eq!(offset_of(p, &e.pose_timestamp_ns as *const i64 as *const u8), 8);
        assert_eq!(offset_of(p, &e.mask_timestamp_ns as *const i64 as *const u8), 16);
        assert_eq!(offset_of(p, &e.cx as *const f32 as *const u8), 24);
        assert_eq!(offset_of(p, &e.cy as *const f32 as *const u8), 28);
        assert_eq!(offset_of(p, &e.w as *const f32 as *const u8), 32);
        assert_eq!(offset_of(p, &e.h as *const f32 as *const u8), 36);
        assert_eq!(offset_of(p, &e.confidence as *const f32 as *const u8), 40);
        assert_eq!(offset_of(p, &e.vx as *const f32 as *const u8), 44);
        assert_eq!(offset_of(p, &e.vy as *const f32 as *const u8), 48);
        assert_eq!(offset_of(p, &e.mask_offset_x as *const u32 as *const u8), 52);
        assert_eq!(offset_of(p, &e.mask_offset_y as *const u32 as *const u8), 56);
        assert_eq!(offset_of(p, &e.mask_offset as *const u32 as *const u8), 60);
        assert_eq!(offset_of(p, &e.mask_num_counts as *const u32 as *const u8), 64);
        assert_eq!(offset_of(p, &e.age_frames as *const u32 as *const u8), 68);
        assert_eq!(offset_of(p, &e.missed_frames as *const u32 as *const u8), 72);
        assert_eq!(offset_of(p, &e.class_id as *const u16 as *const u8), 76);
        assert_eq!(offset_of(p, &e.mask_width as *const u16 as *const u8), 78);
        assert_eq!(offset_of(p, &e.mask_height as *const u16 as *const u8), 80);
        assert_eq!(offset_of(p, &e.status as *const u8), 82);
        assert_eq!(offset_of(p, &e.keypoint_count as *const u8), 83);
        assert_eq!(offset_of(p, &e.mask_encoding as *const u8), 84);
        assert_eq!(offset_of(p, &e._pad1 as *const [u8; 3] as *const u8), 85);
        assert_eq!(offset_of(p, &e.keypoints as *const [KeypointWireV1; 17] as *const u8), 88);
        assert_eq!(offset_of(p, &e._pad2 as *const [u8; 4] as *const u8), 292);
    }

    #[test]
    fn size_entity_v1() {
        assert_eq!(mem::size_of::<EntityV1>(), 296, "ABI BREAK: EntityV1 size");
        // Verify no implicit padding: sum of field sizes == total
        let field_sum = 3 * 8          // track_id + pose_timestamp_ns + mask_timestamp_ns
            + 7 * 4                    // 7 × f32
            + 6 * 4                    // 6 × u32
            + 3 * 2                    // 3 × u16
            + 3                        // 3 × u8
            + 3                        // _pad1
            + 17 * 12                  // keypoints array
            + 4;                       // _pad2
        assert_eq!(mem::size_of::<EntityV1>(), field_sum,
            "IMPLICIT PADDING: size_of != sum of field sizes");
    }

    // ── EntityBatchV1 offset audit ─────────────────────────────

    #[test]
    fn offsets_entity_batch_v1() {
        let b = EntityBatchV1::default();
        let p = &b as *const EntityBatchV1;

        assert_eq!(offset_of(p, &b.frame_id as *const u64 as *const u8), 0);
        assert_eq!(offset_of(p, &b.timestamp_ns as *const i64 as *const u8), 8);
        assert_eq!(offset_of(p, &b.source_id as *const [u8; 48] as *const u8), 16);
        assert_eq!(offset_of(p, &b.schema_version as *const u32 as *const u8), 64);
        assert_eq!(offset_of(p, &b.frame_w as *const u32 as *const u8), 68);
        assert_eq!(offset_of(p, &b.frame_h as *const u32 as *const u8), 72);
        assert_eq!(offset_of(p, &b.entity_count as *const u32 as *const u8), 76);
        assert_eq!(offset_of(p, &b.pipeline_ms as *const f32 as *const u8), 80);
        assert_eq!(offset_of(p, &b.dropped as *const u16 as *const u8), 84);
        assert_eq!(offset_of(p, &b._pad1 as *const [u8; 2] as *const u8), 86);
        assert_eq!(offset_of(p, &b.entities as *const [EntityV1; 16] as *const u8), 88);
    }

    #[test]
    fn size_entity_batch_v1() {
        assert_eq!(
            mem::size_of::<EntityBatchV1>(),
            4824,
            "ABI BREAK: EntityBatchV1 size"
        );
        let header_sum = 8 + 8 + 48 + 4 + 4 + 4 + 4 + 4 + 2 + 2;
        assert_eq!(header_sum, 88, "header size");
        let expected = 88 + MAX_ENTITIES * mem::size_of::<EntityV1>();
        assert_eq!(mem::size_of::<EntityBatchV1>(), expected);
    }

    // ── Proptest roundtrip (bytes → struct → bytes) ────────────

    #[test]
    fn entity_v1_bytes_roundtrip() {
        use bytemuck::bytes_of;
        let e = EntityV1 {
            track_id: 7,
            pose_timestamp_ns: 1_700_000_000_000_000_000,
            mask_timestamp_ns: 1_700_000_000_000_000_001,
            cx: 0.5, cy: 0.3, w: 0.2, h: 0.4,
            confidence: 0.95,
            vx: 0.01, vy: -0.005,
            mask_offset_x: 100, mask_offset_y: 50,
            mask_offset: 1024, mask_num_counts: 64,
            age_frames: 42, missed_frames: 0,
            class_id: 0, mask_width: 128, mask_height: 256,
            status: 1, keypoint_count: 2, mask_encoding: 2,
            _pad1: [0; 3],
            keypoints: {
                let mut kps = [KeypointWireV1::default(); MAX_KEYPOINTS];
                kps[0] = KeypointWireV1 { x: 0.1, y: 0.2, confidence: 0.9 };
                kps[1] = KeypointWireV1 { x: 0.3, y: 0.4, confidence: 0.8 };
                kps
            },
            _pad2: [0; 4],
        };

        let raw: &[u8] = bytes_of(&e);
        assert_eq!(raw.len(), 296);

        let e2: &EntityV1 = bytemuck::from_bytes(raw);
        assert_eq!(e2.track_id, 7);
        assert_eq!(e2.pose_timestamp_ns, 1_700_000_000_000_000_000);
        assert_eq!(e2.cx, 0.5);
        assert_eq!(e2.status, 1);
        assert_eq!(e2.keypoint_count, 2);
        assert_eq!(e2.keypoints[0].x, 0.1);
        assert_eq!(e2.keypoints[1].confidence, 0.8);
        assert_eq!(e2.mask_encoding, 2);
        assert_eq!(e2.mask_offset, 1024);
    }

    #[test]
    fn entity_batch_v1_default_is_valid_pod() {
        let b = EntityBatchV1::default();
        let raw: &[u8] = bytemuck::bytes_of(&b);
        assert_eq!(raw.len(), 4824);
        let b2: &EntityBatchV1 = bytemuck::from_bytes(raw);
        assert_eq!(b2.schema_version, 1);
        assert_eq!(b2.entity_count, 0);
        assert_eq!(b2.dropped, 0);
    }

    #[test]
    fn entity_v1_role_free() {
        // ADR-005: no entity_role field in EntityV1
        let e = EntityV1::default();
        let raw: &[u8] = bytemuck::bytes_of(&e);
        // Send/receive roundtrip
        let e2: &EntityV1 = bytemuck::from_bytes(raw);
        assert_eq!(e2.track_id, 0);
        // The struct compiles without a role field — that's the proof.
    }

    #[test]
    fn valid_slice_clamps_to_max() {
        let b = EntityBatchV1 { entity_count: 999, ..Default::default() };
        assert_eq!(b.valid().len(), MAX_ENTITIES);
    }

    #[test]
    fn valid_slice_empty_batch() {
        let b = EntityBatchV1::default();
        assert_eq!(b.valid().len(), 0);
    }

    #[test]
    fn valid_slice_partial() {
        let mut b = EntityBatchV1 { entity_count: 3, ..Default::default() };
        b.entities[0].track_id = 1;
        b.entities[1].track_id = 2;
        assert_eq!(b.valid().len(), 3);
        assert_eq!(b.valid()[0].track_id, 1);
    }

    #[test]
    fn entity_types_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<KeypointWireV1>();
        assert_send_sync::<EntityV1>();
        assert_send_sync::<EntityBatchV1>();
    }
}

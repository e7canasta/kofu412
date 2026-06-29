// SceneMsgV1 + SceneEntityV1 + ZoneV1 — Spatial scene wire format.
//
// Published by mana-scene-spatial (scene₀). Contains entities enriched with
// spatial meaning: zone membership, entity roles, scene context.
//
// ADR-005: EntityV1 is role-free. The entity_role is assigned here by scene₀
// (which owns zones, BedArea, POI logic). EntityRole never appears in EntityV1.

pub const MAX_ZONES: usize = 8;
pub const ZONE_NAME_LEN: usize = 32;
pub const MAX_SCENE_ENTITIES: usize = 16;

// ── EntityRole ────────────────────────────────────────────────

/// Semantic role assigned by scene₀ (NOT the tracker).
///
/// Stored as `u8` in the wire format (SceneEntityV1.role) because
/// `bytemuck::Pod` requires all bit patterns to be valid — which
/// is not true for an enum with only 4 variants. Consumers convert
/// via `EntityRole::from_u8()`.
///
/// ADR-005: lives in SceneEntityV1, never in EntityV1.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum EntityRole {
    #[default]
    Furniture = 0,
    PersonActive = 1,
    PersonPoi = 2,
    PersonSuppressed = 3,
}

impl EntityRole {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Furniture,
            1 => Self::PersonActive,
            2 => Self::PersonPoi,
            _ => Self::PersonSuppressed,
        }
    }
}

// ── ZoneV1 ────────────────────────────────────────────────────
//
// Layout (descending alignment):
//   offset  0: cx: f32        (4, align 4)
//   offset  4: cy: f32        (4)
//   offset  8: w: f32         (4)
//   offset 12: h: f32         (4)
//   offset 16: name: [u8; 32] (32, align 1)
//   offset 48: zone_type: u8  (1)
//   offset 49: _pad: [u8; 3]  (3)
//
// Total: 52 bytes, align 4.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct ZoneV1 {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub name: [u8; ZONE_NAME_LEN],
    pub zone_type: u8,
    #[doc(hidden)]
    pub _pad: [u8; 3],
}

// ── SceneEntityV1 ─────────────────────────────────────────────
//
// Layout (descending alignment):
//   offset  0: track_id: u64         (8, align 8)
//   offset  8: time_in_zone_secs: f32 (4, align 4)
//   offset 12: cx: f32               (4)
//   offset 16: cy: f32               (4)
//   offset 20: w: f32                (4)
//   offset 24: h: f32                (4)
//   offset 28: confidence: f32       (4)
//   offset 32: vx: f32               (4)
//   offset 36: vy: f32               (4)
//   offset 40: age_frames: u32       (4)
//   offset 44: missed_frames: u32    (4)
//   offset 48: class_id: u16         (2, align 2)
//   offset 50: role: EntityRole      (1, align 1)
//   offset 51: status: u8            (1)
//   offset 52: zone_count: u8        (1)
//   offset 53: zone_indices: [u8; 4] (4)
//   offset 57: line_side: u8         (1)  ← new: 0=None, 1=left, 2=right
//   offset 58: _pad: [u8; 6]         (6)  ← to align 8
//
// Total: 64 bytes, align 8.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SceneEntityV1 {
    pub track_id: u64,

    /// Cumulative time in primary zone (seconds).
    ///
    /// Set to 0.0 by scene₀ (mana-scene-spatial) — scene₀ is stateless and only
    /// reports per-frame zone membership. The clinical crate (scene₁) computes
    /// accumulated durations via its hysteresis state machine and may re-publish
    /// an enriched SceneMsgV1 with this field populated. Consumers (recorder, viz)
    /// should treat 0.0 as "not yet computed by scene₁."
    pub time_in_zone_secs: f32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
    pub vx: f32,
    pub vy: f32,

    pub age_frames: u32,
    pub missed_frames: u32,

    pub class_id: u16,

    pub role: u8, // EntityRole discriminant, convert via EntityRole::from_u8()
    pub status: u8,
    pub zone_count: u8,
    pub zone_indices: [u8; 4],

    /// Line-zone crossing side from scene-spatial.
    /// 0 = not near any line (None), 1 = left side, 2 = right side.
    pub line_side: u8,

    #[doc(hidden)]
    pub _pad: [u8; 6],
}

// ── SceneMsgV1 ────────────────────────────────────────────────
//
// Layout (descending alignment):
//   offset   0: frame_id: u64           (8, align 8)
//   offset   8: timestamp_ns: i64       (8)
//   offset  16: source_id: [u8; 48]     (48, align 1)
//   offset  64: schema_version: u32     (4, align 4)
//   offset  68: zone_count: u32         (4)
//   offset  72: entity_count: u32       (4)
//   offset  76: diag_flags: u16         (2, align 2)
//   offset  78: dropped: u16            (2)
//   offset  80: vision_state: u8        (1, align 1)
//   offset  81: scene_mode: u8          (1)
//   offset  82: person_count: u8        (1)
//   offset  83: _pad1: [u8; 1]          (1)  ← align 4 for zones
//   offset  84: zones: [ZoneV1; 8]      (416)
//   offset 500: _pad2: [u8; 4]          (4)  ← align 8 for entities
//   offset 504: entities: [SceneEntityV1; 16]  (1024)
//
// Total: 1528 bytes, align 8.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SceneMsgV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub source_id: [u8; 48],

    pub schema_version: u32,
    pub zone_count: u32,
    pub entity_count: u32,

    pub diag_flags: u16,
    pub dropped: u16,

    pub vision_state: u8,
    pub scene_mode: u8,
    pub person_count: u8,
    #[doc(hidden)]
    pub _pad1: [u8; 1],

    pub zones: [ZoneV1; MAX_ZONES],

    #[doc(hidden)]
    pub _pad2: [u8; 4],
    pub entities: [SceneEntityV1; MAX_SCENE_ENTITIES],
}

impl SceneMsgV1 {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;
}

impl crate::SchemaVersioned for SceneMsgV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for ZoneV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SceneEntityV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SceneMsgV1 {}

// ── Default impls ─────────────────────────────────────────────

impl Default for ZoneV1 {
    fn default() -> Self {
        Self { cx: 0.0, cy: 0.0, w: 0.0, h: 0.0, name: [0; ZONE_NAME_LEN], zone_type: 0, _pad: [0; 3] }
    }
}

impl Default for SceneEntityV1 {
    fn default() -> Self {
        Self {
            track_id: 0,
            time_in_zone_secs: 0.0,
            cx: 0.0, cy: 0.0, w: 0.0, h: 0.0,
            confidence: 0.0, vx: 0.0, vy: 0.0,
            age_frames: 0, missed_frames: 0,
            class_id: 0,
            role: 0,
            status: 0, zone_count: 0,
            zone_indices: [0; 4],
            line_side: 0,
            _pad: [0; 6],
        }
    }
}

impl Default for SceneMsgV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            source_id: [0; 48],
            schema_version: 1,
            zone_count: 0,
            entity_count: 0,
            diag_flags: 0,
            dropped: 0,
            vision_state: 0,
            scene_mode: 0,
            person_count: 0,
            _pad1: [0; 1],
            zones: [ZoneV1::default(); MAX_ZONES],
            _pad2: [0; 4],
            entities: [SceneEntityV1::default(); MAX_SCENE_ENTITIES],
        }
    }
}

impl SceneMsgV1 {
    /// View valid entities as a slice.
    pub fn valid_entities(&self) -> &[SceneEntityV1] {
        let count = (self.entity_count as usize).min(MAX_SCENE_ENTITIES);
        &self.entities[..count]
    }

    /// View valid zones as a slice.
    pub fn valid_zones(&self) -> &[ZoneV1] {
        let count = (self.zone_count as usize).min(MAX_ZONES);
        &self.zones[..count]
    }
}

// ── Const size asserts ────────────────────────────────────────

#[allow(dead_code)] // Compile-time ABI guard — asserts run during const evaluation, not at call site.
const _: () = {
    assert!(core::mem::size_of::<ZoneV1>() == 52, "ZoneV1 size");
    assert!(core::mem::size_of::<SceneEntityV1>() == 64, "SceneEntityV1 size");
    assert!(core::mem::size_of::<SceneMsgV1>() == 1528, "SceneMsgV1 size");
};

// ── Tests ─────────────────────────────────────────────────────

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    // ── ZoneV1 ─────────────────────────────────────────────────

    #[test]
    fn size_zone_v1() {
        assert_eq!(mem::size_of::<ZoneV1>(), 52, "ABI BREAK: ZoneV1 size");
        let field_sum = 4 * 4 + 32 + 1 + 3;
        assert_eq!(mem::size_of::<ZoneV1>(), field_sum,
            "IMPLICIT PADDING in ZoneV1");
    }

    #[test]
    fn offsets_zone_v1() {
        let z = ZoneV1::default();
        let p = &z as *const ZoneV1;
        assert_eq!(offset_of(p, &z.cx as *const f32 as *const u8), 0);
        assert_eq!(offset_of(p, &z.cy as *const f32 as *const u8), 4);
        assert_eq!(offset_of(p, &z.w as *const f32 as *const u8), 8);
        assert_eq!(offset_of(p, &z.h as *const f32 as *const u8), 12);
        assert_eq!(offset_of(p, &z.name as *const [u8; 32] as *const u8), 16);
        assert_eq!(offset_of(p, &z.zone_type as *const u8), 48);
        assert_eq!(offset_of(p, &z._pad as *const [u8; 3] as *const u8), 49);
    }

    // ── EntityRole ─────────────────────────────────────────────

    #[test]
    fn entity_role_discriminants() {
        assert_eq!(EntityRole::Furniture as u8, 0);
        assert_eq!(EntityRole::PersonActive as u8, 1);
        assert_eq!(EntityRole::PersonPoi as u8, 2);
        assert_eq!(EntityRole::PersonSuppressed as u8, 3);
    }

    // ── SceneEntityV1 ─────────────────────────────────────────

    #[test]
    fn size_scene_entity_v1() {
        assert_eq!(mem::size_of::<SceneEntityV1>(), 64, "ABI BREAK: SceneEntityV1 size");
        // field_sum: u64(8) + 8*f32(32) + 2*u32(8) + u16(2) + 3*u8(3) + [u8;4](4) + line_side(1) + pad(6) = 64
        let field_sum = 8 + 32 + 8 + 2 + 3 + 4 + 1 + 6;
        assert_eq!(mem::size_of::<SceneEntityV1>(), field_sum,
            "IMPLICIT PADDING in SceneEntityV1");
    }

    #[test]
    fn offsets_scene_entity_v1() {
        let e = SceneEntityV1::default();
        let p = &e as *const SceneEntityV1;
        assert_eq!(offset_of(p, &e.track_id as *const u64 as *const u8), 0);
        assert_eq!(offset_of(p, &e.time_in_zone_secs as *const f32 as *const u8), 8);
        assert_eq!(offset_of(p, &e.cx as *const f32 as *const u8), 12);
        assert_eq!(offset_of(p, &e.cy as *const f32 as *const u8), 16);
        assert_eq!(offset_of(p, &e.w as *const f32 as *const u8), 20);
        assert_eq!(offset_of(p, &e.h as *const f32 as *const u8), 24);
        assert_eq!(offset_of(p, &e.confidence as *const f32 as *const u8), 28);
        assert_eq!(offset_of(p, &e.vx as *const f32 as *const u8), 32);
        assert_eq!(offset_of(p, &e.vy as *const f32 as *const u8), 36);
        assert_eq!(offset_of(p, &e.age_frames as *const u32 as *const u8), 40);
        assert_eq!(offset_of(p, &e.missed_frames as *const u32 as *const u8), 44);
        assert_eq!(offset_of(p, &e.class_id as *const u16 as *const u8), 48);
        assert_eq!(offset_of(p, &e.role as *const u8), 50);
        assert_eq!(offset_of(p, &e.status as *const u8), 51);
        assert_eq!(offset_of(p, &e.zone_count as *const u8), 52);
        assert_eq!(offset_of(p, &e.zone_indices as *const [u8; 4] as *const u8), 53);
        assert_eq!(offset_of(p, &e.line_side as *const u8), 57);
        assert_eq!(offset_of(p, &e._pad as *const [u8; 6] as *const u8), 58);
    }

    #[test]
    fn scene_entity_roundtrip() {
        let e = SceneEntityV1 {
            track_id: 42,
            time_in_zone_secs: 5.5,
            cx: 0.5, cy: 0.3, w: 0.2, h: 0.4,
            confidence: 0.95, vx: 0.01, vy: -0.005,
            age_frames: 100, missed_frames: 0,
            class_id: 0,
            role: EntityRole::PersonPoi as u8,
            status: 1, zone_count: 2,
            zone_indices: [0, 3, 0, 0],
            line_side: 1, // left
            _pad: [0; 6],
        };
        let raw: &[u8] = bytemuck::bytes_of(&e);
        assert_eq!(raw.len(), 64);
        let e2: &SceneEntityV1 = bytemuck::from_bytes(raw);
        assert_eq!(e2.track_id, 42);
        assert_eq!(e2.role, EntityRole::PersonPoi as u8);
        assert_eq!(EntityRole::from_u8(e2.role), EntityRole::PersonPoi);
        assert_eq!(e2.zone_indices[0], 0);
        assert_eq!(e2.zone_indices[1], 3);
        assert_eq!(e2.time_in_zone_secs, 5.5);
        assert_eq!(e2.cx, 0.5);
        assert_eq!(e2.vx, 0.01);
        assert_eq!(e2.line_side, 1);
    }

    // ── SceneMsgV1 ─────────────────────────────────────────────

    #[test]
    fn size_scene_msg_v1() {
        assert_eq!(mem::size_of::<SceneMsgV1>(), 1528, "ABI BREAK: SceneMsgV1 size");
    }

    #[test]
    fn offsets_scene_msg_v1() {
        let m = SceneMsgV1::default();
        let p = &m as *const SceneMsgV1;
        assert_eq!(offset_of(p, &m.frame_id as *const u64 as *const u8), 0);
        assert_eq!(offset_of(p, &m.timestamp_ns as *const i64 as *const u8), 8);
        assert_eq!(offset_of(p, &m.source_id as *const [u8; 48] as *const u8), 16);
        assert_eq!(offset_of(p, &m.schema_version as *const u32 as *const u8), 64);
        assert_eq!(offset_of(p, &m.zone_count as *const u32 as *const u8), 68);
        assert_eq!(offset_of(p, &m.entity_count as *const u32 as *const u8), 72);
        assert_eq!(offset_of(p, &m.diag_flags as *const u16 as *const u8), 76);
        assert_eq!(offset_of(p, &m.dropped as *const u16 as *const u8), 78);
        assert_eq!(offset_of(p, &m.vision_state as *const u8), 80);
        assert_eq!(offset_of(p, &m.scene_mode as *const u8), 81);
        assert_eq!(offset_of(p, &m.person_count as *const u8), 82);
        assert_eq!(offset_of(p, &m._pad1 as *const [u8; 1] as *const u8), 83);
        assert_eq!(offset_of(p, &m.zones as *const [ZoneV1; 8] as *const u8), 84);
        assert_eq!(offset_of(p, &m._pad2 as *const [u8; 4] as *const u8), 500);
        assert_eq!(offset_of(p, &m.entities as *const [SceneEntityV1; 16] as *const u8), 504);
    }

    #[test]
    fn scene_msg_roundtrip() {
        let m = SceneMsgV1 {
            frame_id: 100,
            timestamp_ns: 1_700_000_000_000_000_000,
            source_id: { let mut s = [0u8; 48]; s[0] = b'c'; s[1] = b'a'; s[2] = b'm'; s },
            schema_version: 1,
            zone_count: 1,
            entity_count: 1,
            diag_flags: 0x0001,
            dropped: 0,
            vision_state: 1,
            scene_mode: 1,
            person_count: 1,
            _pad1: [0; 1],
            zones: [ZoneV1::default(); MAX_ZONES],
            _pad2: [0; 4],
            entities: {
                let mut ents = [SceneEntityV1::default(); MAX_SCENE_ENTITIES];
                ents[0] = SceneEntityV1 {
                    track_id: 7,
                    time_in_zone_secs: 2.0,
                    role: EntityRole::PersonPoi as u8,
                    status: 1,
                    zone_count: 1,
                    zone_indices: [0, 0, 0, 0],
                    ..SceneEntityV1::default()
                };
                ents
            },
        };
        let raw: &[u8] = bytemuck::bytes_of(&m);
        assert_eq!(raw.len(), 1528);
        let m2: &SceneMsgV1 = bytemuck::from_bytes(raw);
        assert_eq!(m2.frame_id, 100);
        assert_eq!(m2.schema_version, 1);
        assert_eq!(m2.zone_count, 1);
        assert_eq!(m2.vision_state, 1);
        assert_eq!(m2.entities[0].track_id, 7);
        assert_eq!(EntityRole::from_u8(m2.entities[0].role), EntityRole::PersonPoi);
        assert_eq!(m2.entities[0].line_side, 0);
        assert_eq!(m2.zones.len(), MAX_ZONES);
    }

    #[test]
    fn valid_entities_clamps_to_max() {
        let m = SceneMsgV1 { entity_count: 999, ..Default::default() };
        assert_eq!(m.valid_entities().len(), MAX_SCENE_ENTITIES);
    }

    #[test]
    fn valid_entities_partial() {
        let mut m = SceneMsgV1 { entity_count: 2, ..Default::default() };
        m.entities[0].track_id = 10;
        assert_eq!(m.valid_entities().len(), 2);
        assert_eq!(m.valid_entities()[0].track_id, 10);
    }

    #[test]
    fn valid_zones_clamps_to_max() {
        let m = SceneMsgV1 { zone_count: 999, ..Default::default() };
        assert_eq!(m.valid_zones().len(), MAX_ZONES);
    }

    #[test]
    fn scene_types_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ZoneV1>();
        assert_send_sync::<SceneEntityV1>();
        assert_send_sync::<SceneMsgV1>();
    }
}

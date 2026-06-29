// mana-types/src/world_event/payload.rs — WorldEventV1 payload variants
// =======================================================================
//
// The six payload variant structs carried by the [`super::wire`] tagged union.
// Every variant is exactly 32 bytes (asserted in `wire.rs`) so the active
// variant always fully initializes the union — no uninitialized tail bytes
// cross shared memory.

/// Reason an entity was removed from the world model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EntityRemovedReason {
    /// Tracker lost the entity (missed_frames > threshold).
    Lost = 0,
    /// Entity left the tracked scene (zone exit confirmed).
    LeftScene = 1,
}

impl EntityRemovedReason {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Lost,
            _ => Self::LeftScene,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct EntityAddedPayload {
    pub track_id: u64,      // offset  0 (8, align 8)
    pub confidence: f32,    // offset  8 (4, align 4)
    pub x: f32,             // offset 12 (4)
    pub y: f32,             // offset 16 (4)
    pub class_id: u16,      // offset 20 (2, align 2)
    #[doc(hidden)]
    pub _pad: [u8; 10],     // offset 22 (10) → 32 total
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct EntityUpdatedPayload {
    pub track_id: u64,      // offset  0 (8, align 8)
    pub x: f32,             // offset  8 (4, align 4)
    pub y: f32,             // offset 12 (4)
    pub vx: f32,            // offset 16 (4)
    pub vy: f32,            // offset 20 (4)
    pub confidence: f32,    // offset 24 (4)
    pub zone_index: u8,     // offset 28 (1, align 1)
    /// EntityRole discriminant (PersonActive=1, PersonPoi=2, etc.).
    /// Assigned by scene-spatial. 0 = Furniture (unknown / not yet classified).
    pub role: u8,           // offset 29 (1)
    #[doc(hidden)]
    pub _pad: [u8; 2],      // offset 30 (2) → 32 total
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct EntityRemovedPayload {
    pub track_id: u64,      // offset  0 (8, align 8)
    pub reason: u8,         // offset  8 (1) — EntityRemovedReason discriminant
    #[doc(hidden)]
    pub _pad: [u8; 23],     // offset  9 (23) → 32 total
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct ZoneOccupiedPayload {
    pub track_id: u64,      // offset  0 (8, align 8)
    pub zone_index: u8,     // offset  8 (1, align 1)
    #[doc(hidden)]
    pub _pad1: [u8; 3],     // offset  9 (3) → align to 4 for f32
    pub dwell_time_secs: f32, // offset 12 (4, align 4)
    #[doc(hidden)]
    pub _pad2: [u8; 16],    // offset 16 (16) → 32 total
}

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct ZoneVacatedPayload {
    pub track_id: u64,         // offset  0 (8, align 8) — previous occupant
    pub zone_index: u8,        // offset  8 (1)
    #[doc(hidden)]
    pub _pad1: [u8; 3],        // offset  9 (3) → align to 4 for f32
    /// Accumulated dwell time (seconds) of the entity that just left.
    pub dwell_time_secs: f32,  // offset 12 (4)
    #[doc(hidden)]
    pub _pad2: [u8; 16],       // offset 16 (16) → 32 total
}

/// Periodic snapshot of the world model's aggregate state.
///
/// `checksum` is a weak integrity check computed over the serialized
/// entity and zone tables (XOR of all bytes, big-endian). Consumers
/// that receive snapshots at 1 Hz can verify the checksum against
/// their own accumulated state to detect SHM corruption or missed
/// events. Set to 0 if the producer hasn't implemented checksums yet.
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct WorldSnapshotPayload {
    pub entity_count: u16,  // offset  0 (2, align 2)
    pub zone_count: u16,    // offset  2 (2)
    /// Weak integrity check — XOR of serialized entity + zone tables.
    /// 0 = not computed (checksums deferred to Sprint 12).
    pub checksum: u32,      // offset  4 (4, align 4)
    #[doc(hidden)]
    pub _pad: [u8; 24],     // offset  8 (24) → 32 total
}

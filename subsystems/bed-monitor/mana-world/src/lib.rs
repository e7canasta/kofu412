// mana-world/src/lib.rs — World model retained state (BC-002)
// ============================================================
//
// mana-world is the plane of **retained state**. It converts the transient
// per-frame /Entity and /Scene streams into persistent entity tracks,
// zone occupancy, and dwell-time history.
//
// ADR-011: World Model Plane — this crate is the canonical source of truth
// for "what is happening in the room right now." It publishes WorldEventV1
// on /World when entity state changes. The clinical crate (scene₁) will
// eventually query WorldState instead of raw /Scene messages (Sprint 13).
//
// This crate is the complement to scene-spatial (pure geometry) and
// scene-clinical (rule dialect). Together the three planes form the
// mechanism / policy / state separation of the kernel discipline.
//
// Sprint 12: WorldEngine + main loop — populates WorldState from /Entity + /Scene,
// publishes WorldEventV1 on /World. Confidence decay, zone occupancy tracking,
// entity lifecycle (add/update/remove) all active.
//
// Wire format: see ADR-011 and mana-types/src/world_event.rs.

#![forbid(unsafe_code)]

pub mod config;
pub mod engine;

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

// ── Track status ─────────────────────────────────────────────

/// Lifecycle state of a tracked entity in the world model.
///
/// Replaces the per-frame tracker status (`mana_types::entity::TRACK_STATUS_*`)
/// with world-level semantics that include confidence decay and lost-track GC.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrackStatus {
    /// Not yet confirmed (M-de-N not satisfied or world just saw first frame).
    Tentative = 0,
    /// Actively tracked with good confidence.
    Confirmed = 1,
    /// Missed recent frames — holding last position with decaying confidence.
    Coasting = 2,
    /// Confidence below lost threshold — queued for GC after grace period.
    Lost = 3,
}

impl TrackStatus {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Tentative,
            1 => Self::Confirmed,
            2 => Self::Coasting,
            _ => Self::Lost,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

// ── Position / velocity ──────────────────────────────────────

/// 2D position in pixel/image-normalized coordinates.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

/// 2D velocity (pixels per second or normalized-units per second).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec2D {
    pub vx: f32,
    pub vy: f32,
}

// ── WorldEntity — snapshot of one entity at a point in time ──

/// Snapshot of entity state captured at a single timestamp.
///
/// Stored in `EntityTrack.history` for confidence decay and temporal queries.
/// The `position` is the center-point from detection/tracking.
///
/// `zone_index` is an `Option<u8>` that resolves against the zone registry
/// held in `WorldState.zones` — zero per-frame allocs. `None` means the entity
/// was not inside any configured ROI at this point in time.
#[derive(Debug, PartialEq)]
pub struct WorldEntity {
    /// Monotonic timestamp from source frame (nanoseconds).
    pub timestamp_ns: i64,
    /// Center position (pixels or normalized, inherited from source).
    pub position: Point2D,
    /// Smoothed velocity (if available from tracking).
    pub velocity: Vec2D,
    /// Detection/tracking confidence [0, 1].
    pub confidence: f32,
    /// Zone index the entity occupied at this timestamp.
    /// Resolves against WorldState.zones via the engine's zone_index map.
    /// None = entity was not inside any configured ROI.
    pub zone_index: Option<u8>,
    /// Line-zone crossing side from the most recent frame.
    /// 0 = left side, 1 = right side, None = not near a line.
    /// Owned by the world model; scene-spatial provides the value.
    pub line_side: Option<u8>,
}

/// Maximum history frames retained per entity track.
pub const MAX_ENTITY_HISTORY: usize = 64;

// ── EntityTrack — persistent per-entity retained state ───────

/// Retained state for one entity across its entire lifecycle.
///
/// Keyed by `(source_id, track_id)` — globally unique even across
/// multiple cameras (source_id distinguishes streams).
#[derive(Debug)]
pub struct EntityTrack {
    /// Hash of the producer's stream identity string.
    pub source_id: u32,
    /// Kalman tracker identifier (globally unique per source_id).
    pub track_id: u64,

    /// COCO class id (0 = person for bed-monitor domain).
    pub class_id: u16,

    /// When the world model first observed this entity.
    pub first_seen: Instant,
    /// When the world model last received a frame for this entity.
    pub last_seen: Instant,

    /// Current position (latest frame).
    pub position: Point2D,
    /// Current velocity.
    pub velocity: Vec2D,
    /// Latest detection confidence.
    pub confidence: f32,

    /// Current zone (None if not inside any configured ROI).
    pub current_zone: Option<String>,

    /// Semantic role assigned by scene-spatial.
    pub role: u8, // mana_types::scene_msg::EntityRole discriminant

    /// Current line-zone crossing side.
    /// 0 = left, 1 = right, None = not near any line zone.
    /// Updated by the world engine from scene-spatial data.
    /// Crossings are detected as transitions (None → Some, Some → None, 0 → 1).
    pub line_side: Option<u8>,

    /// Consecutive missed frames counter (engine-internal).
    pub missed_frames: u32,

    /// Lifecycle state.
    pub status: TrackStatus,

    /// Rolling history window (most recent at the back).
    /// Guarded by `pop_front()` when `len() > history_frames` in engine.rs.
    pub history: VecDeque<WorldEntity>,
}

impl EntityTrack {
    pub fn new(source_id: u32, track_id: u64, class_id: u16, now: Instant) -> Self {
        Self {
            source_id,
            track_id,
            class_id,
            first_seen: now,
            last_seen: now,
            position: Point2D::default(),
            velocity: Vec2D::default(),
            confidence: 0.0,
            current_zone: None,
            role: 0,
            line_side: None,
            missed_frames: 0,
            status: TrackStatus::Tentative,
            history: VecDeque::with_capacity(MAX_ENTITY_HISTORY),
        }
    }
}

/// Maximum active entities in the world model. Beyond this, the oldest
/// Tentative track is evicted to make room for a new one.
pub const MAX_ACTIVE_ENTITIES: usize = 256;

// ── ZoneState — persistent zone occupancy ────────────────────

/// Retained state for one spatial zone.
///
/// Tracks which entity occupies the zone and for how long.
/// Separate from the per-frame geometry (ZoneV1 in scene_msg.rs).
#[derive(Debug, PartialEq)]
pub struct ZoneState {
    /// Zone name as declared in TOML config.
    pub name: String,

    /// Whether the zone is currently occupied.
    pub occupied: bool,

    /// The entity currently in the zone, if any.
    /// Key: `(source_id, track_id)`.
    pub occupant: Option<(u32, u64)>,

    /// How long the current occupant has been continuously in this zone.
    pub dwell_time: Duration,

    /// Wall-clock time of the last entry transition.
    pub last_entry: Option<Instant>,

    /// Wall-clock time of the last exit transition.
    pub last_exit: Option<Instant>,
}

impl ZoneState {
    pub fn new(name: String) -> Self {
        Self {
            name,
            occupied: false,
            occupant: None,
            dwell_time: Duration::ZERO,
            last_entry: None,
            last_exit: None,
        }
    }
}

// ── WorldState — top-level retained state container ──────────

/// All retained state in the world model.
///
/// Owns the canonical entity track map and zone occupancy map.
/// Consumers query this to know "who is where right now" without
/// polling per-frame messages.
#[derive(Debug)]
pub struct WorldState {
    /// Active entity tracks keyed by (source_id, track_id).
    pub entities: HashMap<(u32, u64), EntityTrack>,

    /// Zone occupancy keyed by zone name (from TOML config).
    pub zones: HashMap<String, ZoneState>,

    /// Wall-clock time of the last update from any source.
    pub last_update: Instant,
}

impl WorldState {
    pub fn new() -> Self {
        Self {
            entities: HashMap::with_capacity(MAX_ACTIVE_ENTITIES),
            zones: HashMap::new(),
            last_update: Instant::now(),
        }
    }

    /// Register zone names from config. Called once at startup.
    /// Zones persist even when empty so consumers can check `occupied`.
    pub fn init_zones(&mut self, zone_names: &[String]) {
        for name in zone_names {
            self.zones
                .entry(name.clone())
                .or_insert_with(|| ZoneState::new(name.clone()));
        }
    }
}

impl Default for WorldState {
    fn default() -> Self {
        Self::new()
    }
}

// ── FNV-1a hash helpers (used by engine + main.rs) ────────────

/// FNV-1a hash step for a u32 value.
pub(crate) fn fnv_hash_u32(mut hash: u32, val: u32) -> u32 {
    for &b in &val.to_le_bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    hash
}

/// FNV-1a hash step for a u64 value.
pub(crate) fn fnv_hash_u64(mut hash: u32, val: u64) -> u32 {
    for &b in &val.to_le_bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    hash
}

/// FNV-1a hash step for an f32 value (via bit-cast to u32).
pub(crate) fn fnv_hash_f32(hash: u32, val: f32) -> u32 {
    fnv_hash_u32(hash, val.to_bits())
}

// ── Unit tests ───────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn entity_track_new_initializes_defaults() {
        let now = Instant::now();
        let track = EntityTrack::new(42, 7, 0, now);
        assert_eq!(track.source_id, 42);
        assert_eq!(track.track_id, 7);
        assert_eq!(track.class_id, 0);
        assert_eq!(track.first_seen, now);
        assert_eq!(track.last_seen, now);
        assert_eq!(track.status, TrackStatus::Tentative);
        assert_eq!(track.confidence, 0.0);
        assert!(track.current_zone.is_none());
        assert_eq!(track.role, 0);
        assert_eq!(track.history.len(), 0);
        assert_eq!(track.history.capacity(), MAX_ENTITY_HISTORY);
    }

    #[test]
    fn zone_state_new_is_unoccupied() {
        let z = ZoneState::new("bed".into());
        assert_eq!(z.name, "bed");
        assert!(!z.occupied);
        assert!(z.occupant.is_none());
        assert_eq!(z.dwell_time, Duration::ZERO);
        assert!(z.last_entry.is_none());
        assert!(z.last_exit.is_none());
    }

    #[test]
    fn world_state_new_is_empty() {
        let ws = WorldState::new();
        assert!(ws.entities.is_empty());
        assert!(ws.zones.is_empty());
    }

    #[test]
    fn world_state_init_zones_registers_names() {
        let mut ws = WorldState::new();
        let names: Vec<String> = vec!["bed".into(), "door".into()];
        ws.init_zones(&names);
        assert_eq!(ws.zones.len(), 2);
        assert!(ws.zones.contains_key("bed"));
        assert!(ws.zones.contains_key("door"));
        assert_eq!(ws.zones["bed"].name, "bed");
        assert!(!ws.zones["bed"].occupied);
    }

    #[test]
    fn world_state_init_zones_is_idempotent() {
        let mut ws = WorldState::new();
        ws.init_zones(&["bed".into()]);
        ws.init_zones(&["bed".into()]);
        assert_eq!(ws.zones.len(), 1);
    }

    #[test]
    fn world_state_default_delegates_to_new() {
        let ws = WorldState::default();
        assert!(ws.entities.is_empty());
        assert!(ws.zones.is_empty());
    }

    #[test]
    fn track_status_sentinel_values() {
        // Verify discriminants don't change accidentally (wire consumers depend on these)
        assert_eq!(TrackStatus::Tentative.as_u8(), 0);
        assert_eq!(TrackStatus::Confirmed.as_u8(), 1);
        assert_eq!(TrackStatus::Coasting.as_u8(), 2);
        assert_eq!(TrackStatus::Lost.as_u8(), 3);
    }

    #[test]
    fn track_status_from_u8_roundtrips() {
        for v in 0..=255u8 {
            let s = TrackStatus::from_u8(v);
            // Known values round-trip; out-of-range maps to Lost
            if v <= 3 {
                assert_eq!(s.as_u8(), v, "round-trip failed for {}", v);
            } else {
                assert_eq!(s, TrackStatus::Lost);
            }
        }
    }

    #[test]
    fn point2d_default_is_zero() {
        let p = Point2D::default();
        assert_eq!(p.x, 0.0);
        assert_eq!(p.y, 0.0);
    }

    #[test]
    fn vec2d_default_is_zero() {
        let v = Vec2D::default();
        assert_eq!(v.vx, 0.0);
        assert_eq!(v.vy, 0.0);
    }
}

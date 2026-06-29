// mana-types/src/event/wire.rs — Layer 2: SceneEventV1 iceoryx2 wire format
// ==========================================================================
//
// Tagged union wire format for iceoryx2: a single #[repr(C)] type published on
// the "SceneEvent" service. Contains discriminant + variant-specific payload.
// Consumers match on `event_type` and read the appropriate payload variant.
//
// This is the compromise between DDD (concrete types in [`super::domain`]) and
// IPC (one type per service). The domain code never touches SceneEventV1
// directly — mana-scene converts its concrete events to wire format at publish
// time (see [`super::convert`]).

/// Event type discriminant for SceneEventV1.
///
/// `#[repr(u32)]` disables niche optimization — every u32 bit pattern
/// maps to a valid discriminant (Rust defines values outside the declared
/// range as unspecified but well-formed variants). Zero variant is Zeroable.
///
/// Manual Pod+Zeroable impl (not derive): bytemuck 1.25 doesn't support
/// `#[derive(Pod)]` on non-C/repr(transparent) enums, and `#[repr(u32)]`
/// is neither. When upstream adds `#[repr(u32)]` enum support, replace
/// the two unsafe impls below with `#[derive(Pod, Zeroable)]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SceneEventType {
    PatientInBed = 0,
    PatientLeftBed = 1,
    PatientEnteredBathroom = 2,
    PatientLeftBathroom = 3,
    PersonEnteredRoom = 4,
    PersonLeftRoom = 5,
    FallDetected = 6,
    BedCalibrated = 7,
    CameraDisplaced = 8,
    RoomEmpty = 9,
}

// SAFETY: SceneEventType is #[repr(u32)] with explicit discriminants 0..=9.
// #[repr] disables niche optimization — every u32 bit pattern maps to a valid
// discriminant. Zero variant is Zeroable. Manual impl (not derive) because
// bytemuck 1.25 doesn't support `#[derive(Pod)]` on #[repr(u32)] enums.
#[allow(unsafe_code)]
unsafe impl bytemuck::Zeroable for SceneEventType {}
#[allow(unsafe_code)]
unsafe impl bytemuck::Pod for SceneEventType {}

/// Union of all event payloads.
///
/// Every variant is exactly 20 bytes (see const assert below) so the
/// active variant always fully initializes the union — no uninitialized
/// tail bytes cross shared memory. All variant types derive Pod+Zeroable,
/// same size, so the union is safe for zero-copy transport.
///
/// Manual Pod+Zeroable impl (not derive): bytemuck 1.25 doesn't support
/// `#[derive(Pod)]` on `#[repr(C)]` unions — the derive macro explicitly
/// rejects unions. When upstream adds union Pod support, the two
/// unsafe impls below can be replaced with `#[derive(Pod, Zeroable)]`.
#[derive(Copy, Clone)]
#[repr(C)]
pub union SceneEventPayload {
    pub patient_in_bed: PatientInBedData,
    pub patient_left_bed: PatientLeftBedData,
    pub patient_entered_bathroom: PatientEnteredBathroomData,
    pub patient_left_bathroom: PatientLeftBathroomData,
    pub person_entered_room: PersonEnteredRoomData,
    pub person_left_room: PersonLeftRoomData,
    pub fall_detected: FallDetectedData,
    pub bed_calibrated: BedCalibratedData,
    pub camera_displaced: CameraDisplacedData,
    pub room_empty: RoomEmptyData,
}
const _SEP_SZ: [(); 20] = [(); core::mem::size_of::<SceneEventPayload>()];

// SAFETY: SceneEventPayload is #[repr(C)] union where every variant is
// Pod+Zeroable (each variant struct derives both) and all variants are
// the exact same size (20 bytes, asserted by _SEP_SZ). The union's memory
// layout is fully determined: reading any variant interprets the same
// 20 bytes, and the zero pattern is valid for all variants.
//
// Manual impl (not derive): bytemuck 1.25 doesn't support `#[derive(Pod)]`
// on #[repr(C)] unions — the derive macro explicitly rejects unions.
// When upstream adds union Pod derive support, replace with #[derive].
#[allow(unsafe_code)]
unsafe impl bytemuck::Zeroable for SceneEventPayload {}
#[allow(unsafe_code)]
unsafe impl bytemuck::Pod for SceneEventPayload {}

/// Wire format published on iceoryx2 "SceneEvent" service.
///
/// ## Layout
///   offset  0: frame_id: u64            (8 bytes)
///   offset  8: timestamp_ns: i64        (8 bytes)
///   offset 16: schema_version: u32      (4 bytes)
///   offset 20: source_id: u32           (4 bytes)
///   offset 24: event_type: SceneEventType (4 bytes, #[repr(u32)])
///   offset 28: payload: SceneEventPayload (20 bytes)
///   offset 48: padding                  (0 bytes; struct aligned to 8)
///
/// Total: 48 bytes.
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SceneEventV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// Wire schema version (currently 1). Bump on any append-only ABI change.
    pub schema_version: u32,
    /// Numeric stream identity — a registry/hash id of the producer's
    /// `source_id` string (the `[u8; 48]` carried by `EntityBatchV1`/`SceneMsgV1`).
    /// Compact here because events are sparse; consumers resolve it via the
    /// same source registry, not by string compare.
    pub source_id: u32,
    pub event_type: SceneEventType,
    pub payload: SceneEventPayload,
}
const _SE_SZ: [(); 48] = [(); core::mem::size_of::<SceneEventV1>()];

impl SceneEventV1 {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;
}

impl crate::SchemaVersioned for SceneEventV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

impl Default for SceneEventV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            source_id: 0,
            event_type: SceneEventType::PatientInBed,
            payload: SceneEventPayload {
                patient_in_bed: PatientInBedData {
                    confidence: 0.0,
                    time_in_bed_secs: 0.0,
                    patient_x: 0.0,
                    patient_y: 0.0,
                    _pad: [0u8; 4],
                },
            },
        }
    }
}

impl std::fmt::Debug for SceneEventPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneEventPayload").finish()
    }
}

impl std::fmt::Debug for SceneEventV1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneEventV1")
            .field("frame_id", &self.frame_id)
            .field("timestamp_ns", &self.timestamp_ns)
            .field("schema_version", &self.schema_version)
            .field("source_id", &self.source_id)
            .field("event_type", &self.event_type)
            .finish()
    }
}

// ── Payload data types (subsets of concrete events) ─────────
// These mirror the concrete event types but omit frame_id and timestamp_ns
// which are stored in the SceneEventV1 header.

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientInBedData {
    pub confidence: f32,
    pub time_in_bed_secs: f32,
    pub patient_x: f32,
    pub patient_y: f32,
    /// Fills the variant to the full 20-byte union size so no uninitialized
    /// tail bytes are shipped over SHM (replay determinism — see SceneEventV1).
    #[doc(hidden)]
    pub _pad: [u8; 4],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientLeftBedData {
    pub time_out_of_bed_secs: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientEnteredBathroomData {
    pub confidence: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientLeftBathroomData {
    #[doc(hidden)]
    pub _pad: [u8; 20],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PersonEnteredRoomData {
    pub confidence: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PersonLeftRoomData {
    #[doc(hidden)]
    pub _pad: [u8; 20],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct FallDetectedData {
    pub confidence: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct BedCalibratedData {
    pub confidence: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct CameraDisplacedData {
    pub confidence: f32,
    #[doc(hidden)]
    pub _pad: [u8; 16],
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct RoomEmptyData {
    #[doc(hidden)]
    pub _pad: [u8; 20],
}

// Every payload variant must EXACTLY fill the 20-byte union. A smaller variant
// would leave uninitialized tail bytes that ship over SHM and break replay
// byte-determinism — so under-fill is a compile error, not a runtime surprise.
const _: () = {
    assert!(core::mem::size_of::<SceneEventPayload>() == 20, "union size");
    assert!(core::mem::size_of::<PatientInBedData>() == 20, "PatientInBedData under-fills union");
    assert!(core::mem::size_of::<PatientLeftBedData>() == 20, "PatientLeftBedData");
    assert!(core::mem::size_of::<PatientEnteredBathroomData>() == 20, "PatientEnteredBathroomData");
    assert!(core::mem::size_of::<PatientLeftBathroomData>() == 20, "PatientLeftBathroomData");
    assert!(core::mem::size_of::<PersonEnteredRoomData>() == 20, "PersonEnteredRoomData");
    assert!(core::mem::size_of::<PersonLeftRoomData>() == 20, "PersonLeftRoomData");
    assert!(core::mem::size_of::<FallDetectedData>() == 20, "FallDetectedData");
    assert!(core::mem::size_of::<BedCalibratedData>() == 20, "BedCalibratedData");
    assert!(core::mem::size_of::<CameraDisplacedData>() == 20, "CameraDisplacedData");
    assert!(core::mem::size_of::<RoomEmptyData>() == 20, "RoomEmptyData");
};

// ── Safety ──────────────────────────────────────────────────
//
// SceneEventV1 and SceneEventPayload contain a union (unions are NOT
// auto-Sync), so they need explicit Send + Sync impls. The unsafe impls are
// explicit documentation of the POD contract.

// SAFETY: all fields are primitive [#[repr(C)]] — no pointers, no alloc, no interior mutability. Union has safe bit patterns.
#[allow(unsafe_code)]
unsafe impl Sync for SceneEventV1 {}
// SAFETY: all union fields are primitive [#[repr(C)]] — no interior mutability.
#[allow(unsafe_code)]
unsafe impl Sync for SceneEventPayload {}

// ── iceoryx2 ZeroCopySend (shared memory safety) ──────────

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)], all fields primitive (no pointers, no alloc, no padding gaps). Shape-stable across processes; safe for SHM placement.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SceneEventV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] union of primitives — no pointers, no alloc, safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SceneEventPayload {}

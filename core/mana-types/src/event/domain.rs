// mana-types/src/event/domain.rs — Layer 1: Concrete Domain Events
// =================================================================
//
// Typed, DDD-style clinical events, each with its own data. Used internally
// by mana-scene for business logic; converted to the [`super::wire`] tagged
// union ([`SceneEventV1`](super::wire::SceneEventV1)) at publish time.

/// Patient entered the bed zone and stayed for confirmation period.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientInBed {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
    /// How long the patient was in the bed zone before confirmation (seconds)
    pub time_in_bed_secs: f32,
    /// Center position of the detection that triggered the event
    pub patient_x: f32,
    pub patient_y: f32,
}

/// Patient left the bed zone for confirmation period.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientLeftBed {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// How long the patient was OUT of the bed zone before confirmation (seconds)
    pub time_out_of_bed_secs: f32,
}

/// Patient entered the bathroom zone.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientEnteredBathroom {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
}

/// Patient left the bathroom zone.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PatientLeftBathroom {
    pub frame_id: u64,
    pub timestamp_ns: i64,
}

/// Someone entered the room (door zone crossing).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PersonEnteredRoom {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
}

/// Someone left the room.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PersonLeftRoom {
    pub frame_id: u64,
    pub timestamp_ns: i64,
}

/// Fall detected: large vertical displacement in short time.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct FallDetected {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
}

/// Bed area calibration completed successfully.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct BedCalibrated {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
}

/// Camera displacement detected (scene geometry changed).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct CameraDisplaced {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub confidence: f32,
}

/// Room confirmed empty (no persons detected for threshold period).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct RoomEmpty {
    pub frame_id: u64,
    pub timestamp_ns: i64,
}

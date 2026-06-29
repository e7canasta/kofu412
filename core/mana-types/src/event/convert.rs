// mana-types/src/event/convert.rs — Domain Events → Wire Format
// ==============================================================
//
// The one-way conversion mana-scene runs at publish time: each concrete
// [`super::domain`] event becomes a tagged [`SceneEventV1`] with the matching
// discriminant + payload variant. frame_id/timestamp_ns move to the header;
// the rest fills the payload, zero-padded to the 20-byte union width.

use super::domain::*;
use super::wire::*;

impl SceneEventV1 {
    pub fn from_patient_in_bed(e: &PatientInBed) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PatientInBed,
            payload: SceneEventPayload {
                patient_in_bed: PatientInBedData {
                    confidence: e.confidence,
                    time_in_bed_secs: e.time_in_bed_secs,
                    patient_x: e.patient_x,
                    patient_y: e.patient_y,
                    _pad: [0u8; 4],
                },
            },
        }
    }

    pub fn from_patient_left_bed(e: &PatientLeftBed) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PatientLeftBed,
            payload: SceneEventPayload {
                patient_left_bed: PatientLeftBedData {
                    time_out_of_bed_secs: e.time_out_of_bed_secs,
                    _pad: [0u8; 16],
                },
            },
        }
    }

    pub fn from_patient_entered_bathroom(e: &PatientEnteredBathroom) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PatientEnteredBathroom,
            payload: SceneEventPayload {
                patient_entered_bathroom: PatientEnteredBathroomData {
                    confidence: e.confidence,
                    _pad: [0u8; 16],
                },
            },
        }
    }

    pub fn from_patient_left_bathroom(e: &PatientLeftBathroom) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PatientLeftBathroom,
            payload: SceneEventPayload {
                patient_left_bathroom: PatientLeftBathroomData { _pad: [0u8; 20] },
            },
        }
    }

    pub fn from_person_entered_room(e: &PersonEnteredRoom) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PersonEnteredRoom,
            payload: SceneEventPayload {
                person_entered_room: PersonEnteredRoomData {
                    confidence: e.confidence,
                    _pad: [0u8; 16],
                },
            },
        }
    }

    pub fn from_person_left_room(e: &PersonLeftRoom) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::PersonLeftRoom,
            payload: SceneEventPayload { person_left_room: PersonLeftRoomData { _pad: [0u8; 20] } },
        }
    }

    pub fn from_fall_detected(e: &FallDetected) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::FallDetected,
            payload: SceneEventPayload {
                fall_detected: FallDetectedData { confidence: e.confidence, _pad: [0u8; 16] },
            },
        }
    }

    pub fn from_bed_calibrated(e: &BedCalibrated) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::BedCalibrated,
            payload: SceneEventPayload {
                bed_calibrated: BedCalibratedData { confidence: e.confidence, _pad: [0u8; 16] },
            },
        }
    }

    pub fn from_camera_displaced(e: &CameraDisplaced) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::CameraDisplaced,
            payload: SceneEventPayload {
                camera_displaced: CameraDisplacedData { confidence: e.confidence, _pad: [0u8; 16] },
            },
        }
    }

    pub fn from_room_empty(e: &RoomEmpty) -> Self {
        Self {
            frame_id: e.frame_id,
            timestamp_ns: e.timestamp_ns,
            schema_version: 1,
            source_id: 0,
            event_type: SceneEventType::RoomEmpty,
            payload: SceneEventPayload {
                room_empty: RoomEmptyData { _pad: [0u8; 20] },
            },
        }
    }
}

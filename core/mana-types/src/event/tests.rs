// mana-types/src/event/tests.rs — SceneEvent layout + conversion tests
// =====================================================================
//
// Kernel-level ABI audit: field offsets and sizes are asserted so an
// accidental layout change is a failing test, not a silent wire break.

use crate::event::*;
use std::mem;

fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
    (field_ptr as usize).wrapping_sub(ptr as usize)
}

#[test]
fn offsets_scene_event_v1() {
    let ev = SceneEventV1 {
        frame_id: 0,
        timestamp_ns: 0,
        schema_version: 1,
        source_id: 0,
        event_type: SceneEventType::PatientInBed,
        // SAFETY: zeroed() on a union is safe — all bit patterns are valid for primitive-only unions.
        #[allow(unsafe_code)]
        payload: unsafe { mem::zeroed() },
    };
    let p = &ev as *const SceneEventV1;

    assert_eq!(offset_of(p, &ev.frame_id as *const u64 as *const u8), 0, "frame_id");
    assert_eq!(offset_of(p, &ev.timestamp_ns as *const i64 as *const u8), 8, "timestamp_ns");
    assert_eq!(offset_of(p, &ev.schema_version as *const u32 as *const u8), 16, "schema_version");
    assert_eq!(offset_of(p, &ev.source_id as *const u32 as *const u8), 20, "source_id");
    assert_eq!(
        offset_of(p, &ev.event_type as *const SceneEventType as *const u8),
        24,
        "event_type"
    );
    assert_eq!(
        offset_of(p, &ev.payload as *const SceneEventPayload as *const u8),
        28,
        "payload"
    );

    assert_eq!(mem::size_of::<SceneEventV1>(), 48, "ABI BREAK: SceneEventV1 size");
}

#[test]
fn offsets_patient_in_bed() {
    let e = PatientInBed {
        frame_id: 0,
        timestamp_ns: 0,
        confidence: 0.0,
        time_in_bed_secs: 0.0,
        patient_x: 0.0,
        patient_y: 0.0,
    };
    let p = &e as *const PatientInBed;

    assert_eq!(offset_of(p, &e.frame_id as *const u64 as *const u8), 0, "frame_id");
    assert_eq!(offset_of(p, &e.timestamp_ns as *const i64 as *const u8), 8, "timestamp_ns");
    assert_eq!(offset_of(p, &e.confidence as *const f32 as *const u8), 16, "confidence");
    assert_eq!(
        offset_of(p, &e.time_in_bed_secs as *const f32 as *const u8),
        20,
        "time_in_bed_secs"
    );
    assert_eq!(offset_of(p, &e.patient_x as *const f32 as *const u8), 24, "patient_x");
    assert_eq!(offset_of(p, &e.patient_y as *const f32 as *const u8), 28, "patient_y");

    assert_eq!(mem::size_of::<PatientInBed>(), 32, "ABI BREAK: PatientInBed size");
}

#[test]
fn layout_patient_left_bed() {
    // u64(8) + i64(8) + f32(4) = 20 → padded to 24 (align 8)
    assert_eq!(
        mem::size_of::<PatientLeftBed>(),
        24,
        "ABI BREAK: PatientLeftBed size = {}",
        mem::size_of::<PatientLeftBed>()
    );
}

#[test]
fn layout_fall_detected() {
    assert_eq!(
        mem::size_of::<FallDetected>(),
        24,
        "ABI BREAK: FallDetected size = {}",
        mem::size_of::<FallDetected>()
    );
}

#[test]
fn event_types_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<PatientInBed>();
    assert_send::<PatientLeftBed>();
    assert_send::<PersonEnteredRoom>();
    assert_send::<SceneEventV1>();
}

#[test]
fn scene_event_type_discriminants() {
    assert_eq!(SceneEventType::PatientInBed as u32, 0);
    assert_eq!(SceneEventType::PatientLeftBed as u32, 1);
    assert_eq!(SceneEventType::PatientEnteredBathroom as u32, 2);
    assert_eq!(SceneEventType::FallDetected as u32, 6);
}

#[test]
fn conversion_patient_in_bed_roundtrip() {
    let domain = PatientInBed {
        frame_id: 42,
        timestamp_ns: 1000,
        confidence: 0.95,
        time_in_bed_secs: 2.5,
        patient_x: 0.5,
        patient_y: 0.6,
    };
    let wire = SceneEventV1::from_patient_in_bed(&domain);

    assert_eq!(wire.frame_id, 42);
    assert_eq!(wire.timestamp_ns, 1000);
    assert_eq!(wire.event_type, SceneEventType::PatientInBed);
    // SAFETY: Union field access is safe because we just wrote PatientInBed variant
    // and the discriminant matches the active field.
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.patient_in_bed.confidence, 0.95);
        assert_eq!(wire.payload.patient_in_bed.time_in_bed_secs, 2.5);
        assert_eq!(wire.payload.patient_in_bed.patient_x, 0.5);
        assert_eq!(wire.payload.patient_in_bed.patient_y, 0.6);
    }
}

#[test]
fn conversion_patient_left_bed_roundtrip() {
    let domain = PatientLeftBed { frame_id: 43, timestamp_ns: 2000, time_out_of_bed_secs: 1.2 };
    let wire = SceneEventV1::from_patient_left_bed(&domain);
    assert_eq!(wire.frame_id, 43);
    assert_eq!(wire.event_type, SceneEventType::PatientLeftBed);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.patient_left_bed.time_out_of_bed_secs, 1.2);
    }
}

#[test]
fn conversion_patient_entered_bathroom_roundtrip() {
    let domain = PatientEnteredBathroom { frame_id: 44, timestamp_ns: 3000, confidence: 0.88 };
    let wire = SceneEventV1::from_patient_entered_bathroom(&domain);
    assert_eq!(wire.event_type, SceneEventType::PatientEnteredBathroom);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.patient_entered_bathroom.confidence, 0.88);
    }
}

#[test]
fn conversion_patient_left_bathroom_roundtrip() {
    let domain = PatientLeftBathroom { frame_id: 45, timestamp_ns: 4000 };
    let wire = SceneEventV1::from_patient_left_bathroom(&domain);
    assert_eq!(wire.event_type, SceneEventType::PatientLeftBathroom);
    assert_eq!(wire.frame_id, 45);
}

#[test]
fn conversion_person_entered_room_roundtrip() {
    let domain = PersonEnteredRoom { frame_id: 46, timestamp_ns: 5000, confidence: 0.77 };
    let wire = SceneEventV1::from_person_entered_room(&domain);
    assert_eq!(wire.event_type, SceneEventType::PersonEnteredRoom);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.person_entered_room.confidence, 0.77);
    }
}

#[test]
fn conversion_person_left_room_roundtrip() {
    let domain = PersonLeftRoom { frame_id: 47, timestamp_ns: 6000 };
    let wire = SceneEventV1::from_person_left_room(&domain);
    assert_eq!(wire.event_type, SceneEventType::PersonLeftRoom);
    assert_eq!(wire.frame_id, 47);
}

#[test]
fn conversion_fall_detected_roundtrip() {
    let domain = FallDetected { frame_id: 48, timestamp_ns: 7000, confidence: 0.92 };
    let wire = SceneEventV1::from_fall_detected(&domain);
    assert_eq!(wire.event_type, SceneEventType::FallDetected);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.fall_detected.confidence, 0.92);
    }
}

#[test]
fn conversion_bed_calibrated_roundtrip() {
    let domain = BedCalibrated { frame_id: 49, timestamp_ns: 8000, confidence: 1.0 };
    let wire = SceneEventV1::from_bed_calibrated(&domain);
    assert_eq!(wire.event_type, SceneEventType::BedCalibrated);
    assert_eq!(wire.frame_id, 49);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.bed_calibrated.confidence, 1.0);
    }
}

#[test]
fn conversion_camera_displaced_roundtrip() {
    let domain = CameraDisplaced { frame_id: 50, timestamp_ns: 9000, confidence: 0.85 };
    let wire = SceneEventV1::from_camera_displaced(&domain);
    assert_eq!(wire.event_type, SceneEventType::CameraDisplaced);
    #[allow(unsafe_code)]
    unsafe {
        assert_eq!(wire.payload.camera_displaced.confidence, 0.85);
    }
}

#[test]
fn conversion_room_empty_roundtrip() {
    let domain = RoomEmpty { frame_id: 51, timestamp_ns: 10000 };
    let wire = SceneEventV1::from_room_empty(&domain);
    assert_eq!(wire.event_type, SceneEventType::RoomEmpty);
    assert_eq!(wire.frame_id, 51);
}

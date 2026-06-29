// mana-types/src/world_event/tests.rs — layout + zero-copy roundtrip audit
// =========================================================================

use super::*;

#[test]
fn world_event_v1_default_is_valid() {
    let evt = WorldEventV1::default();
    assert_eq!(evt.schema_version, WorldEventV1::CURRENT_SCHEMA_VERSION);
    assert_eq!(evt.source_id, 0);
    assert_eq!(evt.event_type, WorldEventType::EntityAdded);
    // Read through the union to verify it's initialized
    #[allow(unsafe_code)]
    let added = unsafe { evt.payload.entity_added };
    assert_eq!(added.track_id, 0);
}

#[test]
fn world_event_v1_size_is_56_bytes() {
    assert_eq!(core::mem::size_of::<WorldEventV1>(), 56);
}

#[test]
fn world_event_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<WorldEventPayload>(), 32);
}

#[test]
fn entity_added_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<EntityAddedPayload>(), 32);
}

#[test]
fn entity_updated_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<EntityUpdatedPayload>(), 32);
}

#[test]
fn entity_removed_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<EntityRemovedPayload>(), 32);
}

#[test]
fn zone_occupied_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<ZoneOccupiedPayload>(), 32);
}

#[test]
fn zone_vacated_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<ZoneVacatedPayload>(), 32);
}

#[test]
fn world_snapshot_payload_is_32_bytes() {
    assert_eq!(core::mem::size_of::<WorldSnapshotPayload>(), 32);
}

#[test]
fn world_event_round_trip_zero_copy() {
    // Write entity_updated variant into the union (safe: writing any variant
    // of a union is always safe; only reads require unsafe).
    let evt = WorldEventV1 {
        timestamp_ns: 1234567890,
        source_id: 42,
        event_type: WorldEventType::EntityUpdated,
        payload: WorldEventPayload {
            entity_updated: EntityUpdatedPayload {
                track_id: 7,
                x: 100.0,
                y: 200.0,
                vx: 1.5,
                vy: -0.5,
                confidence: 0.95,
                zone_index: 2,
                role: 1, // PersonActive
                _pad: [0u8; 2],
            },
        },
        ..Default::default()
    };
    // Cast to bytes and back
    let bytes: &[u8] = bytemuck::bytes_of(&evt);
    let back: &WorldEventV1 = bytemuck::from_bytes(bytes);

    assert_eq!(back.timestamp_ns, 1234567890);
    assert_eq!(back.source_id, 42);
    assert_eq!(back.event_type, WorldEventType::EntityUpdated);
    // Read the same variant we wrote
    #[allow(unsafe_code)]
    let updated = unsafe { back.payload.entity_updated };
    assert_eq!(updated.track_id, 7);
    assert_eq!(updated.x, 100.0);
    assert_eq!(updated.y, 200.0);
    assert_eq!(updated.vx, 1.5);
    assert_eq!(updated.vy, -0.5);
    assert_eq!(updated.confidence, 0.95);
    assert_eq!(updated.zone_index, 2);
    assert_eq!(updated.role, 1);
}

#[test]
fn world_event_type_zero_is_zeroable() {
    let evt = WorldEventV1::default();
    let bytes = bytemuck::bytes_of(&evt);
    // Default should be zeroed except for schema_version
    assert_eq!(bytes[8..12], 1u32.to_le_bytes()); // schema_version = 1
    // The payload region should be zero
    assert_eq!(bytes[24], 0); // first byte of payload
    assert_eq!(bytes[55], 0); // last byte

    // An all-zero buffer should be interpretable (Zeroable).
    let raw = std::alloc::Layout::new::<WorldEventV1>();
    #[allow(unsafe_code)]
    let ptr = unsafe { std::alloc::alloc_zeroed(raw) };
    assert!(!ptr.is_null());
    #[allow(unsafe_code)]
    let _: &WorldEventV1 = bytemuck::from_bytes(unsafe {
        std::slice::from_raw_parts(ptr, 56)
    });
    #[allow(unsafe_code)]
    unsafe { std::alloc::dealloc(ptr, raw); }
}

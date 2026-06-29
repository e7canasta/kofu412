// mana-scene-clinical/src/world_eval.rs — WorldEventV1 → SceneEventV1 rule mapping
// ===================================================================================
// ADR-013: Clinical rule dialect (event-driven, world model owns state).
//
// When rules.source = "world", the clinical component subscribes to /World and
// maps WorldEventV1 events directly to SceneEventV1 — no per-frame polling,
// no hysteresis. The world model's entity lifecycle and confidence decay
// already provide the confirmation signal.
//
// Mapping:
//   ZoneOccupied  { zone_index: N, track_id, dwell_time_secs } → PatientInBed / ...
//   ZoneVacated   { zone_index: N, track_id }                   → PatientLeftBed / ...
//   EntityRemoved { track_id }                                   → trace (invariant check only)

use crate::config::ClinicalRule;
use mana_types::event::*;
use mana_types::world_event::{WorldEventType, WorldEventV1};

/// Evaluate a batch of WorldEventV1 events against clinical rules.
///
/// Returns SceneEventV1 events to publish on /SceneEvent.
/// The world model has already confirmed zone occupancy (via SceneMsgV1 processing
/// and entity lifecycle), so this is a pure mapping with zero hysteresis state.
pub fn evaluate_world(
    world_events: &[WorldEventV1],
    rules: &[(ClinicalRule, /* rule_index */ usize)],
    world_zones: &[String],
) -> Vec<SceneEventV1> {
    let mut events = Vec::new();

    for we in world_events {
        match we.event_type {
            WorldEventType::ZoneOccupied => {
                let payload = we.zone_occupied();
                let zi = payload.zone_index as usize;
                let zone_name = world_zones.get(zi);
                if let Some(&(_, rule_idx)) = rules.iter().find(|(r, _)| {
                    zone_name.is_some_and(|n| r.zone.as_str() == n.as_str())
                }) {
                    if let Some(evt) = build_event_world(
                        rule_idx,
                        ZoneTransition::Entered,
                        we.timestamp_ns,
                        payload.dwell_time_secs,
                    ) {
                        events.push(evt);
                    }
                }
            }
            WorldEventType::ZoneVacated => {
                let payload = we.zone_vacated();
                let zi = payload.zone_index as usize;
                let zone_name = world_zones.get(zi);
                if let Some(&(_, rule_idx)) = rules.iter().find(|(r, _)| {
                    zone_name.is_some_and(|n| r.zone.as_str() == n.as_str())
                }) {
                    if let Some(evt) = build_event_world(
                        rule_idx,
                        ZoneTransition::Exited,
                        we.timestamp_ns,
                        0.0,
                    ) {
                        events.push(evt);
                    }
                }
            }
            WorldEventType::EntityRemoved => {
                // The world model always emits ZoneVacated BEFORE EntityRemoved.
                // If we see EntityRemoved without a prior ZoneVacated, it's a bug
                // in the world model — trace it but don't fire false clinical exits.
                let track_id = we.entity_removed().track_id;
                tracing::trace!(
                    track_id,
                    "EntityRemoved — ZoneVacated should have preceded this (invariant check)"
                );
            }
            _ => {
                // EntityAdded, EntityUpdated, WorldSnapshot — not clinically relevant
            }
        }
    }

    events
}

/// Internal transition type — same as state.rs but we keep world_eval independent.
#[derive(Debug, Clone, Copy)]
enum ZoneTransition {
    Entered,
    Exited,
}

/// Build a SceneEventV1 from a world-model zone transition.
///
/// Rule index → event type mapping (positional, same as rules.rs):
///   0 → PatientInBed / PatientLeftBed
///   1 → PatientEnteredBathroom / PatientLeftBathroom
///   2 → PersonEnteredRoom / PersonLeftRoom
fn build_event_world(
    rule_idx: usize,
    transition: ZoneTransition,
    timestamp_ns: i64,
    dwell_time_secs: f32,
) -> Option<SceneEventV1> {
    match (rule_idx, transition) {
        (0, ZoneTransition::Entered) => Some(SceneEventV1::from_patient_in_bed(&PatientInBed {
            frame_id: 0,
            timestamp_ns,
            confidence: 1.0,
            time_in_bed_secs: dwell_time_secs,
            patient_x: 0.0,
            patient_y: 0.0,
        })),
        (0, ZoneTransition::Exited) => Some(SceneEventV1::from_patient_left_bed(&PatientLeftBed {
            frame_id: 0,
            timestamp_ns,
            time_out_of_bed_secs: 0.0,
        })),
        (1, ZoneTransition::Entered) => Some(SceneEventV1::from_patient_entered_bathroom(&PatientEnteredBathroom {
            frame_id: 0,
            timestamp_ns,
            confidence: 1.0,
        })),
        (1, ZoneTransition::Exited) => Some(SceneEventV1::from_patient_left_bathroom(&PatientLeftBathroom {
            frame_id: 0,
            timestamp_ns,
        })),
        (2, ZoneTransition::Entered) => Some(SceneEventV1::from_person_entered_room(&PersonEnteredRoom {
            frame_id: 0,
            timestamp_ns,
            confidence: 1.0,
        })),
        (2, ZoneTransition::Exited) => Some(SceneEventV1::from_person_left_room(&PersonLeftRoom {
            frame_id: 0,
            timestamp_ns,
        })),
        _ => {
            tracing::warn!(
                rule_idx,
                ?transition,
                "no event mapping for clinical rule index (max 3 supported)"
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::world_event::{
        EntityRemovedPayload, WorldEventPayload,
        ZoneOccupiedPayload, ZoneVacatedPayload,
    };

    fn make_world_event(event_type: WorldEventType, zone_index: u8) -> WorldEventV1 {
        WorldEventV1 {
            timestamp_ns: 1_000_000_000,
            schema_version: 1,
            source_id: 42,
            event_type,
            _pad: [0u8; 4],
            payload: match event_type {
                WorldEventType::ZoneOccupied => WorldEventPayload {
                    zone_occupied: ZoneOccupiedPayload {
                        track_id: 7,
                        zone_index,
                        _pad1: [0u8; 3],
                        dwell_time_secs: 5.0,
                        _pad2: [0u8; 16],
                    },
                },
                WorldEventType::ZoneVacated => WorldEventPayload {
                    zone_vacated: ZoneVacatedPayload {
                        track_id: 7,
                        zone_index,
                        _pad1: [0u8; 3],
                        dwell_time_secs: 0.0,
                        _pad2: [0u8; 16],
                    },
                },
                WorldEventType::EntityRemoved => WorldEventPayload {
                    entity_removed: EntityRemovedPayload {
                        track_id: 7,
                        reason: 0,
                        _pad: [0u8; 23],
                    },
                },
                _ => WorldEventPayload {
                    entity_removed: EntityRemovedPayload {
                        track_id: 0,
                        reason: 0,
                        _pad: [0u8; 23],
                    },
                },
            },
        }
    }

    #[test]
    fn zone_occupied_maps_to_entry_event() {
        let rules = vec![
            (ClinicalRule { zone: "bed".into(), entry_confirm_secs: 2.0, exit_confirm_secs: 2.0 }, 0),
        ];
        let zones = vec!["bed".to_string()];
        let we = make_world_event(WorldEventType::ZoneOccupied, 0);
        let events = evaluate_world(&[we], &rules, &zones);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, SceneEventType::PatientInBed);
    }

    #[test]
    fn zone_vacated_maps_to_exit_event() {
        let rules = vec![
            (ClinicalRule { zone: "bathroom".into(), entry_confirm_secs: 1.0, exit_confirm_secs: 1.0 }, 1),
        ];
        let zones = vec!["bed".to_string(), "bathroom".to_string()];
        let we = make_world_event(WorldEventType::ZoneVacated, 1);
        let events = evaluate_world(&[we], &rules, &zones);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, SceneEventType::PatientLeftBathroom);
    }

    #[test]
    fn zone_index_out_of_bounds_no_panic() {
        let rules = vec![
            (ClinicalRule { zone: "bed".into(), entry_confirm_secs: 2.0, exit_confirm_secs: 2.0 }, 0),
        ];
        let zones = vec!["bed".to_string()];
        let we = make_world_event(WorldEventType::ZoneOccupied, 99);
        let events = evaluate_world(&[we], &rules, &zones);
        assert!(events.is_empty());
    }

    #[test]
    fn entity_removed_does_not_fire_clinical_events() {
        let rules = vec![
            (ClinicalRule { zone: "bed".into(), entry_confirm_secs: 2.0, exit_confirm_secs: 2.0 }, 0),
            (ClinicalRule { zone: "bathroom".into(), entry_confirm_secs: 1.0, exit_confirm_secs: 1.0 }, 1),
        ];
        let zones = vec!["bed".to_string(), "bathroom".to_string()];
        let we = make_world_event(WorldEventType::EntityRemoved, 0);
        let events = evaluate_world(&[we], &rules, &zones);
        // ZoneVacated should precede EntityRemoved — we trust that invariant.
        // EntityRemoved alone should NOT fire clinical exit events.
        assert!(events.is_empty());
    }
}

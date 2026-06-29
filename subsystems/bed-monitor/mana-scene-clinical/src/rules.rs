// mana-scene-clinical/src/rules.rs — Domain rules: SceneMsgV1 → events
// ======================================================================
// This is the executable specification of the clinical monitoring protocol.
//
// ADR-002: scene₁ has ZERO geometry code. Zone containment is pre-computed
// by scene₀ and encoded in SceneEntityV1.zone_indices. This module only
// reads zone_indices and runs the hysteresis state machine.
//
// ADR-006: Events fire ONCE per state transition, not continuously.
//
// Rules iterate over configured [[rules.clinical]] entries (TOML). Rule index
// determines the event type: 0=bed, 1=bathroom, 2=room. Extra rules are ignored.

use crate::state::{SceneState, ZoneTransition};
use mana_types::event::*;
use mana_types::scene_msg::{SceneEntityV1, SceneMsgV1, ZoneV1};

// ── Zone name → index resolution ───────────────────────────────

/// Find the zone index for a named clinical zone in the SceneMsgV1 zone list.
fn find_zone_index(zones: &[ZoneV1], name: &str) -> Option<usize> {
    let needle = name.as_bytes();
    zones.iter().position(|z| {
        let end = z.name.iter().position(|&b| b == 0).unwrap_or(z.name.len());
        &z.name[..end] == needle
    })
}

/// Check if an entity is inside a specific zone (by zone index).
fn entity_in_zone(entity: &SceneEntityV1, zone_idx: usize) -> bool {
    if zone_idx >= 256 {
        return false;
    }
    let target = zone_idx as u8;
    entity.zone_indices[..entity.zone_count as usize].contains(&target)
}

/// Is the best person inside the given (optional) zone this frame?
/// `None` zone or `None` person both mean "not inside".
#[inline]
fn zone_inside(zone_idx: Option<usize>, person: Option<&SceneEntityV1>) -> bool {
    matches!((zone_idx, person), (Some(i), Some(p)) if entity_in_zone(p, i))
}

// ── Best person selection ──────────────────────────────────────

/// Find the best person entity: prefer PersonPoi role, then highest confidence.
fn best_scene_person(entities: &[SceneEntityV1]) -> Option<&SceneEntityV1> {
    use mana_types::scene_msg::EntityRole;
    entities
        .iter()
        .filter(|e| e.class_id == 0)
        .max_by(|a, b| {
            let a_poi = EntityRole::from_u8(a.role) == EntityRole::PersonPoi;
            let b_poi = EntityRole::from_u8(b.role) == EntityRole::PersonPoi;
            match (a_poi, b_poi) {
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                _ => a.confidence.partial_cmp(&b.confidence).unwrap_or(std::cmp::Ordering::Equal),
            }
        })
}

// ── Event construction by rule index ──────────────────────────

/// Build a [`SceneEventV1`] for a clinical rule's zone transition.
///
/// Rule index → event type mapping (positional, from TOML order):
///   0 → PatientInBed / PatientLeftBed
///   1 → PatientEnteredBathroom / PatientLeftBathroom
///   2 → PersonEnteredRoom / PersonLeftRoom
///   ≥3 → logged warning, returns None (no event emitted).
///
/// Internal helper called once per rule per frame — 8 scalar args are
/// the frame context needed by the event constructors.
#[allow(clippy::too_many_arguments)]
fn build_event(
    rule_idx: usize,
    transition: ZoneTransition,
    fid: u64,
    ts: i64,
    conf: f32,
    px: f32,
    py: f32,
    tracker: &crate::state::ZoneTracker,
) -> Option<SceneEventV1> {
    match (rule_idx, transition) {
        (0, ZoneTransition::Entered) => Some(SceneEventV1::from_patient_in_bed(&PatientInBed {
            frame_id: fid,
            timestamp_ns: ts,
            confidence: conf,
            time_in_bed_secs: tracker.time_in.as_secs_f32(),
            patient_x: px,
            patient_y: py,
        })),
        (0, ZoneTransition::Exited) => Some(SceneEventV1::from_patient_left_bed(&PatientLeftBed {
            frame_id: fid,
            timestamp_ns: ts,
            time_out_of_bed_secs: tracker.time_out.as_secs_f32(),
        })),
        (1, ZoneTransition::Entered) => Some(SceneEventV1::from_patient_entered_bathroom(&PatientEnteredBathroom {
            frame_id: fid,
            timestamp_ns: ts,
            confidence: conf,
        })),
        (1, ZoneTransition::Exited) => Some(SceneEventV1::from_patient_left_bathroom(&PatientLeftBathroom {
            frame_id: fid,
            timestamp_ns: ts,
        })),
        (2, ZoneTransition::Entered) => Some(SceneEventV1::from_person_entered_room(&PersonEnteredRoom {
            frame_id: fid,
            timestamp_ns: ts,
            confidence: conf,
        })),
        (2, ZoneTransition::Exited) => Some(SceneEventV1::from_person_left_room(&PersonLeftRoom {
            frame_id: fid,
            timestamp_ns: ts,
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

// ── Top-level evaluate ─────────────────────────────────────────

/// Evaluate a SceneMsgV1 frame against clinical state → produce domain events.
///
/// Zone containment is pre-computed by scene₀ in `zone_indices`; this only runs
/// the hysteresis machine and emits SceneEventV1 on transitions.
///
/// Rules are iterated in config order. Each rule watches one named zone with
/// its own entry/exit confirmation thresholds.
pub fn evaluate(msg: &SceneMsgV1, state: &mut SceneState) -> Vec<SceneEventV1> {
    let mut events: Vec<SceneEventV1> = Vec::new();
    let dt = state.update_timers(msg.timestamp_ns);

    let zones = msg.valid_zones();
    let best = best_scene_person(msg.valid_entities());
    let fid = msg.frame_id;
    let ts = msg.timestamp_ns;
    let conf = best.map_or(0.0, |p| p.confidence);
    let px = best.map_or(0.0, |p| p.cx);
    let py = best.map_or(0.0, |p| p.cy);

    // Loud-once misconfiguration guard
    if !state.warned_missing_zones
        && !zones.is_empty()
        && state.rules.iter().all(|(rule, _)| find_zone_index(zones, &rule.zone).is_none())
    {
        let expected: Vec<&str> = state.rules.iter().map(|(r, _)| r.zone.as_str()).collect();
        tracing::warn!(
            ?expected,
            "no configured clinical zone matched any scene zone — monitoring inactive (check zone names)"
        );
        state.warned_missing_zones = true;
    }

    // Iterate rules in config order — each has its own ZoneTracker + thresholds
    for (ri, (rule, tracker)) in state.rules.iter_mut().enumerate() {
        let zone_idx = find_zone_index(zones, &rule.zone);
        let inside = zone_inside(zone_idx, best);
        if let Some(transition) = tracker.tick(inside, dt, rule.entry_confirm_secs, rule.exit_confirm_secs) {
            if let Some(evt) = build_event(ri, transition, fid, ts, conf, px, py, tracker) {
                events.push(evt);
            }
        }
    }

    events
}

// ── Tests ──────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ClinicalRule;
    use crate::state::ZoneTracker;
    use mana_types::scene_msg::{SceneEntityV1, SceneMsgV1, ZoneV1};

    fn make_state(rules: &[ClinicalRule]) -> SceneState {
        SceneState::new(rules)
    }

    fn default_rules() -> Vec<ClinicalRule> {
        crate::config::RulesSection::default().clinical
    }

    fn make_zone(name: &str) -> ZoneV1 {
        let mut name_bytes = [0u8; 32];
        let b = name.as_bytes();
        name_bytes[..b.len()].copy_from_slice(b);
        ZoneV1 { name: name_bytes, ..Default::default() }
    }

    fn make_person(cx: f32, cy: f32, conf: f32, zone_indices: &[u8]) -> SceneEntityV1 {
        let mut indices: [u8; 4] = [0; 4];
        let n = zone_indices.len().min(4);
        indices[..n].copy_from_slice(&zone_indices[..n]);
        SceneEntityV1 {
            track_id: 1, cx, cy, w: 0.1, h: 0.2,
            confidence: conf, class_id: 0,
            zone_count: n as u8, zone_indices: indices,
            ..Default::default()
        }
    }

    fn make_scene_msg(entities: &[SceneEntityV1], zones: &[ZoneV1]) -> SceneMsgV1 {
        let mut msg = SceneMsgV1 {
            frame_id: 1, timestamp_ns: 1_000_000_000,
            zone_count: zones.len() as u32, entity_count: entities.len() as u32,
            ..Default::default()
        };
        for (i, z) in zones.iter().enumerate() { msg.zones[i] = *z; }
        for (i, e) in entities.iter().enumerate() { msg.entities[i] = *e; }
        msg
    }

    fn fires(events: &[SceneEventV1], ty: SceneEventType) -> bool {
        events.iter().any(|e| e.event_type == ty)
    }

    // ── find_zone_index ─────────────────────────────────

    #[test]
    fn finds_zone_by_name() {
        let z = make_zone("bed");
        assert_eq!(find_zone_index(&[z], "bed"), Some(0));
    }

    #[test]
    fn find_zone_missing_returns_none() {
        let z = make_zone("door_bathroom");
        assert_eq!(find_zone_index(&[z], "bed"), None);
    }

    // ── entity_in_zone ──────────────────────────────────

    #[test]
    fn entity_in_zone_true() {
        let e = make_person(0.5, 0.5, 0.9, &[0, 2]);
        assert!(entity_in_zone(&e, 0));
        assert!(entity_in_zone(&e, 2));
    }

    #[test]
    fn entity_in_zone_false() {
        let e = make_person(0.5, 0.5, 0.9, &[0]);
        assert!(!entity_in_zone(&e, 1));
    }

    #[test]
    fn entity_in_zone_out_of_range() {
        let e = make_person(0.5, 0.5, 0.9, &[0]);
        assert!(!entity_in_zone(&e, 999));
    }

    // ── best_scene_person ───────────────────────────────

    #[test]
    fn best_person_prefers_poi() {
        let a = make_person(0.5, 0.5, 0.8, &[0]);
        let mut b = make_person(0.5, 0.5, 0.9, &[0]);
        b.role = mana_types::scene_msg::EntityRole::PersonPoi as u8;
        let entities = [a, b];
        let result = best_scene_person(&entities);
        assert_eq!(result.unwrap().confidence, 0.9);
    }

    #[test]
    fn best_person_fallback_confidence_when_no_poi() {
        let a = make_person(0.5, 0.5, 0.7, &[0]);
        let b = make_person(0.5, 0.5, 0.9, &[0]);
        let entities = [a, b];
        let result = best_scene_person(&entities);
        assert_eq!(result.unwrap().confidence, 0.9);
    }

    #[test]
    fn best_person_filters_non_person() {
        let mut furniture = make_person(0.5, 0.5, 1.0, &[0]);
        furniture.class_id = 5;
        assert!(best_scene_person(&[furniture]).is_none());
    }

    // ── build_event ─────────────────────────────────────

    #[test]
    fn build_event_bed_entry() {
        let evt = build_event(0, ZoneTransition::Entered, 1, 1_000_000_000, 0.9, 0.5, 0.6, &ZoneTracker::default());
        assert!(evt.is_some());
        assert_eq!(evt.unwrap().event_type, SceneEventType::PatientInBed);
    }

    #[test]
    fn build_event_bed_exit() {
        let evt = build_event(0, ZoneTransition::Exited, 1, 1_000_000_000, 0.0, 0.0, 0.0, &ZoneTracker::default());
        assert!(evt.is_some());
        assert_eq!(evt.unwrap().event_type, SceneEventType::PatientLeftBed);
    }

    #[test]
    fn build_event_bathroom_entry() {
        let evt = build_event(1, ZoneTransition::Entered, 1, 1_000_000_000, 0.8, 0.0, 0.0, &ZoneTracker::default());
        assert!(evt.is_some());
        assert_eq!(evt.unwrap().event_type, SceneEventType::PatientEnteredBathroom);
    }

    #[test]
    fn build_event_room_exit() {
        let evt = build_event(2, ZoneTransition::Exited, 1, 1_000_000_000, 0.0, 0.0, 0.0, &ZoneTracker::default());
        assert!(evt.is_some());
        assert_eq!(evt.unwrap().event_type, SceneEventType::PersonLeftRoom);
    }

    #[test]
    fn build_event_rule_index_out_of_range() {
        let evt = build_event(3, ZoneTransition::Entered, 1, 1_000_000_000, 0.9, 0.0, 0.0, &ZoneTracker::default());
        assert!(evt.is_none());
    }

    // ── evaluate (clinical scenario) ────────────────────

    #[test]
    fn person_in_bed_fires_entry_after_confirm() {
        let mut rules = default_rules();
        rules[0].entry_confirm_secs = 0.5;
        rules[0].exit_confirm_secs = 0.5;
        let mut state = make_state(&rules);

        let person = make_person(0.5, 0.6, 0.9, &[0]);
        let z = make_zone("bed");
        let msg = make_scene_msg(&[person], &[z]);

        let events = evaluate(&msg, &mut state);
        assert_eq!(events.len(), 0, "first frame should not fire entry");

        let msg2 = SceneMsgV1 { timestamp_ns: 2_000_000_000, ..msg };
        let events2 = evaluate(&msg2, &mut state);
        assert!(state.rules[0].1.in_zone);
        assert!(fires(&events2, SceneEventType::PatientInBed));
    }

    #[test]
    fn person_exits_bed_fires_exit_after_confirm() {
        let mut rules = default_rules();
        rules[0].exit_confirm_secs = 0.5;
        let mut state = make_state(&rules);
        state.rules[0].1.in_zone = true;
        state.rules[0].1.time_in = std::time::Duration::from_secs(10);

        let z = make_zone("bed");
        let msg = make_scene_msg(&[], &[z]);

        evaluate(&msg, &mut state);
        assert!(state.rules[0].1.in_zone);

        let msg2 = SceneMsgV1 { timestamp_ns: 2_000_000_000, ..msg };
        let events = evaluate(&msg2, &mut state);
        assert!(!state.rules[0].1.in_zone);
        assert!(fires(&events, SceneEventType::PatientLeftBed));
    }

    #[test]
    fn mismatched_zone_name_is_inactive_and_warns_once() {
        let rules = vec![ClinicalRule { zone: "cama".into(), entry_confirm_secs: 0.0, exit_confirm_secs: 0.5 }];
        let mut state = make_state(&rules);

        let person = make_person(0.5, 0.6, 0.9, &[0]);
        let z = make_zone("bed");
        let msg = make_scene_msg(&[person], &[z]);

        let events = evaluate(&msg, &mut state);
        assert!(events.is_empty());
        assert!(state.warned_missing_zones);
    }

    // ── Integration (full pipeline simulation) ───────────

    #[test]
    fn integration_person_enters_bed() {
        let mut rules = default_rules();
        rules[0].entry_confirm_secs = 2.0;
        let mut state = make_state(&rules);

        let zones = [make_zone("bed"), make_zone("door_bathroom"), make_zone("door_room")];
        let p1 = make_person(0.5, 0.6, 0.9, &[0]);

        let events1 = evaluate(&make_scene_msg(&[p1], &zones), &mut state);
        assert!(events1.is_empty());

        let msg2 = SceneMsgV1 { frame_id: 2, timestamp_ns: 2_000_000_000, ..make_scene_msg(&[p1], &zones) };
        assert!(evaluate(&msg2, &mut state).is_empty());

        let msg3 = SceneMsgV1 { frame_id: 3, timestamp_ns: 4_000_000_000, ..make_scene_msg(&[p1], &zones) };
        let events3 = evaluate(&msg3, &mut state);
        assert!(state.rules[0].1.in_zone);
        assert!(fires(&events3, SceneEventType::PatientInBed));
    }

    #[test]
    fn integration_person_moves_bed_to_bathroom() {
        let mut rules = default_rules();
        rules[0].exit_confirm_secs = 1.0;
        rules[1].entry_confirm_secs = 1.0;
        let mut state = make_state(&rules);
        state.rules[0].1.in_zone = true;
        state.rules[0].1.time_in = std::time::Duration::from_secs(10);

        let zones = [make_zone("bed"), make_zone("door_bathroom")];
        let p = make_person(0.1, 0.3, 0.9, &[1]);

        let events1 = evaluate(&make_scene_msg(&[p], &zones), &mut state);
        assert!(events1.is_empty());

        let msg2 = SceneMsgV1 { frame_id: 2, timestamp_ns: 2_000_000_000, ..make_scene_msg(&[p], &zones) };
        let events2 = evaluate(&msg2, &mut state);
        assert!(!state.rules[0].1.in_zone);
        assert!(state.rules[1].1.in_zone);
        assert!(fires(&events2, SceneEventType::PatientLeftBed));
        assert!(fires(&events2, SceneEventType::PatientEnteredBathroom));
    }

    #[test]
    fn integration_empty_scene_all_zones_exit() {
        let mut rules = default_rules();
        for r in &mut rules { r.exit_confirm_secs = 0.5; }
        let mut state = make_state(&rules);
        for (_, t) in &mut state.rules {
            t.in_zone = true;
            t.time_in = std::time::Duration::from_secs(10);
        }

        let zones = [make_zone("bed"), make_zone("door_bathroom"), make_zone("door_room")];
        let msg1 = make_scene_msg(&[], &zones);
        assert!(evaluate(&msg1, &mut state).is_empty());

        let msg2 = SceneMsgV1 { frame_id: 2, timestamp_ns: 2_000_000_000, ..msg1 };
        let events2 = evaluate(&msg2, &mut state);
        for (_, t) in &state.rules { assert!(!t.in_zone); }
        assert!(fires(&events2, SceneEventType::PatientLeftBed));
        assert!(fires(&events2, SceneEventType::PatientLeftBathroom));
        assert!(fires(&events2, SceneEventType::PersonLeftRoom));
    }

    #[test]
    fn integration_furniture_ignored() {
        let mut rules = default_rules();
        rules[0].exit_confirm_secs = 0.5;
        let mut state = make_state(&rules);
        state.rules[0].1.in_zone = true;

        let mut furniture = make_person(0.5, 0.6, 0.9, &[0]);
        furniture.class_id = 5;

        let zones = [make_zone("bed")];
        evaluate(&make_scene_msg(&[furniture], &zones), &mut state);
        assert!(state.rules[0].1.in_zone);

        let msg2 = SceneMsgV1 { frame_id: 2, timestamp_ns: 2_000_000_000, ..make_scene_msg(&[furniture], &zones) };
        let events = evaluate(&msg2, &mut state);
        assert!(!state.rules[0].1.in_zone);
        assert!(fires(&events, SceneEventType::PatientLeftBed));
    }
}

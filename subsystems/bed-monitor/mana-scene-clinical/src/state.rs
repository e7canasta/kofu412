// mana-scene-clinical/src/state.rs — Scene state machine
// =========================================================
// Tracks the current clinical state across frames.
// Uses confirmation timers to prevent flickering (Schmitt-trigger hysteresis).
//
// The state holds one ZoneTracker per configured clinical rule (in insertion
// order). Rules are defined in TOML as [[rules.clinical]] entries.

use crate::config::ClinicalRule;
use std::time::Duration;

/// First-frame dt when there is no previous timestamp (~30 fps assumption).
const FIRST_FRAME_DT_SECS: f32 = 0.033;

/// Frame gaps larger than this are treated as a discontinuity (clock reset,
/// producer restart, replay seek) rather than real elapsed time.
const MAX_PLAUSIBLE_DT_SECS: f32 = 5.0;

/// One frame's transition for a single zone's hysteresis machine.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(test, derive(PartialEq))]
pub enum ZoneTransition {
    Entered,
    Exited,
}

/// Entry/exit hysteresis for a single zone — pure mechanism.
///
/// Holds only the mutable accumulation state; the confirm thresholds are passed
/// per `tick` so they stay a single source of truth in `ClinicalRule` (policy)
/// and remain live-tunable without rebuilding the tracker.
#[derive(Debug, Default)]
pub struct ZoneTracker {
    pub in_zone: bool,
    pub time_in: Duration,
    pub time_out: Duration,
}

impl ZoneTracker {
    /// Advance the machine by one frame. Returns `Some(..)` only on the frame a
    /// confirmation threshold is crossed (events fire once per transition).
    pub fn tick(
        &mut self,
        inside: bool,
        dt: f32,
        entry_confirm_s: f32,
        exit_confirm_s: f32,
    ) -> Option<ZoneTransition> {
        if inside {
            self.time_out = Duration::ZERO;
            self.time_in += Duration::from_secs_f32(dt);
            if !self.in_zone && self.time_in.as_secs_f32() >= entry_confirm_s {
                self.in_zone = true;
                return Some(ZoneTransition::Entered);
            }
        } else {
            self.time_in = Duration::ZERO;
            self.time_out += Duration::from_secs_f32(dt);
            if self.in_zone && self.time_out.as_secs_f32() >= exit_confirm_s {
                self.in_zone = false;
                return Some(ZoneTransition::Exited);
            }
        }
        None
    }
}

/// Persisted clinical state across frames.
///
/// One `(ClinicalRule, ZoneTracker)` pair per configured rule. Rule order is
/// deterministic (TOML insertion order) and maps to event types:
///   index 0 → PatientInBed/PatientLeftBed
///   index 1 → PatientEnteredBathroom/PatientLeftBathroom
///   index 2 → PersonEnteredRoom/PersonLeftRoom
#[derive(Debug)]
pub struct SceneState {
    pub rules: Vec<(ClinicalRule, ZoneTracker)>,
    pub last_frame_timestamp_ns: i64,
    /// Latches the "no clinical zone matched" warning so it fires once.
    pub warned_missing_zones: bool,
}

impl SceneState {
    pub fn new(clinical_rules: &[ClinicalRule]) -> Self {
        let rules: Vec<_> = clinical_rules
            .iter()
            .map(|r| (r.clone(), ZoneTracker::default()))
            .collect();
        Self { rules, last_frame_timestamp_ns: 0, warned_missing_zones: false }
    }

    /// Calculate delta time since last frame (message-timestamp based).
    ///
    /// A non-monotonic or implausibly large gap returns `0.0` (no accumulation)
    /// so a timestamp discontinuity cannot fire a spurious confirmation event.
    pub fn update_timers(&mut self, timestamp_ns: i64) -> f32 {
        let dt = if self.last_frame_timestamp_ns > 0 {
            let raw = (timestamp_ns - self.last_frame_timestamp_ns) as f32 / 1_000_000_000.0;
            if !(0.0..=MAX_PLAUSIBLE_DT_SECS).contains(&raw) {
                tracing::warn!(
                    dt_secs = raw,
                    "implausible frame gap — treating as discontinuity, not accumulating timers"
                );
                0.0
            } else {
                raw
            }
        } else {
            FIRST_FRAME_DT_SECS
        };
        self.last_frame_timestamp_ns = timestamp_ns;
        dt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_stays_in_zone_when_inside() {
        let mut z = ZoneTracker { in_zone: true, ..Default::default() };
        assert_eq!(z.tick(true, 0.5, 2.0, 2.0), None);
        assert!(z.in_zone);
    }

    #[test]
    fn hysteresis_fires_entry_after_confirm() {
        let mut z = ZoneTracker { time_in: Duration::from_secs(2), ..Default::default() };
        assert_eq!(z.tick(true, 0.0, 1.0, 1.0), Some(ZoneTransition::Entered));
        assert!(z.in_zone);
    }

    #[test]
    fn hysteresis_fires_exit_after_confirm() {
        let mut z = ZoneTracker {
            in_zone: true,
            time_out: Duration::from_secs(3),
            ..Default::default()
        };
        assert_eq!(z.tick(false, 0.0, 1.0, 2.0), Some(ZoneTransition::Exited));
        assert!(!z.in_zone);
    }

    #[test]
    fn scene_state_creates_one_tracker_per_rule() {
        let rules = vec![
            ClinicalRule { zone: "bed".into(), entry_confirm_secs: 2.0, exit_confirm_secs: 2.0 },
            ClinicalRule { zone: "door".into(), entry_confirm_secs: 1.0, exit_confirm_secs: 1.0 },
        ];
        let state = SceneState::new(&rules);
        assert_eq!(state.rules.len(), 2);
        assert_eq!(state.rules[0].0.zone, "bed");
        assert_eq!(state.rules[1].0.zone, "door");
    }
}

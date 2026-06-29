// mana-scene-spatial/src/poi_lock.rs — PoiLock hysteresis state machine
// =====================================================================
// Port of mana-vision's PoiLock: locks tracking onto the Patient of
// Interest (POI) using a 3-gate posture consensus with hysteresis.
//
// ADR-005: EntityRole is role-free. PoiLock controls PersonPoi vs
// PersonSuppressed assignment in scene₀ (spatial), never in scene₁ (clinical).
//
// Architecture:
//  1. Warm-up — first N frames with a person in bed suppress locking, to
//     reject startup transients (skipped entirely when calibration_frames == 0).
//  2. Posture consensus gate — zone membership (baseline) + torso angle +
//     aspect ratio.
//  3. Hysteresis — lock_in_frames confirm, unlock_frames debounce.
//  4. Role assignment — locked person → PersonPoi, others → PersonSuppressed.
//
// TODO(spatial-gate): a true geometric gate (person bottom-edge aligned to a
// calibrated bed bound) is deferred. It needs ground-truth bed geometry to set
// the alignment tolerance — until we can validate against real data, Gate 1
// stays a zone-membership baseline rather than a rationalized magic threshold.

use crate::config::PoiLockConfig;
use mana_types::entity::EntityV1;
use mana_types::scene_msg::EntityRole;

// ── State Machine ────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LockState {
    /// Not locked — accumulating consensus frames.
    Unlocked { good_count: u32 },
    /// Locked onto a track — counting frames without consensus.
    Locked { track_id: u64, bad_count: u32 },
}

/// PoiLock state machine — one per clinical zone with a POI.
pub struct PoiLock {
    config: PoiLockConfig,
    state: LockState,
    /// Candidate track_id during Unlocked state (who we're accumulating consensus for).
    candidate_id: Option<u64>,
    bed_zone_idx: u8,
    /// Whether the warm-up period has elapsed (locking is enabled).
    warmed_up: bool,
    /// Frames seen with a person in bed during warm-up.
    warmup_frames_seen: u32,
}

impl PoiLock {
    pub fn new(config: PoiLockConfig, bed_zone_idx: u8) -> Self {
        Self {
            config,
            state: LockState::Unlocked { good_count: 0 },
            candidate_id: None,
            bed_zone_idx,
            warmed_up: false,
            warmup_frames_seen: 0,
        }
    }

    /// The track_id currently locked on, if any.
    pub fn locked_track_id(&self) -> Option<u64> {
        match self.state {
            LockState::Locked { track_id, .. } => Some(track_id),
            LockState::Unlocked { .. } => None,
        }
    }

    /// Evaluate PoiLock for the current frame.
    ///
    /// `entities` — all entities in the batch (need keypoints for posture).
    /// `entity_zones` — for each entity, which zone indices they're in (from zone_membership).
    ///
    /// Returns `Some(EntityRole)` for entities whose role should be overridden,
    /// or `None` to use the standard role assignment.
    pub fn evaluate(
        &mut self,
        entities: &[EntityV1],
        entity_zones: &[(u8, [u8; 4])],
    ) -> PoiLockResult {
        // Invariant: entity_zones is indexed by entity position (zone membership
        // for entities[i] lives at entity_zones[i]). Several paths below index
        // entity_zones[i] directly, so a length mismatch is a caller bug.
        debug_assert_eq!(
            entities.len(),
            entity_zones.len(),
            "entity_zones must be parallel to entities"
        );

        // ── Warm-up ──────────────────────────────────────
        if !self.warmed_up && self.config.calibration_frames > 0 {
            self.accumulate_warmup(entities, entity_zones);
            // Signal warm-up so role assignment uses the baseline rule
            // (the lock is not yet trustworthy).
            return PoiLockResult { locked_id: None, suppressed: false, calib: true };
        }

        // ── Find best candidate in bed zone ──────────────
        let candidate = self.find_best_candidate(entities, entity_zones);

        // ── Evaluate posture consensus ───────────────────
        let consensus = candidate
            .as_ref()
            .map(|e| posture_consensus(e))
            .unwrap_or(0);

        let inside_bed = candidate.is_some();
        let consensus_ok = consensus >= self.config.consensus_threshold;

        // ── Hysteresis state machine ─────────────────────
        match self.state {
            LockState::Unlocked { good_count } => {
                if inside_bed && consensus_ok {
                    // inside_bed == candidate.is_some() by construction (the
                    // `inside_bed` flag is set from the same `candidate`
                    // Option). If this ever panics, the invariant is broken.
                    let candidate = match candidate {
                        Some(c) => c,
                        None => {
                            tracing::error!("poi_lock: inside_bed=true but candidate is None — invariant broken");
                            return PoiLockResult { locked_id: None, suppressed: false, calib: false };
                        }
                    };
                    let candidate_id = candidate.track_id;

                    // Track consistent candidate — reset count if candidate changed
                    let new_count = if self.candidate_id == Some(candidate_id) {
                        good_count + 1
                    } else {
                        self.candidate_id = Some(candidate_id);
                        1
                    };

                    if new_count >= self.config.lock_in_frames {
                        tracing::info!(
                            track_id = candidate_id,
                            frames = new_count,
                            "PoiLock locked"
                        );
                        self.state = LockState::Locked { track_id: candidate_id, bad_count: 0 };
                    } else {
                        self.state = LockState::Unlocked { good_count: new_count };
                    }
                } else {
                    self.candidate_id = None;
                    self.state = LockState::Unlocked { good_count: 0 };
                }
            }
            LockState::Locked { track_id, bad_count } => {
                // Find the locked entity by track_id and check its zone membership
                let (locked_in_bed, locked_consensus) = entities
                    .iter()
                    .enumerate()
                    .find(|(_, e)| e.track_id == track_id)
                    .map(|(i, e)| {
                        let in_bed = entity_zones[i].0 > 0
                            && entity_zones[i].1.iter().take(entity_zones[i].0 as usize)
                                .any(|&zi| zi == self.bed_zone_idx);
                        let consensus = posture_consensus(e) >= self.config.consensus_threshold;
                        (in_bed, consensus)
                    })
                    .unwrap_or((false, false));

                if locked_in_bed && locked_consensus {
                    self.state = LockState::Locked { track_id, bad_count: 0 };
                } else {
                    let new_bad = bad_count + 1;
                    if new_bad >= self.config.unlock_frames {
                        tracing::info!(
                            track_id,
                            frames = new_bad,
                            "PoiLock unlocked"
                        );
                        self.state = LockState::Unlocked { good_count: 0 };
                        self.candidate_id = None;
                    } else {
                        self.state = LockState::Locked { track_id, bad_count: new_bad };
                    }
                }
            }
        }

        // ── Resolve current state to role assignments ────
        match self.state {
            LockState::Locked { track_id, .. } => {
                PoiLockResult { locked_id: Some(track_id), suppressed: true, calib: false }
            }
            LockState::Unlocked { .. } => {
                PoiLockResult { locked_id: None, suppressed: false, calib: false }
            }
        }
    }

    /// Count a warm-up frame when at least one person is in the bed zone.
    /// Once `calibration_frames` such frames have elapsed, locking is enabled.
    fn accumulate_warmup(&mut self, entities: &[EntityV1], entity_zones: &[(u8, [u8; 4])]) {
        let person_in_bed = entities.iter().enumerate().any(|(i, e)| {
            if e.class_id != 0 {
                return false;
            }
            let (n, indices) = &entity_zones[i];
            *n > 0 && indices.iter().take(*n as usize).any(|&zi| zi == self.bed_zone_idx)
        });

        if person_in_bed {
            self.warmup_frames_seen += 1;
        }

        if self.warmup_frames_seen >= self.config.calibration_frames {
            self.warmed_up = true;
            tracing::info!(
                frames = self.warmup_frames_seen,
                "PoiLock warm-up complete — locking enabled"
            );
        }
    }

    fn find_best_candidate<'a>(
        &self,
        entities: &'a [EntityV1],
        entity_zones: &[(u8, [u8; 4])],
    ) -> Option<&'a EntityV1> {
        let locked_id = self.locked_track_id();

        entities
            .iter()
            .enumerate()
            .filter(|(_, e)| e.class_id == 0)
            .filter(|(i, _)| {
                let (n, indices) = &entity_zones[*i];
                *n > 0 && indices.iter().take(*n as usize).any(|&zi| zi == self.bed_zone_idx)
            })
            .filter(|(_, e)| e.confidence.is_finite())
            .map(|(_, e)| e)
            .max_by(|a, b| {
                if let Some(lid) = locked_id {
                    if a.track_id == lid { return std::cmp::Ordering::Greater; }
                    if b.track_id == lid { return std::cmp::Ordering::Less; }
                }
                a.confidence.partial_cmp(&b.confidence).unwrap_or(std::cmp::Ordering::Equal)
            })
    }
}

// ── Posture Consensus ────────────────────────────────────────

/// Evaluate 3-gate posture consensus for a person entity.
///
/// Returns number of YES votes (0-3). Require ≥2 for person-in-bed.
fn posture_consensus(entity: &EntityV1) -> u8 {
    let mut votes: u8 = 0;

    // Gate 1 (baseline): zone membership. The caller only evaluates entities
    // already inside the bed zone (pre-filtered by zone_membership), so this
    // vote is always 1 — it anchors the consensus on spatial presence.
    // A true geometric gate (bottom-edge alignment to calibrated bed bounds)
    // is deferred; see the module TODO.
    votes += 1;

    // Gate 2: Torso angle — must be near-horizontal (lying down)
    if let Some(angle) = entity_torso_angle(entity) {
        if (45.0..=135.0).contains(&angle) {
            votes += 1;
        }
    }

    // Gate 3: Aspect ratio — person wider than tall (horizontal posture)
    if entity.w > 0.0 && entity.h > 0.0 {
        let ar = entity.w / entity.h;
        if ar > 0.8 {
            votes += 1;
        }
    }

    votes
}

/// Compute torso angle from entity keypoints using mana-signal.
///
/// Returns None if any required keypoint is missing (confidence <= 0).
fn entity_torso_angle(entity: &EntityV1) -> Option<f32> {
    use mana_signal::posture::torso_angle_deg;
    use mana_signal::oks::Keypoint;

    let kp = |i: usize| -> Keypoint {
        Keypoint {
            x: entity.keypoints[i].x,
            y: entity.keypoints[i].y,
            conf: entity.keypoints[i].confidence,
        }
    };

    // COCO-17 indices: 5=L-shoulder, 6=R-shoulder, 11=L-hip, 12=R-hip
    torso_angle_deg(kp(5), kp(6), kp(11), kp(12))
}

// ── Result Type ──────────────────────────────────────────────

/// Result of a PoiLock evaluation per frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct PoiLockResult {
    /// The track_id locked on as POI (None = no lock active).
    pub locked_id: Option<u64>,
    /// Whether non-POI persons in the same zone should be PersonSuppressed.
    pub suppressed: bool,
    /// Whether we're still calibrating (role assignment should use baseline).
    pub calib: bool,
}

// ── Role Assignment ──────────────────────────────────────────

/// Assign EntityRole considering PoiLock state.
///
/// Replaces the simple "in zone = POI" rule with PoiLock-aware logic.
pub fn assign_role_with_poi_lock(
    entity: &EntityV1,
    zone_indices: &[u8],
    poi_result: &PoiLockResult,
) -> EntityRole {
    if entity.class_id != 0 {
        return EntityRole::Furniture;
    }
    if zone_indices.is_empty() {
        return EntityRole::PersonActive;
    }
    if poi_result.calib {
        // During calibration, use baseline: person in zone → PersonPoi
        return EntityRole::PersonPoi;
    }
    if let Some(locked_id) = poi_result.locked_id {
        if entity.track_id == locked_id {
            return EntityRole::PersonPoi;
        }
        if poi_result.suppressed {
            return EntityRole::PersonSuppressed;
        }
    }
    // No lock active: person in zone → PersonPoi (no hysteresis needed)
    EntityRole::PersonPoi
}

// ── Tests ───────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::entity::{EntityV1, KeypointWireV1};

    fn make_person(track_id: u64, cx: f32, cy: f32, w: f32, h: f32, conf: f32) -> EntityV1 {
        let mut kps = [KeypointWireV1 { x: 0.0, y: 0.0, confidence: 0.0 }; 17];
        // Set torso keypoints for horizontal posture
        kps[5] = KeypointWireV1 { x: 0.45, y: 0.50, confidence: 1.0 };  // L-shoulder
        kps[6] = KeypointWireV1 { x: 0.55, y: 0.50, confidence: 1.0 };  // R-shoulder
        kps[11] = KeypointWireV1 { x: 0.45, y: 0.52, confidence: 1.0 }; // L-hip
        kps[12] = KeypointWireV1 { x: 0.55, y: 0.52, confidence: 1.0 }; // R-hip

        EntityV1 { track_id, cx, cy, w, h, confidence: conf, class_id: 0, keypoints: kps, ..Default::default() }
    }

    fn make_standing_person(track_id: u64) -> EntityV1 {
        let mut kps = [KeypointWireV1 { x: 0.0, y: 0.0, confidence: 0.0 }; 17];
        // Set torso keypoints for upright posture
        kps[5] = KeypointWireV1 { x: 0.48, y: 0.30, confidence: 1.0 };  // L-shoulder
        kps[6] = KeypointWireV1 { x: 0.52, y: 0.30, confidence: 1.0 };  // R-shoulder
        kps[11] = KeypointWireV1 { x: 0.48, y: 0.55, confidence: 1.0 }; // L-hip
        kps[12] = KeypointWireV1 { x: 0.52, y: 0.55, confidence: 1.0 }; // R-hip

        EntityV1 { track_id, cx: 0.5, cy: 0.4, w: 0.1, h: 0.3, confidence: 0.9, class_id: 0, keypoints: kps, ..Default::default() }
    }

    #[test]
    fn posture_consensus_lying_person_gets_3_votes() {
        let e = make_person(1, 0.5, 0.5, 0.3, 0.2, 0.95);
        let votes = posture_consensus(&e);
        assert!(votes >= 2, "lying person should get ≥2 votes, got {votes}");
    }

    #[test]
    fn posture_consensus_standing_person_gets_1_vote() {
        let e = make_standing_person(2);
        let votes = posture_consensus(&e);
        assert!(votes < 2, "standing person should get <2 votes, got {votes}");
    }

    #[test]
    fn assign_role_locked_poi_gets_poi() {
        let e = make_person(1, 0.5, 0.5, 0.3, 0.2, 0.9);
        let result = PoiLockResult { locked_id: Some(1), suppressed: true, calib: false };
        let role = assign_role_with_poi_lock(&e, &[0], &result);
        assert_eq!(role, EntityRole::PersonPoi);
    }

    #[test]
    fn assign_role_suppressed_when_other_is_locked() {
        let e = make_person(2, 0.5, 0.5, 0.3, 0.2, 0.9);
        let result = PoiLockResult { locked_id: Some(1), suppressed: true, calib: false };
        let role = assign_role_with_poi_lock(&e, &[0], &result);
        assert_eq!(role, EntityRole::PersonSuppressed);
    }

    #[test]
    fn assign_role_furniture_ignored() {
        let mut e = make_person(1, 0.5, 0.5, 0.3, 0.2, 0.9);
        e.class_id = 5; // furniture
        let result = PoiLockResult { locked_id: Some(1), suppressed: true, calib: false };
        let role = assign_role_with_poi_lock(&e, &[0], &result);
        assert_eq!(role, EntityRole::Furniture);
    }

    #[test]
    fn assign_role_person_active_when_no_zones() {
        let e = make_person(1, 0.5, 0.5, 0.3, 0.2, 0.9);
        let result = PoiLockResult { locked_id: None, suppressed: false, calib: false };
        let role = assign_role_with_poi_lock(&e, &[], &result);
        assert_eq!(role, EntityRole::PersonActive);
    }

    #[test]
    fn poi_lock_initial_state_unlocked() {
        let lock = PoiLock::new(PoiLockConfig::default(), 0);
        assert_eq!(lock.locked_track_id(), None);
    }
}

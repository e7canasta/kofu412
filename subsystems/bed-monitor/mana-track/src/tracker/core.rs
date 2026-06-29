// mana-track/src/tracker/core.rs — the tracking state machine.
//
// Construction, accessors, the per-frame update pipeline (gate → predict →
// associate → create → GC), and starvation coasting. All output/serialization
// lives in `entity_batch`; pose/segment fusion lives in `multimodal`.

use mana_types::detection::DetectionV1;
use mana_types::entity::{KeypointWireV1, MASK_ENCODING_NONE, MAX_KEYPOINTS};
use mana_types::tracked_detection::TrackedDetectionV1;
use crate::confirm::ConfirmCounter;
use crate::kalman::KalmanFilter;
use super::geometry::iou_cxcywh;
use super::{Track, Tracker};

/// Minimum bbox diagonal for distance normalisation (normalised coords).
/// Prevents division blow-up when a track has a degenerate (zero-area) bbox.
const NORM_DIST_EPSILON: f32 = 1e-6;

/// Seconds per millisecond — used to convert `confidence_ema_tau_ms` to seconds.
const MS_PER_S: f32 = 1000.0;

/// Nanoseconds per second — used to convert message timestamp deltas to
/// seconds for Kalman dt.  Message timestamps are the ground-truth time
/// base (ROS / robotics convention); wall-clock is never used for dt.
const NS_PER_S: f32 = 1_000_000_000.0;

/// Hard cap on simultaneous tracks. Bounds tracker state against a flood of
/// spurious detections — `DetectionBatchV1` carries up to 128, all of which
/// could be unmatched garbage. Untrusted input must not drive unbounded
/// allocation (Tesla/kernel: provable worst-case memory). 4× the entity cap
/// leaves headroom for tentative tracks before GC ages them out.
const MAX_TRACKS: usize = 64;

impl<K: KalmanFilter> Tracker<K> {
    /// Construct a tracker over an explicit Kalman filter `K`.
    ///
    /// `Tracker::new` is the production shortcut for `K = BboxKalman`; this is
    /// the seam the parity bench uses to swap in `SignalKalman`.
    pub fn with_kalman(params: crate::config::TrackerParams) -> Self {
        Self {
            tracks: Vec::with_capacity(4),
            next_id: 1,
            params,
            last_timestamp_ns: None,
            last_frame_id: 0,
            last_dt: 1.0,
            tracks_dropped: 0,
            last_frame_w: 0,
            last_frame_h: 0,
        }
    }

    /// Total track creations refused due to the `MAX_TRACKS` cap (observable
    /// backpressure under a spurious-detection flood).
    pub fn tracks_dropped(&self) -> u64 {
        self.tracks_dropped
    }

    /// Accessor for tracker parameters (read-only — use
    /// [`set_params()`](Self::set_params) to replace).
    pub fn params(&self) -> &crate::config::TrackerParams {
        &self.params
    }

    /// Replace active tracking parameters at runtime (SceneGauge adaptation).
    pub fn set_params(&mut self, params: crate::config::TrackerParams) {
        self.params = params;
    }

    /// Max velocity magnitude across all confirmed tracks — for scene motion
    /// classification (SceneGauge). Zero-allocation: single pass over tracks,
    /// no heap. Returns `0.0` when there are no confirmed tracks.
    pub fn max_confirmed_velocity(&self) -> f32 {
        self.tracks
            .iter()
            .filter(|t| t.confirmer.is_confirmed())
            .map(|t| {
                let vx = t.kalman.vx();
                let vy = t.kalman.vy();
                (vx * vx + vy * vy).sqrt()
            })
            .fold(0.0f32, |a: f32, b: f32| if a > b { a } else { b })
    }

    /// Advance the message clock to `timestamp_ns`, returning the elapsed `dt`
    /// in seconds (clamped `>= 0`). The first frame has no predecessor, so it
    /// reports `1.0`. Message timestamps are the ground-truth time base
    /// (ROS/robotics convention) — wall-clock is never used for dt.
    fn advance_clock(&mut self, timestamp_ns: i64) -> f32 {
        let dt = self
            .last_timestamp_ns
            .map(|prev| ((timestamp_ns - prev) as f32 / NS_PER_S).max(0.0))
            .unwrap_or(1.0);
        self.last_timestamp_ns = Some(timestamp_ns);
        self.last_dt = dt;
        dt
    }

    /// Feed one frame of detections using wall-clock dt.
    pub fn update(&mut self, timestamp_ns: i64, detections: &[DetectionV1]) -> Vec<TrackedDetectionV1> {
        let dt = self.advance_clock(timestamp_ns);
        self.update_with_dt(detections, dt)
    }

    /// State update only — zero `Vec<TrackedDetectionV1>` allocation.
    /// Returns confirmed-track count for the trace log. Use instead of
    /// [`update`] when `publish_legacy` is `false` (the default since
    /// v0.8 / BC-002).
    pub fn update_count_only(&mut self, timestamp_ns: i64, detections: &[DetectionV1]) -> usize {
        let dt = self.advance_clock(timestamp_ns);
        self.update_state_only(detections, dt);
        self.tracks.iter().filter(|t| t.confirmer.is_confirmed()).count()
    }

    /// Core state machine — all operations EXCEPT build_output().
    fn update_state_only(&mut self, detections: &[DetectionV1], dt: f32) {
        let valid_dets = self.gate_detections(detections);
        let mut matched = vec![false; valid_dets.len()];
        self.predict_all(dt);
        self.associate_and_update(&valid_dets, dt, &mut matched);
        self.create_new_tracks(&valid_dets, &matched);
        self.garbage_collect();
    }

    /// Last seen frame id — used for entity batch metadata during starvation.
    pub fn last_frame_id(&self) -> u64 {
        self.last_frame_id
    }

    /// Last seen timestamp — used for entity batch metadata during starvation.
    pub fn last_timestamp(&self) -> i64 {
        self.last_timestamp_ns.unwrap_or(0)
    }

    /// Whether the tracker has any active tracks (confirmed or tentative).
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// Called from the main loop when no fresh frame arrived this tick.
    ///
    /// Coasts all tracks forward using the last known dt, increments
    /// `missed_frames`, records a miss on the confirmation counter, and
    /// garbage-collects tracks that have exceeded `max_misses`.
    ///
    /// Returns `true` if any confirmed tracks remain after GC — the main
    /// loop should publish an entity batch so consumers see the fading
    /// (coasting) state. Returns `false` when all tracks are gone (silence
    /// is the correct output — no entities exist).
    pub fn starve_tick(&mut self) -> bool {
        let dt = self.last_dt.max(0.05);
        for track in &mut self.tracks {
            track.kalman.coast(dt);
            track.missed_frames = track.missed_frames.saturating_add(1);
            track.age_frames = track.age_frames.saturating_add(1);
        }
        self.garbage_collect();
        self.tracks.iter().any(|t| t.confirmer.is_confirmed())
    }

    /// Feed one frame of detections with explicit `dt` in seconds.
    /// Useful for testing and deterministic replay.
    pub fn update_with_dt(&mut self, detections: &[DetectionV1], dt: f32) -> Vec<TrackedDetectionV1> {
        self.last_dt = dt;
        self.update_state_only(detections, dt);
        self.build_output()
    }

    /// Filter out low-confidence and invalid (NaN, zero-area) detections.
    fn gate_detections<'a>(&self, detections: &'a [DetectionV1]) -> Vec<&'a DetectionV1> {
        detections
            .iter()
            .filter(|d| {
                d.confidence.is_finite()
                    && d.confidence >= self.params.confidence_floor
                    && d.cx.is_finite()
                    && d.cy.is_finite()
                    && d.w.is_finite()
                    && d.h.is_finite()
                    && d.w > 0.0
                    && d.h > 0.0
            })
            .collect()
    }

    /// Predict all tracks forward by `dt`.
    fn predict_all(&mut self, dt: f32) {
        for track in &mut self.tracks {
            track.kalman.predict(dt);
        }
    }

    /// Greedy association: for each track, find best-matching detection.
    /// Updates matched[], applies Kalman updates, and advances confirm counters.
    fn associate_and_update(
        &mut self,
        valid_dets: &[&DetectionV1],
        dt: f32,
        matched: &mut [bool],
    ) {
        for ti in 0..self.tracks.len() {
            let (pcx, pcy, pw, ph) = self.tracks[ti].bbox_cxcywh();
            let pdiag = pw.hypot(ph);

            let mut best_idx: Option<usize> = None;
            let mut best_score = 0.0f32;

            for (di, det) in valid_dets.iter().enumerate() {
                if matched[di] {
                    continue;
                }
                if self.tracks[ti].class_id != det.class_id {
                    continue;
                }
                // Association score (higher = better), gated below by
                // `params.iou_threshold`. NOTE: the metric is *mixed* — it is
                // IoU when the boxes overlap, otherwise a distance fallback
                // `1 - norm_dist`. Both live in [0,1] and higher is better, so a
                // single threshold works; the config field keeps the historical
                // `iou_threshold` name for TOML compatibility.
                let iou = iou_cxcywh(pcx, pcy, pw, ph, det.cx, det.cy, det.w, det.h);
                let score = if iou > 0.0 {
                    iou
                } else {
                    let dist = ((pcx - det.cx) * (pcx - det.cx)
                        + (pcy - det.cy) * (pcy - det.cy))
                        .sqrt();
                    let norm_dist = dist / pdiag.max(NORM_DIST_EPSILON);
                    if norm_dist < self.params.dist_threshold {
                        1.0 - norm_dist
                    } else {
                        0.0
                    }
                };
                if score > best_score {
                    best_score = score;
                    best_idx = Some(di);
                }
            }

            if best_score > self.params.iou_threshold {
                if let Some(di) = best_idx {
                    matched[di] = true;
                    let det = &valid_dets[di];

                    self.tracks[ti].kalman.update(det.cx, det.cy, det.w, det.h);
                    self.tracks[ti].missed_frames = 0;
                    self.tracks[ti].last_w = det.w;
                    self.tracks[ti].last_h = det.h;

                    // Confidence EMA: alpha = 1 - exp(-dt/tau)
                    let tau_s = (self.params.confidence_ema_tau_ms / MS_PER_S)
                        .max(NORM_DIST_EPSILON);
                    let alpha = if tau_s < 1e-9 {
                        1.0
                    } else {
                        1.0 - (-dt / tau_s).exp()
                    };
                    self.tracks[ti].smoothed_confidence =
                        alpha * det.confidence
                            + (1.0 - alpha) * self.tracks[ti].smoothed_confidence;

                    self.tracks[ti].confirmer.observe(true);
                }
            } else {
                self.tracks[ti].kalman.coast(dt);
                self.tracks[ti].missed_frames =
                    self.tracks[ti].missed_frames.saturating_add(1);
                self.tracks[ti].confirmer.observe(false);
            }

            self.tracks[ti].age_frames =
                self.tracks[ti].age_frames.saturating_add(1);
        }
    }

    /// Create new tracks for unmatched detections.
    fn create_new_tracks(&mut self, valid_dets: &[&DetectionV1], matched: &[bool]) {
        for (di, det) in valid_dets.iter().enumerate() {
            if matched[di] {
                continue;
            }
            if self.tracks.len() >= MAX_TRACKS {
                // Bounded state: refuse new tracks past the cap and count it.
                // Garbage tracks age out via GC; real ones get a slot next frame.
                self.tracks_dropped = self.tracks_dropped.saturating_add(1);
                continue;
            }
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);

            self.tracks.push(Track {
                id,
                class_id: det.class_id,
                kalman: K::new(
                    self.params.process_noise_pos,
                    self.params.process_noise_vel,
                    self.params.measurement_noise,
                    self.params.initial_uncertainty,
                    self.params.velocity_decay,
                    det.cx,
                    det.cy,
                    det.w,
                    det.h,
                ),
                confirmer: {
                    let w = self.params.confirm_window;
                    let mp = self.params.confirm_min_present;
                    let mm = self.params.max_misses.saturating_add(1);
                    if mp <= 1 {
                        ConfirmCounter::new_confirmed(w, mp, mm)
                    } else {
                        ConfirmCounter::new(w, mp, mm)
                    }
                },
                age_frames: 0,
                missed_frames: 0,
                smoothed_confidence: det.confidence,
                last_w: det.w,
                last_h: det.h,
                keypoints: [KeypointWireV1::default(); MAX_KEYPOINTS],
                keypoint_count: 0,
                pose_timestamp_ns: 0,
                mask_timestamp_ns: 0,
                mask_offset_x: 0,
                mask_offset_y: 0,
                mask_num_counts: 0,
                mask_width: 0,
                mask_height: 0,
                mask_encoding: MASK_ENCODING_NONE,
                compact_mask_bytes: Vec::new(),
            });
        }
    }

    /// Garbage-collect tracks that have missed too many frames.
    fn garbage_collect(&mut self) {
        let max_misses = self.params.max_misses;
        self.tracks.retain(|t| {
            if t.confirmer.is_confirmed() {
                return t.missed_frames <= max_misses;
            }
            t.age_frames < self.params.max_age_frames
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TrackerParams;
    use crate::tracker::fixtures::*;
    use crate::tracker::{Tracker, ENTITY_BATCH_HEADER_SIZE};
    use mana_types::entity::{EntityBatchV1, TRACK_STATUS_COASTING};

    #[test]
    fn single_detection_confirms_after_window() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
            // Track should confirm by frame 2 (min_present=2 in 3-window)
        }
        let out = tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        assert_eq!(out.len(), 1, "should have one confirmed track");
        assert_eq!(out[0].track_id, 1);
    }

    #[test]
    fn low_confidence_ignored() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.1)], 1.0);
        }
        let out = tracker.update_with_dt(&[det(0.5, 0.5, 0.1)], 1.0);
        assert_eq!(out.len(), 0, "low-confidence detections must not create tracks");
    }

    #[test]
    fn two_entities_get_different_ids() {
        let mut tracker = Tracker::new(default_params());
        let dets = [
            det(0.3, 0.4, 0.9),
            det(0.7, 0.4, 0.9),
        ];
        for _ in 0..5 {
            tracker.update_with_dt(&dets, 1.0);
        }
        let out = tracker.update_with_dt(&dets, 1.0);
        assert_eq!(out.len(), 2);
        assert_ne!(out[0].track_id, out[1].track_id);
    }

    #[test]
    fn coast_keeps_track_alive() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let out = tracker.update_with_dt(&[], 1.0);
        assert_eq!(out.len(), 1, "coast should keep confirmed track alive for one miss");
        assert_eq!(out[0].track_id, 1);
    }

    #[test]
    fn bbox_is_smoothed_for_moving_entity() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let out = tracker.update_with_dt(&[det(0.6, 0.5, 0.9)], 1.0);
        assert_eq!(out.len(), 1);
        assert!(out[0].x > 0.5 && out[0].x < 0.6, "Kalman should smooth between 0.5 and 0.6");
    }

    #[test]
    fn track_id_is_stable_across_a_moving_trajectory() {
        // Deterministic replay: a single target crossing the frame must keep ONE
        // stable track_id (no ID switch, no spurious second track) and the
        // smoothed position must follow the motion. Guards the greedy
        // association + Kalman path against future tuning regressions.
        let mut tracker = Tracker::new(default_params());

        // Confirm the track at the starting position.
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.20, 0.50, 0.9)], 0.5);
        }
        let first = tracker.update_with_dt(&[det(0.20, 0.50, 0.9)], 0.5);
        assert_eq!(first.len(), 1, "exactly one confirmed track at the start");
        let id = first[0].track_id;

        // Walk the target left→right across 20 frames at constant speed. We
        // assert ID stability every frame; the smoothed position is allowed to
        // lag/transient (Kalman), so progress is checked on the aggregate.
        let mut final_x = first[0].x;
        for step in 1..=20 {
            let cx = 0.20 + step as f32 * 0.03;
            let out = tracker.update_with_dt(&[det(cx, 0.50, 0.9)], 0.5);
            assert_eq!(out.len(), 1, "the moving target must stay a single track");
            assert_eq!(out[0].track_id, id, "track_id must not switch mid-trajectory");
            final_x = out[0].x;
        }

        // It really moved across the frame and never spawned a sibling track.
        assert!(final_x > 0.5, "target should have advanced past mid-frame, got {final_x}");
        assert_eq!(tracker.tracks.len(), 1, "no spurious tracks created");
        assert_eq!(tracker.tracks_dropped(), 0, "no track-cap pressure on a clean trajectory");
    }

    #[test]
    fn confirmed_track_dies_after_max_misses() {
        let mut tracker = Tracker::new(TrackerParams {
            max_misses: 2,
            confirm_window: 2,
            confirm_min_present: 2,
            ..default_params()
        });
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        assert_eq!(tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0).len(), 1, "track should be alive");

        for _ in 0..3 {
            tracker.update_with_dt(&[], 1.0);
        }
        assert_eq!(tracker.update_with_dt(&[], 1.0).len(), 0, "confirmed track should die after max_misses");
    }

    #[test]
    fn confidence_ema_adapts_to_dt() {
        let mut tracker = Tracker::new(TrackerParams {
            confidence_ema_tau_ms: 500.0,
            confirm_window: 2,
            confirm_min_present: 2,
            ..default_params()
        });
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        // tau=500ms, dt=1.0s → alpha = 1-exp(-1.0/0.5) ≈ 0.865
        let out = tracker.update_with_dt(&[det(0.5, 0.5, 0.5)], 1.0);
        assert_eq!(out.len(), 1);
        assert!(out[0].confidence > 0.55 && out[0].confidence < 0.85,
            "EMA should partial-smooth, got {}", out[0].confidence);
    }

    #[test]
    fn track_count_is_capped_against_detection_flood() {
        // 100 distinct spurious detections would create 100 tracks if unbounded;
        // MAX_TRACKS bounds the state and the refusals are counted (Tesla/kernel).
        let mut tracker = Tracker::new(default_params());
        let dets: Vec<DetectionV1> = (0..100)
            .map(|i| DetectionV1 {
                cx: 0.005 + i as f32 * 0.009, // non-overlapping tiny boxes
                cy: 0.5,
                w: 0.004,
                h: 0.004,
                confidence: 0.9,
                class_id: 0,
                _pad: 0,
            })
            .collect();
        tracker.update_with_dt(&dets, 1.0);
        assert!(tracker.tracks.len() <= MAX_TRACKS, "track state must be bounded");
        assert!(tracker.tracks_dropped() > 0, "refused creations must be counted");
    }

    #[test]
    fn starve_tick_coasts_and_garbage_collects() {
        let params = TrackerParams {
            max_misses: 3,
            ..default_params()
        };
        let mut tracker = Tracker::new(params);

        // Feed one detection to create a confirmed track
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        assert_eq!(tracker.build_output().len(), 1, "should have one confirmed track");
        assert!(!tracker.is_empty());

        // Starve: no data for 4 ticks → missed_frames > max_misses (3)
        let mut had_tracks = false;
        for _ in 0..4 {
            had_tracks = tracker.starve_tick();
        }
        assert!(!had_tracks, "all tracks should be GC'd after exceeding max_misses");
        assert!(tracker.is_empty(), "tracker should be empty after GC");
    }

    #[test]
    fn starve_tick_increments_missed_frames() {
        let mut tracker = Tracker::new(default_params());

        // Create a confirmed track with one detection
        for _ in 0..3 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);

        // Starve once — missed_frames must increment
        let had_tracks = tracker.starve_tick();
        assert!(had_tracks, "should still have tracks after one starve tick");

        // Verify missed_frames via entity output
        let tail = tracker.entity_tail_bytes();
        let mut buf = vec![0u8; ENTITY_BATCH_HEADER_SIZE + tail];
        tracker.fill_entity_batch_with_tail(&mut buf, 0, 0);
        let hdr: &EntityBatchV1 = bytemuck::from_bytes(&buf[..ENTITY_BATCH_HEADER_SIZE]);
        assert_eq!(hdr.entity_count, 1);
        assert_eq!(hdr.entities[0].missed_frames, 1, "starve_tick must increment missed_frames");
        assert_eq!(hdr.entities[0].status, TRACK_STATUS_COASTING, "missed > 0 → COASTING");
    }

    #[test]
    fn starve_tick_preserves_entity_metadata() {
        let mut tracker = Tracker::new(default_params());
        tracker.update(1000, &[det(0.5, 0.5, 0.9)]);
        tracker.update(2000, &[det(0.5, 0.5, 0.9)]);
        tracker.update(3000, &[det(0.5, 0.5, 0.9)]);

        // Starve once — entity batch should still have valid timestamp from last update
        tracker.starve_tick();
        assert_eq!(tracker.last_timestamp(), 3000);
    }
}

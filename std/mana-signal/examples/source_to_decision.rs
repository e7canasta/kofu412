//! # From vision detection to brain decision — full pipeline
//!
//! This is the **contract example**: it shows exactly what mana-vision
//! MUST compute per frame (the "source" side) and how mana-brain
//! consumes those computations (the "decision" side).
//!
//! Run with: `cargo run --example source_to_decision`
//!
//! # Contract
//!
//! mana-vision produces a `Frame` struct per entity per tick.
//! mana-brain's FSM reads `SceneState` populated from those frames.
//! The seam is the `PersonPerception` channel on the bus.
//!
//! This example simulates both sides in one file for clarity.

use mana_signal::{
    aspect_ratio, bbox_iou, bbox_zone_overlap, centroid_distance,
    torso_angle_deg, vertical_extent,
    BboxKalman, ConfidenceGate, ConfirmCounter, KalmanConfig,
    MotionEnergy, MotionGauge, MotionState, Ton,
    oks::Keypoint,
};
use std::time::Duration;

// ── The contract: what vision produces per entity per frame ──────

/// Per-entity state that mana-vision maintains.
///
/// One instance per tracked entity (person, chair, bed).
/// Updated each frame from the detector output.
struct VisionTrack {
    id: u64,
    #[allow(dead_code)] // illustrative field — part of the contract example
    class: &'static str,           // "person", "chair", "bed"
    kalman: BboxKalman,
    confirm: ConfirmCounter,        // M-de-N at 1–2 fps
    gate: ConfidenceGate,           // stateless confidence floor
    motion: MotionEnergy,           // normalized displacement energy
    gauge: MotionGauge,
    contour_smoothed: Vec<(f32, f32)>, // per-vertex smoothed contour
    age_frames: u32,
}

/// What vision publishes per entity per frame.
///
/// This is the data that flows into `PersonPerception` on the bus.
/// The brain reads it from `SceneState.person_bboxes` / `person_detections`.
#[derive(Debug, Clone)]
struct VisionFrame {
    #[allow(dead_code)] // illustrative field — part of the contract example
    track_id: u64,
    bbox: (f32, f32, f32, f32),    // (x, y, w, h)
    #[allow(dead_code)] // illustrative field — part of the contract example
    confidence: f32,                // detector confidence for this detection
    aspect: f32,                    // w/h
    #[allow(dead_code)] // illustrative field — part of the contract example
    vert_ext: f32,                  // vertical extent h/diag
    torso_angle: Option<f32>,       // degrees from vertical
    motion_state: MotionState,      // Static/Slow/Moving/Fast
    #[allow(dead_code)] // illustrative field — part of the contract example
    motion_energy: f32,             // normalised displacement
    #[allow(dead_code)] // illustrative field — part of the contract example
    keypoints: Vec<Keypoint>,       // COCO-17
    #[allow(dead_code)] // illustrative field — part of the contract example
    contour: Vec<(f32, f32)>,       // simplified polygon
    #[allow(dead_code)] // illustrative field — part of the contract example
    centroid: (f32, f32),
    confirmed: bool,                // M-de-N confirmed
}

impl VisionTrack {
    fn new(id: u64, class: &'static str, config: KalmanConfig) -> Self {
        Self {
            id, class,
            kalman: BboxKalman::new(config, 0.0, 0.0, 0.0, 0.0),
            confirm: ConfirmCounter::new(5, 3, 2),
            gate: ConfidenceGate::new(0.3),
            motion: MotionEnergy::new(0.3),
            gauge: MotionGauge::new(0.1, 0.5, 2.0),
            contour_smoothed: Vec::new(),
            age_frames: 0,
        }
    }

    /// Process one detector output into a VisionFrame.
    ///
    /// This is the per-frame loop body that mana-vision runs.
    #[allow(clippy::too_many_arguments)] // illustrative detector-output signature
    fn process_frame(&mut self, x: f32, y: f32, w: f32, h: f32,
                     conf: f32, dt: f32,
                     kps: &[Keypoint]) -> Option<VisionFrame>
    {
        self.age_frames = self.age_frames.saturating_add(1);

        // 1. Confidence gate — drop garbage before Kalman
        if self.gate.filter(1.0, conf).is_none() {
            self.confirm.observe(false);
            return None;
        }

        // 2. First frame → seed Kalman. Subsequent → predict + match.
        if self.age_frames == 1 {
            self.kalman = BboxKalman::new(tracking_config(), x, y, w, h);
            self.confirm.observe(true);
        } else {
            self.kalman.predict(dt);
            let (bx, by, bw, bh) = self.kalman.bbox();

            let iou = bbox_iou(bx, by, bw, bh, x, y, w, h);
            let diag = libm::sqrtf(bw * bw + bh * bh);
            let dist = centroid_distance(
                bx + bw / 2.0, by + bh / 2.0,
                x + w / 2.0, y + h / 2.0,
            ) / diag.max(1.0);

            let matched = iou > 0.2 || dist < 1.5;

            if matched {
                self.kalman.update(x, y, w, h);
                self.confirm.observe(true);
            } else {
                self.kalman.coast(dt);
                self.confirm.observe(false);
                return None;
            }
        }

        // 3. Posture + motion (derived from current Kalman state)
        let (bx, by, bw, bh) = self.kalman.bbox();
        let diag = libm::sqrtf(bw * bw + bh * bh);
        let ar = aspect_ratio(bw, bh);
        let ve = vertical_extent(bw, bh);
        let (cx, cy) = (bx + bw / 2.0, by + bh / 2.0);

        // 4. Torso angle (if keypoints available)
        let torso = if kps.len() >= 13 {
            torso_angle_deg(kps[5], kps[6], kps[11], kps[12])
        } else {
            None
        };

        // 5. Motion energy + gauge
        self.motion.set_centroid(cx, cy);
        let energy = self.motion.observe((cx, cy), diag, dt);

        let motion_state = self.gauge.classify_2d(
            self.kalman.vx(), self.kalman.vy(),
            diag,
        );

        // 6. Contour (simplified — not simulated here)
        let contour = &self.contour_smoothed;

        Some(VisionFrame {
            track_id: self.id,
            bbox: (bx, by, bw, bh),
            confidence: conf,
            aspect: ar,
            vert_ext: ve,
            torso_angle: torso,
            motion_state,
            motion_energy: energy,
            keypoints: kps.to_vec(),
            contour: contour.clone(),
            centroid: (cx, cy),
            confirmed: self.confirm.is_confirmed(),
        })
    }
}

// ── Brain side: consuming vision frames ──────────────────────────

/// What the brain's FSM sees in `feed()`.
///
/// The engine ingests `PersonPerception` → writes `SceneState.person_bboxes`,
/// `person_count()`, and passes `PerceptionResult` to the FSM.
///
/// This example simulates a simplified PresenceFsm that composes
/// vision predicates with Ton for clinical decisions.
struct PresenceDecision {
    enter_timer: Ton,
    leave_timer: Ton,
    fallen_timer: Ton,
    bed_dwell_timer: Ton,
}

impl PresenceDecision {
    fn new() -> Self {
        Self {
            enter_timer: Ton::new(Duration::from_millis(400)),
            leave_timer: Ton::new(Duration::from_millis(600)),
            fallen_timer: Ton::new(Duration::from_secs(3)),
            bed_dwell_timer: Ton::new(Duration::from_secs(5)),
        }
    }

    /// Called by the FSM's `feed()` each superloop tick.
    ///
    /// Receives the FRAME from vision (via SceneState).
    /// Returns clinical events (simplified — just strings here).
    fn feed(&mut self, frame: Option<&VisionFrame>,
            bed_zone: &[(f32, f32)], dt: Duration) -> Vec<&'static str>
    {
        let mut events = Vec::new();

        let (has_person, horizontal, in_bed) = if let Some(f) = frame {
            let bx = f.bbox.0;
            let by = f.bbox.1;
            let bw = f.bbox.2;
            let bh = f.bbox.3;

            let in_bed = if f.confirmed {
                let overlap = bbox_zone_overlap(bx, by, bw, bh, bed_zone);
                overlap > 0.5 // >50% of bbox inside bed zone
            } else {
                false
            };

            (true, f.aspect > 1.5, in_bed)
        } else {
            (false, false, false)
        };

        // Temporal hysteresis on presence (wall-clock, not frame count)
        self.enter_timer.check(has_person, dt);
        self.leave_timer.check(!has_person, dt);

        // Fall decision: aspect_ratio > 1.5 sustained 3s
        // This is the clinical threshold — 1.5 is policy, not mechanism
        self.fallen_timer.check(horizontal, dt);

        // Bed dwell: in bed zone for 5s
        self.bed_dwell_timer.check(in_bed, dt);

        if self.enter_timer.q() {
            events.push("person_entered");
        }
        if self.leave_timer.q() {
            events.push("scene_clear");
        }
        if self.fallen_timer.q() {
            events.push("potential_fall_alert");
        }
        if self.bed_dwell_timer.q() {
            events.push("person_in_bed");
        }

        events
    }
}

// ── Simulation ──────────────────────────────────────────────────

fn tracking_config() -> KalmanConfig {
    KalmanConfig::new(100.0, 500.0, 0.5, 2.0)
}

fn main() {
    let bed_zone = vec![
        (50.0, 100.0), (250.0, 100.0), (250.0, 250.0), (50.0, 250.0),
    ];

    let mut track = VisionTrack::new(1, "person", tracking_config());
    let mut brain = PresenceDecision::new();

    // Simulate 4 frames at 1 fps (dt=1.0s)
    // Frame 1: person enters, walking, upright
    // Frame 2-4: person lays down in bed
    let keypoints = vec![
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 }, // 0: nose
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 130.0, y: 100.0, conf: 1.0 },  // 5: L shoulder
        Keypoint { x: 150.0, y: 100.0, conf: 1.0 },  // 6: R shoulder
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 },
        Keypoint { x: 125.0, y: 180.0, conf: 1.0 },  // 11: L hip
        Keypoint { x: 155.0, y: 180.0, conf: 1.0 },  // 12: R hip
    ];

    let dt = Duration::from_secs(1);
    let frames = [
        (120.0, 150.0, 60.0, 150.0, 0.85, &keypoints),  // standing, outside bed
        (100.0, 140.0, 160.0, 60.0, 0.78, &keypoints),   // lying down, entering bed zone
        (90.0, 130.0, 170.0, 55.0, 0.82, &keypoints),   // lying, fully in bed
        (90.0, 130.0, 170.0, 55.0, 0.90, &keypoints),   // lying, fully in bed
    ];

    for (i, &(x, y, w, h, conf, kps)) in frames.iter().enumerate() {
        println!("── Frame {i} ──");
        let frame = track.process_frame(x, y, w, h, conf, dt.as_secs_f32(), kps);

        if let Some(ref f) = frame {
            println!("  Vision: aspect={:.2} torso={:?} motion={:?} conf={}",
                f.aspect, f.torso_angle, f.motion_state, f.confirmed);
        } else {
            println!("  Vision: no detection (gated or unmatched)");
        }

        let events = brain.feed(frame.as_ref(), &bed_zone, dt);
        for ev in &events {
            println!("  Brain event: {ev}");
        }
    }
}

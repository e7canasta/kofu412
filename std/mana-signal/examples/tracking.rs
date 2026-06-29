//! # Tracking pipeline — specification for mana-vision
//!
//! This example shows the complete per-entity tracking loop that
//! `mana-vision` should implement. It is a living API specification:
//! every type and method used here is the contract.
//!
//! Run with: `cargo run --example tracking`

use mana_signal::{bbox_iou, BboxKalman, ConfirmCounter, ConfidenceGate, KalmanConfig, MotionGauge};

fn main() {
    // ── Configuration (per entity class) ─────────────────────────
    //
    // These thresholds come from the vision config, not from mana-signal.
    // mana-signal provides the mechanism; you provide the numbers.

    let confidence_floor = 0.3;    // drop detections below this confidence
    let iou_match_threshold = 0.2;  // IoU > this → same entity
    let dist_match_threshold = 1.5; // fallback: centroid dist / bbox_diag < this

    let config = KalmanConfig::new(100.0, 500.0, 0.5, 2.0);

    // ── Per-entity state ─────────────────────────────────────────
    //
    // Each tracked entity (person, chair, etc.) carries this state.
    // In mana-vision this lives in a HashMap<track_id, Track>.

    struct Track {
        id: u64,
        kalman: BboxKalman,
        confirm: ConfirmCounter,
        gauge: MotionGauge,
        gate: ConfidenceGate,
        age: u32,
    }

    // ── Birth: create a track from a new detection ───────────────
    //
    // Called when IoU + distance matching finds no existing track.

    let mut track = Track {
        id: 1,
        kalman: BboxKalman::new(config, 100.0, 200.0, 50.0, 80.0),
        confirm: ConfirmCounter::new(5, 3, 2),    // window=5, min_present=3, max_misses=2
        gauge: MotionGauge::new(0.1, 0.5, 2.0),   // thresholds in body-lengths/s
        gate: ConfidenceGate::new(confidence_floor),
        age: 0,
    };

    // ── Per-frame loop ──────────────────────────────────────────
    //
    // For each incoming frame with dt seconds since last frame:

    let dt = 0.5; // seconds (2 fps)
    let detections: [(f32, f32, f32, f32, f32); 2] = [
        // (x, y, w, h, confidence)
        (110.0, 210.0, 52.0, 82.0, 0.85),
        (500.0, 100.0, 40.0, 60.0, 0.92),
    ];

    for &(dx, dy, dw, dh, conf) in &detections {
        // ── Step 1: Confidence gate (stateless, per-detection) ───
        // Drop before Kalman — don't feed garbage to the filter.
        let Some(_) = track.gate.filter(1.0, conf) else {
            // Detection below floor — treat as "not seen this frame"
            track.kalman.coast(dt);
            track.confirm.observe(false);
            continue;
        };

        // ── Step 2: Predict forward ──────────────────────────────
        // Move the Kalman state from t-1 to t using the motion model.
        track.kalman.predict(dt);
        let (px, py, pw, ph) = track.kalman.bbox();

        // ── Step 3: Associate ────────────────────────────────────
        // Try IoU first (fast, works when overlap > 0).
        // At 1–2 fps IoU is often 0 for a walking person →
        // fall back to centroid distance normalized by bbox.
        let iou = bbox_iou(px, py, pw, ph, dx, dy, dw, dh);

        let matched = if iou > iou_match_threshold {
            true
        } else {
            // Fallback: distance between centroids / predicted bbox diagonal
            let pdiag = libm::sqrtf(pw * pw + ph * ph);
            let cx = px + pw / 2.0;
            let cy = py + ph / 2.0;
            let mx = dx + dw / 2.0;
            let my = dy + dh / 2.0;
            let dist = libm::sqrtf((cx - mx) * (cx - mx) + (cy - my) * (cy - my));
            dist / pdiag.max(1.0) < dist_match_threshold
        };

        if matched {
            // ── Step 4: Update with measurement ──────────────────
            track.kalman.update(dx, dy, dw, dh);

            // ── Step 5: Motion classification ────────────────────
            let (vx, vy) = (
                track.kalman.x() - px,  // delta since predict (approximate velocity)
                track.kalman.y() - py,
            );
            let diag = libm::sqrtf(pw * pw + ph * ph);
            let _motion = track.gauge.classify_2d(vx, vy, diag);
            // motion can gate downstream smoothing decisions

            // ── Step 6: Persistence ──────────────────────────────
            track.confirm.observe(true);
        } else {
            // No match — coast on the motion model
            track.kalman.coast(dt);
            track.confirm.observe(false);
        }

        track.age = track.age.saturating_add(1);
    }

    // ── Death: remove if unconfirmed for too long ────────────────
    if !track.confirm.is_confirmed() {
        println!("Track {} died: unconfirmed", track.id);
    } else {
        println!("Track {} alive at bbox {:?}", track.id, track.kalman.bbox());
    }
}

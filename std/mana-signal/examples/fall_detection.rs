//! # Fall-detection geometry — specification for mana-vision
//!
//! Shows how to use posture primitives (aspect_ratio, vertical_extent,
//! torso_angle_deg) and how the brain composes them with Ton timers
//! for clinical fall detection.
//!
//! Run with: `cargo run --example fall_detection`

use mana_signal::{
    aspect_ratio, torso_angle_deg, vertical_extent,
    oks::Keypoint,
    Ton,
};
use std::time::Duration;

fn main() {
    // ── Detection 1: Person standing (upright) ───────────────────
    //
    // The detector reports: bbox + COCO-17 keypoints.
    //
    // Posture primitives are STATELESS geometry — they answer
    // "what does this frame look like?" not "is the person falling?".
    // The brain composes them with Ton for the clinical decision.

    let w = 60.0;
    let h = 180.0; // portrait bbox: taller than wide

    let ar = aspect_ratio(w, h);
    let ve = vertical_extent(w, h);
    // Standing: ar ≈ 0.33, ve ≈ 0.95
    println!("Standing: aspect={ar:.2} vertical_extent={ve:.2}");

    // Torso angle from keypoints (COCO indices 5,6,11,12)
    let shoulders_l = Keypoint { x: 120.0, y: 80.0, conf: 1.0 };
    let shoulders_r = Keypoint { x: 140.0, y: 80.0, conf: 1.0 };
    let hips_l = Keypoint { x: 115.0, y: 180.0, conf: 1.0 };
    let hips_r = Keypoint { x: 145.0, y: 180.0, conf: 1.0 };

    if let Some(angle) = torso_angle_deg(shoulders_l, shoulders_r, hips_l, hips_r) {
        println!("Torso angle: {angle:.1}°"); // ≈ 0° = upright
    }

    // ── Detection 2: Person lying down ───────────────────────────
    //
    // After a fall: bbox becomes landscape, torso near horizontal.

    let w = 200.0;
    let h = 60.0; // landscape bbox: wider than tall

    let ar = aspect_ratio(w, h);
    let ve = vertical_extent(w, h);
    // Fallen: ar ≈ 3.3, ve ≈ 0.29
    println!("Fallen: aspect={ar:.2} vertical_extent={ve:.2}");

    // ── Brain side: composing predicates with Ton ────────────────
    //
    // The FSM's feed() receives these geometric predicates from vision.
    // It does NOT compute angles — it receives them and decides.

    // Simulate 3 seconds of "person is horizontal" observations
    let mut fallen_timer = Ton::new(Duration::from_secs(3));
    let observations = [
        (true, Duration::from_millis(500)),
        (true, Duration::from_millis(500)),
        (true, Duration::from_millis(500)),
        (true, Duration::from_millis(500)),
        (true, Duration::from_millis(500)),
        (true, Duration::from_millis(500)),
    ];

    for &(horizontal, dt) in &observations {
        fallen_timer.check(horizontal, dt);
    }

    if fallen_timer.q() {
        // "Person has been horizontal for ≥3 seconds"
        // The brain emits: SceneEvent::Alert { code: "potential_fall", ... }
        println!("ALERT: person horizontal for 3+ seconds");
    } else {
        println!("No alert: timer not reached");
    }

    // ── Vision's responsibility ──────────────────────────────────
    //
    // Vision provides the PREDICATES (aspect_ratio, torso_angle).
    // The brain provides the DECISION (Ton + clinical threshold).
    // Double-axis discipline: vision smooths geometry; brain smooths decision.
    // Never the same axis twice.
    println!("\n--- Contract ---");
    println!("Vision:  aspect_ratio(), torso_angle_deg(), vertical_extent()");
    println!("           → per-frame, stateless, geometry");
    println!("Brain:   Ton.check(horizontal, dt)");
    println!("           → stateful, wall-clock, clinical threshold");
}

//! # Signal filtering pipeline — specification for both loops
//!
//! Shows EMA with variable-rate correction (`alpha_for_rate`),
//! confidence-adaptive smoothing, and spike rejection.
//! These compose before the tracking Kalman or inside a FSM feed().
//!
//! Run with: `cargo run --example filtering`

use mana_signal::{
    alpha_for_rate, median3, ConfidenceAdaptiveEma, Ema, MotionEnergy,
};

fn main() {
    // ── EMA with irregular frame timing ──────────────────────────
    //
    // At 1–2 fps, inference time varies by 100–300 ms per frame.
    // A fixed-alpha EMA drifts — the effective smoothing changes
    // depending on how long ago the last frame was.
    //
    // Solution: recompute alpha from the time constant τ each update.

    let tau = 0.5; // time constant = 500 ms
    let mut ema = Ema::new(0.3); // default alpha, will be overridden

    // Frame arrives at t=0
    ema.update(100.0); // first call seeds

    // Frame arrives at t=200ms
    let dt = 0.2;
    ema.set_alpha(alpha_for_rate(tau, dt));
    let val = ema.update(150.0);
    println!("EMA at t=200ms: {val:.1}");

    // Frame arrives at t=1200ms (gap!)
    let dt = 1.0;
    ema.set_alpha(alpha_for_rate(tau, dt));
    let val = ema.update(200.0);
    // alpha ≈ 0.86 → trusts measurement more (long gap = stale prior)
    println!("EMA at t=1200ms: {val:.1}");

    // ── Confidence-adaptive smoothing ────────────────────────────
    //
    // High confidence → trust the detector → high alpha (track tightly).
    // Low confidence → distrust → low alpha (smooth heavily).
    //
    // Use this for per-entity bbox coords, keypoint positions, contours.

    let mut coord_x = ConfidenceAdaptiveEma::new(
        0.1, // min_alpha: at confidence=0, smooth heavily
        0.6, // max_alpha: at confidence=1, track tightly
    );

    // First detection seeds the filter
    coord_x.update(100.0, 0.92);

    // Next frame: low-confidence detection → heavy smoothing
    let smoothed = coord_x.update(130.0, 0.35);
    println!("Low-conf smoothed x: {smoothed:.1}"); // leans on prior

    // Next frame: high-confidence detection → tight tracking
    let smoothed = coord_x.update(135.0, 0.88);
    println!("High-conf smoothed x: {smoothed:.1}"); // follows closely

    // ── Spike rejection at 1–2 fps ───────────────────────────────
    //
    // A single bad detection at 1 fps is an entire second of wrong data.
    // median3() rejects solitary spikes before they feed the filter.

    let prev1 = 100.0; // t-1 measurement
    let prev2 = 98.0;  // t-2 measurement
    let current = 900.0; // spike (occlusion, reflection)

    let filtered = median3(current, prev1, prev2);
    // median of {100, 98, 900} = 100 → spike dropped
    println!("Spike filtered: {filtered:.1}");

    // ── Motion energy ────────────────────────────────────────────
    //
    // Scale-invariant motion energy: displacement / (bbox_diag · dt).
    // Smoothed with EMA. Used by the brain to gate "immobility" predicates.

    let mut me = MotionEnergy::new(0.3); // alpha = 0.3
    me.set_centroid(200.0, 300.0);

    // Observe centroid movement
    let energy = me.observe((210.0, 305.0), 100.0, 0.5);
    println!("Motion energy: {energy:.3}"); // body-lengths/s
}

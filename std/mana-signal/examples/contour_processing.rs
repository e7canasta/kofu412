//! # Contour processing — specification for mana-vision
//!
//! Shows contour simplification (Douglas-Peucker), centroid
//! computation for alignment, and per-vertex smoothing.
//!
//! Run with: `cargo run --example contour_processing`

use mana_signal::{
    simplify_polyline, polygon_area, polygon_centroid,
    ConfidenceAdaptiveEma,
};

fn main() {
    // ── Raw contour from segmentation model ──────────────────────
    //
    // A segmentation mask → findContours → raw polyline with ~300 vertices.
    // This is noisy, frame-to-frame, and too heavy to transmit.

    #[rustfmt::skip]
    let raw_contour: Vec<(f32, f32)> = vec![
        // ... 300 points tracing the person's outline ...
        // Simplified for this example:
        (100.0, 150.0), (105.0, 148.0), (108.0, 147.0), (112.0, 146.0),
        (115.0, 146.0), (120.0, 147.0), (125.0, 150.0), (128.0, 155.0),
        (130.0, 160.0), (128.0, 165.0), (125.0, 168.0), (120.0, 170.0),
        (115.0, 169.0), (110.0, 167.0), (105.0, 164.0), (100.0, 160.0),
    ];

    // ── Step 1: Simplify (Douglas-Peucker, stateless per frame) ──
    //
    // ε = 2.0 px for person (moderate detail preservation).
    // ε = 5.0 px for bed/chair (aggressive, keep only major shape).

    let simplified = simplify_polyline(&raw_contour, 2.0);
    println!("Raw: {} vertices → Simplified: {} vertices",
        raw_contour.len(), simplified.len());

    // ── Step 2: Centroid for frame-to-frame alignment ────────────

    let (cx, cy) = polygon_centroid(&simplified);
    println!("Centroid: ({cx:.1}, {cy:.1})");

    // ── Step 3: Per-vertex smoothing with confidence gating ──────
    //
    // Each vertex (x, y) is smoothed independently with
    // ConfidenceAdaptiveEma. High-confidence detections track
    // tightly; low-confidence ones lean on the prior shape.
    //
    // In practice, mana-vision maintains one EMA per vertex
    // in its per-track state.

    let detection_confidence = 0.85;
    let mut vertex_x = ConfidenceAdaptiveEma::new(0.1, 0.6);
    let mut vertex_y = ConfidenceAdaptiveEma::new(0.1, 0.6);

    // Seed with first frame's vertices
    vertex_x.update(simplified[0].0, detection_confidence);
    vertex_y.update(simplified[0].1, detection_confidence);

    // Next frame: update with new vertex position + confidence
    let new_x = vertex_x.update(102.0, detection_confidence);
    let new_y = vertex_y.update(152.0, detection_confidence);
    println!("Smoothed vertex: ({new_x:.1}, {new_y:.1})");

    // ── Step 4: Shape change detection ───────────────────────────
    //
    // Compare polygon areas between frames to detect significant
    // shape changes (resets the smoother if > 10%).

    let prev_area = polygon_area(&simplified);
    let current_area = polygon_area(&[(100.0, 150.0), (200.0, 150.0), (200.0, 200.0), (100.0, 200.0)]);
    let change = (current_area - prev_area).abs() / prev_area.max(1.0);
    println!("Area change: {:.1}%", change * 100.0);

    if change > 0.1 {
        println!("Significant shape change — reset contour track");
        vertex_x.reset(0.0);
        vertex_y.reset(0.0);
    }
}

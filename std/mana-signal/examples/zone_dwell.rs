//! # Zone-dwell detection — specification for both loops
//!
//! Shows point-in-polygon for clinical zones (bed, door, chair)
//! and bounding-box zone overlap for "is the entity in the zone?".
//!
//! Run with: `cargo run --example zone_dwell`

use mana_signal::{
    point_in_polygon, bbox_zone_overlap, centroid_distance,
    polygon_area, Ton,
};
use std::time::Duration;

fn main() {
    // ── Zone definitions (policy: comes from room config) ─────────
    //
    // Defined in pixel coordinates, loaded from room calibration.
    // These are the four corners of the bed zone.

    let bed_zone: [(f32, f32); 4] = [
        (50.0, 100.0),   // top-left
        (250.0, 100.0),  // top-right
        (250.0, 250.0),  // bottom-right
        (50.0, 250.0),   // bottom-left
    ];

    // ── Vision side: is the entity in the zone? ──────────────────

    let centroid = (150.0, 180.0); // person's centroid (from bbox)
    let inside = point_in_polygon(centroid.0, centroid.1, &bed_zone);

    // Bbox of the person: (x, y, w, h)
    let overlap = bbox_zone_overlap(130.0, 150.0, 40.0, 100.0, &bed_zone);
    println!("Centroid in bed zone: {inside}");
    println!("Bbox overlap fraction: {overlap:.2}"); // 1.0 = fully inside

    // ── Distance to zone center ──────────────────────────────────

    let zone_center = (150.0, 175.0); // precomputed from bed_zone
    let dist = centroid_distance(
        centroid.0, centroid.1,
        zone_center.0, zone_center.1,
    );
    println!("Distance to bed center: {dist:.1} px");

    // ── Zone area (for change detection) ─────────────────────────

    let area = polygon_area(&bed_zone);
    println!("Bed zone area: {area:.0} px²");

    // ── Brain side: dwell-in-zone with Ton ───────────────────────

    let mut bed_dwell = Ton::new(Duration::from_secs(5));

    // Simulate 6 seconds of "centroid inside bed zone"
    for _ in 0..12 {
        let inside = point_in_polygon(150.0, 180.0, &bed_zone);
        bed_dwell.check(inside, Duration::from_millis(500));
    }

    if bed_dwell.q() {
        println!("PERSON IN BED (confirmed for 5+ seconds)");
    }
}

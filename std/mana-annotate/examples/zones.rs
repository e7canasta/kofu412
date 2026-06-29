//! Capability: zone & line facilitators (decoupled from pipeline logic).
//!
//! The counting logic lives in `mana-scene` (`PolygonZone`, `LineZone`); these
//! annotators only *draw* its output. Here we fake the counts to show the
//! visualization a contributor would wire up:
//!   pipeline computes counts -> annotator draws geometry + counts.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example zones -- [out_dir]
//! ```

use image::{Rgb, RgbImage};
use mana_annotate::{
    Annotator, BoxAnnotator, Detections, DotAnnotator, LineZoneAnnotator, Position,
    PolygonZoneAnnotator,
};

mod common;

fn main() {
    let out_dir = common::out_dir();

    let mut scene = RgbImage::from_pixel(480, 320, Rgb([22, 24, 30]));

    // A few detections (as a real pipeline would produce).
    let boxes = [
        (0.35, 0.55, 0.12, 0.22, 0.95, 0u16), // inside the zone
        (0.50, 0.50, 0.12, 0.22, 0.90, 0u16), // inside the zone
        (0.82, 0.30, 0.12, 0.22, 0.88, 2u16), // outside
    ];
    let det = Detections::new(&boxes);

    // 1. Polygon zone with translucent fill + occupancy count (2 inside).
    let zone = [[0.20, 0.30], [0.65, 0.25], [0.70, 0.85], [0.25, 0.90]];
    PolygonZoneAnnotator::new(Rgb([0, 200, 255]))
        .with_fill_opacity(0.18)
        .with_thickness(3)
        .annotate(&mut scene, &zone, Some(2));

    // 2. A directed counting line with running in/out totals.
    LineZoneAnnotator::new(Rgb([255, 190, 0]))
        .with_thickness(3)
        .annotate(&mut scene, (0.10, 0.18), (0.95, 0.42), 12, 5);

    // 3. The detections themselves on top.
    BoxAnnotator::new().with_thickness(2).annotate(&mut scene, &det);
    DotAnnotator::new()
        .with_position(Position::BottomCenter)
        .with_radius(4)
        .annotate(&mut scene, &det);

    common::save(&image::DynamicImage::ImageRgb8(scene), &out_dir, "zones.png");
}

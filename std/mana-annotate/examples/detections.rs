//! Capability: object-detection overlay (`annotate_detections`).
//!
//! Shows the high-level detection policy: class-colored boxes with labels,
//! with text scale and line thickness chosen automatically from the frame
//! resolution. Tweak `detections` / `class_names` to experiment.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example detections -- [out_dir]
//! ```

use std::collections::HashMap;

use image::{DynamicImage, Rgb, RgbImage};

mod common;

fn main() {
    let out_dir = common::out_dir();

    // A 640x480 dark frame stands in for a decoded camera frame.
    let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(640, 480, Rgb([30, 30, 30])));

    // (cx, cy, w, h, confidence, class_id), all normalized 0..1 — exactly the
    // tuple layout that flows from the detector ABI (zero-copy).
    let detections = [
        (0.30, 0.50, 0.20, 0.45, 0.92, 0u16),
        (0.70, 0.45, 0.25, 0.50, 0.81, 1u16),
        (0.50, 0.20, 0.10, 0.12, 0.55, 2u16),
    ];

    let class_names = HashMap::from([
        (0u16, "person".to_string()),
        (1u16, "bed".to_string()),
        (2u16, "pillow".to_string()),
    ]);

    let annotated = mana_annotate::annotate_detections(&frame, &detections, &class_names);
    common::save(&annotated, &out_dir, "detections.png");
}

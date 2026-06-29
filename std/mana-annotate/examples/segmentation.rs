//! Capability: instance segmentation (`annotate_segments`, `mask_to_polygons`).
//!
//! Demonstrates the full segmentation flow a contributor would touch:
//! 1. build a probability mask,
//! 2. polygonize it with `mask_to_polygons` (contour + RDP simplification),
//! 3. overlay it with `annotate_segments` (+ `SegmentOverlay`),
//! 4. draw detection boxes on top (typical real pipeline order).
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example segmentation -- [out_dir]
//! ```

use std::collections::HashMap;

use image::{DynamicImage, Rgb, RgbImage};
use mana_annotate::SegmentOverlay;

mod common;

/// Build a filled-disk probability mask (1.0 inside, 0.0 outside).
fn disk_mask(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
    let mut mask = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            if dx * dx + dy * dy <= r * r {
                mask[y * w + x] = 1.0;
            }
        }
    }
    mask
}

fn main() {
    let out_dir = common::out_dir();

    let (mw, mh) = (160usize, 160usize);
    let mask = disk_mask(mw, mh, 80.0, 80.0, 50.0);

    // Polygonize: threshold 0.5, simplify away 50% of the contour points.
    let polygons = mana_annotate::mask_to_polygons(&mask, mw, mh, 0.5, 0.5, Some(0.0001), None);
    println!(
        "mask_to_polygons -> {} polygon(s), first has {} vertices",
        polygons.len(),
        polygons.first().map(|p| p.len()).unwrap_or(0)
    );

    // The frame the overlay is composited onto.
    let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(160, 160, Rgb([40, 40, 40])));

    // One detection box matching the disk, then the segment overlay for it.
    let detections = [(0.5, 0.5, 0.65, 0.65, 0.97, 0u16)];
    let segments = [SegmentOverlay {
        class_id: 0,
        mask_w: mw as u16,
        mask_h: mh as u16,
        polygons: &polygons,
    }];

    // Overlay masks first, then draw boxes on top (reference pipeline order).
    let with_masks = mana_annotate::annotate_segments(&frame, &detections, &segments);
    let class_names = HashMap::from([(0u16, "person".to_string())]);
    let final_img = mana_annotate::annotate_detections(&with_masks, &detections, &class_names);

    common::save(&final_img, &out_dir, "segmentation.png");
}

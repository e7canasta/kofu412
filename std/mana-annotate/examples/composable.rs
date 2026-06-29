//! Capability: composable annotators (supervision-style chaining).
//!
//! Shows the second annotation style of the crate: small configurable
//! annotators with a uniform `annotate(scene, ..)` that writes in place and
//! chains. A contributor improving a single visualization (e.g. adding a new
//! box style) only needs to implement one `Annotator`.
//!
//! 1. Box + Label over a shared scene (chained, in place).
//! 2. Mask + OrientedBox driven by `Detections::with_segments`.
//! 3. Edge + Vertex over a keypoint skeleton.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example composable -- [out_dir]
//! ```

use std::collections::HashMap;

use image::{Rgb, RgbImage};
use mana_annotate::{
    Annotator, BoxAnnotator, ColorLookup, Detections, EdgeAnnotator, KeyPointAnnotator, KeyPoints,
    LabelAnnotator, MaskAnnotator, OrientedBoxAnnotator, Position, SegmentOverlay, VertexAnnotator,
};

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

    // --- 1. Box + Label, chained in place over one scene. ---
    let mut scene = RgbImage::from_pixel(384, 256, Rgb([28, 28, 32]));
    let boxes = [
        (0.30, 0.45, 0.30, 0.55, 0.94, 0u16),
        (0.70, 0.55, 0.34, 0.40, 0.81, 2u16),
    ];
    let class_names = HashMap::from([(0u16, "person".to_string()), (2u16, "car".to_string())]);
    let det = Detections::new(&boxes);

    BoxAnnotator::new().annotate(&mut scene, &det);
    LabelAnnotator::new()
        .with_position(Position::TopLeft)
        .with_class_names(class_names)
        .annotate(&mut scene, &det);
    common::save(
        &image::DynamicImage::ImageRgb8(scene),
        &out_dir,
        "composable_box_label.png",
    );

    // --- 2. Mask + OrientedBox from attached segments. ---
    let (mw, mh) = (160usize, 160usize);
    let mask = disk_mask(mw, mh, 80.0, 70.0, 48.0);
    let polygons = mana_annotate::mask_to_polygons(&mask, mw, mh, 0.5, 0.4, Some(0.0001), None);
    let segments = [SegmentOverlay {
        class_id: 1,
        mask_w: mw as u16,
        mask_h: mh as u16,
        polygons: &polygons,
    }];
    let seg_boxes = [(0.5, 0.45, 0.6, 0.6, 0.9, 1u16)];
    let seg_det = Detections::new(&seg_boxes).with_segments(&segments);

    let mut seg_scene = RgbImage::from_pixel(320, 320, Rgb([40, 40, 40]));
    MaskAnnotator::new()
        .with_opacity(0.45)
        .annotate(&mut seg_scene, &seg_det);
    OrientedBoxAnnotator::new()
        .with_color_lookup(ColorLookup::Class)
        .annotate(&mut seg_scene, &seg_det);
    common::save(
        &image::DynamicImage::ImageRgb8(seg_scene),
        &out_dir,
        "composable_mask_obb.png",
    );

    // --- 3. Edge + Vertex over a keypoint skeleton. ---
    // Minimal upper-body COCO subset: nose, shoulders, elbows, wrists.
    let kps = [
        [0.50, 0.20, 0.99], // 0 nose
        [0.00, 0.00, 0.0],  // 1 eye (unused)
        [0.00, 0.00, 0.0],  // 2 eye
        [0.00, 0.00, 0.0],  // 3 ear
        [0.00, 0.00, 0.0],  // 4 ear
        [0.38, 0.38, 0.97], // 5 l-shoulder
        [0.62, 0.38, 0.97], // 6 r-shoulder
        [0.30, 0.60, 0.93], // 7 l-elbow
        [0.70, 0.60, 0.93], // 8 r-elbow
        [0.26, 0.82, 0.90], // 9 l-wrist
        [0.74, 0.82, 0.90], // 10 r-wrist
    ];
    let kp = KeyPoints::new(&kps).with_min_conf(0.3);

    let mut pose_scene = RgbImage::from_pixel(256, 320, Rgb([24, 24, 28]));
    EdgeAnnotator::new(Rgb([0, 220, 120])).annotate(&mut pose_scene, &kp);
    VertexAnnotator::new(Rgb([255, 80, 80]), 4).annotate(&mut pose_scene, &kp);
    common::save(
        &image::DynamicImage::ImageRgb8(pose_scene),
        &out_dir,
        "composable_pose.png",
    );
}

//! Capability: pose and posture overlays.
//!
//! Covers the whole pose policy surface:
//! - `annotate_poses` (COCO skeleton + keypoints)
//! - `annotate_poses_with_skeleton` (custom edge list)
//! - `annotate_vertex_labels` (per-keypoint text)
//! - `draw_posture_triangles` (clinical thorax/pelvis triangles)
//!
//! Keypoints are `[x, y, confidence]` in normalized 0..1 coordinates.
//! A contributor improving skeleton rendering can edit `POSE` or the skeleton
//! and immediately see the effect.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example poses -- [out_dir]
//! ```

use image::{Rgb, RgbImage};
use mana_annotate::annotator::COCO_SKELETON;

mod common;

/// A standing person, 17 COCO keypoints (see module docs for the index map).
const POSE: [[f32; 3]; 17] = [
    [0.50, 0.12, 0.95], // 0  nose
    [0.47, 0.10, 0.90], // 1  left_eye
    [0.53, 0.10, 0.90], // 2  right_eye
    [0.44, 0.11, 0.85], // 3  left_ear
    [0.56, 0.11, 0.85], // 4  right_ear
    [0.42, 0.25, 0.92], // 5  left_shoulder
    [0.58, 0.25, 0.92], // 6  right_shoulder
    [0.38, 0.40, 0.88], // 7  left_elbow
    [0.62, 0.40, 0.88], // 8  right_elbow
    [0.35, 0.55, 0.80], // 9  left_wrist
    [0.65, 0.55, 0.80], // 10 right_wrist
    [0.45, 0.55, 0.90], // 11 left_hip
    [0.55, 0.55, 0.90], // 12 right_hip
    [0.44, 0.75, 0.85], // 13 left_knee
    [0.56, 0.75, 0.85], // 14 right_knee
    [0.43, 0.92, 0.80], // 15 left_ankle
    [0.57, 0.92, 0.80], // 16 right_ankle
];

fn main() {
    let out_dir = common::out_dir();
    let min_conf = 0.3;

    // 1. COCO skeleton + keypoints.
    let mut coco = RgbImage::from_pixel(480, 480, Rgb([20, 20, 28]));
    mana_annotate::annotate_poses(&mut coco, &POSE, min_conf, Rgb([0, 255, 0]));
    common::save(&image::DynamicImage::ImageRgb8(coco), &out_dir, "poses_coco.png");

    // 2. Custom skeleton: only the limbs (drop the face edges) to show how
    //    `annotate_poses_with_skeleton` decouples topology from rendering.
    let limbs: [[usize; 2]; 8] =
        [[5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16]];
    let mut custom = RgbImage::from_pixel(480, 480, Rgb([20, 20, 28]));
    mana_annotate::annotate_poses_with_skeleton(
        &mut custom,
        &POSE,
        &limbs,
        min_conf,
        Rgb([0, 200, 255]),
    );
    common::save(
        &image::DynamicImage::ImageRgb8(custom),
        &out_dir,
        "poses_custom_skeleton.png",
    );

    // 3. Posture triangles (thorax + pelvis) used for clinical orientation.
    let mut posture = RgbImage::from_pixel(480, 480, Rgb([20, 20, 28]));
    mana_annotate::annotate_poses(&mut posture, &POSE, min_conf, Rgb([90, 90, 110]));
    mana_annotate::draw_posture_triangles(&mut posture, &POSE, min_conf, Rgb([255, 120, 0]));
    common::save(
        &image::DynamicImage::ImageRgb8(posture),
        &out_dir,
        "poses_posture.png",
    );

    // 4. Per-keypoint labels (degrades gracefully to no text if no font).
    let labels = [
        "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr",
        "r_wr", "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank",
    ];
    let mut labeled = RgbImage::from_pixel(480, 480, Rgb([20, 20, 28]));
    mana_annotate::annotate_poses(&mut labeled, &POSE, min_conf, Rgb([0, 255, 0]));
    mana_annotate::annotate_vertex_labels(
        &mut labeled,
        &POSE,
        &labels,
        min_conf,
        12.0,
        Rgb([255, 255, 255]),
        Rgb([0, 0, 0]),
        2,
    );
    common::save(
        &image::DynamicImage::ImageRgb8(labeled),
        &out_dir,
        "poses_labeled.png",
    );

    println!("COCO_SKELETON has {} edges", COCO_SKELETON.len());
}

// mana-rfdetr/tests/integration_tests.rs — Pipeline integration tests.
// ======================================================================
// Verifies all three RF-DETR decoders work together on the same frame:
// detect → pose → segment pipeline on 101.jpg.
//
// Run: cargo test -p mana-rfdetr --test integration_tests -- --nocapture

use image::GenericImageView;
use mana_image::preprocess::preprocess_rfdetr;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_rfdetr::detect::RFDetrDetect;
use mana_rfdetr::pose::RFDetrPose;
use mana_rfdetr::segment::RFDetrSegment;
use std::path::Path;

fn model_path(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../models/public")
        .join(name)
        .join(format!("{name}.onnx"))
        .to_string_lossy()
        .to_string()
}

fn roi_geom(frame_w: u32, frame_h: u32, imgsz: u32) -> RoiGeom {
    RoiGeom {
        frame_w,
        frame_h,
        ox: 0,
        oy: 0,
        rw: frame_w,
        rh: frame_h,
        input_w: imgsz,
        input_h: imgsz,
    }
}

fn read_test_image() -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../101.jpg");
    std::fs::read(&path).expect("test image 101.jpg not found")
}

// ── Full pipeline: detect → pose → segment ──────────────────────────

#[test]
#[ignore = "requires all three ONNX models; run with --ignored"]
fn full_pipeline() {
    mana_ort::init("rfdetr-pipeline-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    // ── Detect (rf-detr-medium @ 576) ──────────────────────────
    let geom_det = roi_geom(img_w, img_h, 576);
    let pr_det = preprocess_rfdetr(&img, 576, 576);
    let shape_det = [3usize, 576, 576];

    let mut session_det = OrtSession::load(&model_path("rf-detr-medium")).unwrap();
    let all_det = session_det.run_all(&pr_det.tensor, shape_det).unwrap();
    assert_eq!(all_det.len(), 2);

    let decoder_det = RFDetrDetect::new(0.35).with_imgsz(576);
    let detections = decoder_det.decode(&all_det[0], &all_det[1], &geom_det);

    assert!(!detections.is_empty(), "detect: at least one detection");
    for d in &detections {
        assert!(d.confidence > 0.35);
        assert!((0.0..=1.0).contains(&d.cx) && (0.0..=1.0).contains(&d.cy));
        assert!(d.w > 0.0 && d.w <= 1.0 && d.h > 0.0 && d.h <= 1.0);
    }
    let det_count = detections.len();

    // ── Pose (rf-detr-keypoint-preview @ 576) ──────────────────
    let geom_pose = roi_geom(img_w, img_h, 576);
    let pr_pose = preprocess_rfdetr(&img, 576, 576);
    let shape_pose = [3usize, 576, 576];

    let mut session_pose =
        OrtSession::load(&model_path("rf-detr-keypoint-preview")).unwrap();
    let all_pose = session_pose.run_all(&pr_pose.tensor, shape_pose).unwrap();
    assert_eq!(all_pose.len(), 3);

    let decoder_pose = RFDetrPose::new(17, 0.35)
        .with_kpt_threshold(0.3)
        .with_imgsz(576);
    let poses = decoder_pose.decode(&all_pose[0], &all_pose[1], &all_pose[2], &geom_pose);

    assert!(!poses.is_empty(), "pose: at least one pose");
    for p in &poses {
        assert!(p.confidence > 0.35);
        assert!(p.count > 0);
        let valid = p.keypoints.iter().filter(|k| k.confidence > 0.0).count();
        assert!(valid > 0, "at least one keypoint with confidence");
    }
    let pose_count = poses.len();

    // ── Segment (rf-detr-seg-small @ 384) ──────────────────────
    let geom_seg = roi_geom(img_w, img_h, 384);
    let pr_seg = preprocess_rfdetr(&img, 384, 384);
    let shape_seg = [3usize, 384, 384];

    let mut session_seg = OrtSession::load(&model_path("rf-detr-seg-small")).unwrap();
    let all_seg = session_seg.run_all(&pr_seg.tensor, shape_seg).unwrap();
    assert_eq!(all_seg.len(), 3);

    let decoder_seg = RFDetrSegment::new(0.35).with_imgsz(384);
    let segments = decoder_seg.decode(&all_seg[0], &all_seg[1], &all_seg[2], &geom_seg);

    assert!(!segments.is_empty(), "segment: at least one segment");
    for seg in &segments {
        assert!(seg.confidence > 0.35);
        assert!((0.0..=1.0).contains(&seg.box_x) && (0.0..=1.0).contains(&seg.box_y));
        assert!(seg.box_w > 0.0 && seg.box_w <= 1.0);
        assert!(seg.box_h > 0.0 && seg.box_h <= 1.0);
        assert!(!seg.polygons.is_empty(), "segment: polygons non-empty");
    }
    let seg_count = segments.len();

    // ── Pipeline summary ───────────────────────────────────────
    println!(
        "Pipeline on 101.jpg ({img_w}×{img_h}): detect={det_count} pose={pose_count} segment={seg_count}"
    );

    // Semantic check: if we detect persons, we should also have poses.
    let has_person_det = detections.iter().any(|d| d.class_id == 0);
    if has_person_det {
        assert!(
            pose_count >= 1,
            "person detected by detect model → pose model should also find person(s)"
        );
    } else {
        println!("note: no person in detections — pose model may still find people independently");
    }

    // Reasonable upper bound: shouldn't produce more than MAX_* items.
    assert!(det_count <= 300, "detections within max_det");
    assert!(pose_count <= 100, "poses within max_poses");
    assert!(seg_count <= 16, "segments within MAX_SEGMENTS");
}

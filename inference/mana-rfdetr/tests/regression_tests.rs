// mana-rfdetr/tests/regression_tests.rs — RF-DETR regression tests.
// ===================================================================
// Sanity + synthetic tests for all three RF-DETR decoders.
//
// Run: cargo test -p mana-rfdetr --test regression_tests -- --nocapture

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
        frame_w, frame_h,
        ox: 0, oy: 0,
        rw: frame_w, rh: frame_h,
        input_w: imgsz, input_h: imgsz,
    }
}

fn read_test_image() -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../101.jpg");
    std::fs::read(&path).expect("test image 101.jpg not found")
}

// ── Detect ───────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn detect_sanity() {
    mana_ort::init("rfdetr-detect-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("rf-detr-medium")).unwrap();
    let geom = roi_geom(img_w, img_h, 576);

    let pr = preprocess_rfdetr(&img, 576, 576);
    let shape = [3usize, 576, 576];
    let all = session.run_all(&pr.tensor, shape).unwrap();
    assert_eq!(all.len(), 2, "detect model must have 2 outputs");

    let decoder = RFDetrDetect::new(0.35).with_imgsz(576);
    let detections = decoder.decode(&all[0], &all[1], &geom);

    assert!(!detections.is_empty(), "should produce at least one detection");
    for d in &detections {
        assert!(d.confidence > 0.35, "confidence above threshold");
        assert!((0.0..=1.0).contains(&d.cx), "x in [0,1]");
        assert!((0.0..=1.0).contains(&d.cy), "y in [0,1]");
        assert!(d.w > 0.0 && d.w <= 1.0, "w positive and <= 1");
        assert!(d.h > 0.0 && d.h <= 1.0, "h positive and <= 1");
        assert!(d.class_id < 80, "valid COCO class");
    }
}

#[test]
fn detect_synthetic() {
    let geom = RoiGeom {
        frame_w: 640, frame_h: 480,
        ox: 0, oy: 0, rw: 640, rh: 480,
        input_w: 576, input_h: 576,
    };

    let decoder = RFDetrDetect::new(0.4).with_imgsz(576);

    // Empty output
    assert!(decoder.decode(&[], &[], &geom).is_empty());

    // Single query, score below threshold
    let boxes = [0.5f32, 0.5, 0.1, 0.1];
    let logits = [-10.0f32, 10.0]; // c0=noobj, c1=person (low sigmoid)
    assert!(decoder.decode(&boxes, &logits, &geom).is_empty());
}

// ── Segment ──────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn segment_sanity() {
    mana_ort::init("rfdetr-seg-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("rf-detr-seg-small")).unwrap();
    let geom = roi_geom(img_w, img_h, 384);

    let pr = preprocess_rfdetr(&img, 384, 384);
    let shape = [3usize, 384, 384];
    let all = session.run_all(&pr.tensor, shape).unwrap();
    assert_eq!(all.len(), 3, "seg model must have 3 outputs");

    let decoder = RFDetrSegment::new(0.35)
        .with_imgsz(384);
    let results = decoder.decode(&all[0], &all[1], &all[2], &geom);

    assert!(!results.is_empty(), "should produce at least one segment");
    for r in &results {
        assert!(r.confidence > 0.35, "confidence above threshold");
        assert!((0.0..=1.0).contains(&r.box_x), "box_x in [0,1]");
        assert!((0.0..=1.0).contains(&r.box_y), "box_y in [0,1]");
        assert!(r.box_w > 0.0 && r.box_w <= 1.0);
        assert!(r.box_h > 0.0 && r.box_h <= 1.0);
        assert!(!r.polygons.is_empty(), "polygons non-empty");
    }
}

#[test]
fn segment_synthetic() {
    let geom = RoiGeom {
        frame_w: 640, frame_h: 480,
        ox: 0, oy: 0, rw: 640, rh: 480,
        input_w: 384, input_h: 384,
    };

    let decoder = RFDetrSegment::new(0.4).with_imgsz(384);

    assert!(decoder.decode(&[], &[], &[], &geom).is_empty());
    // Sigmoid of -10 is ~0.000045, well below confidence threshold.
    assert!(decoder.decode(&[0.5; 4], &[-10.0; 162], &[0.0; 9216], &geom).is_empty());
}

// ── Pose ─────────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn pose_sanity() {
    mana_ort::init("rfdetr-pose-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("rf-detr-keypoint-preview")).unwrap();
    let geom = roi_geom(img_w, img_h, 576);

    let pr = preprocess_rfdetr(&img, 576, 576);
    let shape = [3usize, 576, 576];
    let all = session.run_all(&pr.tensor, shape).unwrap();
    assert_eq!(all.len(), 3, "pose model must have 3 outputs");

    let decoder = RFDetrPose::new(17, 0.35).with_kpt_threshold(0.3).with_imgsz(576);
    let poses = decoder.decode(&all[0], &all[1], &all[2], &geom);

    assert!(!poses.is_empty(), "should produce at least one pose");
    for p in &poses {
        assert!(p.confidence > 0.35, "confidence above threshold");
        assert!(p.count > 0, "at least one valid keypoint");
        let valid_kpts: Vec<_> = p.keypoints.iter().filter(|k| k.confidence > 0.0).collect();
        assert!(!valid_kpts.is_empty(), "at least one keypoint with non-zero confidence");
        for k in valid_kpts {
            assert!((0.0..=1.0).contains(&k.x), "keypoint x in [0,1]");
            assert!((0.0..=1.0).contains(&k.y), "keypoint y in [0,1]");
            assert!(k.confidence > 0.3, "keypoint confidence above kpt threshold");
        }
    }
}

#[test]
fn pose_synthetic() {
    let geom = RoiGeom {
        frame_w: 640, frame_h: 480,
        ox: 0, oy: 0, rw: 640, rh: 480,
        input_w: 576, input_h: 576,
    };

    let decoder = RFDetrPose::new(17, 0.4).with_imgsz(576);

    // Empty outputs.
    assert!(decoder.decode(&[], &[], &[], &geom).is_empty());

    // All-zero logits → scores ~0.5 sigmoid → below threshold.
    let boxes = vec![0.5f32; 400];
    let logits = vec![0.0f32; 200];
    // keypoints: 100 queries × 2 classes × 17 kp × 8 dims
    let mut kpts = vec![0.0f32; 100 * 2 * 17 * 8];
    // Set findable_logit (index 2) high for one keypoint to trigger trace fusion
    for q in 0..100 {
        kpts[q * 2 * 17 * 8 + 17 * 8 + 2] = 10.0; // class_id=1, kp=0, findable=10 → sigmoid≈1
    }
    // Still below threshold since class scores are ~0.5
    assert!(decoder.decode(&boxes, &logits, &kpts, &geom).is_empty());
}

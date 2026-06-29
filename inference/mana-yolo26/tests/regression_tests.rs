// mana-yolo26/tests/regression_tests.rs — End-to-End YOLO26 regression tests.
// =============================================================================
// Sanity tests using real ONNX models. Designed to catch regressions in the
// end-to-end decode pipeline (letterbox undo, keypoint extraction, mask proto).
//
// Run with: cargo test -p mana-yolo26 --test regression_tests -- --nocapture

use image::GenericImageView;
use mana_image::preprocess::preprocess_yolo;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_yolo26::detect::End2EndYoloDetect;
use mana_yolo26::pose::End2EndYoloPose;
use mana_yolo26::segment::End2EndYoloSegment;
use std::path::Path;

// ── Helpers ────────────────────────────────────────────────────────────────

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
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../101.jpg");
    std::fs::read(&path).expect("test image 101.jpg not found")
}

// ── Detect ─────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn detect_sanity() {
    mana_ort::init("yolo26-detect-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("yolo26x-detect-640")).unwrap();
    let geom = roi_geom(img_w, img_h, 640);

    let pr = preprocess_yolo(&img, 640, 640);
    let output = session.run(&pr.tensor, [3, 640, 640]).unwrap();

    let decoder = End2EndYoloDetect::new(0.35).with_imgsz(640);
    let detections = decoder.decode(&output, &geom);

    // Real model should produce at least 3 detections on 101.jpg at conf=0.35
    assert!(
        detections.len() >= 3,
        "expected >= 3 detections, got {}",
        detections.len()
    );

    // Each detection should have valid normalized coords
    for d in &detections {
        assert!((0.0..=1.0).contains(&d.cx), "x out of range: {}", d.cx);
        assert!((0.0..=1.0).contains(&d.cy), "y out of range: {}", d.cy);
        assert!(d.w > 0.0 && d.w <= 1.0, "w out of range: {}", d.w);
        assert!(d.h > 0.0 && d.h <= 1.0, "h out of range: {}", d.h);
        assert!(d.confidence >= 0.35, "conf below threshold: {}", d.confidence);
    }

    // Detections should be sorted by confidence (end2end invariant)
    for pair in detections.windows(2) {
        assert!(pair[0].confidence >= pair[1].confidence, "not sorted by confidence");
    }
}

// ── Pose ───────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn pose_sanity() {
    mana_ort::init("yolo26-pose-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    // yolo26x-pose-640 is actually a 320 model
    let mut session = OrtSession::load(&model_path("yolo26x-pose-640")).unwrap();
    let geom = roi_geom(img_w, img_h, 320);

    let pr = preprocess_yolo(&img, 320, 320);
    let output = session.run(&pr.tensor, [3, 320, 320]).unwrap();

    let decoder = End2EndYoloPose::new(17, 3, 0.35).with_kpt_threshold(0.3);
    let poses = decoder.decode(&output, &geom);

    // Should find at least 1 pose on 101.jpg
    assert!(!poses.is_empty(), "expected at least 1 pose");

    for pose in &poses {
        assert!(pose.confidence >= 0.35, "pose confidence below threshold");
        assert!(pose.count > 0, "pose has no valid keypoints");
        assert!(pose.count <= 17, "too many keypoints for COCO");

        // At least one keypoint should have confidence > 0
        let has_valid = pose.keypoints.iter()
            .any(|k| k.confidence >= 0.3);
        assert!(has_valid, "no keypoint above threshold");
    }
}

// ── Segment ────────────────────────────────────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn segment_sanity() {
    mana_ort::init("yolo26-seg-test").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("yolo26x-seg-640")).unwrap();
    let geom = roi_geom(img_w, img_h, 640);

    let pr = preprocess_yolo(&img, 640, 640);
    let outputs = session.run_all(&pr.tensor, [3, 640, 640]).unwrap();
    assert!(outputs.len() >= 2, "segment model needs 2 outputs");

    let mut decoder = End2EndYoloSegment::new(32, 0.35);
    decoder.infer_proto_shape(outputs[1].len());

    let results = decoder.decode(&outputs[0], &outputs[1], &geom);
    assert!(!results.is_empty(), "expected at least 1 segment");

    for r in &results {
        assert!(r.confidence >= 0.35, "confidence below threshold");
        assert!(r.box_w > 0.0, "zero width box");
        assert!(r.box_h > 0.0, "zero height box");
        assert!(!r.polygons.is_empty(), "empty polygon data");
        // At least one polygon with >= 3 vertices
        assert!(r.polygons.iter().any(|p| p.len() >= 3), "no valid polygon");
    }
}

// ── Synthetic tests ────────────────────────────────────────────────────────

#[test]
fn detect_empty_output() {
    let decoder = End2EndYoloDetect::new(0.5);
    let geom = roi_geom(640, 480, 640);
    let result = decoder.decode(&[], &geom);
    assert!(result.is_empty());
}

#[test]
fn detect_below_threshold_all_skipped() {
    let decoder = End2EndYoloDetect::new(0.9);
    let geom = roi_geom(640, 480, 640);

    // [x1, y1, x2, y2, conf, cls] at letterbox coords (full ROI, no pad)
    let output = vec![
        100.0, 100.0, 200.0, 200.0, 0.5, 0.0,   // conf 0.5 < 0.9 → skipped
        300.0, 300.0, 400.0, 400.0, 0.8, 1.0,   // conf 0.8 < 0.9 → skipped
    ];

    let result = decoder.decode(&output, &geom);
    assert!(result.is_empty());
}

#[test]
fn detect_stops_at_first_below_threshold() {
    let decoder = End2EndYoloDetect::new(0.6);
    let geom = roi_geom(640, 480, 640);

    // First has high conf, second has low conf — decoder should stop at second
    let output = vec![
        100.0, 100.0, 200.0, 200.0, 0.9, 0.0,   // keep
        300.0, 300.0, 400.0, 400.0, 0.5, 1.0,   // stop here (below 0.6)
        50.0, 50.0, 150.0, 150.0, 0.9, 2.0,     // should be ignored
    ];

    let result = decoder.decode(&output, &geom);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].class_id, 0);
    assert!((result[0].confidence - 0.9).abs() < 0.001);
}

#[test]
fn pose_empty_output() {
    let decoder = End2EndYoloPose::new(17, 3, 0.4);
    let geom = roi_geom(640, 480, 640);
    let result = decoder.decode(&[], &geom);
    assert!(result.is_empty());
}

#[test]
fn segment_empty_output() {
    let decoder = End2EndYoloSegment::new(32, 0.4);
    let geom = roi_geom(640, 480, 640);
    let result = decoder.decode(&[], &[], &geom);
    assert!(result.is_empty());
}

// ── decode_batch tests ──────────────────────────────────────────────────────

use mana_types::frame::RawFrameV1;

fn test_header() -> RawFrameV1 {
    RawFrameV1 {
        frame_id: 1,
        timestamp_ns: 0,
        width: 640,
        height: 480,
        pixel_format: mana_types::frame::PixelFormat::Rgb8 as u32,
    }
}

#[test]
fn detect_decode_batch() {
    let decoder = End2EndYoloDetect::new(0.3);
    let geom = roi_geom(640, 480, 640);
    // One detection with high confidence
    let output = vec![
        100.0, 100.0, 300.0, 300.0, 0.9, 0.0,
    ];

    let header = test_header();
    let batch = decoder.decode_batch(&output, &header, &geom);
    assert_eq!(batch.count, 1);
    assert!((batch.detections[0].confidence - 0.9).abs() < 0.001);
}

#[test]
fn pose_decode_batch() {
    let decoder = End2EndYoloPose::new(17, 3, 0.3).with_kpt_threshold(0.1);
    let geom = roi_geom(640, 480, 640);
    // 6 + 17*3 = 57 features: box + 6 + 51 keypoint values
    let mut output = vec![0.0f32; 57];
    output[0] = 100.0; // x1
    output[1] = 100.0; // y1
    output[2] = 300.0; // x2
    output[3] = 300.0; // y2
    output[4] = 0.9;   // conf
    // keypoints at offset 6+: all at center with high conf
    for k in 0..17 {
        output[6 + k * 3] = 200.0;     // kx
        output[6 + k * 3 + 1] = 200.0; // ky
        output[6 + k * 3 + 2] = 0.8;   // kconf
    }

    let header = test_header();
    let batch = decoder.decode_batch(&output, &header, &geom);
    assert_eq!(batch.count, 1);
    assert_eq!(batch.poses[0].count, 17); // all 17 keypoints valid
}

#[test]
fn segment_decode_batch() {
    let mut decoder = End2EndYoloSegment::new(32, 0.3);
    let geom = roi_geom(640, 480, 640);
    // 6 + 32 = 38 features per detection
    let mut output0 = vec![0.0f32; 38];
    output0[0] = 100.0;
    output0[1] = 100.0;
    output0[2] = 300.0;
    output0[3] = 300.0;
    output0[4] = 0.9;
    // protos: 32 channels, 4x4 proto grid
    let output1 = vec![0.0f32; 32 * 4 * 4];
    decoder.infer_proto_shape(output1.len());

    let header = test_header();
    let batch = decoder.decode_batch(&output0, &output1, &header, &geom);
    assert_eq!(batch.count, 1);
}

// ── Integration test: full pipeline detect ─────────────────────────────────

#[test]
#[ignore = "real-model test: needs ORT_DYLIB_PATH + ONNX models; run with --ignored"]
fn integration_detect_pipeline() {
    mana_ort::init("yolo26-integration").expect("ORT init failed — set ORT_DYLIB_PATH");

    let img_data = read_test_image();
    let img = image::load_from_memory(&img_data).unwrap();
    let (img_w, img_h) = img.dimensions();

    let mut session = OrtSession::load(&model_path("yolo26x-detect-640")).unwrap();
    let geom = roi_geom(img_w, img_h, 640);

    // Preprocess
    let pr = preprocess_yolo(&img, 640, 640);

    // ORT inference
    let output = session.run(&pr.tensor, [3, 640, 640]).unwrap();

    // Decode
    let decoder = End2EndYoloDetect::new(0.35).with_imgsz(640);
    let detections = decoder.decode(&output, &geom);
    assert!(detections.len() >= 3);

    // Annotate
    let boxes: Vec<_> = detections.iter()
        .map(|d| (d.cx, d.cy, d.w, d.h, d.confidence, d.class_id))
        .collect();
    let annotated = mana_annotate::annotator::annotate_detections(&img, &boxes, &std::collections::HashMap::new());

    // Pixels should be non-empty
    let rgb = annotated.to_rgb8();
    assert!(rgb.width() > 0 && rgb.height() > 0);
}

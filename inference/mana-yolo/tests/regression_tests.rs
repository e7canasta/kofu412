// Regression tests — decoder logic verification.
// ==============================================
// Synthetic vectors verify the decode math. Real ONNX output fixtures verify
// the end-to-end decoder produces sensible results (classes, confs, box ranges).
#![forbid(unsafe_code)]

use mana_runtime::RoiGeom;
use mana_yolo::detect::{ClassicYoloDetect, DetectPolicy};
use mana_yolo::pose::ClassicYoloPose;

// ── helpers ──────────────────────────────────────────────────────────────────

fn bytes_as_f32(raw: &[u8]) -> Vec<f32> {
    assert!(raw.len().is_multiple_of(4));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn test_geom() -> RoiGeom {
    RoiGeom {
        frame_w: 1920,
        frame_h: 1080,
        ox: 0,
        oy: 0,
        rw: 1920,
        rh: 1080,
        input_w: 640,
        input_h: 640,
    }
}

fn permissive_policy() -> DetectPolicy {
    DetectPolicy {
        classes: vec![],
        conf_threshold: 0.1,
        nms_threshold: 0.7,
    }
}

// ── classic detect: synthetic vector ─────────────────────────────────────────

#[test]
fn classic_detect_synthetic() {
    // 2 proposals × stride=6 (4 box + 2 classes). Channel-major [C, N].
    let output = vec![
        320.0, 400.0,  // channel 0 (cx): proposal 0=320, proposal 1=400
        200.0, 300.0,  // channel 1 (cy): proposal 0=200, proposal 1=300
        100.0, 80.0,   // channel 2 (w):  proposal 0=100, proposal 1=80
        200.0, 60.0,   // channel 3 (h):  proposal 0=200, proposal 1=60
        0.1, 0.9,      // channel 4 (class 0 score)
        0.8, 0.1,      // channel 5 (class 1 score)
    ];

    let geom = test_geom();
    let policy = permissive_policy();

    let mut decoder = ClassicYoloDetect::new(2);
    let dets = decoder.decode(&output, &geom, &policy);

    // Proposal 0: class 1 (score 0.8), Proposal 1: class 0 (score 0.9)
    assert_eq!(dets.len(), 2);

    // Both proposals should decode to valid center-normalized coords.
    // Don't assume ordering — match by class_id.
    let p0 = dets.iter().find(|d| d.class_id == 0).expect("class 0 missing");
    let p1 = dets.iter().find(|d| d.class_id == 1).expect("class 1 missing");

    assert!(p0.confidence > 0.8);
    assert!(p1.confidence > 0.7);

    // After transpose: p0=proposal 1 (cx=400 → x_norm = 400*3/1920 = 0.625)
    assert!((p0.cx - 0.625).abs() < 0.01);
    // p1=proposal 0 (cx=320 → x_norm = 320*3/1920 = 0.5)
    assert!((p1.cx - 0.5).abs() < 0.01);
}

// ── classic detect: real ONNX output sanity ──────────────────────────────────

#[test]
fn classic_detect_real_onnx_sanity() {
    let raw = include_bytes!("test_classic_seg_detect.raw");
    let output = bytes_as_f32(raw);

    let geom = test_geom();
    let policy = permissive_policy();

    let mut decoder = ClassicYoloDetect::new(80).with_extra_columns(32);
    let dets = decoder.decode(&output, &geom, &policy);

    // With permissive policy we expect many detections
    assert!(dets.len() >= 5, "expected ≥5 detections, got {}", dets.len());

    for d in &dets {
        assert!((0.0..=1.0).contains(&d.cx) || (d.cx - 1.0).abs() < 0.001);
        assert!((0.0..=1.0).contains(&d.cy) || (d.cy - 1.0).abs() < 0.001);
        assert!(d.confidence > 0.0);
    }

    // Top detection should be high-confidence
    assert!(dets[0].confidence >= 0.5);
}

// ── pose: synthetic vector ───────────────────────────────────────────────────

#[test]
fn pose_decode_synthetic() {
    // 1 proposal, stride = 4 + 1 class + 2 kpt * 3 = 11
    // [C, N] with N=1: [cx, cy, w, h, cls0, k0_x, k0_y, k0_c, k1_x, k1_y, k1_c]
    let output = vec![
        320.0, // cx
        300.0, // cy
        100.0, // w
        200.0, // h
        0.9,   // class 0 score
        310.0, // kp0 x
        280.0, // kp0 y
        0.95,  // kp0 conf
        350.0, // kp1 x
        320.0, // kp1 y
        0.85,  // kp1 conf
    ];

    let mut decoder = ClassicYoloPose::new(1, 2, 3, 0.1, 0.7);
    let geom = mana_runtime::RoiGeom {
        frame_w: 640,
        frame_h: 640,
        ox: 0,
        oy: 0,
        rw: 640,
        rh: 640,
        input_w: 640,
        input_h: 640,
    };
    let poses = decoder.decode(&output, &geom);

    assert_eq!(poses.len(), 1);
    assert!((poses[0].confidence - 0.9).abs() < 0.01);

    // Keypoints should be normalized [0, 1]
    let kps = &poses[0].keypoints;
    assert_eq!(poses[0].count, 2);
    assert!((kps[0].x - 310.0 / 640.0).abs() < 0.01);
    assert!((kps[0].y - 280.0 / 640.0).abs() < 0.01);
    assert!((kps[0].confidence - 0.95).abs() < 0.01);
}

// ── pose: real ONNX output sanity ────────────────────────────────────────────

#[test]
fn pose_real_onnx_sanity() {
    let raw = include_bytes!("test_classic_pose.raw");
    let output = bytes_as_f32(raw);

    let mut decoder = ClassicYoloPose::new(1, 17, 3, 0.25, 0.5);
    let geom = mana_runtime::RoiGeom {
        frame_w: 640,
        frame_h: 640,
        ox: 0,
        oy: 0,
        rw: 640,
        rh: 640,
        input_w: 640,
        input_h: 640,
    };
    let poses = decoder.decode(&output, &geom);

    assert!(!poses.is_empty(), "expected at least 1 pose");

    for pose in &poses {
        assert!(pose.confidence > 0.0);
        assert!(pose.confidence <= 1.0);
        for kp in pose.keypoints.iter().take(pose.count as usize) {
            assert!((0.0..=1.0).contains(&kp.x));
            assert!((0.0..=1.0).contains(&kp.y));
            assert!(kp.confidence >= 0.0);
        }
    }

    // Top pose should have high confidence
    assert!(poses[0].confidence >= 0.85);
}

// ── transpose ────────────────────────────────────────────────────────────────

#[test]
fn transpose_roundtrip() {
    // [2 channels, 3 proposals] — channel-major
    let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut dst = vec![0.0_f32; input.len()];
    mana_yolo::transpose_into(&input, 2, &mut dst);
    assert_eq!(dst, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn transpose_same_as_allocating() {
    let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut dst = vec![0.0_f32; input.len()];
    mana_yolo::transpose_into(&input, 2, &mut dst);
    let out = mana_yolo::transpose_output(&input, 2);
    assert_eq!(out, dst);
}

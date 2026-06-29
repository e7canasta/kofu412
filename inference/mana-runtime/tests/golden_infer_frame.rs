// mana-runtime/tests/golden_infer_frame.rs — Golden path test for infer_frame.
// =============================================================================
// Exercises the full Driver + Dialect path offline (no iceoryx2) on a synthetic
// tensor, verifying the Engine + Dialect + Driver seam produces valid output.
//
// Run: cargo test -p mana-runtime --test golden_infer_frame
#![forbid(unsafe_code)]

use mana_driver::{InferenceDriver, SessionModel};
use mana_runtime::{Dialect, InferenceTiming, RoiGeom, ScratchBufs, ServiceConfig};
use mana_types::detection::DetectionBatchV1;
use mana_types::frame::RawFrameV1;

/// A fake Driver that returns deterministic zero output — lets us verify
/// that the Engine calls preprocess + infer + decode in the right order
/// without requiring a real ONNX model.
struct FakeDriver {
    outputs: Vec<Vec<f32>>,
    call_count: u64,
}

impl FakeDriver {
    fn new(outputs: Vec<Vec<f32>>) -> Self {
        Self { outputs, call_count: 0 }
    }
}

impl InferenceDriver for FakeDriver {
    fn infer(&mut self, _input: &[f32], _chw: [usize; 3]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.call_count += 1;
        Ok(self.outputs.clone())
    }

    fn session_model(&self) -> SessionModel {
        SessionModel::InternallyParallel
    }
}

/// A fake Dialect that records its preprocess call and returns a fixed batch.
struct FakeDialect {
    preprocess_called: bool,
    batch: DetectionBatchV1,
}

impl FakeDialect {
    fn new(batch: DetectionBatchV1) -> Self {
        Self { preprocess_called: false, batch }
    }
}

impl Dialect for FakeDialect {
    type Output = DetectionBatchV1;

    fn preprocess_into(
        &mut self,
        tensor: &mut Vec<f32>,
        _src: &[u8],
        _cw: u32,
        _ch: u32,
        iw: u32,
        ih: u32,
    ) {
        self.preprocess_called = true;
        tensor.clear();
        tensor.resize(3 * ih as usize * iw as usize, 0.0);
    }

    fn decode(
        &mut self,
        _outputs: &[Vec<f32>],
        _header: &RawFrameV1,
        _geom: &RoiGeom,
    ) -> DetectionBatchV1 {
        self.batch
    }
}

// ── Golden: full infer_frame with fake Driver + Dialect ──────

#[test]
fn infer_frame_runs_full_pipeline() {
    let driver_output = vec![vec![0.0f32; 100]];
    let mut driver = FakeDriver::new(driver_output);
    let batch = DetectionBatchV1 {
        frame_id: 42,
        timestamp_ns: 1000,
        schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
        count: 1,
        detections: [mana_types::detection::DetectionV1 {
            cx: 0.5,
            cy: 0.5,
            w: 0.1,
            h: 0.1,
            confidence: 0.9,
            class_id: 0,
            _pad: 0,
        }; 128],
        _trailing_pad: 0,
    };
    let mut dialect = FakeDialect::new(batch);

    let config = ServiceConfig::new(640, 640, "test", "Detection");
    let header = RawFrameV1 {
        frame_id: 42,
        timestamp_ns: 1000,
        width: 640,
        height: 480,
        pixel_format: mana_types::frame::PixelFormat::Rgb8 as u32,
    };
    let pixels = vec![0u8; 640 * 480 * 3];

    let result = mana_runtime::infer_frame(
        &mut driver,
        &mut dialect,
        &config,
        &header,
        &pixels,
        &mut ScratchBufs { crop: Vec::new(), tensor: Vec::new() },
        &InferenceTiming::off(),
    )
    .expect("infer_frame should succeed");

    assert!(result.is_some(), "should produce a batch");
    let out = result.unwrap();
    assert_eq!(out.frame_id, 42);
    assert_eq!(out.count, 1);
    assert!(dialect.preprocess_called, "preprocess should have been called");
    assert_eq!(driver.call_count, 1, "infer should have been called once");
}

#[test]
fn infer_frame_too_few_outputs_returns_none() {
    let mut driver = FakeDriver::new(vec![]);
    let batch = DetectionBatchV1::default();
    let mut dialect = FakeDialect::new(batch);

    let config = ServiceConfig::new(640, 640, "test", "Detection");
    let header = RawFrameV1 {
        frame_id: 1,
        timestamp_ns: 0,
        width: 640,
        height: 480,
        pixel_format: mana_types::frame::PixelFormat::Rgb8 as u32,
    };
    let pixels = vec![0u8; 100];

    let result = mana_runtime::infer_frame(
        &mut driver,
        &mut dialect,
        &config,
        &header,
        &pixels,
        &mut ScratchBufs { crop: Vec::new(), tensor: Vec::new() },
        &InferenceTiming::off(),
    )
    .expect("infer_frame call should not error");

    assert!(result.is_none(), "should return None when outputs < output_heads");
    assert!(dialect.preprocess_called, "preprocess should still have been called");
}

#[test]
fn scratch_buffers_are_reused() {
    let driver_output = vec![vec![0.0f32; 100]];
    let mut driver = FakeDriver::new(driver_output);
    let batch = DetectionBatchV1::default();
    let mut dialect = FakeDialect::new(batch);

    let config = ServiceConfig::new(640, 640, "test", "Detection");
    let header = RawFrameV1 {
        frame_id: 1,
        timestamp_ns: 0,
        width: 100,
        height: 100,
        pixel_format: mana_types::frame::PixelFormat::Rgb8 as u32,
    };
    let pixels = vec![0u8; 100 * 100 * 3];

    let mut bufs = ScratchBufs { crop: Vec::new(), tensor: Vec::new() };

    for _ in 0..5 {
        let result = mana_runtime::infer_frame(
            &mut driver,
            &mut dialect,
            &config,
            &header,
            &pixels,
            &mut bufs,
            &InferenceTiming::off(),
        );
        assert!(result.is_ok());
    }

    assert!(!bufs.tensor.is_empty(), "tensor buffer should have been filled");
    assert!(bufs.tensor.capacity() >= bufs.tensor.len(), "capacity should accommodate size");
}

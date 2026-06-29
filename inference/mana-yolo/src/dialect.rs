// mana-yolo/src/dialect.rs — Engine `Dialect` impls for classic YOLO.
// ====================================================================
// Wraps the existing decoders (the math is untouched) so the registry/factory
// can hand a `Box<dyn Dialect>` to the Engine. Classic YOLO uses the letterbox
// `preprocess_rgb` and a single output head for detect/pose, two for segment.

use mana_runtime::{Dialect, RoiGeom, SegmentDialect};
use mana_types::detection::DetectionBatchV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;

use crate::detect::{ClassicYoloDetect, DetectPolicy};
use crate::pose::ClassicYoloPose;
use crate::segment::ClassicYoloSegment;

// ── Detect ──────────────────────────────────────────────────────

/// Classic-YOLO detection dialect: `preprocess_rgb` + `ClassicYoloDetect` decode.
pub struct YoloDetectDialect {
    decoder: ClassicYoloDetect,
    policy: DetectPolicy,
}

impl YoloDetectDialect {
    pub fn new(decoder: ClassicYoloDetect, policy: DetectPolicy) -> Self {
        Self { decoder, policy }
    }
}

impl Dialect for YoloDetectDialect {
    type Output = DetectionBatchV1;

    fn preprocess_into(
        &mut self,
        tensor: &mut Vec<f32>,
        src: &[u8],
        cw: u32,
        ch: u32,
        iw: u32,
        ih: u32,
    ) {
        mana_image::preprocess::preprocess_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> DetectionBatchV1 {
        self.decoder
            .decode_batch(&outputs[0], header, geom, &self.policy)
    }
}

// ── Pose ────────────────────────────────────────────────────────

pub struct YoloPoseDialect {
    decoder: ClassicYoloPose,
}

impl YoloPoseDialect {
    pub fn new(decoder: ClassicYoloPose) -> Self {
        Self { decoder }
    }
}

impl Dialect for YoloPoseDialect {
    type Output = PoseBatchV1;

    fn preprocess_into(
        &mut self,
        tensor: &mut Vec<f32>,
        src: &[u8],
        cw: u32,
        ch: u32,
        iw: u32,
        ih: u32,
    ) {
        mana_image::preprocess::preprocess_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> PoseBatchV1 {
        self.decoder.decode_batch(&outputs[0], header, geom)
    }
}

// ── Segment ─────────────────────────────────────────────────────

pub struct YoloSegmentDialect {
    decoder: ClassicYoloSegment,
    policy: DetectPolicy,
}

impl YoloSegmentDialect {
    pub fn new(decoder: ClassicYoloSegment, policy: DetectPolicy) -> Self {
        Self { decoder, policy }
    }
}

impl Dialect for YoloSegmentDialect {
    type Output = SegmentationBatchV1;

    fn output_heads(&self) -> usize {
        2
    }

    fn preprocess_into(
        &mut self,
        tensor: &mut Vec<f32>,
        src: &[u8],
        cw: u32,
        ch: u32,
        iw: u32,
        ih: u32,
    ) {
        mana_image::preprocess::preprocess_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> SegmentationBatchV1 {
        self.decoder.decode_batch(&outputs[0], &outputs[1], header, geom, &self.policy)
    }
}

impl SegmentDialect for YoloSegmentDialect {
    fn take_payloads(&mut self) -> Vec<Vec<u8>> {
        self.decoder.take_payloads()
    }
}

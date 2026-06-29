// mana-yolo26/src/dialect.rs — Engine `Dialect` impl for end-to-end YOLO26.
// =========================================================================
// End2End YOLO bakes NMS into the model. Uses the YOLO letterbox preprocess.

use mana_runtime::{Dialect, RoiGeom, SegmentDialect};
use mana_types::detection::DetectionBatchV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;

use crate::detect::End2EndYoloDetect;
use crate::pose::End2EndYoloPose;
use crate::segment::End2EndYoloSegment;

// ── Detect ──────────────────────────────────────────────────────

pub struct Yolo26DetectDialect {
    decoder: End2EndYoloDetect,
}

impl Yolo26DetectDialect {
    pub fn new(decoder: End2EndYoloDetect) -> Self {
        Self { decoder }
    }
}

impl Dialect for Yolo26DetectDialect {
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
        self.decoder.decode_batch(&outputs[0], header, geom)
    }
}

// ── Pose ────────────────────────────────────────────────────────

pub struct Yolo26PoseDialect {
    decoder: End2EndYoloPose,
}

impl Yolo26PoseDialect {
    pub fn new(decoder: End2EndYoloPose) -> Self {
        Self { decoder }
    }
}

impl Dialect for Yolo26PoseDialect {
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

pub struct Yolo26SegmentDialect {
    decoder: End2EndYoloSegment,
}

impl Yolo26SegmentDialect {
    pub fn new(decoder: End2EndYoloSegment) -> Self {
        Self { decoder }
    }
}

impl Dialect for Yolo26SegmentDialect {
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
        self.decoder.decode_batch(&outputs[0], &outputs[1], header, geom)
    }
}

impl SegmentDialect for Yolo26SegmentDialect {
    fn take_payloads(&mut self) -> Vec<Vec<u8>> {
        self.decoder.take_payloads()
    }
}
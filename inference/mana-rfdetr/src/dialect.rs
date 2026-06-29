// mana-rfdetr/src/dialect.rs — Engine `Dialect` impl for RF-DETR.
// ==========================================================================
// RF-DETR is the multi-head case: ImageNet `preprocess_rfdetr_rgb`.
// Detect: 2 heads (boxes + logits)
// Pose:   3 heads (boxes + logits + keypoints)
// Segment: 3 heads (boxes + logits + masks)
// The box vs logit disambiguation by length is shared across all three tasks.

use mana_runtime::{Dialect, RoiGeom, SegmentDialect};
use mana_types::detection::DetectionBatchV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;

use crate::detect::RFDetrDetect;
use crate::pose::RFDetrPose;
use crate::segment::RFDetrSegment;

/// Disambiguate the box head (Q×4, shorter) from the logit head (Q×C, longer).
/// ONNX Runtime and OpenVINO may emit these in different orders.
fn disambiguate_boxes_logits(outputs: &[Vec<f32>]) -> (&[f32], &[f32]) {
    if outputs[0].len() <= outputs[1].len() {
        (&outputs[0], &outputs[1])
    } else {
        (&outputs[1], &outputs[0])
    }
}

// ── Detect ──────────────────────────────────────────────────────

pub struct RfDetrDetectDialect {
    decoder: RFDetrDetect,
}

impl RfDetrDetectDialect {
    pub fn new(decoder: RFDetrDetect) -> Self {
        Self { decoder }
    }
}

impl Dialect for RfDetrDetectDialect {
    type Output = DetectionBatchV1;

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
        mana_image::preprocess::preprocess_rfdetr_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> DetectionBatchV1 {
        let (boxes, logits) = disambiguate_boxes_logits(outputs);
        self.decoder.decode_batch(boxes, logits, header, geom)
    }
}

// ── Pose ────────────────────────────────────────────────────────

pub struct RfDetrPoseDialect {
    decoder: RFDetrPose,
}

impl RfDetrPoseDialect {
    pub fn new(decoder: RFDetrPose) -> Self {
        Self { decoder }
    }
}

impl Dialect for RfDetrPoseDialect {
    type Output = PoseBatchV1;

    fn output_heads(&self) -> usize {
        3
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
        mana_image::preprocess::preprocess_rfdetr_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> PoseBatchV1 {
        let (boxes, logits) = disambiguate_boxes_logits(outputs);
        self.decoder.decode_batch(boxes, logits, &outputs[2], header, geom)
    }
}

// ── Segment ─────────────────────────────────────────────────────

pub struct RfDetrSegmentDialect {
    decoder: RFDetrSegment,
}

impl RfDetrSegmentDialect {
    pub fn new(decoder: RFDetrSegment) -> Self {
        Self { decoder }
    }
}

impl Dialect for RfDetrSegmentDialect {
    type Output = SegmentationBatchV1;

    fn output_heads(&self) -> usize {
        3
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
        mana_image::preprocess::preprocess_rfdetr_rgb_into(tensor, src, cw, ch, iw, ih)
    }

    fn decode(
        &mut self,
        outputs: &[Vec<f32>],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> SegmentationBatchV1 {
        let (boxes, logits) = disambiguate_boxes_logits(outputs);
        self.decoder.decode_batch(boxes, logits, &outputs[2], header, geom)
    }
}

impl SegmentDialect for RfDetrSegmentDialect {
    fn take_payloads(&mut self) -> Vec<Vec<u8>> {
        self.decoder.take_payloads()
    }
}

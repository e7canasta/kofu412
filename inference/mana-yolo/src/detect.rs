// mana-yolo/src/detect.rs — Classic YOLO detection decode (the "dialect").
// =========================================================================
// Model families: YOLO8, YOLO11
// Output: [1, 4 + num_classes (+ extra), num_proposals]  (cx, cy, w, h, class_0..)
//
// This is the DIALECT (mechanism) for classic YOLO detect: it knows the output
// layout, the letterbox geometry, and that NMS is required. It does NOT encode
// opinion (which classes matter, thresholds) — that is POLICY, carried in
// `DetectPolicy` from the pipeline TOML. (mechanism vs policy.)
//
// Boxes are decoded from model-input space and mapped — via `RoiGeom` — all the
// way back to FULL-frame center-normalized coords (the `DetectionV1` ABI).

use mana_runtime::RoiGeom;
use mana_types::detection::{DetectionBatchV1, DetectionV1, MAX_DETECTIONS};
use mana_types::frame::RawFrameV1;

/// Per-stream opinion (POLICY), sourced from the pipeline/scene TOML.
#[derive(Debug, Clone)]
pub struct DetectPolicy {
    /// Class IDs to keep (e.g. person=0, chair=56, couch=57, bed=59). Empty = keep all.
    pub classes: Vec<u16>,
    pub conf_threshold: f32,
    pub nms_threshold: f32,
}

impl DetectPolicy {
    #[inline]
    fn keeps(&self, class_id: u16) -> bool {
        self.classes.is_empty() || self.classes.contains(&class_id)
    }
}

/// Classic YOLO detect dialect (MECHANISM): output layout decode.
pub struct ClassicYoloDetect {
    pub(crate) num_classes: usize,
    pub(crate) total_channels: usize,
    scratch: Vec<f32>,
}

impl ClassicYoloDetect {
    pub fn new(num_classes: usize) -> Self {
        Self { num_classes, total_channels: 4 + num_classes, scratch: Vec::new() }
    }

    /// Extra trailing columns beyond `4 + num_classes` (e.g. 32 mask coeffs when a
    /// segmentation model is used as a detector). They are ignored during decode.
    pub fn with_extra_columns(mut self, extra: usize) -> Self {
        self.total_channels += extra;
        self
    }

    pub fn decode_batch(
        &mut self,
        output: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
        policy: &DetectPolicy,
    ) -> DetectionBatchV1 {
        let detections = self.decode(output, geom, policy);
        let count = detections.len().min(MAX_DETECTIONS) as u32;
        let mut batch = DetectionBatchV1 {
            frame_id: header.frame_id,
            timestamp_ns: header.timestamp_ns,
            schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
            count,
            detections: [DetectionV1::default(); MAX_DETECTIONS],
            _trailing_pad: 0,
        };
        for (i, det) in detections.iter().take(MAX_DETECTIONS).enumerate() {
            batch.detections[i] = *det;
        }
        batch
    }

    /// Decode flat ORT output into **center-normalized** detections in FULL-frame
    /// space (the `DetectionV1` ABI — `iou`/`annotate` expect cx,cy).
    ///
    /// Maps each box: model-input px → (undo letterbox) ROI px → (+ ROI origin)
    /// full-frame px → normalize by full-frame size.
    /// Decode with original proposal indices (for segmentation mask coefficient extraction).
    pub(crate) fn decode_indexed(
        &mut self,
        output: &[f32],
        geom: &RoiGeom,
        policy: &DetectPolicy,
    ) -> (Vec<DetectionV1>, Vec<usize>) {
        if self.scratch.len() < output.len() {
            self.scratch.resize(output.len(), 0.0);
        }
        crate::transpose_into(output, self.total_channels, &mut self.scratch);
        let output = &self.scratch[..output.len()];

        let (scale, pad_left, pad_top) = geom.letterbox_params();

        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;

        let num_proposals = output.len() / self.total_channels;
        let mut candidates: Vec<(DetectionV1, usize)> = Vec::with_capacity(num_proposals);

        for i in 0..num_proposals {
            let off = i * self.total_channels;
            let cx = output[off];
            let cy = output[off + 1];
            let w = output[off + 2];
            let h = output[off + 3];

            let class_scores = &output[off + 4..off + 4 + self.num_classes];
            let (class_idx, &confidence) = class_scores
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or((0, &0.0));
            let class_id = class_idx as u16;

            if confidence < policy.conf_threshold || !policy.keeps(class_id) {
                continue;
            }

            let cx_f = ox + crate::unletterbox(cx, pad_left, scale);
            let cy_f = oy + crate::unletterbox(cy, pad_top, scale);
            let w_f = crate::unletterbox(w, 0.0, scale);
            let h_f = crate::unletterbox(h, 0.0, scale);

            candidates.push((DetectionV1 {
                cx: (cx_f / fw).clamp(0.0, 1.0),
                cy: (cy_f / fh).clamp(0.0, 1.0),
                w: (w_f / fw).clamp(0.0, 1.0),
                h: (h_f / fh).clamp(0.0, 1.0),
                confidence,
                class_id,
                _pad: 0,
            }, i));
        }

        // NMS with index tracking
        let mut candidates_indexed: Vec<(DetectionV1, usize)> = candidates;
        let kept = mana_geometry::nms::nms_per_class_indexed(
            &mut candidates_indexed,
            policy.nms_threshold,
            MAX_DETECTIONS,
        );

        let dets: Vec<DetectionV1> = kept.iter().map(|(d, _)| *d).collect();
        let indices: Vec<usize> = kept.iter().map(|(_, i)| *i).collect();
        (dets, indices)
    }

    pub fn decode(
        &mut self,
        output: &[f32],
        geom: &RoiGeom,
        policy: &DetectPolicy,
    ) -> Vec<DetectionV1> {
        self.decode_indexed(output, geom, policy).0
    }
}

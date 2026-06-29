// mana-rfdetr/src/detect.rs — RF-DETR detection decode.
// =======================================================
// Inputs: boxes [1, Q, 4] (cxcywh normalised [0,1]) + logits [1, Q, C] (raw logits).
// No anchor grid, no NMS. Post-processing: sigmoid → global top-k across
// (query, class) pairs → drop no-object → confidence filter → unletterbox.

use mana_runtime::RoiGeom;
use mana_types::detection::{DetectionBatchV1, DetectionV1, MAX_DETECTIONS};
use mana_types::frame::RawFrameV1;

use crate::common::{select_global_topk, sigmoid};

#[derive(Debug, Clone)]
pub struct RFDetrDetect {
    conf_threshold: f32,
    imgsz: u32,
}

impl RFDetrDetect {
    pub fn new(conf_threshold: f32) -> Self {
        Self { conf_threshold, imgsz: 576 }
    }

    #[must_use]
    pub fn with_imgsz(mut self, imgsz: u32) -> Self {
        self.imgsz = imgsz;
        self
    }

    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    /// Decode two ONNX outputs into normalised `DetectionV1` values (0..1 full-frame).
    pub fn decode(&self, boxes: &[f32], logits: &[f32], geom: &RoiGeom) -> Vec<DetectionV1> {
        let per_box = 4;
        if boxes.len() < per_box || logits.len() < 2 {
            return Vec::new();
        }
        let num_queries = boxes.len() / per_box;
        let num_classes = logits.len() / num_queries;
        if num_classes < 2 || num_queries == 0 {
            return Vec::new();
        }

        let scores = sigmoid(logits);
        let topk = select_global_topk(&scores, num_queries, num_classes, num_queries);
        if topk.is_empty() {
            return Vec::new();
        }

        let (scale, pad_left, pad_top) = geom.letterbox_params();
        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;
        let input_w = self.imgsz as f32;
        let input_h = self.imgsz as f32;

        let mut detections: Vec<DetectionV1> = Vec::with_capacity(topk.len().min(MAX_DETECTIONS));

        for (score, class_id, query_idx) in topk {
            if class_id >= num_classes - 1 {
                continue;
            }
            if score <= self.conf_threshold {
                continue;
            }

            let off = query_idx * per_box;
            let cx_n = boxes[off];
            let cy_n = boxes[off + 1];
            let w_n = boxes[off + 2];
            let h_n = boxes[off + 3];

            let cx_px = mana_geometry::transform::unletterbox(cx_n * input_w, pad_left, scale) + ox;
            let cy_px = mana_geometry::transform::unletterbox(cy_n * input_h, pad_top, scale) + oy;
            let w_px = (w_n * input_w) / scale;
            let h_px = (h_n * input_h) / scale;

            let det_cx = (cx_px / fw).clamp(0.0, 1.0);
            let det_cy = (cy_px / fh).clamp(0.0, 1.0);
            let w = (w_px / fw).clamp(0.0, 1.0);
            let h = (h_px / fh).clamp(0.0, 1.0);

            detections.push(DetectionV1 {
                cx: det_cx,
                cy: det_cy,
                w,
                h,
                confidence: score,
                class_id: class_id as u16,
                _pad: 0,
            });

            if detections.len() >= MAX_DETECTIONS {
                break;
            }
        }

        detections
    }

    pub fn decode_batch(
        &self,
        boxes: &[f32],
        logits: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> DetectionBatchV1 {
        let detections = self.decode(boxes, logits, geom);
        let count = detections.len().min(MAX_DETECTIONS) as u32;
        let mut batch = DetectionBatchV1 {
            frame_id: header.frame_id,
            timestamp_ns: header.timestamp_ns,
            schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
            count,
            detections: [DetectionV1::default(); MAX_DETECTIONS],
            _trailing_pad: 0,
        };
        for (i, d) in detections.into_iter().enumerate() {
            batch.detections[i] = d;
        }
        batch
    }
}


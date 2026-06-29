// mana-yolo26/src/detect.rs — End-to-End YOLO detection decode.
// ===============================================================
// Output: [1, max_det, 6]  (x1, y1, x2, y2, conf, class_id)
// NMS already applied by the model. Coordinates are in letterboxed
// model-input pixel space.
//
// Moved from mana-yolo/src/end2end.rs, now uses RoiGeom for letterbox undo.

use mana_runtime::RoiGeom;
use mana_types::detection::{DetectionBatchV1, DetectionV1, MAX_DETECTIONS};
use mana_types::frame::RawFrameV1;

#[derive(Debug, Clone)]
pub struct End2EndYoloDetect {
    conf_threshold: f32,
    imgsz: u32,
}

impl End2EndYoloDetect {
    pub fn new(conf_threshold: f32) -> Self {
        Self { conf_threshold, imgsz: 640 }
    }

    #[must_use]
    pub fn with_imgsz(mut self, imgsz: u32) -> Self {
        self.imgsz = imgsz;
        self
    }

    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    /// Decode from flat output into normalized `DetectionV1` values.
    ///
    /// Returns detections in normalized frame coords (0..1), ready for annotation.
    pub fn decode(&self, output: &[f32], geom: &RoiGeom) -> Vec<DetectionV1> {
        let per_det = 6;
        let num_dets = output.len() / per_det;
        let mut detections: Vec<DetectionV1> = Vec::with_capacity(num_dets.min(MAX_DETECTIONS));

        let (scale, pad_left, pad_top) = geom.letterbox_params();
        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;

        for i in 0..num_dets {
            let off = i * per_det;
            let confidence = output[off + 4];
            if confidence < self.conf_threshold {
                break; // sorted by confidence; rest are lower
            }

            let raw_x1 = mana_geometry::transform::unletterbox(output[off], pad_left, scale) + ox;
            let raw_y1 = mana_geometry::transform::unletterbox(output[off + 1], pad_top, scale) + oy;
            let raw_x2 = mana_geometry::transform::unletterbox(output[off + 2], pad_left, scale) + ox;
            let raw_y2 = mana_geometry::transform::unletterbox(output[off + 3], pad_top, scale) + oy;

            let x1 = raw_x1.max(0.0).min(fw);
            let y1 = raw_y1.max(0.0).min(fh);
            let x2 = raw_x2.max(0.0).min(fw);
            let y2 = raw_y2.max(0.0).min(fh);

            // End2end output is xyxy; DetectionV1 stores cxcywh.
            let det_cx = (x1 + x2) / 2.0 / fw;
            let det_cy = (y1 + y2) / 2.0 / fh;
            let w = (x2 - x1) / fw;
            let h = (y2 - y1) / fh;

            detections.push(DetectionV1 {
                cx: det_cx,
                cy: det_cy,
                w: w.max(0.0),
                h: h.max(0.0),
                confidence,
                class_id: output[off + 5] as u16,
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
        output: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> DetectionBatchV1 {
        let detections = self.decode(output, geom);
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
}

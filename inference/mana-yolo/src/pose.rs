// mana-yolo/src/pose.rs — Classic YOLO pose decode.
// ==================================================
// Output: [1, 4 + num_classes + kpts, num_proposals]
//   kpts = kpt_shape[0] * kpt_shape[1]  (e.g. 17 * 3 = 51)
// Steps: box decode → per-class NMS with index tracking → keypoint extraction.
//
// Keypoints and boxes are mapped from model-input space → ROI space → full-frame
// space via RoiGeom, producing normalized coords (0..1), matching the DetectionV1
// and KeypointV1 ABI.

use mana_runtime::RoiGeom;
use mana_types::detection::DetectionV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::{KeypointV1, PoseBatchV1, PoseV1, MAX_KEYPOINTS, MAX_POSES};

pub struct ClassicYoloPose {
    num_classes: usize,
    num_keypoints: usize,
    kpt_dim: usize,
    conf_threshold: f32,
    nms_threshold: f32,
    kpt_threshold: f32,
    scratch: Vec<f32>,
}

impl ClassicYoloPose {
    pub fn new(
        num_classes: usize,
        num_keypoints: usize,
        kpt_dim: usize,
        conf_threshold: f32,
        nms_threshold: f32,
    ) -> Self {
        Self {
            num_classes,
            num_keypoints,
            kpt_dim,
            conf_threshold,
            nms_threshold,
            kpt_threshold: 0.5,
            scratch: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_kpt_threshold(mut self, t: f32) -> Self {
        self.kpt_threshold = t;
        self
    }

    pub fn decode_batch(
        &mut self,
        output: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> PoseBatchV1 {
        let poses = self.decode(output, geom);
        let count = poses.len().min(MAX_POSES) as u32;
        let mut batch = PoseBatchV1 {
            frame_id: header.frame_id,
            timestamp_ns: header.timestamp_ns,
            schema_version: PoseBatchV1::CURRENT_SCHEMA_VERSION,
            count,
            poses: [PoseV1::default(); MAX_POSES],
            _trailing_pad: 0,
        };
        for (i, pose) in poses.iter().take(MAX_POSES).enumerate() {
            batch.poses[i] = *pose;
        }
        batch
    }

    pub fn decode(&mut self, output: &[f32], geom: &RoiGeom) -> Vec<PoseV1> {
        let extra = self.num_keypoints * self.kpt_dim;
        let stride = 4 + self.num_classes + extra;

        if self.scratch.len() < output.len() {
            self.scratch.resize(output.len(), 0.0);
        }
        crate::transpose_into(output, stride, &mut self.scratch);
        let output = &self.scratch[..output.len()];

        // Letterbox geometry
        let (scale, pad_left, pad_top) = geom.letterbox_params();

        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;

        let num_proposals = output.len() / stride;

        // Step 1: box decode with index tracking
        let mut candidates: Vec<(DetectionV1, usize)> =
            Vec::with_capacity(num_proposals);

        for i in 0..num_proposals {
            let off = i * stride;
            let cx = output[off];
            let cy = output[off + 1];
            let w = output[off + 2];
            let h = output[off + 3];

            let class_scores = &output[off + 4..off + 4 + self.num_classes];
            let (class_id, &confidence) = class_scores
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or((0, &0.0));

            if confidence < self.conf_threshold {
                continue;
            }

            // Undo letterbox → full-frame pixel → normalize to 0..1
            let cx_f = ox + crate::unletterbox(cx, pad_left, scale);
            let cy_f = oy + crate::unletterbox(cy, pad_top, scale);
            let w_f = crate::unletterbox(w, 0.0, scale);
            let h_f = crate::unletterbox(h, 0.0, scale);

            candidates.push((
                DetectionV1 {
                    cx: (cx_f / fw).clamp(0.0, 1.0),
                    cy: (cy_f / fh).clamp(0.0, 1.0),
                    w: (w_f / fw).clamp(0.0, 1.0),
                    h: (h_f / fh).clamp(0.0, 1.0),
                    confidence,
                    class_id: class_id as u16,
                    _pad: 0,
                },
                off,
            ));
        }

        // Per-class NMS with index preservation
        let kept = mana_geometry::nms::nms_per_class_indexed(
            &mut candidates,
            self.nms_threshold,
            128,
        );

        // Step 2: keypoint extraction for each kept detection
        let mut poses: Vec<PoseV1> =
            Vec::with_capacity(kept.len().min(MAX_POSES));

        for (det, off) in kept.iter().take(MAX_POSES) {
            let kpt_start = off + 4 + self.num_classes;
            let num_kpts = self.num_keypoints.min(MAX_KEYPOINTS);

            let mut keypoints = [KeypointV1::default(); MAX_KEYPOINTS];
            let mut valid_count = 0u32;

            for (k, kp) in keypoints.iter_mut().enumerate().take(num_kpts) {
                let base = kpt_start + k * self.kpt_dim;
                let kx = output[base];
                let ky = output[base + 1];
                let kc = if self.kpt_dim >= 3 { output[base + 2] } else { 1.0 };

                if kc < self.kpt_threshold {
                    continue;
                }

                // Undo letterbox → full-frame pixel → normalize to 0..1
                let kx_f = ox + crate::unletterbox(kx, pad_left, scale);
                let ky_f = oy + crate::unletterbox(ky, pad_top, scale);

                *kp = KeypointV1 {
                    x: (kx_f / fw).clamp(0.0, 1.0),
                    y: (ky_f / fh).clamp(0.0, 1.0),
                    confidence: kc.clamp(0.0, 1.0),
                };
                valid_count += 1;
            }

            poses.push(PoseV1 {
                keypoints,
                confidence: det.confidence,
                count: valid_count,
            });
        }

        poses.truncate(MAX_POSES);
        poses
    }
}

// mana-rfdetr/src/pose.rs — RF-DETR keypoint detection decode.
// ===============================================================
// Inputs: boxes [1,Q,4], logits [1,Q,C], keypoints [1,Q,Kpadded,8].
// Global top-k → trace fusion score amplification → keypoint unletterbox.
//
// Keypoint encoding per point (8D):
//   [x, y, findable_logit, visible_logit, log_l11, l21, log_l22, class_logit]
//
// Trace fusion: amplifies score based on keypoint covariance uncertainty.
//   Σ = (L L^T)^-1,  trace(Σ) penalises high-uncertainty poses.

use mana_runtime::RoiGeom;
use mana_types::frame::RawFrameV1;
use mana_types::pose::{KeypointV1, PoseBatchV1, PoseV1, MAX_KEYPOINTS, MAX_POSES};

use crate::common::{select_global_topk, sigmoid, sigmoid_one};

const KP_DIM: usize = 8;
const MAX_KP: usize = 32;
const FUSION_ALPHA: f32 = 0.20;
const EPS: f32 = 1e-12;

#[derive(Debug, Clone)]
pub struct RFDetrPose {
    nk: usize,
    conf_threshold: f32,
    kpt_threshold: f32,
    imgsz: u32,
}

impl RFDetrPose {
    pub fn new(nk: usize, conf_threshold: f32) -> Self {
        Self { nk, conf_threshold, kpt_threshold: 0.3, imgsz: 576 }
    }

    #[must_use]
    pub fn with_kpt_threshold(mut self, t: f32) -> Self {
        self.kpt_threshold = t;
        self
    }

    #[must_use]
    pub fn with_imgsz(mut self, imgsz: u32) -> Self {
        self.imgsz = imgsz;
        self
    }

    pub fn kpt_threshold(&self) -> f32 {
        self.kpt_threshold
    }

    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    /// Decode three ONNX outputs into `PoseV1` values with trace fusion.
    pub fn decode(
        &self,
        boxes: &[f32],
        logits: &[f32],
        keypoints_in: &[f32],
        geom: &RoiGeom,
    ) -> Vec<PoseV1> {
        let per_box = 4;
        if boxes.len() < per_box || logits.len() < 2 || keypoints_in.is_empty() {
            return Vec::new();
        }
        let num_queries = boxes.len() / per_box;
        let num_output_classes = logits.len() / num_queries;
        if num_output_classes < 2 || num_queries == 0 {
            return Vec::new();
        }

        let kp_per_class = keypoints_in.len() / num_queries / num_output_classes / KP_DIM;
        if kp_per_class < self.nk {
            return Vec::new();
        }

        let scores = sigmoid(logits);
        let topk = select_global_topk(&scores, num_queries, num_output_classes, num_queries);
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

        let mut poses: Vec<PoseV1> = Vec::new();
        let mut trace_buf = TraceFusionBuf::new();

        for (score, class_id, query_idx) in topk {
            let kp_base = query_idx * num_output_classes * kp_per_class * KP_DIM
                + class_id * kp_per_class * KP_DIM;

            let amplified_score = trace_buf.compute(score, keypoints_in, kp_base, self.nk);
            if amplified_score <= self.conf_threshold {
                continue;
            }

            let mut keypoints = [KeypointV1::default(); MAX_KEYPOINTS];
            let mut valid_count = 0u32;

            for (k, kp) in keypoints.iter_mut().enumerate().take(self.nk) {
                let off = kp_base + k * KP_DIM;
                let kx_n = keypoints_in[off];
                let ky_n = keypoints_in[off + 1];
                let findable_logit = keypoints_in[off + 2];
                let findable = sigmoid_one(findable_logit);

                if findable < self.kpt_threshold {
                    continue;
                }

                let kx_px = mana_geometry::transform::unletterbox(kx_n * input_w, pad_left, scale) + ox;
                let ky_px = mana_geometry::transform::unletterbox(ky_n * input_h, pad_top, scale) + oy;

                *kp = KeypointV1 {
                    x: (kx_px / fw).clamp(0.0, 1.0),
                    y: (ky_px / fh).clamp(0.0, 1.0),
                    confidence: findable,
                };
                valid_count += 1;
            }

            poses.push(PoseV1 {
                keypoints,
                confidence: amplified_score,
                count: valid_count,
            });

            if poses.len() >= MAX_POSES {
                break;
            }
        }

        poses
    }

    pub fn decode_batch(
        &self,
        boxes: &[f32],
        logits: &[f32],
        keypoints_in: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> PoseBatchV1 {
        let poses = self.decode(boxes, logits, keypoints_in, geom);
        let count = poses.len().min(MAX_POSES) as u32;
        let mut batch = PoseBatchV1 {
            frame_id: header.frame_id,
            timestamp_ns: header.timestamp_ns,
            schema_version: PoseBatchV1::CURRENT_SCHEMA_VERSION,
            count,
            poses: [PoseV1::default(); MAX_POSES],
            _trailing_pad: 0,
        };
        for (i, p) in poses.into_iter().enumerate() {
            batch.poses[i] = p;
        }
        batch
    }
}

// ── Trace fusion ──────────────────────────────────────────────────

struct TraceFusionBuf {
    log_wt: [f32; MAX_KP],
    log_w: [f32; MAX_KP],
    count: usize,
}

impl TraceFusionBuf {
    fn new() -> Self {
        Self { log_wt: [0.0; MAX_KP], log_w: [0.0; MAX_KP], count: 0 }
    }

    fn compute(
        &mut self,
        score: f32,
        kp_data: &[f32],
        kp_base: usize,
        num_keypoints: usize,
    ) -> f32 {
        self.count = 0;

        for k in 0..num_keypoints {
            let off = kp_base + k * KP_DIM;
            let findable_logit = kp_data[off + 2];
            let findable = sigmoid_one(findable_logit);
            if findable <= 0.0 {
                continue;
            }

            let log_l11 = kp_data[off + 4];
            let l21 = kp_data[off + 5];
            let log_l22 = kp_data[off + 6];

            let log_trace = compute_log_trace(log_l11, l21, log_l22);
            let log_w = findable.max(EPS).ln();

            self.log_wt[self.count] = log_w + log_trace;
            self.log_w[self.count] = log_w;
            self.count += 1;
        }

        if self.count == 0 {
            return score;
        }

        let log_sum_wt = logsumexp(&self.log_wt[..self.count]);
        let log_sum_w = logsumexp(&self.log_w[..self.count]);
        let log_mean_trace = log_sum_wt - log_sum_w;

        let amplified = score * (-FUSION_ALPHA * log_mean_trace).exp();
        amplified / (1.0 + amplified)
    }
}

fn compute_log_trace(log_l11: f32, l21: f32, log_l22: f32) -> f32 {
    let log_t1 = -2.0 * log_l11;
    let log_t2 = -2.0 * log_l22;
    let log_t3 = 2.0 * l21.abs().max(EPS).ln() + log_t1 + log_t2;
    let max_log = log_t1.max(log_t2).max(log_t3);
    if max_log.is_infinite() {
        return max_log;
    }
    max_log + ((log_t1 - max_log).exp() + (log_t2 - max_log).exp() + (log_t3 - max_log).exp()).ln()
}

fn logsumexp(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max.is_infinite() {
        return max;
    }
    let sum: f32 = values.iter().map(|v| (v - max).exp()).sum();
    max + sum.ln()
}

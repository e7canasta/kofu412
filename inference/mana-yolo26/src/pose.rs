// mana-yolo26/src/pose.rs — End-to-End YOLO pose decode.
// =======================================================
// Output: [1, max_det, 6 + nk*kpt_dim]
// Layout: x1, y1, x2, y2, conf, cls, then nk keypoints (each kpt_dim values).
// NMS already baked in. COCO default: nk=17, kpt_dim=3 (x, y, conf).

use mana_runtime::RoiGeom;
use mana_types::frame::RawFrameV1;
use mana_types::pose::{KeypointV1, PoseBatchV1, PoseV1, MAX_KEYPOINTS, MAX_POSES};

#[derive(Debug, Clone)]
pub struct End2EndYoloPose {
    nk: usize,
    kpt_dim: usize,
    conf_threshold: f32,
    kpt_threshold: f32,
}

impl End2EndYoloPose {
    pub fn new(nk: usize, kpt_dim: usize, conf_threshold: f32) -> Self {
        Self { nk, kpt_dim, conf_threshold, kpt_threshold: 0.3 }
    }

    #[must_use]
    pub fn with_kpt_threshold(mut self, t: f32) -> Self {
        self.kpt_threshold = t;
        self
    }

    pub fn kpt_threshold(&self) -> f32 {
        self.kpt_threshold
    }

    /// Decode poses from end-to-end output.
    ///
    /// Returns `PoseV1` with normalized coords (0..1) in full-frame space.
    pub fn decode(&self, output: &[f32], geom: &RoiGeom) -> Vec<PoseV1> {
        let feats = 6 + self.nk * self.kpt_dim;
        let max_det = output.len() / feats;
        if max_det == 0 {
            return Vec::new();
        }

        let (scale, pad_left, pad_top) = geom.letterbox_params();
        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;

        let mut poses: Vec<PoseV1> = Vec::with_capacity(max_det.min(MAX_POSES));

        for i in 0..max_det {
            let base = i * feats;
            let conf = output[base + 4];
            if conf < self.conf_threshold {
                break; // sorted by confidence
            }

            // Keypoint decode: compact valid ones to front of array
            let kstart = base + 6;
            let num_kpts = self.nk.min(MAX_KEYPOINTS);

            let mut keypoints = [KeypointV1::default(); MAX_KEYPOINTS];
            let mut valid_count = 0u32;

            for (k, kp) in keypoints.iter_mut().enumerate().take(num_kpts) {
                let off = kstart + k * self.kpt_dim;
                let kx_raw = mana_geometry::transform::unletterbox(output[off], pad_left, scale) + ox;
                let ky_raw = mana_geometry::transform::unletterbox(output[off + 1], pad_top, scale) + oy;
                let kconf = if self.kpt_dim >= 3 { output[off + 2] } else { 1.0 };

                if kconf < self.kpt_threshold {
                    continue;
                }

                *kp = KeypointV1 {
                    x: (kx_raw / fw).clamp(0.0, 1.0),
                    y: (ky_raw / fh).clamp(0.0, 1.0),
                    confidence: kconf.clamp(0.0, 1.0),
                };
                valid_count += 1;
            }

            poses.push(PoseV1 {
                keypoints,
                confidence: conf,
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
        for (i, p) in poses.iter().take(MAX_POSES).enumerate() {
            batch.poses[i] = *p;
        }
        batch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_output_returns_empty() {
        let decoder = End2EndYoloPose::new(17, 3, 0.4);
        let geom = RoiGeom {
            frame_w: 640, frame_h: 480,
            ox: 0, oy: 0, rw: 640, rh: 480,
            input_w: 640, input_h: 640,
        };
        let result = decoder.decode(&[], &geom);
        assert!(result.is_empty());
    }
}

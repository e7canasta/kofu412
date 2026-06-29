// mana-track/src/tracker/multimodal.rs — pose + segmentation fusion.
//
// Both methods enrich existing confirmed person tracks with extra modalities
// via greedy bbox-IoU association. They never create tracks — detection is
// the only track source; pose/segment only decorate.

use mana_types::entity::{KeypointWireV1, MASK_ENCODING_COMPACT_MASK, MAX_KEYPOINTS};
use mana_types::pose::PoseV1;
use mana_types::segmentation::{CompactMaskHeader, SegmentV1};
use crate::kalman::KalmanFilter;
use super::geometry::{compute_keypoint_bbox, iou_cxcywh};
use super::Tracker;

impl<K: KalmanFilter> Tracker<K> {
    /// Associate segmentation masks with confirmed tracks via bbox IoU.
    ///
    /// Greedy one-to-one assignment: each `SegmentV1` is matched to the
    /// best-overlapping confirmed person track with IoU ≥ threshold.  The
    /// CompactMask payload bytes are stored on the track and shipped in the
    /// EntityBatchV1 variable tail.
    pub fn associate_segments(
        &mut self,
        timestamp_ns: i64,
        frame_w: u32,
        frame_h: u32,
        segments: &[SegmentV1],
        payloads: &[&[u8]],
    ) {
        self.last_frame_w = frame_w;
        self.last_frame_h = frame_h;
        let threshold = self.params.mask_iou_threshold;
        let mut assigned = vec![false; self.tracks.len()];

        for (seg, payload) in segments.iter().zip(payloads.iter().copied()) {
            // Parse + validate the CompactMask header through the single uapi
            // accessor (bounds + overflow checked, unaligned-safe, never panics).
            let Some((mask_hdr, total_payload)) = CompactMaskHeader::parse(payload) else {
                continue;
            };

            // Segment bbox is already normalised centre-format
            let scx = seg.cx;
            let scy = seg.cy;
            let sw = seg.w;
            let sh = seg.h;

            if !scx.is_finite() || !scy.is_finite() || !sw.is_finite() || !sh.is_finite() {
                continue;
            }
            if sw <= 0.0 || sh <= 0.0 {
                continue;
            }

            let mut best_idx: Option<usize> = None;
            let mut best_iou = threshold;

            for (ti, track) in self.tracks.iter().enumerate() {
                if assigned[ti] {
                    continue;
                }
                if track.class_id != 0 {
                    continue;
                }
                if !track.confirmer.is_confirmed() {
                    continue;
                }
                let (tcx, tcy, tw, th) = track.bbox_cxcywh();
                let iou = iou_cxcywh(scx, scy, sw, sh, tcx, tcy, tw, th);
                if iou > best_iou {
                    best_iou = iou;
                    best_idx = Some(ti);
                }
            }

            if let Some(ti) = best_idx {
                assigned[ti] = true;
                let track = &mut self.tracks[ti];
                track.mask_timestamp_ns = timestamp_ns;
                track.mask_offset_x = mask_hdr.offset_x;
                track.mask_offset_y = mask_hdr.offset_y;
                track.mask_num_counts = mask_hdr.num_counts;
                track.mask_width = seg.mask_width;
                track.mask_height = seg.mask_height;
                track.mask_encoding = MASK_ENCODING_COMPACT_MASK;
                // Reuse allocation: clear + extend avoids per-tick Vec alloc
                // for established tracks with stable mask sizes.
                track.compact_mask_bytes.clear();
                track.compact_mask_bytes.extend_from_slice(&payload[..total_payload]);
            }
        }
    }

    pub fn associate_poses(&mut self, timestamp_ns: i64, poses: &[PoseV1]) {
        let mut assigned = vec![false; self.tracks.len()];

        for pose in poses {
            let kp_bbox = compute_keypoint_bbox(&pose.keypoints, pose.count);
            let (pk_cx, pk_cy, pk_w, pk_h) = match kp_bbox {
                Some(b) => b,
                None => continue,
            };

            let mut best_idx: Option<usize> = None;
            let mut best_iou = self.params.pose_iou_threshold;

            for (ti, track) in self.tracks.iter().enumerate() {
                if assigned[ti] {
                    continue;
                }
                if track.class_id != 0 {
                    continue;
                }
                let (tcx, tcy, tw, th) = track.bbox_cxcywh();
                let iou = iou_cxcywh(pk_cx, pk_cy, pk_w, pk_h, tcx, tcy, tw, th);
                if iou > best_iou {
                    best_iou = iou;
                    best_idx = Some(ti);
                }
            }

            if let Some(ti) = best_idx {
                assigned[ti] = true;
                let track = &mut self.tracks[ti];
                for (dst, src) in track.keypoints.iter_mut().zip(pose.keypoints.iter()) {
                    *dst = KeypointWireV1::from(*src);
                }
                track.keypoint_count = (pose.count as u8).min(MAX_KEYPOINTS as u8);
                track.pose_timestamp_ns = timestamp_ns;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tracker::fixtures::*;
    use crate::tracker::{Tracker, ENTITY_BATCH_HEADER_SIZE};
    use mana_types::detection::DetectionV1;
    use mana_types::entity::{EntityBatchV1, MASK_ENCODING_COMPACT_MASK};
    use mana_types::segmentation::SegmentV1;

    #[test]
    fn pose_keypoints_in_entity_batch() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let pose = pose(&[(0.45, 0.45, 0.95), (0.55, 0.55, 0.95)], None);
        tracker.associate_poses(1000, &[pose]);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 1);
        let e = &batch.entities[0];
        assert_eq!(e.keypoint_count, 2);
        assert!(e.keypoints[0].confidence > 0.0);
        assert!((e.keypoints[0].x - 0.45).abs() < 0.01);
    }

    #[test]
    fn pose_association_respects_iou_threshold() {
        let mut tracker = Tracker::new(crate::config::TrackerParams {
            pose_iou_threshold: 0.8,
            ..default_params()
        });
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let pose_far = pose(&[(0.1, 0.1, 0.9), (0.15, 0.15, 0.9)], None);
        tracker.associate_poses(1000, &[pose_far]);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entities[0].keypoint_count, 0);
    }

    #[test]
    fn pose_association_high_iou() {
        let mut tracker = Tracker::new(crate::config::TrackerParams {
            pose_iou_threshold: 0.3,
            ..default_params()
        });
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let pose_overlap = pose(&[(0.45, 0.45, 0.9), (0.55, 0.55, 0.9)], None);
        tracker.associate_poses(2000, &[pose_overlap]);
        let batch = tracker.build_entity_batch(0, 0);
        let e = &batch.entities[0];
        assert_eq!(e.keypoint_count, 2);
        assert_eq!(e.pose_timestamp_ns, 2000);
    }

    #[test]
    fn pose_timestamp_persists_on_entity() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let pose = pose(&[(0.45, 0.45, 0.9), (0.55, 0.55, 0.9)], None);
        tracker.associate_poses(42_000_000_000, &[pose]);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entities[0].pose_timestamp_ns, 42_000_000_000);
    }

    #[test]
    fn pose_not_assigned_to_furniture_track() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            let chair = DetectionV1 {
                cx: 0.5, cy: 0.5, w: 0.1, h: 0.2,
                confidence: 0.9, class_id: 56, _pad: 0,
            };
            tracker.update_with_dt(&[chair], 1.0);
        }
        let pose_person = pose(&[(0.45, 0.45, 0.9), (0.55, 0.55, 0.9)], None);
        tracker.associate_poses(1000, &[pose_person]);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entities[0].keypoint_count, 0);
    }

    /// Detection + pose + segment all flow into the same track.
    /// Verifies the full multi-input fusion path: detection creates the
    /// track, pose enriches keypoints, segmentation adds a compact mask.
    #[test]
    fn multi_input_fusion_detection_pose_segment() {
        let mut tracker = Tracker::new(crate::config::TrackerParams {
            pose_iou_threshold: 0.3,
            ..default_params()
        });
        // Confirm a person track via detection
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        // Associate overlapping pose
        let pose_overlap = pose(&[(0.45, 0.45, 0.9), (0.55, 0.55, 0.9)], None);
        tracker.associate_poses(3000, &[pose_overlap]);
        // Associate overlapping segment
        let mask_bytes = compact_mask_payload(100, 50, &[3, 5, 7]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payloads: &[&[u8]] = &[&mask_bytes];
        tracker.associate_segments(3000, 1920, 1080, &[seg], payloads);
        // Build entity batch — should have both keypoints and mask
        let tail = tracker.entity_tail_bytes();
        let mut buf = vec![0u8; ENTITY_BATCH_HEADER_SIZE + tail];
        tracker.fill_entity_batch_with_tail(&mut buf, 42, 3000);
        let hdr: &EntityBatchV1 = bytemuck::from_bytes(&buf[..ENTITY_BATCH_HEADER_SIZE]);
        assert_eq!(hdr.entity_count, 1);
        let e = &hdr.entities[0];
        // Detection data
        assert!((e.cx - 0.5).abs() < 0.1);
        assert!((e.cy - 0.5).abs() < 0.1);
        // Pose data
        assert_eq!(e.keypoint_count, 2);
        assert_eq!(e.pose_timestamp_ns, 3000);
        // Segment data
        assert_eq!(e.mask_encoding, MASK_ENCODING_COMPACT_MASK);
        assert_ne!(e.mask_num_counts, 0);
    }

    #[test]
    fn associate_segment_assigns_mask_to_matching_track() {
        let mut tracker = Tracker::new(default_params());
        // Create a confirmed person track at (0.5, 0.5)
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[3, 5, 7]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;

        tracker.associate_segments(1_000_000_000, 1920, 1080, &[seg], &[payload]);

        let tail = tracker.entity_tail_bytes();
        assert!(tail > 0, "mask payload should contribute to tail size");

        let mut buf = vec![0u8; ENTITY_BATCH_HEADER_SIZE + tail];
        tracker.fill_entity_batch_with_tail(&mut buf, 42, 1000);
        let hdr: &EntityBatchV1 = bytemuck::from_bytes(&buf[..ENTITY_BATCH_HEADER_SIZE]);
        assert_eq!(hdr.frame_id, 42);
        assert_eq!(hdr.frame_w, 1920);
        assert_eq!(hdr.frame_h, 1080);
        assert_eq!(hdr.entity_count, 1);

        let entity = &hdr.entities[0];
        assert_eq!(entity.mask_encoding, MASK_ENCODING_COMPACT_MASK);
        // First entity's mask starts at offset 0 (right after the header)
        assert_eq!(entity.mask_offset, 0);
        // Verify payload bytes were copied to tail
        let tail_start = ENTITY_BATCH_HEADER_SIZE + entity.mask_offset as usize;
        assert_eq!(&buf[tail_start..tail_start + mask_bytes.len()], mask_bytes.as_slice());
    }

    #[test]
    fn associate_segment_skips_non_person_track() {
        let mut tracker = Tracker::new(default_params());
        // Create a furniture track (class_id=56, not person)
        for _ in 0..5 {
            tracker.update_with_dt(&[DetectionV1 {
                cx: 0.5, cy: 0.5, w: 0.1, h: 0.2,
                confidence: 0.9, class_id: 56, _pad: 0,
            }], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[1, 2]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;

        tracker.associate_segments(1000, 1920, 1080, &[seg], &[payload]);
        assert_eq!(tracker.entity_tail_bytes(), 0);
    }

    #[test]
    fn associate_segment_skips_unconfirmed_track() {
        let mut tracker = Tracker::new(default_params());
        // Single frame — track is still tentative
        tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        let mask_bytes = compact_mask_payload(100, 50, &[1]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;

        tracker.associate_segments(1000, 1920, 1080, &[seg], &[payload]);
        assert_eq!(tracker.entity_tail_bytes(), 0);
    }

    #[test]
    fn associate_segment_ignores_nan_bbox() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[1]);
        let seg = SegmentV1 {
            cx: f32::NAN, cy: 0.5, w: 0.1, h: 0.2,
            ..segment(0.5, 0.5, 0.1, 0.2, 0)
        };
        let payload: &[u8] = &mask_bytes;

        tracker.associate_segments(1000, 1920, 1080, &[seg], &[payload]);
        assert_eq!(tracker.entity_tail_bytes(), 0, "NaN bbox should be gated");
    }

    #[test]
    fn frame_dims_forwarded_from_segmentation_to_entity_batch() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[1]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;

        tracker.associate_segments(1000, 1280, 720, &[seg], &[payload]);

        let tail = tracker.entity_tail_bytes();
        let mut buf = vec![0u8; ENTITY_BATCH_HEADER_SIZE + tail];
        tracker.fill_entity_batch_with_tail(&mut buf, 0, 0);
        let hdr: &EntityBatchV1 = bytemuck::from_bytes(&buf[..ENTITY_BATCH_HEADER_SIZE]);
        assert_eq!(hdr.frame_w, 1280);
        assert_eq!(hdr.frame_h, 720);
    }
}

// mana-track/src/tracker/track.rs — per-entity state accessors.
//
// `Track` is defined in the parent module (so all submodules can reach its
// private fields); this file holds the read-only projections used by the
// state machine (`bbox_cxcywh`) and the wire serializer (`to_entity`).

use mana_types::entity::{EntityV1, TRACK_STATUS_COASTING, TRACK_STATUS_CONFIRMED,
    TRACK_STATUS_TENTATIVE};
use crate::kalman::KalmanFilter;
use super::Track;

impl<K: KalmanFilter> Track<K> {
    pub(super) fn bbox_cxcywh(&self) -> (f32, f32, f32, f32) {
        (self.kalman.cx(), self.kalman.cy(), self.last_w, self.last_h)
    }

    pub(super) fn to_entity(&self) -> EntityV1 {
        EntityV1 {
            track_id: self.id,
            cx: self.kalman.cx(),
            cy: self.kalman.cy(),
            w: self.last_w,
            h: self.last_h,
            confidence: self.smoothed_confidence,
            vx: self.kalman.vx(),
            vy: self.kalman.vy(),
            class_id: self.class_id,
            age_frames: self.age_frames,
            missed_frames: self.missed_frames,
            status: if self.confirmer.is_confirmed() {
                if self.missed_frames > 0 {
                    TRACK_STATUS_COASTING
                } else {
                    TRACK_STATUS_CONFIRMED
                }
            } else {
                TRACK_STATUS_TENTATIVE
            },
            keypoints: self.keypoints,
            keypoint_count: self.keypoint_count,
            pose_timestamp_ns: self.pose_timestamp_ns,
            mask_timestamp_ns: self.mask_timestamp_ns,
            mask_offset_x: self.mask_offset_x,
            mask_offset_y: self.mask_offset_y,
            mask_offset: 0, // filled by the batch writer during tail assembly
            mask_num_counts: self.mask_num_counts,
            mask_width: self.mask_width,
            mask_height: self.mask_height,
            mask_encoding: self.mask_encoding,
            ..Default::default()
        }
    }
}

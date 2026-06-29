// mana-track/src/tracker — Object tracker: IoU association,
// Kalman smoothing, M-de-N confirmation.
//
// Design (informed by single-room, 1–2 fps, 1–2 person context):
//
// - Greedy association (not Hungarian) — with N ≤ 2 the O(n²)
//   scan is faster than building a cost matrix + Kuhn-Munkres.
// - Kalman 4-state [cx,cy,vx,vy] in normalised coords — a fixed
//   camera makes pixel→norm conversion unnecessary.
// - Killed tracks are removed eagerly via retain() — no unbounded
//   growth.
// - ConfidenceGate runs before Kalman so junk is never fed to
//   the filter.
//
// Module layout: this file is the facade + shared data model. The
// `Tracker`/`Track` structs live here (in the ancestor module) so the
// descendant submodules can reach their private fields without widening
// visibility. Behaviour is split by responsibility:
//
// - `geometry`     — pure bbox math (IoU, keypoint bbox).
// - `track`        — per-entity state accessors (`Track`).
// - `core`         — the association/confirm/GC state machine.
// - `multimodal`   — pose + segmentation association.
// - `entity_batch` — `/Entity` wire serialization.

use mana_types::entity::{KeypointWireV1, MAX_KEYPOINTS};
use crate::config::TrackerParams;
use crate::confirm::ConfirmCounter;
use crate::kalman::{BboxKalman, KalmanFilter};

mod geometry;
mod track;
mod core;
mod multimodal;
mod entity_batch;

pub use entity_batch::{ENTITY_BATCH_HEADER_SIZE, ENTITY_BATCH_MAX_PAYLOAD};

/// Per-entity tracker state.
struct Track<K: KalmanFilter> {
    id: u64,
    class_id: u16,
    kalman: K,
    confirmer: ConfirmCounter,
    age_frames: u32,
    missed_frames: u32,
    smoothed_confidence: f32,
    last_w: f32,
    last_h: f32,

    // ── Multi-modal (P1.1) ─────────────────────────────────
    keypoints: [KeypointWireV1; MAX_KEYPOINTS],
    keypoint_count: u8,
    pose_timestamp_ns: i64,

    // ── Segmentation (P1-post) ─────────────────────────────
    mask_timestamp_ns: i64,
    mask_offset_x: u32,
    mask_offset_y: u32,
    mask_num_counts: u32,
    mask_width: u16,
    mask_height: u16,
    mask_encoding: u8,
    /// Raw CompactMask wire-format payload (12 + 4 * num_counts bytes).
    compact_mask_bytes: Vec<u8>,
}

/// The tracker — accumulates entity state across frames.
///
/// Generic over its Kalman smoother via [`KalmanFilter`]. Production uses the
/// default `BboxKalman` (constructed with [`Tracker::new`]); the parity bench
/// instantiates `Tracker::<SignalKalman>::with_kalman(..)` to compare filters
/// under identical association/confirm/GC logic.
pub struct Tracker<K: KalmanFilter = BboxKalman> {
    tracks: Vec<Track<K>>,
    next_id: u64,
    params: TrackerParams,
    last_timestamp_ns: Option<i64>,
    last_frame_id: u64,
    last_dt: f32,
    /// Track creations refused because `MAX_TRACKS` was hit — observable
    /// backpressure, never silent (ADR-006 truncation discipline).
    tracks_dropped: u64,
    /// Most recent segmentation frame dimensions (pixels). Forwarded to
    /// EntityBatchV1 so consumers can interpret `mask_offset_{x,y}`.
    last_frame_w: u32,
    last_frame_h: u32,
}

impl Tracker<BboxKalman> {
    /// Construct the production tracker (in-tree `BboxKalman` smoother).
    pub fn new(params: TrackerParams) -> Self {
        Self::with_kalman(params)
    }
}

#[cfg(test)]
pub(crate) mod fixtures {
    use crate::config::TrackerParams;
    use mana_types::detection::DetectionV1;
    use mana_types::pose::{KeypointV1, PoseV1};
    use mana_types::entity::MAX_KEYPOINTS;
    use mana_types::segmentation::SegmentV1;

    pub fn default_params() -> TrackerParams {
        TrackerParams {
            confidence_floor: 0.3,
            iou_threshold: 0.15,
            dist_threshold: 1.5,
            confirm_window: 3,
            confirm_min_present: 2,
            max_age_frames: 10,
            ..Default::default()
        }
    }

    pub fn det(cx_val: f32, cy_val: f32, conf: f32) -> DetectionV1 {
        DetectionV1 {
            cx: cx_val, cy: cy_val, w: 0.1, h: 0.2,
            confidence: conf, class_id: 0, _pad: 0,
        }
    }

    pub fn pose(keys: &[(f32, f32, f32)], count_override: Option<u32>) -> PoseV1 {
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        let count = count_override.unwrap_or(keys.len() as u32);
        for (i, &(x, y, c)) in keys.iter().enumerate() {
            if i >= MAX_KEYPOINTS { break; }
            kps[i] = KeypointV1 { x, y, confidence: c };
        }
        PoseV1 { keypoints: kps, confidence: 0.9, count }
    }

    pub fn compact_mask_payload(offset_x: u32, offset_y: u32, counts: &[u32]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(12 + 4 * counts.len());
        payload.extend_from_slice(&offset_x.to_ne_bytes());
        payload.extend_from_slice(&offset_y.to_ne_bytes());
        payload.extend_from_slice(&(counts.len() as u32).to_ne_bytes());
        for c in counts {
            payload.extend_from_slice(&c.to_ne_bytes());
        }
        payload
    }

    pub fn segment(cx: f32, cy: f32, w: f32, h: f32, class_id: u16) -> SegmentV1 {
        SegmentV1 {
            cx, cy, w, h,
            class_id,
            confidence: 0.9,
            mask_width: (w * 1920.0) as u16,
            mask_height: (h * 1080.0) as u16,
            mask_encoding: 2, // MASK_ENCODING_COMPACT_MASK as u32
            mask_bytes: 0, // filled below
            ..Default::default()
        }
    }
}

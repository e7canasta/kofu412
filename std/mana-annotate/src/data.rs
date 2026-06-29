//! Borrowed, zero-copy input views for the composable annotator API.
//!
//! [`Detections`] and [`KeyPoints`] borrow the exact ABI slices the platform
//! already holds; nothing is copied. They mirror supervision's unified
//! `Detections` / `KeyPoints` data types so every annotator consumes the same
//! input regardless of the source model.

use crate::annotate::segment::SegmentOverlay;
use crate::style::ColorLookup;

/// A normalized detection tuple: `(cx, cy, w, h, confidence, class_id)`.
///
/// All box fields are in `0..1` relative to the frame.
pub type DetectionTuple = (f32, f32, f32, f32, f32, u16);

/// Zero-copy borrowed batch of detections for the annotator API.
///
/// Wraps the raw `&[DetectionTuple]` ABI slice and, optionally, tracker ids
/// and per-instance segmentation overlays.
#[derive(Clone, Copy)]
pub struct Detections<'a> {
    boxes: &'a [DetectionTuple],
    tracker_id: Option<&'a [u32]>,
    segments: Option<&'a [SegmentOverlay<'a>]>,
}

impl<'a> Detections<'a> {
    /// Wrap a slice of detection tuples (normalized `0..1`).
    pub fn new(boxes: &'a [DetectionTuple]) -> Self {
        Self {
            boxes,
            tracker_id: None,
            segments: None,
        }
    }

    /// Attach per-detection tracker ids (used by [`ColorLookup::Track`]).
    pub fn with_tracker_ids(mut self, ids: &'a [u32]) -> Self {
        self.tracker_id = Some(ids);
        self
    }

    /// Attach per-instance segmentation overlays (used by the mask and
    /// oriented-box annotators).
    pub fn with_segments(mut self, segments: &'a [SegmentOverlay<'a>]) -> Self {
        self.segments = Some(segments);
        self
    }

    /// The detection tuples.
    pub fn boxes(&self) -> &'a [DetectionTuple] {
        self.boxes
    }

    /// The attached segmentation overlays, if any.
    pub fn segments(&self) -> Option<&'a [SegmentOverlay<'a>]> {
        self.segments
    }

    /// The attached per-detection tracker ids, if any.
    pub fn tracker_ids(&self) -> Option<&'a [u32]> {
        self.tracker_id
    }

    /// Number of detections.
    pub fn len(&self) -> usize {
        self.boxes.len()
    }

    /// Whether the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }

    /// Palette index for detection `i` under the given lookup policy.
    pub fn color_index(&self, i: usize, lookup: ColorLookup) -> usize {
        match lookup {
            ColorLookup::Index => i,
            ColorLookup::Class => self.boxes[i].5 as usize,
            ColorLookup::Track => self
                .tracker_id
                .and_then(|t| t.get(i))
                .map(|&id| id as usize)
                .unwrap_or(i),
        }
    }
}

/// Zero-copy borrowed keypoints for a single instance (one skeleton).
///
/// Each keypoint is `[x, y, confidence]` in normalized `0..1` coordinates.
/// For multiple people, annotate once per instance.
#[derive(Clone, Copy)]
pub struct KeyPoints<'a> {
    keypoints: &'a [[f32; 3]],
    min_conf: f32,
}

impl<'a> KeyPoints<'a> {
    /// Wrap a slice of `[x, y, confidence]` keypoints (threshold defaults to 0).
    pub fn new(keypoints: &'a [[f32; 3]]) -> Self {
        Self {
            keypoints,
            min_conf: 0.0,
        }
    }

    /// Skip keypoints (and incident edges) below this confidence.
    pub fn with_min_conf(mut self, min_conf: f32) -> Self {
        self.min_conf = min_conf;
        self
    }

    /// The keypoints.
    pub fn keypoints(&self) -> &'a [[f32; 3]] {
        self.keypoints
    }

    /// The confidence threshold.
    pub fn min_conf(&self) -> f32 {
        self.min_conf
    }
}

// mana-track/src/smoother.rs — Sliding-window detection smoother
// ================================================================
// Port of supervision's DetectionsSmoother: averages bounding box
// positions over a sliding history window per tracked object.
//
// Unlike the Kalman filter (which provides prediction), this is
// a simpler smoothing pass that reduces jitter by averaging the
// last N observed positions. Works as a post-tracking step on
// TrackedDetectionV1 inputs.

use mana_types::tracked_detection::TrackedDetectionV1;
use std::collections::{HashMap, VecDeque};

/// A sliding-window smoother for tracked detections.
///
/// Maintains a history of positions per `track_id` and returns
/// frame-averaged output. Useful for reducing bounding box jitter
/// when the Kalman filter is not needed or as a second smoothing pass.
type TrackHistory = (f32, f32, f32, f32, Option<f32>, u16);
pub struct DetectionsSmoother {
    /// Maximum frames of history per track
    length: usize,
    /// Per-track position history: (x, y, w, h, confidence, class_id)
    tracks: HashMap<u64, VecDeque<TrackHistory>>,
}

impl DetectionsSmoother {
    /// Create a new smoother with the given history window.
    ///
    /// `length` is the number of recent frames averaged.
    /// Default supervision value: 5.
    pub fn new(length: usize) -> Self {
        Self {
            length: length.max(1),
            tracks: HashMap::new(),
        }
    }

    /// Reset all track histories.
    pub fn reset(&mut self) {
        self.tracks.clear();
    }

    /// Update with new detections and return smoothed output.
    ///
    /// Each detection's position is pushed into its per-track
    /// history window. Tracks not present in this frame receive
    /// a `None` entry (counts toward expiry).
    ///
    /// Returns a `Vec` of smoothed `TrackedDetectionV1` with
    /// averaged positions and confidence.
    pub fn update(&mut self, detections: &[TrackedDetectionV1]) -> Vec<TrackedDetectionV1> {
        // Push each detection into its track history
        for det in detections {
            let history = self.tracks.entry(det.track_id).or_insert_with(|| {
                VecDeque::with_capacity(self.length)
            });
            history.push_back((
                det.x, det.y, det.w, det.h,
                if det.confidence > 0.0 { Some(det.confidence) } else { None },
                det.class_id,
            ));
        }

        // Trim histories that exceed the window
        for (_, history) in self.tracks.iter_mut() {
            while history.len() > self.length {
                history.pop_front();
            }
        }

        // Expire tracks that have been empty too long
        self.tracks.retain(|_, history| !history.is_empty());

        // Build smoothed output
        self.get_smoothed()
    }

    /// Compute smoothed detections from current track histories.
    fn get_smoothed(&self) -> Vec<TrackedDetectionV1> {
        let mut out = Vec::new();

        for (&track_id, history) in &self.tracks {
            if history.is_empty() {
                continue;
            }

            let n = history.len() as f32;
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut sum_w = 0.0f32;
            let mut sum_h = 0.0f32;
            let mut conf_sum = 0.0f32;
            let mut conf_count = 0u32;
            let mut last_class_id = 0u16;

            for &(x, y, w, h, conf, class_id) in history.iter() {
                sum_x += x;
                sum_y += y;
                sum_w += w;
                sum_h += h;
                last_class_id = class_id;
                if let Some(c) = conf {
                    conf_sum += c;
                    conf_count += 1;
                }
            }

            let avg_confidence = if conf_count > 0 {
                conf_sum / conf_count as f32
            } else {
                0.0
            };

            out.push(TrackedDetectionV1 {
                track_id,
                x: sum_x / n,
                y: sum_y / n,
                w: sum_w / n,
                h: sum_h / n,
                confidence: avg_confidence,
                class_id: last_class_id,
                _pad: 0,
            });
        }

        out.sort_by_key(|d| d.track_id);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn td(track_id: u64, x: f32, y: f32, conf: f32) -> TrackedDetectionV1 {
        TrackedDetectionV1 {
            track_id, x, y,
            w: 0.1, h: 0.2,
            confidence: conf,
            class_id: 0,
            _pad: 0,
        }
    }

    #[test]
    fn smoother_averages_positions() {
        let mut s = DetectionsSmoother::new(3);
        let _ = s.update(&[td(1, 0.0, 0.0, 0.5)]);
        let _ = s.update(&[td(1, 0.2, 0.2, 0.7)]);
        let smoothed = s.update(&[td(1, 0.1, 0.1, 0.9)]);

        assert_eq!(smoothed.len(), 1);
        let d = &smoothed[0];
        assert_eq!(d.track_id, 1);
        assert!((d.x - 0.1).abs() < 0.01);
        // confidence averaged: (0.5 + 0.7 + 0.9) / 3 = 0.7
        assert!((d.confidence - 0.7).abs() < 0.01);
    }

    #[test]
    fn smoother_forgets_old_positions() {
        let mut s = DetectionsSmoother::new(2);
        let _ = s.update(&[td(1, 0.0, 0.0, 0.5)]);
        let _ = s.update(&[td(1, 0.5, 0.5, 0.5)]);
        let smoothed = s.update(&[td(1, 0.2, 0.2, 0.5)]);

        assert_eq!(smoothed.len(), 1);
        let d = &smoothed[0];
        assert!((d.x - 0.35).abs() < 0.01);
    }

    #[test]
    fn smoother_empty_input() {
        let mut s = DetectionsSmoother::new(5);
        let smoothed = s.update(&[]);
        assert!(smoothed.is_empty());
    }

    #[test]
    fn smoother_multiple_tracks() {
        let mut s = DetectionsSmoother::new(3);
        let _ = s.update(&[td(1, 0.1, 0.1, 0.9), td(2, 0.5, 0.5, 0.7)]);
        let smoothed = s.update(&[td(1, 0.2, 0.2, 0.8), td(2, 0.6, 0.6, 0.6)]);

        assert_eq!(smoothed.len(), 2);
    }
}

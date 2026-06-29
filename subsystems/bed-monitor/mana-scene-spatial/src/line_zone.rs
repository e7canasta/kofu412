// mana-scene-spatial/src/line_zone.rs — Line crossing detection
// ==============================================================
// Tracks objects crossing a directed line using cross_product (signed area)
// from mana-geometry. Coordinates are centre-format (cx, cy, w, h),
// converted to corners for anchor-based triggering.
//
// Wired into mana-scene-spatial main loop for line-type ROIs.

use crate::bbox::HasBbox;
use crate::roi::TriggeringAnchor;
use mana_geometry::polygon::cross_product;
use std::collections::{HashMap, VecDeque};

/// Direction of a line crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossingDirection {
    In,
    Out,
}

/// A line crossing event for a specific detection index.
#[derive(Debug, Clone)]
pub struct CrossingEvent {
    pub detection_index: usize,
    pub direction: CrossingDirection,
}

/// Track objects crossing a directed line segment.
///
/// Uses the 2D cross product to determine which side of
/// the line each detection anchor is on. Maintains a
/// per-object crossing history to suppress flicker.
#[derive(Debug, Clone)]
pub struct LineZone {
    start_x: f32,
    start_y: f32,
    end_x: f32,
    end_y: f32,
    limit_x: f32,
    limit_y: f32,
    is_valid: bool,
    anchors: Vec<TriggeringAnchor>,
    history_length: usize,
    crossing_history: HashMap<u64, VecDeque<bool>>,
    in_count: u64,
    out_count: u64,
}

impl LineZone {
    pub fn new(
        start_x: f32,
        start_y: f32,
        end_x: f32,
        end_y: f32,
        anchors: Option<Vec<TriggeringAnchor>>,
        minimum_crossing_threshold: usize,
    ) -> Self {
        let anchors = anchors.unwrap_or_else(|| {
            vec![
                TriggeringAnchor::Center,
                TriggeringAnchor::TopLeft,
                TriggeringAnchor::TopRight,
                TriggeringAnchor::BottomLeft,
                TriggeringAnchor::BottomRight,
            ]
        });

        let dx = end_x - start_x;
        let dy = end_y - start_y;
        let mag_sq = dx * dx + dy * dy;
        let is_valid = mag_sq > 0.0;
        let (perp_x, perp_y) = if is_valid {
            let mag = mag_sq.sqrt();
            (-dy / mag, dx / mag)
        } else {
            (0.0, 0.0)
        };

        let history_length = 2usize.max(minimum_crossing_threshold + 1);

        Self {
            start_x, start_y, end_x, end_y,
            limit_x: perp_x, limit_y: perp_y,
            is_valid,
            anchors,
            history_length,
            crossing_history: HashMap::new(),
            in_count: 0,
            out_count: 0,
        }
    }

    #[allow(dead_code)] // exercised by unit tests; no non-test callers yet
    pub fn in_count(&self) -> u64 { self.in_count }
    #[allow(dead_code)] // exercised by unit tests; no non-test callers yet
    pub fn out_count(&self) -> u64 { self.out_count }

    #[allow(dead_code)] // exercised by unit tests; no non-test callers yet
    pub fn reset(&mut self) {
        self.in_count = 0;
        self.out_count = 0;
        self.crossing_history.clear();
    }

    pub fn trigger<T: HasBbox>(
        &mut self,
        detections: &[T],
        tracker_ids: &[u64],
    ) -> Vec<CrossingEvent> {
        if !self.is_valid {
            return Vec::new();
        }
        let mut events = Vec::new();
        let n = detections.len().min(tracker_ids.len());
        if n == 0 {
            return events;
        }

        for i in 0..n {
            let det = &detections[i];
            let tid = tracker_ids[i];
            if tid == 0 {
                continue;
            }

            let (has_left, has_right, in_limits) = self.compute_anchor_sides(det);
            if has_left && has_right {
                continue;
            }
            if !in_limits {
                continue;
            }

            let side = has_left;
            let history = self.crossing_history.entry(tid).or_insert_with(|| {
                VecDeque::with_capacity(self.history_length)
            });
            history.push_back(side);
            while history.len() > self.history_length {
                history.pop_front();
            }
            if history.len() < self.history_length {
                continue;
            }

            let oldest = history[0];
            let oldest_count = history.iter().filter(|&&v| v == oldest).count();
            if oldest_count > 1 {
                continue;
            }

            if side {
                self.in_count += 1;
                events.push(CrossingEvent { detection_index: i, direction: CrossingDirection::In });
            } else {
                self.out_count += 1;
                events.push(CrossingEvent { detection_index: i, direction: CrossingDirection::Out });
            }
        }

        events
    }

    fn compute_anchor_sides(&self, det: &impl HasBbox) -> (bool, bool, bool) {
        let half_w = det.w() / 2.0;
        let half_h = det.h() / 2.0;
        let x1 = det.cx() - half_w;
        let y1 = det.cy() - half_h;
        let x2 = det.cx() + half_w;
        let y2 = det.cy() + half_h;

        let mut has_left = false;
        let mut has_right = false;
        let mut all_in_limits = true;

        for anchor in &self.anchors {
            let (ax, ay) = match anchor {
                TriggeringAnchor::Center => (det.cx(), det.cy()),
                TriggeringAnchor::TopLeft => (x1, y1),
                TriggeringAnchor::TopRight => (x2, y1),
                TriggeringAnchor::BottomLeft => (x1, y2),
                TriggeringAnchor::BottomRight => (x2, y2),
            };

            let cp = cross_product(ax, ay, self.start_x, self.start_y, self.end_x, self.end_y);
            if cp < 0.0 {
                has_left = true;
            } else {
                has_right = true;
            }

            let limit_cp1 = cross_product(
                ax, ay,
                self.start_x, self.start_y,
                self.start_x + self.limit_x, self.start_y + self.limit_y,
            );
            let limit_cp2 = cross_product(
                ax, ay,
                self.end_x, self.end_y,
                self.end_x - self.limit_x, self.end_y - self.limit_y,
            );

            if (limit_cp1 > 0.0) != (limit_cp2 > 0.0) {
                all_in_limits = false;
            }
        }

        (has_left, has_right, all_in_limits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::entity::EntityV1;

    fn det(cx_val: f32, cy_val: f32, w: f32, h: f32) -> EntityV1 {
        EntityV1 { cx: cx_val, cy: cy_val, w, h, confidence: 1.0, class_id: 0, ..Default::default() }
    }

    #[test]
    fn line_zone_empty_detections() {
        let mut zone = LineZone::new(0.0, 0.5, 1.0, 0.5, None, 1);
        let empty_dets: [EntityV1; 0] = [];
        let empty_ids: [u64; 0] = [];
        let events = zone.trigger(&empty_dets, &empty_ids);
        assert!(events.is_empty());
    }

    #[test]
    fn line_zone_crosses_horizontal_line() {
        let mut zone = LineZone::new(0.0, 0.5, 1.0, 0.5, None, 0);
        let _ = zone.trigger(&[det(0.5, 0.3, 0.1, 0.1)], &[1]);
        assert_eq!(zone.in_count(), 0);

        let events = zone.trigger(&[det(0.5, 0.7, 0.1, 0.1)], &[1]);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0].direction, CrossingDirection::Out));
    }

    #[test]
    fn line_zone_no_crossing_on_untracked() {
        let mut zone = LineZone::new(0.0, 0.5, 1.0, 0.5, None, 0);
        let events = zone.trigger(&[det(0.5, 0.3, 0.1, 0.1)], &[0]);
        assert!(events.is_empty());
    }

    #[test]
    fn line_zone_crossing_on_vertical_line() {
        let mut zone = LineZone::new(0.5, 0.0, 0.5, 1.0, None, 0);
        let _ = zone.trigger(&[det(0.3, 0.5, 0.1, 0.1)], &[1]);
        let events = zone.trigger(&[det(0.7, 0.5, 0.1, 0.1)], &[1]);
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn line_zone_counts_accumulate() {
        let mut zone = LineZone::new(0.0, 0.5, 1.0, 0.5, None, 0);
        let _ = zone.trigger(&[det(0.3, 0.3, 0.1, 0.1)], &[1]);
        let _ = zone.trigger(&[det(0.3, 0.7, 0.1, 0.1)], &[1]);
        assert_eq!(zone.in_count() + zone.out_count(), 1);
    }

    #[test]
    fn line_zone_degenerate_line_no_events() {
        let mut zone = LineZone::new(0.5, 0.5, 0.5, 0.5, None, 0);
        let events = zone.trigger(&[det(0.3, 0.3, 0.1, 0.1)], &[1]);
        assert!(events.is_empty());
        assert_eq!(zone.in_count(), 0);
    }
}

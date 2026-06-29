// mana-geometry/src/nms.rs — Non-Maximum Suppression
// ======================================================
// Filters overlapping detections, keeping the highest confidence.
//
// Three strategies:
//   suppress()              — suppresses any overlapping box, regardless of class
//   nms_per_class()         — only suppresses same-class boxes (Ultralytics behavior)
//   nms_per_class_indexed() — same as nms_per_class but preserves a payload tag per box
//
// Used by all YOLO family crates (detect, pose, segment).

use crate::iou;
use alloc::vec::Vec;
use mana_types::detection::DetectionV1;

/// Generic NMS: suppresses all boxes with IoU > threshold (any class).
pub fn suppress(
    detections: &mut [DetectionV1],
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<DetectionV1> {
    if detections.is_empty() {
        return Vec::new();
    }

    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut kept: Vec<DetectionV1> = Vec::new();

    for candidate in detections.iter() {
        if kept.len() >= max_detections {
            break;
        }

        let suppressed = kept.iter().any(|k| iou::compute(candidate, k) > iou_threshold);

        if !suppressed {
            kept.push(*candidate);
        }
    }

    kept
}

/// Per-class NMS (Ultralytics behavior): only suppresses boxes of the SAME class.
///
/// A person standing next to a bed won't suppress the bed detection.
pub fn nms_per_class(
    detections: &mut [DetectionV1],
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<DetectionV1> {
    if detections.is_empty() {
        return Vec::new();
    }

    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut kept: Vec<DetectionV1> = Vec::new();

    for candidate in detections.iter() {
        if kept.len() >= max_detections {
            break;
        }

        let suppressed = kept.iter().any(|k| {
            k.class_id == candidate.class_id && iou::compute(candidate, k) > iou_threshold
        });

        if !suppressed {
            kept.push(*candidate);
        }
    }

    kept
}

/// Per-class NMS preserving a payload tag per detection.
///
/// Used by pose/segment decoders that need to map NMS-kept boxes back to
/// their original rows in the output tensor (for keypoint / mask coefficient extraction).
///
/// `T` is the payload (e.g. stride offset, original index).
pub fn nms_per_class_indexed<T: Copy>(
    candidates: &mut [(DetectionV1, T)],
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<(DetectionV1, T)> {
    if candidates.is_empty() {
        return Vec::new();
    }

    candidates.sort_by(|a, b| {
        b.0.confidence
            .partial_cmp(&a.0.confidence)
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut kept: Vec<(DetectionV1, T)> = Vec::new();

    for candidate in candidates.iter() {
        if kept.len() >= max_detections {
            break;
        }

        let suppressed = kept.iter().any(|k| {
            k.0.class_id == candidate.0.class_id
                && iou::compute(&candidate.0, &k.0) > iou_threshold
        });

        if !suppressed {
            kept.push(*candidate);
        }
    }

    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::detection::DetectionV1;

    fn det(cx_val: f32, cy_val: f32, w: f32, h: f32, conf: f32) -> DetectionV1 {
        DetectionV1 { cx: cx_val, cy: cy_val, w, h, confidence: conf, class_id: 0, _pad: 0 }
    }

    fn det_cls(cx_val: f32, cy_val: f32, w: f32, h: f32, conf: f32, class_id: u16) -> DetectionV1 {
        DetectionV1 { cx: cx_val, cy: cy_val, w, h, confidence: conf, class_id, _pad: 0 }
    }

    #[test]
    fn suppress_keeps_best_of_two_overlapping() {
        let mut boxes = vec![det(0.5, 0.5, 0.4, 0.4, 0.6), det(0.5, 0.5, 0.4, 0.4, 0.9)];
        let result = suppress(&mut boxes, 0.5, 10);
        assert_eq!(result.len(), 1);
        assert!((result[0].confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn suppress_keeps_non_overlapping() {
        let mut boxes = vec![det(0.1, 0.1, 0.1, 0.1, 0.8), det(0.9, 0.9, 0.1, 0.1, 0.7)];
        let result = suppress(&mut boxes, 0.5, 10);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn suppress_respects_max_detections() {
        let mut boxes: Vec<DetectionV1> = (0..10)
            .map(|i| det(0.1 * i as f32, 0.1 * i as f32, 0.05, 0.05, 1.0 - i as f32 * 0.1))
            .collect();
        let result = suppress(&mut boxes, 0.1, 3);
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn suppress_empty() {
        let mut boxes: Vec<DetectionV1> = vec![];
        let result = suppress(&mut boxes, 0.5, 10);
        assert!(result.is_empty());
    }

    #[test]
    fn nms_per_class_keeps_diff_class_overlapping() {
        let mut boxes = vec![
            det_cls(0.5, 0.5, 0.4, 0.4, 0.9, 0),  // person
            det_cls(0.5, 0.5, 0.4, 0.4, 0.8, 59), // bed
        ];
        let result = nms_per_class(&mut boxes, 0.5, 10);
        assert_eq!(result.len(), 2, "different classes should both survive");
    }

    #[test]
    fn nms_per_class_indexed_preserves_payload() {
        let mut boxes = vec![
            (det_cls(0.5, 0.5, 0.4, 0.4, 0.9, 0), 10usize),
            (det_cls(0.5, 0.5, 0.4, 0.4, 0.8, 59), 42),
        ];
        let result = nms_per_class_indexed(&mut boxes, 0.5, 10);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].1, 10);
        assert_eq!(result[1].1, 42);
    }

    #[test]
    fn nms_per_class_indexed_suppresses_with_payload() {
        let mut boxes = vec![
            (det_cls(0.5, 0.5, 0.4, 0.4, 0.6, 0), 7),
            (det_cls(0.5, 0.5, 0.4, 0.4, 0.9, 0), 3),
        ];
        let result = nms_per_class_indexed(&mut boxes, 0.5, 10);
        assert_eq!(result.len(), 1);
        assert!((result[0].0.confidence - 0.9).abs() < 1e-6);
        assert_eq!(result[0].1, 3);
    }
}

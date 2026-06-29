// mana-track/src/tracker/geometry.rs — pure bbox geometry helpers.
//
// Stateless math shared by the association state machine and the
// multi-modal (pose/segment) association. No tracker state, no I/O.

use mana_types::entity::MAX_KEYPOINTS;
use mana_types::pose::KeypointV1;

/// Compute IoU between two CXCYWH bboxes.
#[allow(clippy::too_many_arguments)]
pub(super) fn iou_cxcywh(
    cx1: f32, cy1: f32, w1: f32, h1: f32,
    cx2: f32, cy2: f32, w2: f32, h2: f32,
) -> f32 {
    let x1 = (cx1 - w1 / 2.0).max(0.0);
    let y1 = (cy1 - h1 / 2.0).max(0.0);
    let x2 = (cx2 - w2 / 2.0).max(0.0);
    let y2 = (cy2 - h2 / 2.0).max(0.0);

    let xi = x1.max(x2);
    let yi = y1.max(y2);
    let xa = (cx1 + w1 / 2.0).min(cx2 + w2 / 2.0);
    let ya = (cy1 + h1 / 2.0).min(cy2 + h2 / 2.0);

    let iw = (xa - xi).max(0.0);
    let ih = (ya - yi).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area1 = w1 * h1;
    let area2 = w2 * h2;
    let union = area1 + area2 - inter;
    if union <= 0.0 {
        return 0.0;
    }
    inter / union
}

pub(super) fn compute_keypoint_bbox(
    kps: &[KeypointV1; MAX_KEYPOINTS],
    count: u32,
) -> Option<(f32, f32, f32, f32)> {
    let n = (count as usize).min(MAX_KEYPOINTS);
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    let mut found = false;

    for kp in &kps[..n] {
        // Gate confidence AND coordinates: a finite-confidence keypoint with an
        // Inf coordinate would blow the bbox to infinity (max.max(Inf) = Inf).
        if !kp.confidence.is_finite()
            || kp.confidence <= 0.0
            || !kp.x.is_finite()
            || !kp.y.is_finite()
        {
            continue;
        }
        found = true;
        min_x = min_x.min(kp.x);
        min_y = min_y.min(kp.y);
        max_x = max_x.max(kp.x);
        max_y = max_y.max(kp.y);
    }

    if found && max_x > min_x && max_y > min_y {
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let w = max_x - min_x;
        let h = max_y - min_y;
        Some((cx, cy, w, h))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::pose::KeypointV1;

    #[test]
    fn pose_bbox_constructs_minmax() {
        let kps_array: [KeypointV1; MAX_KEYPOINTS] = {
            let mut arr = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
            arr[0] = KeypointV1 { x: 0.35, y: 0.35, confidence: 0.9 };
            arr[1] = KeypointV1 { x: 0.65, y: 0.65, confidence: 0.9 };
            arr
        };
        let bbox = compute_keypoint_bbox(&kps_array, 2);
        assert!(bbox.is_some());
        let (cx, cy, w, h) = bbox.unwrap();
        assert!((cx - 0.5).abs() < 0.01);
        assert!((cy - 0.5).abs() < 0.01);
        assert!((w - 0.3).abs() < 0.01);
        assert!((h - 0.3).abs() < 0.01);
    }

    #[test]
    fn pose_bbox_returns_none_on_no_valid_kps() {
        let kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        let bbox = compute_keypoint_bbox(&kps, 0);
        assert!(bbox.is_none());
    }

    #[test]
    fn pose_bbox_returns_none_on_single_kp() {
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        kps[0] = KeypointV1 { x: 0.5, y: 0.5, confidence: 0.9 };
        let bbox = compute_keypoint_bbox(&kps, 1);
        assert!(bbox.is_none());
    }

    #[test]
    fn pose_bbox_ignores_zero_conf_keypoints() {
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        kps[0] = KeypointV1 { x: 0.3, y: 0.3, confidence: 0.0 };
        kps[1] = KeypointV1 { x: 0.6, y: 0.6, confidence: 0.9 };
        kps[2] = KeypointV1 { x: 0.7, y: 0.7, confidence: 0.0 };
        let bbox = compute_keypoint_bbox(&kps, 3);
        assert!(bbox.is_none());
    }

    #[test]
    fn nan_keypoint_does_not_poison_bbox() {
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        kps[0] = KeypointV1 { x: 0.3, y: 0.3, confidence: 0.9 };
        kps[1] = KeypointV1 { x: f32::NAN, y: f32::NAN, confidence: f32::NAN };
        kps[2] = KeypointV1 { x: 0.7, y: 0.7, confidence: 0.9 };
        let bbox = compute_keypoint_bbox(&kps, 3);
        assert!(bbox.is_some());
        let (cx, cy, w, h) = bbox.unwrap();
        assert!((cx - 0.5).abs() < 0.01);
        assert!((cy - 0.5).abs() < 0.01);
        assert!(w > 0.0);
        assert!(h > 0.0);
    }

    #[test]
    fn inf_keypoint_also_skipped() {
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        kps[0] = KeypointV1 { x: f32::INFINITY, y: f32::INFINITY, confidence: f32::INFINITY };
        kps[1] = KeypointV1 { x: 0.3, y: 0.3, confidence: 0.9 };
        kps[2] = KeypointV1 { x: 0.7, y: 0.7, confidence: 0.9 };
        let bbox = compute_keypoint_bbox(&kps, 3);
        assert!(bbox.is_some());
        let (cx, cy, _, _) = bbox.unwrap();
        assert!((cx - 0.5).abs() < 0.01);
        assert!((cy - 0.5).abs() < 0.01);
    }

    #[test]
    fn finite_confidence_inf_coordinate_is_skipped() {
        // The real gap: a keypoint with VALID confidence but an Inf coordinate.
        // The old gate only checked confidence, so this slipped through and
        // `max.max(Inf)` blew the bbox to infinity. The coordinate gate fixes it.
        let mut kps = [KeypointV1 { x: 0.0, y: 0.0, confidence: 0.0 }; MAX_KEYPOINTS];
        kps[0] = KeypointV1 { x: f32::INFINITY, y: 0.5, confidence: 0.9 };
        kps[1] = KeypointV1 { x: 0.3, y: 0.3, confidence: 0.9 };
        kps[2] = KeypointV1 { x: 0.7, y: 0.7, confidence: 0.9 };
        let bbox = compute_keypoint_bbox(&kps, 3);
        let (cx, cy, w, h) = bbox.expect("valid keypoints present");
        assert!(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite(),
            "Inf coordinate must not leak into the bbox: ({cx},{cy},{w},{h})");
        assert!((cx - 0.5).abs() < 0.01, "bbox centre from the two finite keypoints");
    }
}

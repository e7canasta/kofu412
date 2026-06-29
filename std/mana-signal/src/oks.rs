//! Object Keypoint Similarity — per-keypoint matching score for
//! pose-tracking pipelines.

/// Per-keypoint standard deviation — COCO sigmas, normalised to a
/// bounding-box area of 1.0.
///
/// These are the canonical values from the COCO evaluation protocol.
/// They reflect the annotation difficulty of each keypoint: eyes and
/// nose are tight (σ ≈ 0.025); hips are loose (σ ≈ 0.107). The
/// caller scales by `sqrt(area)` to make the metric scale-invariant.
pub const COCO_SIGMAS: [f32; 17] = [
    0.026, // 0: nose
    0.025, // 1: left eye
    0.025, // 2: right eye
    0.035, // 3: left ear
    0.035, // 4: right ear
    0.079, // 5: left shoulder
    0.079, // 6: right shoulder
    0.072, // 7: left elbow
    0.072, // 8: right elbow
    0.062, // 9: left wrist
    0.062, // 10: right wrist
    0.107, // 11: left hip
    0.107, // 12: right hip
    0.087, // 13: left knee
    0.087, // 14: right knee
    0.089, // 15: left ankle
    0.089, // 16: right ankle
];

/// A computational *view* of a keypoint — `(x, y)` plus the detector's
/// reported `conf`idence.
///
/// This is **not** a competing contract type: the serialized contract is
/// [`mana_fsm::types::Keypoint`], which also carries `conf`. Callers convert
/// to this view at the boundary (explicit, cheap, serde-free) so the leaf
/// stays pure. "Visibility" is not stored — it is a downstream view derived
/// by thresholding `conf` (see [`keypoint_oks`]'s `vis_threshold`); at
/// inference time a pose model emits confidence, not a COCO annotation flag.
#[derive(Debug, Clone, Copy)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    /// Per-keypoint confidence in `[0.0, 1.0]` as reported by the detector.
    pub conf: f32,
}

/// Object Keypoint Similarity between two sets of keypoints.
///
/// Returns a value in `[0.0, 1.0]`. `1.0` = keypoints are in
/// identical positions; `0.0` = completely different or disjoint.
///
/// `sigmas` should be [`COCO_SIGMAS`] for the standard COCO body model.
/// A keypoint counts as visible when its `conf >= vis_threshold` — this
/// threshold is the *policy* knob (Tesla-style derived view); at runtime
/// there is no ground-truth visibility flag, only the detector's confidence.
///
/// The formula (from COCO evaluation protocol):
///
/// ```text
/// OKS = Σᵢ exp(-dᵢ² / (2 s² σᵢ²)) · δ(vᵢ) / Σᵢ δ(vᵢ)
/// ```
///
/// where `dᵢ` is the Euclidean distance between keypoint `i` in the
/// two sets, `s` is the scale factor (√(bbox_area)), `σᵢ` is the
/// per-keypoint standard deviation, and `δ(vᵢ)` is `conf ≥ vis_threshold`.
#[must_use]
pub fn keypoint_oks(
    a: &[Keypoint],
    b: &[Keypoint],
    bbox_area: f32,
    sigmas: &[f32],
    vis_threshold: f32,
) -> f32 {
    let n = a.len().min(b.len()).min(sigmas.len());
    if n == 0 || bbox_area <= 0.0 {
        return 0.0;
    }

    let s = libm::sqrtf(bbox_area);
    let two_s2 = 2.0 * s * s;

    let mut numerator = 0.0f32;
    let mut denominator = 0.0f32;

    for i in 0..n {
        let va = a[i].conf >= vis_threshold;
        let vb = b[i].conf >= vis_threshold;
        if !va && !vb {
            continue;
        }
        denominator += 1.0;

        // If only one is visible, contribution is 0.
        if !va || !vb {
            continue;
        }

        let dx = a[i].x - b[i].x;
        let dy = a[i].y - b[i].y;
        let d2 = dx * dx + dy * dy;
        let sigma2 = sigmas[i] * sigmas[i];

        numerator += libm::expf(-d2 / (two_s2 * sigma2));
    }

    if denominator == 0.0 { 0.0 } else { numerator / denominator }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIS: f32 = 0.5;

    fn kp(x: f32, y: f32, conf: f32) -> Keypoint {
        Keypoint { x, y, conf }
    }

    #[test]
    fn identical_keypoints_score_one() {
        let pts = [kp(100.0, 200.0, 0.9)];
        let oks = keypoint_oks(&pts, &pts, 10000.0, &[0.05], VIS);
        assert!((oks - 1.0).abs() < 0.001);
    }

    #[test]
    fn far_apart_scores_zero() {
        let a = [kp(0.0, 0.0, 0.9)];
        let b = [kp(1000.0, 1000.0, 0.9)];
        let oks = keypoint_oks(&a, &b, 10000.0, &[0.05], VIS);
        assert!(oks < 0.01);
    }

    #[test]
    fn both_below_threshold_skips() {
        let a = [kp(0.0, 0.0, 0.1)];
        let b = [kp(100.0, 200.0, 0.2)];
        let oks = keypoint_oks(&a, &b, 10000.0, &[0.05], VIS);
        assert_eq!(oks, 0.0);
    }

    #[test]
    fn one_above_one_below_scores_zero() {
        let a = [kp(100.0, 200.0, 0.9)];
        let b = [kp(0.0, 0.0, 0.1)];
        let oks = keypoint_oks(&a, &b, 10000.0, &[0.05], VIS);
        assert_eq!(oks, 0.0);
    }

    #[test]
    fn zero_area_returns_zero() {
        let pts = [kp(100.0, 200.0, 0.9)];
        let oks = keypoint_oks(&pts, &pts, 0.0, &[0.05], VIS);
        assert_eq!(oks, 0.0);
    }
}

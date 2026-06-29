//! Posture geometry primitives for fall-detection and body-orientation
//! analysis. Operates on bbox dimensions and COCO-17 keypoints.
//!
//! These are pure geometry — no clinical thresholds. The brain composes
//! these predicates with [`Ton`](super::Ton) to decide clinical events.

use crate::oks::Keypoint;

// ── BBox aspect ratio ───────────────────────────────────────────

/// Width-to-height ratio of a bounding box.
///
/// - `> 1.0` → landscape (apaisado), typical of a person lying down.
/// - `< 1.0` → portrait (vertical), typical of standing/sitting.
/// - `≈ 1.0` → square, ambiguous (crouching, camera angle).
#[must_use]
pub fn aspect_ratio(w: f32, h: f32) -> f32 {
    if h <= 0.0 { return f32::INFINITY; }
    w / h
}

/// Vertical extent of a bounding box relative to its diagonal.
///
/// `h / diag` — ranges from ~0 (flat) to ~1 (upright). More robust
/// than `aspect_ratio` under rotation because the diagonal is
/// invariant to 90° flips.
#[must_use]
pub fn vertical_extent(w: f32, h: f32) -> f32 {
    let diag = libm::sqrtf(w * w + h * h);
    if diag <= 0.0 { 0.0 } else { h / diag }
}

// ── Torso angle ─────────────────────────────────────────────────

/// Angle of the torso (shoulders → hips) relative to vertical.
///
/// Returns `None` if any of the four keypoints is missing (`conf <= 0`).
///
/// - `0°` = upright standing.
/// - `90°` = horizontal (lying down).
/// - `> 90°` = inverted (rare, possible during a fall sequence).
///
/// The angle is computed from the vector connecting the midpoint of
/// the shoulders to the midpoint of the hips. COCO indices used:
/// 5=left shoulder, 6=right shoulder, 11=left hip, 12=right hip.
#[must_use]
pub fn torso_angle_deg(
    shoulder_left: Keypoint,
    shoulder_right: Keypoint,
    hip_left: Keypoint,
    hip_right: Keypoint,
) -> Option<f32> {
    if shoulder_left.conf <= 0.0 || shoulder_right.conf <= 0.0
        || hip_left.conf <= 0.0 || hip_right.conf <= 0.0
    {
        return None;
    }

    let mx = (shoulder_left.x + shoulder_right.x) * 0.5;
    let my = (shoulder_left.y + shoulder_right.y) * 0.5;
    let hx = (hip_left.x + hip_right.x) * 0.5;
    let hy = (hip_left.y + hip_right.y) * 0.5;

    // Vector from hips to shoulders (torso). In pixel coords +y is down,
    // so a vector pointing "up" has a negative y-component.
    let dx = mx - hx;
    let dy = my - hy; // negative when shoulders are above hips

    let mag = libm::sqrtf(dx * dx + dy * dy);
    if mag <= 0.001 {
        return None;
    }

    // Angle from vertical (0° = upright, 90° = horizontal).
    // Vertical in pixel space is (0, -1). The angle between torso and
    // vertical is cos⁻¹(torso · vertical / mag).
    // torso · (0, -1) = -dy, but we need the dot product with upward
    // unit vector (0, -1): dx*0 + dy*(-1) = -dy.
    // Actually: cos θ = (torso · (0,-1)) / mag = (-dy) / mag.
    // When torso points up (dy < 0), -dy > 0, cos θ → 1, angle → 0.
    let cos_theta = (-dy / mag).clamp(-1.0, 1.0);
    let angle_rad = libm::acosf(cos_theta);
    Some(angle_rad * 57.295_78)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kp(x: f32, y: f32) -> Keypoint {
        Keypoint { x, y, conf: 1.0 }
    }

    fn kp_hidden() -> Keypoint {
        Keypoint { x: 0.0, y: 0.0, conf: 0.0 }
    }

    #[test]
    fn aspect_ratio_landscape() {
        assert!(aspect_ratio(100.0, 50.0) > 1.5);
    }

    #[test]
    fn aspect_ratio_portrait() {
        assert!(aspect_ratio(50.0, 100.0) < 0.7);
    }

    #[test]
    fn aspect_ratio_zero_height() {
        assert!(aspect_ratio(10.0, 0.0).is_infinite());
    }

    #[test]
    fn vertical_extent_upright() {
        let ve = vertical_extent(50.0, 200.0);
        assert!(ve > 0.7);
    }

    #[test]
    fn vertical_extent_flat() {
        let ve = vertical_extent(200.0, 50.0);
        assert!(ve < 0.5);
    }

    #[test]
    fn torso_upright_near_zero() {
        let angle = torso_angle_deg(
            kp(100.0, 100.0), kp(120.0, 100.0), // shoulders
            kp(100.0, 160.0), kp(120.0, 160.0), // hips
        );
        assert!(angle.unwrap() < 10.0);
    }

    #[test]
    fn torso_horizontal_near_90() {
        // Person lying down: shoulders and hips at the same y, x offset
        let angle = torso_angle_deg(
            kp(100.0, 200.0), kp(120.0, 200.0), // shoulders
            kp(100.0, 200.0), kp(120.0, 200.0), // hips → same center as shoulders
        );
        assert!(angle.is_none()); // zero-length vector → None
    }

    #[test]
    fn torso_horizontal_near_90_shifted() {
        // Person lying: head at (100,50), hips at (200,50)
        let angle = torso_angle_deg(
            kp(95.0, 50.0), kp(105.0, 50.0),  // shoulders at x=100
            kp(195.0, 50.0), kp(205.0, 50.0),  // hips at x=200
        );
        let a = angle.unwrap();
        // dx = 100-200 = -100, dy = 0. Angle from vertical = 90°
        assert!((a - 90.0).abs() < 5.0);
    }

    #[test]
    fn torso_missing_keypoint() {
        let angle = torso_angle_deg(
            kp(100.0, 100.0), kp_hidden(),
            kp(100.0, 160.0), kp(120.0, 160.0),
        );
        assert!(angle.is_none());
    }
}

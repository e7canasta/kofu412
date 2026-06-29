//! Polygon utilities — contour simplification and geometry.
//!
//! These are stateless, pure-geometry primitives for the vision
//! pipeline's contour-processing stage.

/// Simplify a polyline using the Ramer-Douglas-Peucker algorithm.
///
/// Reduces the number of vertices while preserving the overall shape.
/// `epsilon` is the maximum perpendicular distance a point can have
/// from the simplified segment to be dropped.
///
/// # Typical values
///
/// - `epsilon = 2.0` — moderate simplification, preserves fine detail
/// - `epsilon = 5.0` — aggressive, keeps only major shape features
///
/// # Complexity
///
/// O(n log n) average, O(n²) worst case.
pub fn simplify_polyline(points: &[(f32, f32)], epsilon: f32) -> alloc::vec::Vec<(f32, f32)> {
    if points.len() <= 2 {
        return points.to_vec();
    }

    let mut max_dist = 0.0f32;
    let mut max_idx = 0usize;

    let first = points[0];
    let last = points[points.len() - 1];

    for (i, &pt) in points.iter().enumerate().skip(1).take(points.len().saturating_sub(2)) {
        let d = perpendicular_distance(pt, first, last);
        if d > max_dist {
            max_dist = d;
            max_idx = i;
        }
    }

    if max_dist > epsilon {
        let mut left = simplify_polyline(&points[..=max_idx], epsilon);
        let right = simplify_polyline(&points[max_idx..], epsilon);
        left.pop(); // remove duplicate at split point
        left.extend(right);
        left
    } else {
        alloc::vec![first, last]
    }
}

/// Perpendicular distance from point `p` to line segment `a→b`.
fn perpendicular_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;

    if len_sq == 0.0 {
        let ddx = p.0 - a.0;
        let ddy = p.1 - a.1;
        return libm::sqrtf(ddx * ddx + ddy * ddy);
    }

    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq;
    let t = t.clamp(0.0, 1.0);
    let proj_x = a.0 + t * dx;
    let proj_y = a.1 + t * dy;
    let ddx = p.0 - proj_x;
    let ddy = p.1 - proj_y;
    libm::sqrtf(ddx * ddx + ddy * ddy)
}

/// Signed area of a polygon (shoelace formula).
///
/// Positive → counter-clockwise winding. Negative → clockwise.
/// Divide by 2 to get the actual area. Useful for detecting
/// significant shape changes (area delta > threshold → update).
pub fn polygon_signed_area(points: &[(f32, f32)]) -> f32 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += points[i].0 * points[j].1;
        sum -= points[j].0 * points[i].1;
    }
    sum
}

/// Absolute area of a polygon.
pub fn polygon_area(points: &[(f32, f32)]) -> f32 {
    polygon_signed_area(points).abs() * 0.5
}

/// Centroid (center of mass) of a polygon's vertices.
///
/// Note: this is the vertex-average centroid, not the area-weighted
/// centroid. For uniform vertex distribution (Douglas-Peucker output)
/// the two are close enough for alignment purposes.
pub fn polygon_centroid(points: &[(f32, f32)]) -> (f32, f32) {
    let n = points.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for &(x, y) in points {
        sx += x;
        sy += y;
    }
    (sx / n as f32, sy / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── simplify_polyline ────────────────────────────────────────

    #[test]
    fn simplify_keeps_line_endpoints() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)];
        let out = simplify_polyline(&pts, 1.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (0.0, 0.0));
        assert_eq!(out[1], (30.0, 0.0));
    }

    #[test]
    fn simplify_preserves_corner() {
        // L-shape: (0,0)→(10,0)→(10,10) with some noisy intermediate points
        let pts = [(0.0, 0.0), (5.0, 0.2), (10.0, 0.0), (10.0, 5.0), (10.0, 10.0)];
        let out = simplify_polyline(&pts, 1.0);
        // Should keep (0,0), the corner (10,0), and (10,10)
        assert_eq!(out[0], (0.0, 0.0));
        assert!(out.contains(&(10.0, 0.0)));
        assert_eq!(out.last().unwrap(), &(10.0, 10.0));
    }

    #[test]
    fn simplify_epsilon_zero_keeps_all() {
        let pts = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)];
        let out = simplify_polyline(&pts, 0.0);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn simplify_two_points_unchanged() {
        let pts = [(0.0, 0.0), (10.0, 10.0)];
        let out = simplify_polyline(&pts, 100.0);
        assert_eq!(out, pts.to_vec());
    }

    // ── polygon_area ─────────────────────────────────────────────

    #[test]
    fn area_of_square() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        assert!((polygon_area(&pts) - 100.0).abs() < 0.001);
    }

    #[test]
    fn area_empty() {
        assert_eq!(polygon_area(&[]), 0.0);
    }

    // ── polygon_centroid ─────────────────────────────────────────

    #[test]
    fn centroid_of_square() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let (cx, cy) = polygon_centroid(&pts);
        assert!((cx - 5.0).abs() < 0.001);
        assert!((cy - 5.0).abs() < 0.001);
    }
}

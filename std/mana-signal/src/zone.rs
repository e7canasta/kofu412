//! Zone-geometry primitives — point-in-polygon, bounding-box zone
//! overlap, and centroid distance.
//!
//! These are stateless, pure-geometry functions used by the brain
//! to determine whether an entity is inside a clinical zone (bed,
//! door, chair). Zone definitions are policy — these functions are
//! mechanism.

/// Is a point inside a polygon?
///
/// Ray-casting algorithm (even-odd rule). `polygon` is a closed
/// polyline — the last edge is implicit from the last point to the
/// first.
#[must_use]
pub fn point_in_polygon(px: f32, py: f32, polygon: &[(f32, f32)]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = polygon[i];
        let (xj, yj) = polygon[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Fraction of a bounding-box that overlaps with a polygon zone.
///
/// Returns a value in `[0.0, 1.0]` where `1.0` = fully inside the
/// zone, `0.0` = fully outside. The approximation samples the bbox
/// corners — fast and good enough for zone-dwell decisions. For
/// higher precision, subdivide the bbox or use polygon intersection.
///
/// `(bx, by, bw, bh)` — top-left corner + dimensions.
#[must_use]
pub fn bbox_zone_overlap(
    bx: f32, by: f32, bw: f32, bh: f32,
    zone: &[(f32, f32)],
) -> f32 {
    if bw <= 0.0 || bh <= 0.0 {
        return 0.0;
    }
    let corners = [
        (bx, by),
        (bx + bw, by),
        (bx + bw, by + bh),
        (bx, by + bh),
        // Centre point too — catches case where bbox straddles a thin zone
        (bx + bw * 0.5, by + bh * 0.5),
    ];
    let inside = corners.iter().filter(|&&(x, y)| point_in_polygon(x, y, zone)).count();
    inside as f32 / corners.len() as f32
}

/// Euclidean distance between two centroids.
#[must_use]
pub fn centroid_distance(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax - bx;
    let dy = ay - by;
    libm::sqrtf(dx * dx + dy * dy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn square_zone() -> Vec<(f32, f32)> {
        alloc::vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    }

    #[test]
    fn point_inside() {
        assert!(point_in_polygon(5.0, 5.0, &square_zone()));
    }

    #[test]
    fn point_outside() {
        assert!(!point_in_polygon(20.0, 5.0, &square_zone()));
    }

    #[test]
    fn point_on_boundary() {
        assert!(point_in_polygon(0.0, 0.0, &square_zone()));
    }

    #[test]
    fn point_empty_polygon() {
        assert!(!point_in_polygon(0.0, 0.0, &[]));
    }

    #[test]
    fn bbox_fully_inside() {
        let overlap = bbox_zone_overlap(2.0, 2.0, 4.0, 4.0, &square_zone());
        assert!((overlap - 1.0).abs() < 0.01);
    }

    #[test]
    fn bbox_fully_outside() {
        let overlap = bbox_zone_overlap(20.0, 20.0, 4.0, 4.0, &square_zone());
        assert_eq!(overlap, 0.0);
    }

    #[test]
    fn bbox_partial_overlap() {
        let overlap = bbox_zone_overlap(8.0, 5.0, 10.0, 4.0, &square_zone());
        assert!(overlap > 0.0 && overlap < 1.0);
    }

    #[test]
    fn centroid_distance_same_point() {
        assert_eq!(centroid_distance(0.0, 0.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn centroid_distance_3_4_5() {
        let d = centroid_distance(0.0, 0.0, 3.0, 4.0);
        assert!((d - 5.0).abs() < 0.001);
    }
}

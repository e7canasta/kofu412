// mana-scene-spatial/src/polygon_zone.rs — Polygon containment detection
// =======================================================================
// Ray-casting (even-odd rule) for point-in-polygon tests.
// Used by roi.rs ZoneKind::Polygon via anchor_contains.

/// Check if a point is inside a polygon (ray-casting / even-odd rule).
pub fn point_in_polygon(px: f32, py: f32, vertices: &[[f32; 2]]) -> bool {
    let n = vertices.len();
    if n < 3 {
        return false;
    }

    let mut inside = false;
    let mut j = n - 1;

    for i in 0..n {
        let (xi, yi) = (vertices[i][0], vertices[i][1]);
        let (xj, yj) = (vertices[j][0], vertices[j][1]);

        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);

        if intersects {
            inside = !inside;
        }
        j = i;
    }

    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_in_square() {
        let square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
        assert!(point_in_polygon(0.5, 0.5, &square));
        assert!(!point_in_polygon(0.1, 0.1, &square));
    }

    #[test]
    fn point_in_triangle() {
        let tri = [[0.5, 0.1], [0.9, 0.9], [0.1, 0.9]];
        assert!(point_in_polygon(0.5, 0.7, &tri));
        assert!(!point_in_polygon(0.5, 0.05, &tri));
    }
}

//! Oriented bounding boxes via PCA (mechanism).
//!
//! Both [`compute_mask_obb`] (binary mask) and [`compute_polygon_obb`]
//! (polygon vertices) treat their input as a 2-D point cloud and share the
//! same covariance accumulation and principal-axis estimation, then apply
//! their own extent logic (axis projection vs. eigenvalues).

/// Oriented Bounding Box computed from points or a binary mask.
///
/// All fields normalized 0..1 relative to input dimensions.
#[derive(Copy, Clone, Debug)]
pub struct MaskObb {
    /// Center x, normalized 0..1.
    pub cx: f32,
    /// Center y, normalized 0..1.
    pub cy: f32,
    /// Width, normalized 0..1.
    pub w: f32,
    /// Height, normalized 0..1.
    pub h: f32,
    /// Rotation angle in radians, in [-PI/2, PI/2].
    pub rotation: f32,
}

fn covariance_2d(points: &[(f32, f32)]) -> Option<(f32, f32, f32, f32, f32)> {
    if points.len() < 3 {
        return None;
    }
    let n = points.len() as f32;
    let cx = points.iter().map(|p| p.0).sum::<f32>() / n;
    let cy = points.iter().map(|p| p.1).sum::<f32>() / n;

    let mut cov_xx = 0.0f32;
    let mut cov_xy = 0.0f32;
    let mut cov_yy = 0.0f32;
    for &(x, y) in points {
        let dx = x - cx;
        let dy = y - cy;
        cov_xx += dx * dx;
        cov_xy += dx * dy;
        cov_yy += dy * dy;
    }
    cov_xx /= n;
    cov_xy /= n;
    cov_yy /= n;
    Some((cx, cy, cov_xx, cov_xy, cov_yy))
}

#[inline]
fn principal_angle(cov_xx: f32, cov_xy: f32, cov_yy: f32) -> f32 {
    0.5 * f32::atan2(2.0 * cov_xy, cov_xx - cov_yy)
}

/// Compute the minimum-area oriented bounding box from a binary mask.
///
/// Uses PCA on non-zero pixels to find the principal axis, then computes
/// the extent along that axis for a tight-fitting rotated rectangle.
/// Returns `None` for masks with fewer than 3 non-zero pixels.
///
/// # Example
///
/// ```
/// use mana_annotate::compute_mask_obb;
///
/// // A horizontal bar in a 20x20 mask is roughly axis-aligned.
/// let mut mask = vec![0u8; 20 * 20];
/// for y in 8..11 {
///     for x in 4..14 {
///         mask[y * 20 + x] = 1;
///     }
/// }
/// let obb = compute_mask_obb(&mask, 20, 20).unwrap();
/// assert!(obb.rotation.abs() < 0.01);
/// ```
pub fn compute_mask_obb(mask: &[u8], mask_w: usize, mask_h: usize) -> Option<MaskObb> {
    let mut points = Vec::new();
    for y in 0..mask_h {
        let row_off = y * mask_w;
        for x in 0..mask_w {
            if mask[row_off + x] != 0 {
                points.push((x as f32, y as f32));
            }
        }
    }

    let (cx, cy, cov_xx, cov_xy, cov_yy) = covariance_2d(&points)?;
    let angle = principal_angle(cov_xx, cov_xy, cov_yy);
    let cos_a = angle.cos();
    let sin_a = angle.sin();

    let mut min_u = f32::MAX;
    let mut max_u = f32::MIN;
    let mut min_v = f32::MAX;
    let mut max_v = f32::MIN;

    for &(x, y) in &points {
        let dx = x - cx;
        let dy = y - cy;
        let u = dx * cos_a + dy * sin_a;
        let v = -dx * sin_a + dy * cos_a;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }

    let w_local = max_u - min_u + 1.0;
    let h_local = max_v - min_v + 1.0;
    if w_local < 1.0 || h_local < 1.0 {
        return None;
    }

    let cx_local = (min_u + max_u) * 0.5;
    let cy_local = (min_v + max_v) * 0.5;
    let cx_world = cx + cx_local * cos_a - cy_local * sin_a;
    let cy_world = cy + cx_local * sin_a + cy_local * cos_a;

    Some(MaskObb {
        cx: cx_world / mask_w as f32,
        cy: cy_world / mask_h as f32,
        w: w_local / mask_w as f32,
        h: h_local / mask_h as f32,
        rotation: angle,
    })
}

/// Compute oriented bounding box from polygon vertices (normalized coords).
pub fn compute_polygon_obb(polygon: &[[f32; 2]]) -> Option<MaskObb> {
    if polygon.len() < 3 {
        return None;
    }
    let points: Vec<(f32, f32)> = polygon.iter().map(|p| (p[0], p[1])).collect();
    let (cx, cy, cov_xx, cov_xy, cov_yy) = covariance_2d(&points)?;

    let trace = cov_xx + cov_yy;
    let det = cov_xx * cov_yy - cov_xy * cov_xy;
    let half_trace = trace * 0.5;
    let disc = (half_trace * half_trace - det).max(0.0).sqrt();
    let eig1 = half_trace + disc;
    let eig2 = (half_trace - disc).max(0.0);

    let angle = if cov_xx > cov_yy {
        cov_xy.atan2(eig1 - cov_xx + 1e-10)
    } else {
        (eig1 - cov_yy).atan2(cov_xy + 1e-10)
    };

    let w = (eig1.sqrt() * 2.0).clamp(0.0, 1.0);
    let h = (eig2.sqrt() * 2.0).clamp(0.0, 1.0);
    if w < 1e-6 || h < 1e-6 {
        return None;
    }

    Some(MaskObb {
        cx,
        cy,
        w,
        h,
        rotation: angle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obb_empty_mask_returns_none() {
        let mask = vec![0u8; 10 * 10];
        let obb = compute_mask_obb(&mask, 10, 10);
        assert!(obb.is_none());
    }

    #[test]
    fn obb_two_pixels_returns_none() {
        let mut mask = vec![0u8; 10 * 10];
        mask[0] = 1;
        mask[1] = 1;
        let obb = compute_mask_obb(&mask, 10, 10);
        assert!(obb.is_none());
    }

    #[test]
    fn obb_axis_aligned_rectangle() {
        let mut mask = vec![0u8; 20 * 20];
        for y in 8..11 {
            for x in 4..14 {
                mask[y * 20 + x] = 1;
            }
        }
        let obb = compute_mask_obb(&mask, 20, 20).unwrap();
        assert!(obb.rotation.abs() < 0.01, "angle={}", obb.rotation);
        assert!((obb.w - 0.5).abs() < 0.02, "w={}", obb.w);
        assert!((obb.h - 0.15).abs() < 0.02, "h={}", obb.h);
        assert!((obb.cx - 0.425).abs() < 0.02, "cx={}", obb.cx);
        assert!((obb.cy - 0.45).abs() < 0.02, "cy={}", obb.cy);
    }

    #[test]
    fn obb_diagonal_line() {
        let mut mask = vec![0u8; 20 * 20];
        for i in 0..10 {
            mask[i * 20 + i] = 1;
        }
        let obb = compute_mask_obb(&mask, 20, 20).unwrap();
        let expected = std::f32::consts::FRAC_PI_4;
        assert!(
            (obb.rotation - expected).abs() < 0.1,
            "expected ~{:.3}, got {:.3}",
            expected,
            obb.rotation
        );
    }
}

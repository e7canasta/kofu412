//! Intersection-over-Union — the cornerstone of bounding-box matching
//! in multi-object tracking.

/// Intersection over Union between two axis-aligned bounding boxes.
///
/// Returns a value in `[0.0, 1.0]`. `1.0` = perfect overlap,
/// `0.0` = disjoint.
///
/// Boxes are defined by `(x, y, w, h)` in pixel coordinates, where
/// `(x, y)` is the top-left corner and `(w, h)` are width and height.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bbox_iou(
    ax: f32, ay: f32, aw: f32, ah: f32,
    bx: f32, by: f32, bw: f32, bh: f32,
) -> f32 {
    let ax2 = ax + aw;
    let ay2 = ay + ah;
    let bx2 = bx + bw;
    let by2 = by + bh;

    let ix = (ax2.min(bx2) - ax.max(bx)).max(0.0);
    let iy = (ay2.min(by2) - ay.max(by)).max(0.0);
    let intersection = ix * iy;

    let area_a = aw * ah;
    let area_b = bw * bh;
    let union = area_a + area_b - intersection;

    if union <= 0.0 { 0.0 } else { intersection / union }
}

/// IoU between two bounding boxes in `[x1, y1, x2, y2]` (xyxy) format.
///
/// Same algorithm as [`bbox_iou`], different coordinate convention —
/// no conversion cost at the call site.
#[must_use]
pub fn bbox_iou_xyxy(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    inter / (area_a + area_b - inter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_overlap() {
        let iou = bbox_iou(10.0, 10.0, 20.0, 30.0, 10.0, 10.0, 20.0, 30.0);
        assert!((iou - 1.0).abs() < 0.001);
    }

    #[test]
    fn disjoint() {
        let iou = bbox_iou(0.0, 0.0, 10.0, 10.0, 100.0, 100.0, 10.0, 10.0);
        assert_eq!(iou, 0.0);
    }

    #[test]
    fn half_overlap() {
        let iou = bbox_iou(0.0, 0.0, 10.0, 10.0, 5.0, 0.0, 10.0, 10.0);
        // intersection = 5×10 = 50, union = 100+100-50 = 150, IoU = 50/150 ≈ 0.333
        assert!((iou - 1.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn one_inside_other() {
        let iou = bbox_iou(0.0, 0.0, 100.0, 100.0, 20.0, 20.0, 10.0, 10.0);
        // intersection = 10×10 = 100, union = 10000, IoU = 100/10000 = 0.01
        assert!((iou - 0.01).abs() < 0.001);
    }

    #[test]
    fn zero_area_boxes() {
        let iou = bbox_iou(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(iou, 0.0);
    }

    #[test]
    fn xyxy_perfect_overlap() {
        let iou = bbox_iou_xyxy(&[10.0, 10.0, 30.0, 40.0], &[10.0, 10.0, 30.0, 40.0]);
        assert!((iou - 1.0).abs() < 0.001);
    }

    #[test]
    fn xyxy_disjoint() {
        let iou = bbox_iou_xyxy(&[0.0, 0.0, 10.0, 10.0], &[100.0, 100.0, 110.0, 110.0]);
        assert_eq!(iou, 0.0);
    }

    #[test]
    fn xyxy_half_overlap() {
        let iou = bbox_iou_xyxy(&[0.0, 0.0, 10.0, 10.0], &[5.0, 0.0, 15.0, 10.0]);
        // inter = 5×10 = 50, area_a = 100, area_b = 100, union = 150, IoU = 1/3
        assert!((iou - 1.0 / 3.0).abs() < 0.01);
    }
}

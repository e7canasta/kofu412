//! Pose and posture overlays (policy).
//!
//! Draws skeletons and keypoints ([`annotate_poses`],
//! [`annotate_poses_with_skeleton`]), per-keypoint labels
//! ([`annotate_vertex_labels`]) and clinical posture triangles
//! ([`draw_posture_triangles`]). Keypoints are `[x, y, confidence]` in
//! normalized 0..1 coordinates.

use crate::font::{load_font, scale};
use crate::primitives::{blend_overlay_masked, draw_line};
use image::{Rgb, RgbImage};
use imageproc::drawing::draw_line_segment_mut;

/// COCO-pose skeleton: pairs of connected keypoint indices.
pub const COCO_SKELETON: [[usize; 2]; 19] = [
    [15, 13],
    [13, 11],
    [16, 14],
    [14, 12],
    [11, 12],
    [5, 11],
    [6, 12],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [1, 2],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
];

/// Draw posture triangles from COCO keypoints (thorax + pelvis).
pub fn draw_posture_triangles(
    img: &mut RgbImage,
    keypoints: &[[f32; 3]],
    min_conf: f32,
    color: Rgb<u8>,
) {
    const LS: usize = 5;
    const RS: usize = 6;
    const LH: usize = 11;
    const RH: usize = 12;

    let max_idx = LS.max(RS).max(LH).max(RH);
    if keypoints.len() <= max_idx {
        return;
    }

    let ls = keypoints[LS];
    let rs = keypoints[RS];
    let lh = keypoints[LH];
    let rh = keypoints[RH];
    if ls[2] < min_conf || rs[2] < min_conf || lh[2] < min_conf || rh[2] < min_conf {
        return;
    }

    let (w, h) = img.dimensions();
    let w_f = w as f32;
    let h_f = h as f32;
    let to_pt = |kp: [f32; 3]| ((kp[0] * w_f).round() as i32, (kp[1] * h_f).round() as i32);

    let p_ls = to_pt(ls);
    let p_rs = to_pt(rs);
    let p_lh = to_pt(lh);
    let p_rh = to_pt(rh);

    let mid_s = ((p_ls.0 + p_rs.0) / 2, (p_ls.1 + p_rs.1) / 2);
    let mid_h = ((p_lh.0 + p_rh.0) / 2, (p_lh.1 + p_rh.1) / 2);

    let mut overlay = RgbImage::from_pixel(w, h, Rgb([0u8, 0, 0]));
    fill_triangle(&mut overlay, [p_ls, p_rs, mid_h], color);
    fill_triangle(&mut overlay, [p_lh, p_rh, mid_s], color);
    blend_overlay_masked(img, &overlay, 0.15);

    draw_line_segment_mut(
        img,
        (p_ls.0 as f32, p_ls.1 as f32),
        (p_rs.0 as f32, p_rs.1 as f32),
        color,
    );
    draw_line_segment_mut(
        img,
        (p_rs.0 as f32, p_rs.1 as f32),
        (mid_h.0 as f32, mid_h.1 as f32),
        color,
    );
    draw_line_segment_mut(
        img,
        (mid_h.0 as f32, mid_h.1 as f32),
        (p_ls.0 as f32, p_ls.1 as f32),
        color,
    );
    draw_line_segment_mut(
        img,
        (p_lh.0 as f32, p_lh.1 as f32),
        (p_rh.0 as f32, p_rh.1 as f32),
        color,
    );
    draw_line_segment_mut(
        img,
        (p_rh.0 as f32, p_rh.1 as f32),
        (mid_s.0 as f32, mid_s.1 as f32),
        color,
    );
    draw_line_segment_mut(
        img,
        (mid_s.0 as f32, mid_s.1 as f32),
        (p_lh.0 as f32, p_lh.1 as f32),
        color,
    );
}

/// Fill a triangle defined by 3 vertices (integer pixel coords) with a solid color.
fn fill_triangle(img: &mut RgbImage, mut pts: [(i32, i32); 3], color: Rgb<u8>) {
    pts.sort_by_key(|&(_, y)| y);
    let (ax, ay) = pts[0];
    let (bx, by) = pts[1];
    let (cx, cy) = pts[2];

    if ay == cy {
        return;
    }

    let (w, h) = img.dimensions();
    let iw = w as i32;
    let ih = h as i32;

    for y in ay.max(0)..cy.min(ih) {
        let (left_x, right_x) = if y < by {
            let x_ac = interpolate_x(ax, ay, cx, cy, y);
            let x_ab = interpolate_x(ax, ay, bx, by, y);
            if x_ac < x_ab { (x_ac, x_ab) } else { (x_ab, x_ac) }
        } else {
            let x_ac = interpolate_x(ax, ay, cx, cy, y);
            let x_bc = interpolate_x(bx, by, cx, cy, y);
            if x_ac < x_bc { (x_ac, x_bc) } else { (x_bc, x_ac) }
        };

        let sx = left_x.max(0).min(iw);
        let ex = right_x.max(0).min(iw);
        for x in sx..ex {
            if x >= 0 && x < iw {
                img.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}

fn interpolate_x(x0: i32, y0: i32, x1: i32, y1: i32, y: i32) -> i32 {
    if y0 == y1 {
        return x0;
    }
    x0 + (x1 - x0) * (y - y0) / (y1 - y0)
}

/// Draw pose skeleton + keypoints on an image.
pub fn annotate_poses_with_skeleton(
    img: &mut image::RgbImage,
    keypoints: &[[f32; 3]],
    skeleton: &[[usize; 2]],
    min_conf: f32,
    color: Rgb<u8>,
) {
    let (w, h) = img.dimensions();
    let w_f = w as f32;
    let h_f = h as f32;

    for &[a, b] in skeleton {
        if a >= keypoints.len() || b >= keypoints.len() {
            continue;
        }
        let ka = &keypoints[a];
        let kb = &keypoints[b];
        if ka[2] < min_conf || kb[2] < min_conf {
            continue;
        }
        draw_line(
            img,
            (ka[0] * w_f) as i32,
            (ka[1] * h_f) as i32,
            (kb[0] * w_f) as i32,
            (kb[1] * h_f) as i32,
            color,
        );
    }

    let radius: i32 = 2;
    for kp in keypoints {
        if kp[2] < min_conf {
            continue;
        }
        let cx = (kp[0] * w_f) as i32;
        let cy = (kp[1] * h_f) as i32;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let px = (cx + dx).clamp(0, w as i32 - 1) as u32;
                let py = (cy + dy).clamp(0, h as i32 - 1) as u32;
                img.put_pixel(px, py, color);
            }
        }
    }
}

/// Draw pose skeleton + keypoints on an image using the COCO skeleton.
///
/// Keypoints below `min_conf` (and skeleton edges touching them) are skipped.
///
/// # Example
///
/// ```
/// use image::{Rgb, RgbImage};
/// use mana_annotate::annotate_poses;
///
/// let mut img = RgbImage::from_pixel(16, 16, Rgb([0, 0, 0]));
/// // 17 COCO keypoints; only a confident one at the center is drawn.
/// let mut kps = [[0.0f32, 0.0, 0.0]; 17];
/// kps[0] = [0.5, 0.5, 0.9];
/// annotate_poses(&mut img, &kps, 0.3, Rgb([0, 255, 0]));
/// assert_eq!(img.get_pixel(8, 8).0, [0, 255, 0]);
/// ```
pub fn annotate_poses(
    img: &mut image::RgbImage,
    keypoints: &[[f32; 3]],
    min_conf: f32,
    color: Rgb<u8>,
) {
    annotate_poses_with_skeleton(img, keypoints, &COCO_SKELETON, min_conf, color)
}

/// Draw per-keypoint labels on an image.
#[allow(clippy::too_many_arguments)]
pub fn annotate_vertex_labels(
    img: &mut RgbImage,
    keypoints: &[[f32; 3]],
    labels: &[&str],
    min_conf: f32,
    text_scale: f32,
    text_color: Rgb<u8>,
    bg_color: Rgb<u8>,
    padding: i32,
) {
    let Some(font) = load_font() else { return };
    let (w, h) = img.dimensions();
    let w_f = w as f32;
    let h_f = h as f32;
    let scale_px = scale(text_scale);

    for (i, kp) in keypoints.iter().enumerate() {
        if kp[2] < min_conf {
            continue;
        }
        let label = labels.get(i).copied().unwrap_or("");
        if label.is_empty() {
            continue;
        }

        let anchor_x = (kp[0] * w_f) as i32;
        let anchor_y = (kp[1] * h_f) as i32;

        let (tw, th) = imageproc::drawing::text_size(scale_px, font, label);
        let tw = tw as i32;
        let th = th as i32;

        let rect_x = (anchor_x - tw / 2 - padding).max(0) as u32;
        let rect_y = (anchor_y - th / 2 - padding).max(0) as u32;
        let rect_w = (tw + 2 * padding) as u32;
        let rect_h = (th + 2 * padding) as u32;
        let rect_w_clamped = rect_w.min(w - rect_x);
        let rect_h_clamped = rect_h.min(h - rect_y);
        let rect = imageproc::rect::Rect::at(rect_x as i32, rect_y as i32)
            .of_size(rect_w_clamped, rect_h_clamped);
        imageproc::drawing::draw_filled_rect_mut(img, rect, bg_color);

        imageproc::drawing::draw_text_mut(
            img,
            text_color,
            anchor_x - tw / 2,
            anchor_y - th / 2,
            scale_px,
            font,
            label,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotate_poses_draws_keypoint() {
        let mut img = RgbImage::from_pixel(10, 10, Rgb([50u8, 50, 50]));
        let kps = [[0.5, 0.5, 0.9]];
        annotate_poses(&mut img, &kps, 0.3, Rgb([255, 0, 0]));
        assert_eq!(img.get_pixel(5, 5).0, [255, 0, 0]);
        assert_eq!(img.get_pixel(0, 0).0, [50, 50, 50]);
    }

    #[test]
    fn annotate_poses_skips_low_confidence() {
        let mut img = RgbImage::from_pixel(4, 4, Rgb([50u8, 50, 50]));
        let kps = [[0.5, 0.5, 0.2]];
        annotate_poses(&mut img, &kps, 0.3, Rgb([255, 0, 0]));
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(img.get_pixel(x, y).0, [50, 50, 50]);
            }
        }
    }

    #[test]
    fn annotate_poses_two_keypoints() {
        let mut img = RgbImage::from_pixel(10, 10, Rgb([0u8, 0, 0]));
        let kps = [[0.0, 0.0, 0.9], [1.0, 1.0, 0.9]];
        annotate_poses(&mut img, &kps, 0.3, Rgb([0, 255, 0]));
        assert_eq!(img.get_pixel(0, 0).0, [0, 255, 0]);
        assert_eq!(img.get_pixel(9, 9).0, [0, 255, 0]);
    }

    #[test]
    fn vertex_labels_no_crash() {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([10u8, 20, 30]));
        let kps = [[0.1, 0.1, 0.9], [0.9, 0.9, 0.5]];
        let labels = ["L", ""];
        annotate_vertex_labels(
            &mut img,
            &kps,
            &labels,
            0.3,
            12.0,
            Rgb([255, 255, 255]),
            Rgb([0, 0, 0]),
            2,
        );
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30]);
    }
}

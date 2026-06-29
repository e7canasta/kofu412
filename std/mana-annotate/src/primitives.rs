//! Raster primitives and alpha blending (mechanism).
//!
//! Low-level drawing that takes explicit colors and coordinates and writes
//! in place into an `RgbImage`. The blending helpers are the single source
//! of truth for the `dst = src * a + dst * (1 - a)` math reused by filled
//! rectangles, posture triangles and segmentation overlays.

use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_hollow_rect_mut, draw_line_segment_mut};
use imageproc::rect::Rect;

/// Blend a source RGB color into a destination RGB pixel.
#[inline]
pub(crate) fn blend_rgb(dst: &mut [u8], src: [u8; 3], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    dst[0] = (src[0] as f32 * a + dst[0] as f32 * inv) as u8;
    dst[1] = (src[1] as f32 * a + dst[1] as f32 * inv) as u8;
    dst[2] = (src[2] as f32 * a + dst[2] as f32 * inv) as u8;
}

/// Alpha-blend a non-zero overlay image onto a base image.
pub(crate) fn blend_overlay_masked(base: &mut RgbImage, overlay: &RgbImage, alpha: f32) {
    let overlay_bytes: &[u8] = overlay;
    let base_bytes: &mut [u8] = base;
    for (dst, src) in base_bytes
        .chunks_exact_mut(3)
        .zip(overlay_bytes.chunks_exact(3))
    {
        if src[0] != 0 || src[1] != 0 || src[2] != 0 {
            blend_rgb(dst, [src[0], src[1], src[2]], alpha);
        }
    }
}

/// Draw an anti-aliased line segment on an RGB image.
pub fn draw_line(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>) {
    draw_line_segment_mut(img, (x1 as f32, y1 as f32), (x2 as f32, y2 as f32), color);
}

/// Draw an oriented bounding box on an RGB image.
///
/// All geometry parameters are normalized 0..1 relative to the image dimensions.
/// `rotation` is in radians, counter-clockwise, in `[-PI/2, PI/2]`.
///
/// # Example
///
/// ```
/// use image::{Rgb, RgbImage};
/// use mana_annotate::draw_obb;
///
/// let mut img = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
/// // Axis-aligned box centered in the frame, half the width/height.
/// draw_obb(&mut img, 0.5, 0.5, 0.5, 0.5, 0.0, Rgb([255, 0, 0]));
/// ```
pub fn draw_obb(
    img: &mut RgbImage,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    rotation: f32,
    color: Rgb<u8>,
) {
    let (img_w, img_h) = img.dimensions();
    let cx_px = cx * img_w as f32;
    let cy_px = cy * img_h as f32;
    let hw = w * img_w as f32 * 0.5;
    let hh = h * img_h as f32 * 0.5;

    let cos_a = rotation.cos();
    let sin_a = rotation.sin();
    let corners: [(f32, f32); 4] = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];

    let mut pts = [(0i32, 0i32); 4];
    for (i, (dx, dy)) in corners.iter().enumerate() {
        let rx = cx_px + dx * cos_a - dy * sin_a;
        let ry = cy_px + dx * sin_a + dy * cos_a;
        pts[i] = (rx.round() as i32, ry.round() as i32);
    }

    for i in 0..4 {
        let j = (i + 1) % 4;
        draw_line_segment_mut(
            img,
            (pts[i].0 as f32, pts[i].1 as f32),
            (pts[j].0 as f32, pts[j].1 as f32),
            color,
        );
    }
}

/// Draw a hollow box outline in normalized center format at a given thickness.
///
/// `cx, cy, w, h` are normalized 0..1. The outline is drawn as `thickness`
/// nested 1px rectangles. Returns the pixel-space corners `(x1, y1, x2, y2)`
/// actually drawn, or `None` if the box is degenerate (zero area after
/// clamping to the image).
///
/// # Example
///
/// ```
/// use image::{Rgb, RgbImage};
/// use mana_annotate::draw_box_outline;
///
/// let mut img = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
/// let drawn = draw_box_outline(&mut img, 0.5, 0.5, 0.5, 0.5, Rgb([255, 0, 0]), 2);
/// assert!(drawn.is_some());
/// ```
pub fn draw_box_outline(
    img: &mut RgbImage,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    color: Rgb<u8>,
    thickness: i32,
) -> Option<(i32, i32, i32, i32)> {
    let (img_w, img_h) = img.dimensions();
    let fw = img_w as f32;
    let fh = img_h as f32;

    let x1 = ((cx - w * 0.5) * fw).round().max(0.0) as i32;
    let y1 = ((cy - h * 0.5) * fh).round().max(0.0) as i32;
    let x2 = ((cx + w * 0.5) * fw).round().min(fw - 1.0) as i32;
    let y2 = ((cy + h * 0.5) * fh).round().min(fh - 1.0) as i32;

    if x2 <= x1 || y2 <= y1 {
        return None;
    }

    for t in 0..thickness {
        let tx1 = (x1 + t).min(x2);
        let ty1 = (y1 + t).min(y2);
        let tx2 = (x2 - t).max(tx1);
        let ty2 = (y2 - t).max(ty1);
        if tx2 > tx1 && ty2 > ty1 {
            let rect = Rect::at(tx1, ty1).of_size((tx2 - tx1) as u32, (ty2 - ty1) as u32);
            draw_hollow_rect_mut(img, rect, color);
        }
    }

    Some((x1, y1, x2, y2))
}

/// Draw L-shaped corner brackets for a pixel-space box `(x1, y1, x2, y2)`.
///
/// `corner_len` is the bracket arm length and `thickness` its width, both in
/// pixels. Useful for a lighter-weight box style than a full outline.
pub fn draw_box_corners(
    img: &mut RgbImage,
    rect: (i32, i32, i32, i32),
    color: Rgb<u8>,
    thickness: i32,
    corner_len: i32,
) {
    let (x1, y1, x2, y2) = rect;
    let t = thickness.max(1);
    let len = corner_len.max(t);
    let mut h = |x: i32, y: i32| {
        draw_filled_rect_mut(img, Rect::at(x, y).of_size(len.max(1) as u32, t as u32), color);
    };
    // Horizontal arms.
    h(x1, y1);
    h(x2 - len, y1);
    h(x1, y2 - t);
    h(x2 - len, y2 - t);

    let mut v = |x: i32, y: i32| {
        draw_filled_rect_mut(img, Rect::at(x, y).of_size(t as u32, len.max(1) as u32), color);
    };
    // Vertical arms.
    v(x1, y1);
    v(x2 - t, y1);
    v(x1, y2 - len);
    v(x2 - t, y2 - len);
}

fn rounded_rect_points(x1: f32, y1: f32, x2: f32, y2: f32, radius: f32) -> Vec<(f32, f32)> {
    let r = radius
        .min((x2 - x1) * 0.5)
        .min((y2 - y1) * 0.5)
        .max(0.0);
    const STEPS: usize = 8;
    // Corner arc centers and their starting angle (radians), clockwise.
    let corners = [
        (x2 - r, y2 - r, 0.0_f32),                              // bottom-right
        (x1 + r, y2 - r, std::f32::consts::FRAC_PI_2),          // bottom-left
        (x1 + r, y1 + r, std::f32::consts::PI),                 // top-left
        (x2 - r, y1 + r, std::f32::consts::PI * 1.5),           // top-right
    ];
    let mut pts = Vec::with_capacity(corners.len() * (STEPS + 1));
    for &(cx, cy, start) in &corners {
        for s in 0..=STEPS {
            let a = start + (std::f32::consts::FRAC_PI_2) * (s as f32 / STEPS as f32);
            pts.push((cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    pts
}

/// Draw a rounded-corner box outline in pixel space.
///
/// `radius` is clamped to half the shorter side. With `radius == 0` this is a
/// plain rectangle outline.
pub fn draw_rounded_box_outline(
    img: &mut RgbImage,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    radius: f32,
    color: Rgb<u8>,
) {
    let pts = rounded_rect_points(x1 as f32, y1 as f32, x2 as f32, y2 as f32, radius);
    if pts.len() < 2 {
        return;
    }
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        draw_line_segment_mut(img, a, b, color);
    }
}

/// Draw a filled rectangle at a given pixel position.
pub fn draw_filled_rect_alpha(
    img: &mut RgbImage,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    color: Rgb<u8>,
    alpha: f32,
) {
    let (iw, ih) = img.dimensions();
    let left = x.max(0) as u32;
    let top = y.max(0) as u32;
    if left >= iw || top >= ih {
        return;
    }
    let rect = Rect::at(left as i32, top as i32).of_size(w.min(iw - left), h.min(ih - top));
    if rect.width() == 0 || rect.height() == 0 {
        return;
    }

    if alpha >= 1.0 {
        draw_filled_rect_mut(img, rect, color);
        return;
    }

    for py in rect.top()..rect.bottom() {
        for px in rect.left()..rect.right() {
            let pixel = img.get_pixel_mut(px as u32, py as u32);
            blend_rgb(&mut pixel.0, color.0, alpha);
        }
    }
}

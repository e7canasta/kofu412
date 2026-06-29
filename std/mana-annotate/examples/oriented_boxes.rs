//! Capability: oriented bounding boxes (`compute_mask_obb`,
//! `compute_polygon_obb`, `draw_obb`).
//!
//! Builds a rotated rectangle mask, recovers its oriented box via PCA, and
//! draws it. Also recovers an OBB straight from polygon vertices. Useful when
//! improving the PCA/extent math in `geom::obb`.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example oriented_boxes -- [out_dir]
//! ```

use image::{DynamicImage, Rgb, RgbImage};

mod common;

/// Rasterize a rotated rectangle into a binary mask.
fn rotated_rect_mask(w: usize, h: usize, angle: f32, half_w: f32, half_h: f32) -> Vec<u8> {
    let mut mask = vec![0u8; w * h];
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            // Project into the rectangle's local frame.
            let u = dx * cos_a + dy * sin_a;
            let v = -dx * sin_a + dy * cos_a;
            if u.abs() <= half_w && v.abs() <= half_h {
                mask[y * w + x] = 1;
            }
        }
    }
    mask
}

fn main() {
    let out_dir = common::out_dir();
    let (w, h) = (200usize, 200usize);

    // ~30 degree rotated rectangle.
    let angle = 30f32.to_radians();
    let mask = rotated_rect_mask(w, h, angle, 60.0, 25.0);

    let obb = mana_annotate::compute_mask_obb(&mask, w, h).expect("non-empty mask");
    println!(
        "compute_mask_obb -> center=({:.3},{:.3}) size=({:.3},{:.3}) rot={:.1} deg",
        obb.cx,
        obb.cy,
        obb.w,
        obb.h,
        obb.rotation.to_degrees()
    );

    // Draw the recovered OBB over a render of the mask.
    let mut img = RgbImage::from_pixel(w as u32, h as u32, Rgb([20, 20, 20]));
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] != 0 {
                img.put_pixel(x as u32, y as u32, Rgb([70, 70, 90]));
            }
        }
    }
    mana_annotate::draw_obb(&mut img, obb.cx, obb.cy, obb.w, obb.h, obb.rotation, Rgb([255, 80, 0]));
    common::save(&DynamicImage::ImageRgb8(img), &out_dir, "oriented_boxes.png");

    // OBB straight from polygon vertices (normalized), e.g. from a detector.
    let polygon = [[0.3, 0.4], [0.7, 0.3], [0.8, 0.6], [0.4, 0.7]];
    if let Some(poly_obb) = mana_annotate::compute_polygon_obb(&polygon) {
        println!(
            "compute_polygon_obb -> center=({:.3},{:.3}) rot={:.1} deg",
            poly_obb.cx,
            poly_obb.cy,
            poly_obb.rotation.to_degrees()
        );
    }
}

//! Capability: zero-copy RGB ROI cropping.
//!
//! Shows the ergonomic `Size`/`Rect` wrappers and the two cropping paths:
//! 1. `crop_roi` — allocate a fresh patch.
//! 2. `crop_roi_into` — reuse a caller-owned buffer across ROIs (no per-crop
//!    allocation after warm-up).
//!
//! Each ROI is saved as its own PNG.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-image --example crop_roi -- [out_dir]
//! ```

use image::{DynamicImage, Rgb, RgbImage};
use mana_image::{crop_roi, crop_roi_into, Rect, Size};

mod common;

fn main() {
    let out_dir = common::out_dir();

    let src = Size::new(256, 192);
    let scene = RgbImage::from_fn(src.w, src.h, |x, y| {
        Rgb([(x % 256) as u8, (y % 256) as u8, 128])
    });
    let rgb = scene.as_raw();

    // --- 1. Allocate a single ROI. ---
    let roi = Rect::new(32, 24, 96, 96);
    let patch = crop_roi(rgb, src, roi);
    let patch_img = RgbImage::from_raw(roi.w, roi.h, patch).expect("patch is RGB8");
    common::save(
        &DynamicImage::ImageRgb8(patch_img),
        &out_dir,
        "crop_roi_single.png",
    );
    println!("[crop] single ROI {:?} → {} bytes", roi, (roi.w * roi.h * 3));

    // --- 2. Reuse one buffer across a grid of ROIs (zero-copy). ---
    let mut buf = Vec::new();
    let tile = Size::new(64, 64);
    for (i, (rx, ry)) in [(0, 0), (96, 0), (0, 96), (96, 96)].into_iter().enumerate() {
        crop_roi_into(&mut buf, rgb, src, Rect::new(rx, ry, tile.w, tile.h));
        let tile_img = RgbImage::from_raw(tile.w, tile.h, buf.clone()).expect("tile is RGB8");
        common::save(
            &DynamicImage::ImageRgb8(tile_img),
            &out_dir,
            &format!("crop_roi_tile_{i}.png"),
        );
    }
    println!("[crop] 4 tiles cropped reusing a single buffer (cap={})", buf.capacity());
}

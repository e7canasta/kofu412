//! Capability: image → NCHW tensor (letterbox + bilinear resize).
//!
//! Demonstrates the full preprocessing surface:
//! 1. Ergonomic `Preprocessor` over a decoded `DynamicImage` (YOLO `[0,1]`),
//!    inspecting the returned scale/padding metadata.
//! 2. RF-DETR (ImageNet) policy — same call, different normalization.
//! 3. The zero-copy hot path: `run_rgb_reuse` reusing the internal scratch
//!    buffer across frames (no per-frame allocation after warm-up).
//!
//! The YOLO tensor is rebuilt into an RGB image so the letterbox bars are visible.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-image --example preprocess -- [out_dir]
//! ```

use image::{DynamicImage, Rgb, RgbImage};
use mana_image::{Normalization, Preprocessor, Size};

mod common;

/// A diagonal gradient so the resize + letterbox is easy to see.
fn gradient(size: Size) -> RgbImage {
    RgbImage::from_fn(size.w, size.h, |x, y| {
        Rgb([
            (x * 255 / size.w.max(1)) as u8,
            (y * 255 / size.h.max(1)) as u8,
            96,
        ])
    })
}

/// Rebuild an RGB image from a YOLO `[0,1]` NCHW tensor for visualization.
fn yolo_tensor_to_rgb(tensor: &[f32], size: Size) -> RgbImage {
    let (w, h) = (size.w as usize, size.h as usize);
    let plane = w * h;
    RgbImage::from_fn(size.w, size.h, |x, y| {
        let i = y as usize * w + x as usize;
        let ch = |c: usize| (tensor[c * plane + i].clamp(0.0, 1.0) * 255.0) as u8;
        Rgb([ch(0), ch(1), ch(2)])
    })
}

fn main() {
    let out_dir = common::out_dir();

    // Wide source (16:9-ish) → vertical letterbox bars in a square target.
    let src = Size::new(320, 180);
    let img = DynamicImage::ImageRgb8(gradient(src));
    let target = Size::new(256, 256);

    // --- 1. YOLO via the ergonomic facade, with metadata. ---
    let pp = Preprocessor::yolo(target);
    let result = pp.run(&img);
    println!(
        "[yolo] input={:?} orig={:?} scale={:.4} padding(top,left)=({:.1},{:.1}) len={}",
        result.input_shape,
        result.orig_shape,
        result.scale,
        result.padding.0,
        result.padding.1,
        result.tensor.len(),
    );
    let vis = yolo_tensor_to_rgb(&result.tensor, target);
    common::save(
        &DynamicImage::ImageRgb8(vis),
        &out_dir,
        "preprocess_yolo_letterbox.png",
    );

    // --- 2. RF-DETR (ImageNet) — same mechanism, different policy. ---
    let rfdetr = Preprocessor::rfdetr(Size::new(192, 192));
    let rgb = img.to_rgb8();
    let t = rfdetr.run_rgb(rgb.as_raw(), src);
    let (min, max) = t.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &v| {
        (lo.min(v), hi.max(v))
    });
    println!(
        "[rfdetr] norm={:?} len={} range=[{:.3},{:.3}] (ImageNet-standardized)",
        Normalization::ImageNet,
        t.len(),
        min,
        max,
    );

    // --- 3. Zero-copy hot path: reuse the internal scratch across frames. ---
    let mut stream = Preprocessor::yolo(target);
    let frame = img.to_rgb8();
    for f in 0..3 {
        let tensor = stream.run_rgb_reuse(frame.as_raw(), src);
        println!("[stream] frame {f}: reused buffer, len={}", tensor.len());
    }
}

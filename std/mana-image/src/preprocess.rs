//! Image → NCHW f32 tensor (bilinear resize with letterbox padding).
//!
//! Output is a flat `f32` `[C*H*W]` in NCHW layout (Ultralytics-style letterbox).
//!
//! Design — **mechanism vs policy**:
//! - `Letterbox` — geometry value object (scale + padding), computed once.
//! - `resample_into` — the single bilinear + letterbox loop (the *mechanism*).
//! - `Normalize` — per-model normalization (the *policy*), injected as a
//!   monomorphized generic so the hot loop stays zero-cost.
//!
//! Zero-copy: the `*_into` variants fill a caller-owned buffer, no extra alloc.
//!
//! For an ergonomic wrapper over these functions see [`crate::api::Preprocessor`].
//! `crop_rgb` / `crop_rgb_into` are re-exported here for backwards compatibility;
//! their home is now [`crate::crop`].

use image::{DynamicImage, GenericImageView};

pub use crate::crop::{crop_rgb, crop_rgb_into};

/// Parameters for mapping inference-space coordinates back to image-space.
#[derive(Debug, Clone)]
pub struct PreprocessResult {
    /// NCHW flat tensor (channels * height * width).
    pub tensor: Vec<f32>,
    /// Model input dimensions (height, width)
    pub input_shape: (u32, u32),
    /// Original image dimensions (height, width)  
    pub orig_shape: (u32, u32),
    /// Scale factor applied to both axes during letterbox
    pub scale: f32,
    /// Padding (top, left) in pixels added during letterbox
    pub padding: (f32, f32),
}

// ── Mechanism ────────────────────────────────────────────────────────────────

const CHANNELS: usize = 3;

/// Letterbox geometry: aspect-preserving scale plus centering padding.
struct Letterbox {
    scale: f32,
    scaled_w: u32,
    scaled_h: u32,
    pad_left: u32,
    pad_top: u32,
    target_w: u32,
    target_h: u32,
}

impl Letterbox {
    /// Fit `src` into `target` preserving aspect ratio (Ultralytics rule).
    fn fit(src_w: u32, src_h: u32, target_w: u32, target_h: u32) -> Self {
        let scale = (target_w as f32 / src_w as f32).min(target_h as f32 / src_h as f32);
        let scaled_w = (src_w as f32 * scale) as u32;
        let scaled_h = (src_h as f32 * scale) as u32;
        let pad_left = (target_w - scaled_w) / 2;
        let pad_top = (target_h - scaled_h) / 2;
        Self {
            scale,
            scaled_w,
            scaled_h,
            pad_left,
            pad_top,
            target_w,
            target_h,
        }
    }
}

/// Bilinear resize + letterbox into `dst` (NCHW), applying `normalize` (POLICY).
///
/// `pad01` is the padding fill expressed in [0,1] *before* normalization, so the
/// fill follows the same policy as sampled pixels. `dst` must already be sized to
/// `CHANNELS * target_h * target_w`. `normalize` is a generic (monomorphized) so
/// the per-pixel loop carries no indirection — preserving the zero-cost hot path.
#[inline]
fn resample_into<N: Fn(usize, f32) -> f32>(
    dst: &mut [f32],
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    lb: &Letterbox,
    pad01: f32,
    normalize: N,
) {
    let iw = lb.target_w as usize;
    let ih = lb.target_h as usize;
    let sw = src_w as usize;
    let pad_left = lb.pad_left as usize;
    let pad_top = lb.pad_top as usize;
    let scaled_w = lb.scaled_w as usize;
    let scaled_h = lb.scaled_h as usize;
    let scale = lb.scale;
    let plane = ih * iw;

    for dy in 0..ih {
        for dx in 0..iw {
            let out_base = dy * iw + dx;
            if dx < pad_left
                || dx >= pad_left + scaled_w
                || dy < pad_top
                || dy >= pad_top + scaled_h
            {
                for c in 0..CHANNELS {
                    dst[c * plane + out_base] = normalize(c, pad01);
                }
                continue;
            }

            let sx = (dx as f32 - pad_left as f32 + 0.5) / scale - 0.5;
            let sy = (dy as f32 - pad_top as f32 + 0.5) / scale - 0.5;

            let x0 = (sx.floor() as usize).min(sw - 1);
            let y0 = (sy.floor() as usize).min(src_h as usize - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(src_h as usize - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let i00 = (y0 * sw + x0) * CHANNELS;
            let i01 = (y0 * sw + x1) * CHANNELS;
            let i10 = (y1 * sw + x0) * CHANNELS;
            let i11 = (y1 * sw + x1) * CHANNELS;

            for c in 0..CHANNELS {
                let v = (1.0 - fx) * (1.0 - fy) * rgb[i00 + c] as f32
                    + fx * (1.0 - fy) * rgb[i01 + c] as f32
                    + (1.0 - fx) * fy * rgb[i10 + c] as f32
                    + fx * fy * rgb[i11 + c] as f32;
                dst[c * plane + out_base] = normalize(c, v / 255.0);
            }
        }
    }
}

// ── Policies ─────────────────────────────────────────────────────────────────

/// Ultralytics letterbox fill: gray 114/255 (before normalization).
const YOLO_PAD01: f32 = 114.0 / 255.0;
/// RF-DETR pads with black (0) and lets ImageNet normalization shift it.
const RFDETR_PAD01: f32 = 0.0;

/// YOLO policy: plain [0,1] scaling (channel-independent).
#[inline]
fn norm_unit(_channel: usize, pixel_01: f32) -> f32 {
    pixel_01
}

// ImageNet normalization constants for RF-DETR.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// RF-DETR policy: ImageNet `(pixel/255 - mean) / std` per channel.
#[inline]
fn norm_imagenet(channel: usize, pixel_01: f32) -> f32 {
    (pixel_01 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
}

// ── Public API (thin adapters; signatures preserved) ──────────────────────────

/// Preprocess raw RGB bytes for YOLO inference (zero-copy path for iceoryx2 pipelines).
///
/// Unlike [`preprocess_yolo`], this avoids constructing a `DynamicImage` intermediate.
/// Performs bilinear resize with letterbox padding, normalizes to [0,1], NCHW layout.
///
/// # Panics
/// Panics if `rgb.len() < (src_w * src_h * 3)`.
///
/// # Examples
/// ```
/// use mana_image::preprocess_rgb;
/// let rgb = vec![0u8; 320 * 240 * 3];
/// let tensor = preprocess_rgb(&rgb, 320, 240, 640, 640);
/// assert_eq!(tensor.len(), 3 * 640 * 640);
/// ```
pub fn preprocess_rgb(rgb: &[u8], src_w: u32, src_h: u32, target_w: u32, target_h: u32) -> Vec<f32> {
    let lb = Letterbox::fit(src_w, src_h, target_w, target_h);
    let mut tensor = vec![0.0f32; CHANNELS * target_h as usize * target_w as usize];
    resample_into(&mut tensor, rgb, src_w, src_h, &lb, YOLO_PAD01, norm_unit);
    tensor
}

/// Preprocess into a reusable buffer (YOLO letterbox, bilinear resize, NCHW).
///
/// Same as [`preprocess_rgb`] but writes into `tensor` (cleared and resized).
///
/// # Panics
/// Panics if `rgb.len() < (src_w * src_h * 3)`.
pub fn preprocess_rgb_into(
    tensor: &mut Vec<f32>,
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) {
    let lb = Letterbox::fit(src_w, src_h, target_w, target_h);
    tensor.clear();
    tensor.resize(CHANNELS * target_h as usize * target_w as usize, 0.0);
    resample_into(tensor, rgb, src_w, src_h, &lb, YOLO_PAD01, norm_unit);
}

/// Preprocess raw RGB bytes for RF-DETR inference (zero-copy path for service pipelines).
///
/// Same bilinear resize + letterbox as [`preprocess_rgb`], but applies ImageNet
/// normalization `(pixel/255 - mean) / std` instead of plain [0,1] scaling.
///
/// # Panics
/// Panics if `rgb.len() < (src_w * src_h * 3)`.
pub fn preprocess_rfdetr_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) -> Vec<f32> {
    let lb = Letterbox::fit(src_w, src_h, target_w, target_h);
    let mut tensor = vec![0.0f32; CHANNELS * target_h as usize * target_w as usize];
    resample_into(&mut tensor, rgb, src_w, src_h, &lb, RFDETR_PAD01, norm_imagenet);
    tensor
}

/// Preprocess into a reusable buffer for RF-DETR (ImageNet normalization).
///
/// Same as [`preprocess_rfdetr_rgb`] but writes into `tensor` (cleared and resized).
///
/// # Panics
/// Panics if `rgb.len() < (src_w * src_h * 3)`.
pub fn preprocess_rfdetr_rgb_into(
    tensor: &mut Vec<f32>,
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) {
    let lb = Letterbox::fit(src_w, src_h, target_w, target_h);
    tensor.clear();
    tensor.resize(CHANNELS * target_h as usize * target_w as usize, 0.0);
    resample_into(tensor, rgb, src_w, src_h, &lb, RFDETR_PAD01, norm_imagenet);
}

/// Preprocess an image for YOLO inference.
///
/// Performs:
/// 1. Bilinear resize maintaining aspect ratio (fit within target)
/// 2. Letterbox padding to reach exact target dimensions
/// 3. BGR→RGB channel reordering (handled by image crate)
/// 4. Normalize [0,255] → [0,1] f32
/// 5. NCHW layout [C, H, W] flat
///
/// `target_w` and `target_h` should match the model's input dimensions.
///
/// # Examples
/// ```
/// use image::{DynamicImage, RgbImage};
/// use mana_image::preprocess_yolo;
/// let img = DynamicImage::ImageRgb8(RgbImage::new(320, 180));
/// let out = preprocess_yolo(&img, 640, 640);
/// assert_eq!(out.input_shape, (640, 640));
/// assert_eq!(out.orig_shape, (180, 320));
/// ```
pub fn preprocess_yolo(img: &DynamicImage, target_w: u32, target_h: u32) -> PreprocessResult {
    let (orig_w, orig_h) = img.dimensions();
    let rgb = img.to_rgb8();
    let lb = Letterbox::fit(orig_w, orig_h, target_w, target_h);
    let mut tensor = vec![0.0f32; CHANNELS * target_h as usize * target_w as usize];
    resample_into(&mut tensor, rgb.as_raw(), orig_w, orig_h, &lb, YOLO_PAD01, norm_unit);
    PreprocessResult {
        tensor,
        input_shape: (target_h, target_w),
        orig_shape: (orig_h, orig_w),
        scale: lb.scale,
        padding: (lb.pad_top as f32, lb.pad_left as f32),
    }
}

/// Preprocess an image for RF-DETR inference.
///
/// Same pipeline as [`preprocess_yolo`] but applies ImageNet normalization
/// `(pixel/255 - mean) / std` per channel instead of plain [0,1] scaling.
pub fn preprocess_rfdetr(img: &DynamicImage, target_w: u32, target_h: u32) -> PreprocessResult {
    let (orig_w, orig_h) = img.dimensions();
    let rgb = img.to_rgb8();
    let lb = Letterbox::fit(orig_w, orig_h, target_w, target_h);
    let mut tensor = vec![0.0f32; CHANNELS * target_h as usize * target_w as usize];
    resample_into(
        &mut tensor,
        rgb.as_raw(),
        orig_w,
        orig_h,
        &lb,
        RFDETR_PAD01,
        norm_imagenet,
    );
    PreprocessResult {
        tensor,
        input_shape: (target_h, target_w),
        orig_shape: (orig_h, orig_w),
        scale: lb.scale,
        padding: (lb.pad_top as f32, lb.pad_left as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, RgbImage};

    fn checkerboard_rgb(w: u32, h: u32) -> Vec<u8> {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let v = (((x + y) % 2) * 200 + 30) as u8;
                rgb[i] = v;
                rgb[i + 1] = v.wrapping_add(10);
                rgb[i + 2] = v.wrapping_add(20);
            }
        }
        rgb
    }

    #[test]
    fn output_length_is_nchw() {
        let rgb = checkerboard_rgb(7, 5);
        let t = preprocess_rgb(&rgb, 7, 5, 16, 12);
        assert_eq!(t.len(), 3 * 12 * 16);
    }

    // Golden / regression net: the allocating and `*_into` paths must agree
    // byte-for-byte, locking the mechanism against accidental divergence.
    #[test]
    fn yolo_alloc_matches_into() {
        let rgb = checkerboard_rgb(13, 9);
        let owned = preprocess_rgb(&rgb, 13, 9, 32, 32);
        let mut buf = Vec::new();
        preprocess_rgb_into(&mut buf, &rgb, 13, 9, 32, 32);
        assert_eq!(owned, buf);
    }

    #[test]
    fn rfdetr_alloc_matches_into() {
        let rgb = checkerboard_rgb(11, 17);
        let owned = preprocess_rfdetr_rgb(&rgb, 11, 17, 24, 24);
        let mut buf = Vec::new();
        preprocess_rfdetr_rgb_into(&mut buf, &rgb, 11, 17, 24, 24);
        assert_eq!(owned, buf);
    }

    // The DynamicImage path must equal the raw-RGB path for identical pixels.
    #[test]
    fn dynamic_image_matches_raw_rgb_yolo() {
        let rgb = checkerboard_rgb(10, 6);
        let img = DynamicImage::ImageRgb8(RgbImage::from_raw(10, 6, rgb.clone()).unwrap());
        let from_img = preprocess_yolo(&img, 20, 16);
        let from_raw = preprocess_rgb(&rgb, 10, 6, 20, 16);
        assert_eq!(from_img.tensor, from_raw);
        assert!((from_img.scale - (16.0f32 / 6.0).min(20.0 / 10.0)).abs() < 1e-6);
    }

    #[test]
    fn dynamic_image_matches_raw_rgb_rfdetr() {
        let rgb = checkerboard_rgb(9, 9);
        let img = DynamicImage::ImageRgb8(RgbImage::from_raw(9, 9, rgb.clone()).unwrap());
        let from_img = preprocess_rfdetr(&img, 16, 16);
        let from_raw = preprocess_rfdetr_rgb(&rgb, 9, 9, 16, 16);
        assert_eq!(from_img.tensor, from_raw);
    }

    // Padding policy: YOLO fills the letterbox bars with gray 114/255.
    #[test]
    fn yolo_padding_fill_is_gray_114() {
        // Wide source → vertical letterbox bars top & bottom at target.
        let rgb = checkerboard_rgb(40, 10);
        let t = preprocess_rgb(&rgb, 40, 10, 32, 32);
        let plane = 32 * 32;
        // Top-left corner pixel is always in the pad region here.
        for c in 0..3 {
            assert!((t[c * plane] - 114.0 / 255.0).abs() < 1e-6);
        }
    }

    // Padding policy: RF-DETR fills bars with ImageNet-normalized zero.
    #[test]
    fn rfdetr_padding_fill_is_imagenet_zero() {
        let rgb = checkerboard_rgb(40, 10);
        let t = preprocess_rfdetr_rgb(&rgb, 40, 10, 32, 32);
        let plane = 32 * 32;
        for c in 0..3 {
            let expected = (0.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            assert!((t[c * plane] - expected).abs() < 1e-6);
        }
    }
}

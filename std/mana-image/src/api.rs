//! Ergonomic facade over the free-function mechanisms.
//!
//! The functions in [`crate::preprocess`] and [`crate::crop`] are the *mechanisms*:
//! explicit, positional, and zero-copy. This module is a thin *policy* layer that
//! makes them memorable without hiding any power:
//!
//! - [`Size`] / [`Rect`] replace loose `(w, h)` / `(x, y, w, h)` integers, killing
//!   the classic width/height swap bug (a *parameter object*).
//! - [`Normalization`] turns the per-model policy into a first-class value instead
//!   of being baked into a function name (`preprocess_rgb` vs `preprocess_rfdetr_rgb`).
//! - [`Preprocessor`] is a reusable config object that *owns its scratch buffer*,
//!   so the zero-copy path needs no buffer bookkeeping from the caller.
//!
//! Every method here delegates to the legacy free functions, so behavior — and the
//! golden tests guarding it — are unchanged. The classic API stays fully public.
//!
//! ```
//! use mana_image::{Normalization, Preprocessor, Size};
//!
//! // Configure once; reuse across frames.
//! let mut pp = Preprocessor::yolo(Size::new(640, 640));
//! let frame = vec![0u8; 320 * 240 * 3];
//! let tensor = pp.run_rgb_reuse(&frame, Size::new(320, 240));
//! assert_eq!(tensor.len(), 3 * 640 * 640);
//! assert_eq!(pp.normalization(), Normalization::Unit);
//! ```

use image::DynamicImage;

use crate::crop;
use crate::preprocess::{self, PreprocessResult};

/// A width/height pair in pixels.
///
/// Using a named type instead of two `u32` arguments prevents accidentally
/// swapping width and height at a call site.
///
/// ```
/// use mana_image::Size;
/// let s = Size::new(640, 480);
/// assert_eq!((s.w, s.h), (640, 480));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Size {
    /// Width in pixels.
    pub w: u32,
    /// Height in pixels.
    pub h: u32,
}

impl Size {
    /// Construct a [`Size`] from width and height.
    #[must_use]
    pub const fn new(w: u32, h: u32) -> Self {
        Self { w, h }
    }

    /// Number of pixels (`w * h`).
    #[must_use]
    pub const fn area(self) -> u64 {
        self.w as u64 * self.h as u64
    }
}

/// An axis-aligned rectangle in pixel coordinates.
///
/// ```
/// use mana_image::Rect;
/// let roi = Rect::new(10, 20, 100, 50);
/// assert_eq!(roi.w * roi.h, 5000);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    /// Left edge (x offset) in pixels.
    pub x: u32,
    /// Top edge (y offset) in pixels.
    pub y: u32,
    /// Width in pixels.
    pub w: u32,
    /// Height in pixels.
    pub h: u32,
}

impl Rect {
    /// Construct a [`Rect`] from origin and extent.
    #[must_use]
    pub const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }
}

/// Normalization policy applied after the letterbox resize.
///
/// Modeled as a closed enum (not a trait) on purpose: the set of supported
/// model families is small and known, and the per-pixel hot path must stay
/// branch-predictable and zero-cost. Adding a family is a single new variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Normalization {
    /// Plain `[0,1]` scaling — the YOLO family.
    #[default]
    Unit,
    /// ImageNet per-channel standardization `(pixel/255 - mean) / std` — RF-DETR.
    ImageNet,
}

/// Reusable preprocessing configuration plus an owned scratch buffer.
///
/// Build it once with the target input size and a [`Normalization`] policy, then
/// run it per frame. The four legacy preprocess functions collapse into this one
/// object plus a policy value:
///
/// | Legacy free function          | Ergonomic call                       |
/// |-------------------------------|--------------------------------------|
/// | `preprocess_yolo(img, w, h)`  | `Preprocessor::yolo(sz).run(img)`    |
/// | `preprocess_rfdetr(img, w, h)`| `Preprocessor::rfdetr(sz).run(img)`  |
/// | `preprocess_rgb(..)`          | `pp.run_rgb(rgb, src)`               |
/// | `preprocess_rgb_into(..)`     | `pp.run_rgb_into(dst, rgb, src)`     |
///
/// ```
/// use mana_image::{Preprocessor, Size};
/// let pp = Preprocessor::rfdetr(Size::new(576, 576));
/// let rgb = vec![0u8; 64 * 48 * 3];
/// let tensor = pp.run_rgb(&rgb, Size::new(64, 48));
/// assert_eq!(tensor.len(), 3 * 576 * 576);
/// ```
pub struct Preprocessor {
    target: Size,
    norm: Normalization,
    scratch: Vec<f32>,
}

impl Preprocessor {
    /// Create a preprocessor for `target` input size with an explicit policy.
    #[must_use]
    pub fn new(target: Size, norm: Normalization) -> Self {
        Self {
            target,
            norm,
            scratch: Vec::new(),
        }
    }

    /// Shortcut for the YOLO family ([`Normalization::Unit`]).
    #[must_use]
    pub fn yolo(target: Size) -> Self {
        Self::new(target, Normalization::Unit)
    }

    /// Shortcut for the RF-DETR family ([`Normalization::ImageNet`]).
    #[must_use]
    pub fn rfdetr(target: Size) -> Self {
        Self::new(target, Normalization::ImageNet)
    }

    /// The configured model input size.
    #[must_use]
    pub fn target(&self) -> Size {
        self.target
    }

    /// The configured normalization policy.
    #[must_use]
    pub fn normalization(&self) -> Normalization {
        self.norm
    }

    /// Preprocess a decoded image, returning the tensor plus letterbox metadata.
    ///
    /// Delegates to [`preprocess::preprocess_yolo`] / [`preprocess::preprocess_rfdetr`].
    ///
    /// ```
    /// use image::{DynamicImage, RgbImage};
    /// use mana_image::{Preprocessor, Size};
    /// let img = DynamicImage::ImageRgb8(RgbImage::new(40, 30));
    /// let out = Preprocessor::yolo(Size::new(64, 64)).run(&img);
    /// assert_eq!(out.input_shape, (64, 64));
    /// assert_eq!(out.orig_shape, (30, 40));
    /// ```
    #[must_use]
    pub fn run(&self, img: &DynamicImage) -> PreprocessResult {
        match self.norm {
            Normalization::Unit => preprocess::preprocess_yolo(img, self.target.w, self.target.h),
            Normalization::ImageNet => {
                preprocess::preprocess_rfdetr(img, self.target.w, self.target.h)
            }
        }
    }

    /// Preprocess raw RGB8 bytes into a freshly allocated tensor.
    ///
    /// # Panics
    /// Panics if `rgb.len() < src.area() * 3`.
    #[must_use]
    pub fn run_rgb(&self, rgb: &[u8], src: Size) -> Vec<f32> {
        match self.norm {
            Normalization::Unit => {
                preprocess::preprocess_rgb(rgb, src.w, src.h, self.target.w, self.target.h)
            }
            Normalization::ImageNet => {
                preprocess::preprocess_rfdetr_rgb(rgb, src.w, src.h, self.target.w, self.target.h)
            }
        }
    }

    /// Preprocess raw RGB8 bytes into a caller-owned buffer (zero-copy reuse).
    ///
    /// `dst` is cleared and resized as needed; after warm-up there are no
    /// allocations. Prefer this when you manage the destination buffer yourself.
    ///
    /// # Panics
    /// Panics if `rgb.len() < src.area() * 3`.
    pub fn run_rgb_into(&self, dst: &mut Vec<f32>, rgb: &[u8], src: Size) {
        match self.norm {
            Normalization::Unit => {
                preprocess::preprocess_rgb_into(dst, rgb, src.w, src.h, self.target.w, self.target.h)
            }
            Normalization::ImageNet => preprocess::preprocess_rfdetr_rgb_into(
                dst,
                rgb,
                src.w,
                src.h,
                self.target.w,
                self.target.h,
            ),
        }
    }

    /// Preprocess into the preprocessor's own scratch buffer and borrow the result.
    ///
    /// This is the most ergonomic zero-copy path: the buffer lives inside `self`,
    /// so repeated calls reuse the same allocation with no caller bookkeeping.
    ///
    /// # Panics
    /// Panics if `rgb.len() < src.area() * 3`.
    ///
    /// ```
    /// use mana_image::{Preprocessor, Size};
    /// let mut pp = Preprocessor::yolo(Size::new(32, 32));
    /// let rgb = vec![0u8; 16 * 16 * 3];
    /// let t1_len = pp.run_rgb_reuse(&rgb, Size::new(16, 16)).len();
    /// let t2_len = pp.run_rgb_reuse(&rgb, Size::new(16, 16)).len(); // reuses buffer
    /// assert_eq!(t1_len, t2_len);
    /// ```
    pub fn run_rgb_reuse(&mut self, rgb: &[u8], src: Size) -> &[f32] {
        let (tw, th) = (self.target.w, self.target.h);
        match self.norm {
            Normalization::Unit => {
                preprocess::preprocess_rgb_into(&mut self.scratch, rgb, src.w, src.h, tw, th)
            }
            Normalization::ImageNet => {
                preprocess::preprocess_rfdetr_rgb_into(&mut self.scratch, rgb, src.w, src.h, tw, th)
            }
        }
        &self.scratch
    }
}

/// Crop a rectangular ROI out of a tightly-packed RGB8 buffer.
///
/// Ergonomic wrapper over [`crop::crop_rgb`] using [`Size`] / [`Rect`].
///
/// # Panics
/// Panics if `roi` is not fully inside `src` (the underlying slice copy is
/// out of bounds). Clamp `roi` to `src` beforehand.
///
/// ```
/// use mana_image::{crop_roi, Rect, Size};
/// let rgb: Vec<u8> = (0..(4 * 4 * 3) as u8).collect();
/// let patch = crop_roi(&rgb, Size::new(4, 4), Rect::new(1, 1, 2, 2));
/// assert_eq!(patch.len(), 2 * 2 * 3);
/// ```
#[must_use]
pub fn crop_roi(rgb: &[u8], src: Size, roi: Rect) -> Vec<u8> {
    crop::crop_rgb(rgb, src.w, src.h, roi.x, roi.y, roi.w, roi.h)
}

/// Crop a rectangular ROI into a caller-owned buffer (zero-copy reuse).
///
/// Ergonomic wrapper over [`crop::crop_rgb_into`]. `dst` is cleared and resized.
///
/// # Panics
/// Panics if `roi` is not fully inside `src`.
pub fn crop_roi_into(dst: &mut Vec<u8>, rgb: &[u8], src: Size, roi: Rect) {
    crop::crop_rgb_into(dst, rgb, src.w, src.h, roi.x, roi.y, roi.w, roi.h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp_rgb(s: Size) -> Vec<u8> {
        (0..(s.area() as usize * 3)).map(|i| (i % 256) as u8).collect()
    }

    // The facade must be byte-identical to the legacy free functions.
    #[test]
    fn preprocessor_matches_legacy_yolo() {
        let src = Size::new(23, 15);
        let rgb = ramp_rgb(src);
        let via_api = Preprocessor::yolo(Size::new(48, 48)).run_rgb(&rgb, src);
        let legacy = preprocess::preprocess_rgb(&rgb, src.w, src.h, 48, 48);
        assert_eq!(via_api, legacy);
    }

    #[test]
    fn preprocessor_matches_legacy_rfdetr() {
        let src = Size::new(19, 21);
        let rgb = ramp_rgb(src);
        let via_api = Preprocessor::rfdetr(Size::new(32, 32)).run_rgb(&rgb, src);
        let legacy = preprocess::preprocess_rfdetr_rgb(&rgb, src.w, src.h, 32, 32);
        assert_eq!(via_api, legacy);
    }

    #[test]
    fn reuse_matches_into() {
        let src = Size::new(17, 9);
        let rgb = ramp_rgb(src);
        let mut pp = Preprocessor::yolo(Size::new(40, 40));
        let reused = pp.run_rgb_reuse(&rgb, src).to_vec();
        let mut buf = Vec::new();
        Preprocessor::yolo(Size::new(40, 40)).run_rgb_into(&mut buf, &rgb, src);
        assert_eq!(reused, buf);
    }

    #[test]
    fn crop_roi_matches_legacy() {
        let src = Size::new(10, 8);
        let rgb = ramp_rgb(src);
        let roi = Rect::new(2, 1, 5, 4);
        let via_api = crop_roi(&rgb, src, roi);
        let legacy = crop::crop_rgb(&rgb, src.w, src.h, roi.x, roi.y, roi.w, roi.h);
        assert_eq!(via_api, legacy);
    }

    #[test]
    fn normalization_default_is_unit() {
        assert_eq!(Normalization::default(), Normalization::Unit);
    }
}

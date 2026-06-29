//! Image preprocessing and segmentation-mask utilities.
//!
//! A small, dependency-light toolkit (only the `image` crate) for the CPU-side
//! glue around object-detection models: turning frames into NCHW tensors and
//! turning model masks back into polygons. No IPC, no ORT, no `mana-types`.
//!
//! # Two ways to use it
//!
//! - **Ergonomic facade** ([`Preprocessor`], [`Size`], [`Rect`], [`Normalization`]):
//!   memorable, hard to misuse, and what new contributors should reach for first.
//!
//!   ```
//!   use mana_image::{Preprocessor, Size};
//!   let mut pp = Preprocessor::yolo(Size::new(640, 640));
//!   let frame = vec![0u8; 320 * 240 * 3];
//!   let tensor = pp.run_rgb_reuse(&frame, Size::new(320, 240)); // zero-copy reuse
//!   assert_eq!(tensor.len(), 3 * 640 * 640);
//!   ```
//!
//! - **Classic free functions** ([`preprocess_yolo`], [`preprocess_rgb`],
//!   [`crop::crop_rgb`], [`find_contours`], …): explicit and positional. The
//!   facade is a thin policy layer over these; both stay fully public.
//!
//! # Module map (each is a self-contained mechanism)
//!
//! - [`preprocess`] — bilinear resize + letterbox → NCHW f32; normalization is an
//!   injected policy (YOLO `[0,1]` / ImageNet).
//! - [`crop`] — RGB ROI cropping (zero-copy into a reusable buffer).
//! - [`contour`] — Moore-Neighbor boundary tracing.
//! - [`mask`] — connected components, polygon rasterization.
//! - [`geometry`] — Ramer-Douglas-Peucker polygon simplification.
#![forbid(unsafe_code)]

pub mod api;
pub mod contour;
pub mod crop;
pub mod geometry;
pub mod mask;
pub mod preprocess;

pub use api::{crop_roi, crop_roi_into, Normalization, Preprocessor, Rect, Size};
pub use contour::{find_contours, find_contours_buffered};
pub use geometry::{approximate_polygon_dp, arc_length};
pub use mask::{
    all_connected_components, count_foreground, largest_connected_component, rasterize_polygon,
    ConnectedComponent,
};
pub use preprocess::{
    preprocess_rfdetr, preprocess_rfdetr_rgb, preprocess_rgb, preprocess_yolo, PreprocessResult,
};

/// Convenience re-exports for the ergonomic API: `use mana_image::prelude::*;`.
pub mod prelude {
    pub use crate::api::{crop_roi, crop_roi_into, Normalization, Preprocessor, Rect, Size};
    pub use crate::preprocess::PreprocessResult;
}

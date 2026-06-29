#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Drawing and geometric processing for computer-vision overlays.
//!
//! `mana-annotate` renders detection boxes, instance-segmentation masks and
//! human poses onto RGB frames, and provides the geometric primitives
//! (oriented bounding boxes, polygonization, mask decoding) that feed those
//! overlays. It depends only on [`image`] and [`imageproc`] plus the
//! workspace's `mana-geometry`, and contains no I/O, IPC or model code.
//!
//! # Architecture: mechanism vs policy
//!
//! The crate is split into two layers, mirroring the
//! "mechanism / policy" separation used elsewhere in the platform:
//!
//! - **Mechanism** (low level, no styling decisions): pure primitives that
//!   just execute. Geometry ([`compute_mask_obb`], [`compute_polygon_obb`],
//!   [`mask_to_polygons`]), mask decoding ([`rle_decode`],
//!   [`decode_compact_mask`]), raster primitives ([`draw_line`], [`draw_obb`],
//!   [`draw_filled_rect_alpha`]), text ([`draw_text_with_background`]),
//!   resolution heuristics ([`calculate_optimal_text_scale`],
//!   [`calculate_optimal_line_thickness`]) and the color palette
//!   ([`palette`]).
//! - **Policy** (high level): the `annotate_*` entry points that decide
//!   colors, thresholds and label layout, then drive the mechanisms.
//!   See [`annotate_detections`], [`annotate_poses`] and
//!   [`annotate_segments`].
//!
//! # Two ways to annotate
//!
//! - **Free functions** (`annotate_detections`, `annotate_poses`,
//!   `annotate_segments`): one call, fixed styling, returns a new image.
//! - **Composable annotators** ([`annotators`]): small configurable values
//!   ([`BoxAnnotator`], [`LabelAnnotator`], [`MaskAnnotator`],
//!   [`OrientedBoxAnnotator`], [`VertexAnnotator`], [`EdgeAnnotator`]) with a
//!   uniform [`Annotator::annotate`] / [`KeyPointAnnotator::annotate`] method
//!   that writes in place and chains, in the spirit of Roboflow supervision.
//!
//! # Zero-copy boundaries
//!
//! Inputs flow as borrowed slices and tuples that map directly onto the
//! platform's ABI structs (for example detections as
//! `&[(f32, f32, f32, f32, f32, u16)]` in normalized `0..1` coordinates, and
//! keypoints as `&[[f32; 3]]`). Functions borrow rather than own, and write
//! in place into `&mut RgbImage` wherever the call site already holds a
//! buffer. New allocations only happen where a fresh image must be returned.
//!
//! # Example
//!
//! ```
//! use std::collections::HashMap;
//! use image::{DynamicImage, RgbImage};
//!
//! let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(128, 128, image::Rgb([30, 30, 30])));
//! // One centered detection: (cx, cy, w, h, confidence, class_id), normalized.
//! let detections = [(0.5, 0.5, 0.4, 0.4, 0.9, 0u16)];
//! let class_names = HashMap::from([(0u16, "person".to_string())]);
//!
//! let annotated = mana_annotate::annotate_detections(&frame, &detections, &class_names);
//! assert_eq!(annotated.to_rgb8().dimensions(), (128, 128));
//! ```

/// Composable, configurable annotators (supervision-style API).
pub mod annotators;
/// Backward-compatible facade re-exporting the public annotation surface.
pub mod annotator;
/// Backward-compatible facade re-exporting drawing utilities.
pub mod draw_utils;
/// System font loading and pixel-scale helpers (mechanism, text layer).
pub mod font;
/// Standard class color palette and contrast helpers (mechanism, color layer).
pub mod palette;

mod annotate;
mod data;
mod decode;
mod geom;
mod primitives;
mod render;
mod style;
mod text;

pub use annotator::{
    annotate_detections, annotate_poses, annotate_poses_with_skeleton,
    annotate_segments, annotate_vertex_labels,
    compute_mask_obb, compute_polygon_obb, draw_line, draw_obb,
    decode_compact_mask, draw_posture_triangles, mask_to_polygons, rle_decode, MaskObb, SegmentOverlay,
};
pub use draw_utils::{
    calculate_optimal_line_thickness, calculate_optimal_text_scale,
    draw_box_outline, draw_box_with_label, draw_filled_rect_alpha, draw_text_with_background,
};

pub use annotators::{
    Annotator, BackgroundOverlayAnnotator, BlurAnnotator, BoxAnnotator, BoxCornerAnnotator,
    CircleAnnotator, ColorAnnotator, DotAnnotator, EdgeAnnotator, EllipseAnnotator, HaloAnnotator,
    HeatMapAnnotator, KeyPointAnnotator, LabelAnnotator, LineZoneAnnotator, MaskAnnotator,
    OrientedBoxAnnotator, PercentageBarAnnotator, PixelateAnnotator, PolygonAnnotator,
    PolygonZoneAnnotator, RoundBoxAnnotator, TemporalAnnotator, TraceAnnotator, TriangleAnnotator,
    VertexAnnotator,
};
pub use data::{DetectionTuple, Detections, KeyPoints};
pub use palette::ColorPalette;
pub use style::{ColorLookup, Position};

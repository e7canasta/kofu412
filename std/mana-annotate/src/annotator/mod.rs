//! Compatibility facade.
//!
//! Historically the public API lived under `mana_annotate::annotator::*`.
//! The implementation now lives in the `annotate`, `geom`, `decode` and
//! `primitives` modules; this module re-exports those symbols so existing
//! call sites keep compiling unchanged.

pub use crate::annotate::detection::annotate_detections;
pub use crate::annotate::pose::{
    annotate_poses, annotate_poses_with_skeleton, annotate_vertex_labels, draw_posture_triangles,
    COCO_SKELETON,
};
pub use crate::annotate::segment::{annotate_segments, SegmentOverlay};
pub use crate::decode::{decode_compact_mask, rle_decode};
pub use crate::geom::obb::{compute_mask_obb, compute_polygon_obb, MaskObb};
pub use crate::geom::polygon::mask_to_polygons;
pub use crate::primitives::{draw_line, draw_obb};

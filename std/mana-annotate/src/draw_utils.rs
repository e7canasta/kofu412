//! Compatibility facade for resolution-aware drawing utilities.
//!
//! These symbols now live in the `render`, `text`, `primitives` and
//! `annotate::detection` modules; this module re-exports them under the
//! original `mana_annotate::draw_utils::*` paths.

pub use crate::annotate::detection::draw_box_with_label;
pub use crate::primitives::{
    draw_box_corners, draw_box_outline, draw_filled_rect_alpha, draw_rounded_box_outline,
};
pub use crate::render::{calculate_optimal_line_thickness, calculate_optimal_text_scale};
pub use crate::text::draw_text_with_background;

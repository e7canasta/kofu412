//! Policy layer: high-level annotation entry points.
//!
//! Each submodule decides colors, thresholds and label layout for one task
//! (detection, pose, segmentation) and drives the mechanism layer
//! (`primitives`, `text`, `geom`, `palette`) to draw the result.

pub mod detection;
pub mod pose;
pub mod segment;

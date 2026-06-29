// mana-geometry — Spatial Geometry Commons
// =======================================================
// Shared by mana-detect, mana-pose, mana-segment, mana-scene.
// Every crate that manipulates bounding boxes, computes IoU,
// does NMS, or transforms coordinates uses this.
//
// This is NOT per-model code (that stays in each crate).
// It IS the reusable math that multiple subsystems need.
//
// Kernel equivalent: lib/geometry/ or include/linux/math.h
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bbox;
pub mod compact_mask;
pub mod iou;
pub mod nms;
pub mod polygon;
pub mod transform;

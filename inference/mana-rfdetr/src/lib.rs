// mana-rfdetr — RF-DETR end-to-end decode for detect, segment, pose.
// ====================================================================
// DETR-family models output per-query boxes + logits + optional masks/keypoints.
// No anchor grid, no NMS — post-processing is sigmoid on logits, top-k across
// (query, class) pairs, and coordinate unletterboxing.
//
// Depends on mana-geometry for coordinate transforms (unletterbox, bilinear_resize_mask)
// and mana-decode-common for standalone utilities (class names, ROI, OBB, annotation).
#![forbid(unsafe_code)]

pub mod common;
pub mod detect;
pub mod dialect;
pub mod pose;
pub mod segment;

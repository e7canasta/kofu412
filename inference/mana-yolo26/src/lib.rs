// mana-yolo26 — End-to-End YOLO decode for detect, pose, and segment.
// =====================================================================
// Model family: YOLO26 (and RF-DETR).
// Output shape: [1, max_det, features] — NMS already baked into the ONNX graph.
// No transpose needed. Detections are pre-sorted by confidence.
#![forbid(unsafe_code)]

pub mod detect;
pub mod dialect;
pub mod pose;
pub mod segment;

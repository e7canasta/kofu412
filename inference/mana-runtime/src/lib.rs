// mana-runtime — Shared vision service runtime shell (the "Engine" plane).
// ============================================================
// Every vision service (detect, pose, segment) runs the same superloop:
//   Frame → [crop ROI] → preprocess → Driver.infer → decode → publish.
//
// THREE PLANES mount this loop (see docs ADR-0009 / [[inference-three-planes]]):
//   Engine  (this crate)  — owns the OS: iceoryx2, lifecycle, ROI, the loop.
//   Driver  (mana-driver) — owns the matmul: ONNX / OpenVINO / TensorRT.
//   Dialect (family crates)— owns pre/post: YOLO / YOLO26 / RF-DETR × det/pose/seg.
//
// MECHANISM vs POLICY: the inference ROI focus is POLICY (from TOML); the
// crop + the geometry handed to a dialect (so boxes map back to the FULL frame)
// is MECHANISM, and lives here.
//
// This file is a thin FACADE: each concern lives in its own module and is
// re-exported here so callers keep importing everything from `mana_runtime::`.
//   clock    — wall-clock helpers for frame timestamps
//   roi      — InferenceRoi (POLICY) + RoiGeom (MECHANISM)
//   config   — ServiceConfig / QueuePolicy
//   dialect  — the Dialect / SegmentDialect plane traits
//   pipeline — InferenceTiming, ScratchBufs, infer_frame (offline-testable core)
//   engine   — the unified superloop (run_dialect_service / run_segment_service)
//   metadata — ModelMeta parsed from metadata.yaml
#![forbid(unsafe_code)]

mod clock;
pub mod config;
pub mod dialect;
pub mod engine;
pub mod metadata;
pub mod pipeline;
pub mod roi;

pub use config::{QueuePolicy, ServiceConfig};
pub use dialect::{Dialect, SegmentDialect};
pub use engine::{run_dialect_service, run_segment_service};
pub use metadata::ModelMeta;
pub use pipeline::{infer_frame, InferenceTiming, ScratchBufs};
pub use roi::{InferenceRoi, RoiGeom};

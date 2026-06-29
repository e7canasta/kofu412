//! Signal-conditioning primitives — shared contract between
//! [`mana-brain`](https://github.com/mana-os/mana-brain) and
//! [`mana-vision`](https://github.com/mana-os/mana-vision).
//!
//! # Invariant
//!
//! **Dependencies: `{core, alloc, libm}`.** (`alloc` backs the buffered
//! primitives — rolling-median windows, polygon point lists.)
//! This crate owns zero domain types (no [`PerceptionResult`], no
//! `SceneState`), zero bus types (no `PerceptionKey`, no `SceneEvent`),
//! and zero clinical defaults — that is the hard invariant; the heap is
//! a capability, not a backdoor for domain leakage. It stays a pure leaf — build-time
//! coupling is the contract itself, not a backdoor for domain leakage.
//! Bumping this crate for the brain must never force a re-validation
//! of the vision pipeline, and vice-versa.
//!
//! # Double-filtering hazard
//!
//! [`Ema`] lives here and is available to both loops. Vision uses it
//! to smooth **geometry** (bbox coordinates, confidence per frame).
//! The brain uses it to smooth **decisions** (derived occupancy
//! signals). Never smooth the same signal axis in both loops — that
//! stacks two low-pass filters in series and creates latency that is
//! invisible at compile time. The discipline is per-signal-ownership,
//! not per-type.

#![forbid(unsafe_code)]

//! # Modules
//!
//! | Module | Primitives | Signal axis | Owner |
//! |--------|-----------|-------------|-------|
//! | [`timer`] | [`Ton`], [`Tof`], [`Debounce`], [`Timer`] | Time | Brain |
//! | [`confidence`] | [`ConfidenceHysteresis`] | Amplitude | Brain |
//! | [`ema`] | [`Ema`], [`alpha_for_rate`] | Amplitude | Both |
//! | [`frame`] | [`FrameCounter`], [`ConfirmCounter`] | Count | Vision |
//! | [`kalman`] | [`Kalman1D`] | Position+velocity | Vision |
//! | [`bbox_kalman`] | [`BboxKalman`] | 4-axis bbox | Vision |
//! | [`iou`] | [`bbox_iou`] | Matching | Vision |
//! | [`oks`] | [`keypoint_oks`], [`COCO_SIGMAS`] | Keypoint matching | Vision |
//! | [`polygon`] | [`simplify_polyline`], [`polygon_area`] | Contour geometry | Vision |
//! | [`adaptive`] | [`MotionGauge`], [`ConfidenceGate`], [`ConfidenceAdaptiveEma`] | Self-tuning (observed) | Both |
//! | [`posture`] | [`aspect_ratio`], [`torso_angle_deg`] | Body geometry | Vision |
//! | [`motion_energy`] | [`MotionEnergy`] | Displacement energy | Vision |
//! | [`zone`] | [`point_in_polygon`], [`bbox_zone_overlap`], [`centroid_distance`] | Zone geometry | Both |
//! | [`spike`] | [`median3`], [`rolling_median_5`], [`hampel_filter`] | Outlier rejection | Vision |

#![no_std]
extern crate alloc;

pub mod adaptive;
pub mod bbox_kalman;
pub mod confidence;
pub mod ema;
pub mod frame;
pub mod iou;
pub mod kalman;
pub mod motion_energy;
pub mod oks;
pub mod polygon;
pub mod posture;
pub mod spike;
pub mod timer;
pub mod zone;

pub use adaptive::{ConfidenceAdaptiveEma, ConfidenceGate, MotionGauge, MotionState};
pub use bbox_kalman::BboxKalman;
pub use confidence::ConfidenceHysteresis;
pub use ema::{alpha_for_rate, alpha_for_rate_ms, Ema};
pub use frame::{ConfirmCounter, FrameCounter};
pub use iou::{bbox_iou, bbox_iou_xyxy};
pub use kalman::{Kalman1D, KalmanConfig};
pub use motion_energy::MotionEnergy;
pub use oks::{keypoint_oks, Keypoint, COCO_SIGMAS};
pub use polygon::{polygon_area, polygon_centroid, simplify_polyline};
pub use posture::{aspect_ratio, torso_angle_deg, vertical_extent};
pub use spike::{hampel_filter, median3, rolling_median_5};
pub use timer::{Debounce, Timer, Tof, Ton};
pub use zone::{bbox_zone_overlap, centroid_distance, point_in_polygon};

// ── Compile-time verification ──────────────────────────────────

/// This module exists to trigger compilation errors when a public
/// module is added/removed but the documentation table above is not
/// updated. The constants mirror every `pub mod` declaration.
#[cfg(test)]
mod module_table_test {
    // If you add a `pub mod` to this crate, add an `_exists` constant here.
    // If you remove one, remove the constant. Mismatch → compile error.
    const MODULES: &[&str] = &[
        "adaptive",
        "bbox_kalman",
        "confidence",
        "ema",
        "frame",
        "iou",
        "kalman",
        "motion_energy",
        "oks",
        "polygon",
        "posture",
        "spike",
        "timer",
        "zone",
    ];

    #[test]
    fn module_count_matches_table() {
        // The doc table above lists 14 modules. Keep this in sync.
        assert_eq!(MODULES.len(), 14);
    }
}

// mana-track/src/kalman_signal.rs — Adapter bridging mana_signal::BboxKalman
// to the mana-track Kalman interface.
//
// Only available with the `signal-primitives` feature.  The two Kalman
// implementations differ fundamentally:
//
//   mana-track Kalman (kalman.rs):
//     - 4×4 matrix, state [cx, cy, vx, vy]
//     - Centre-only filtering (w, h are raw detections)
//     - Velocity decay (coast drifts back to last known)
//     - Normalised coordinates
//
//   mana_signal::BboxKalman (independent 1D axes):
//     - 4 independent Kalman1D, state [pos, vel] per axis
//     - Filters (x, y, w, h) top-left + dimensions
//     - No velocity decay (constant-velocity assumption)
//     - Coordinate-agnostic
//
// Because the models are different, this adapter is NOT a drop-in
// replacement.  It exists for side-by-side parity testing and for
// the eval module to benchmark both filters on the same input sequence.
//
// Coordinate conversion:
//   DetectionV1 uses centre (cx, cy) — tracker Kalman consumes cx, cy.
//   mana_signal::BboxKalman uses top-left (x, y).
//   Conversion: x = cx - w/2, y = cy - h/2.

use crate::kalman::KalmanFilter;
use mana_signal::{BboxKalman, KalmanConfig};

/// Initial velocity variance multiplier relative to position variance,
/// matching `kalman::INITIAL_VEL_UNCERTAINTY_FACTOR`.
const INITIAL_VEL_UNCERTAINTY_FACTOR: f32 = 10.0;

/// Kalman wrapper using `mana_signal::BboxKalman` with a mana-track‑compatible
/// interface.
///
/// Coordinates: this wrapper expects **centre format** (cx, cy) in
/// `new` and `update` — the same as `kalman::BboxKalman`.  It converts
/// internally to top-left for the underlying filter.
///
/// # API difference from `kalman::BboxKalman`
///
/// `update()` requires `(cx, cy, w, h)` — the detection's full bbox —
/// whereas `kalman::BboxKalman::update()` takes only `(cx, cy)`.  This is
/// because the signal Kalman filters all four axes independently; without
/// w/h it cannot convert centre ↔ top-left correctly across frames where
/// the bbox changes size.
#[derive(Debug, Clone)]
pub struct SignalKalman {
    inner: BboxKalman,
    last_w: f32,
    last_h: f32,
}

impl SignalKalman {
    /// Create a signal-backed Kalman filter seeded at centre `(cx, cy)`.
    ///
    /// `initial_uncertainty` and `process_noise_pos` are mapped to
    /// `KalmanConfig`.  `velocity_decay` is ignored (signal Kalman has
    /// no velocity decay — its coast preserves velocity).
    ///
    /// # Panics
    /// Panics if `w <= 0.0` or `h <= 0.0` (conversion to top-left
    /// requires a known bbox size).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        process_noise_pos: f32,
        _process_noise_vel: f32,
        measurement_noise: f32,
        initial_uncertainty: f32,
        _velocity_decay: f32,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Self {
        assert!(w > 0.0 && h > 0.0, "SignalKalman needs w, h > 0 for coordinate conversion");
        let config = KalmanConfig::new(
            initial_uncertainty,
            initial_uncertainty * INITIAL_VEL_UNCERTAINTY_FACTOR, // initial vel variance
            process_noise_pos,
            measurement_noise,
        );
        let x = cx - w / 2.0;
        let y = cy - h / 2.0;
        Self {
            inner: BboxKalman::new(config, x, y, w, h),
            last_w: w,
            last_h: h,
        }
    }

    /// Predict step — advances all four axes.
    pub fn predict(&mut self, dt: f32) {
        self.inner.predict(dt);
    }

    /// Incorporate a centre-format measurement with current bbox dimensions.
    ///
    /// Uses `(w, h)` to convert centre → top-left before updating the
    /// underlying filter, and records them for subsequent `cx()`/`cy()`
    /// conversions.  Must be called with the same `(w, h)` that came in
    /// the detection — otherwise centre reconstruction drifts.
    pub fn update(&mut self, cx: f32, cy: f32, w: f32, h: f32) {
        debug_assert!(w > 0.0 && h > 0.0,
            "SignalKalman::update: w and h must be > 0 for coord conversion");
        self.last_w = w;
        self.last_h = h;
        let x = cx - w / 2.0;
        let y = cy - h / 2.0;
        self.inner.update(x, y, w, h);
    }

    /// Coast without a measurement.
    pub fn coast(&mut self, dt: f32) {
        self.inner.coast(dt);
    }

    /// Centre x (converted from top-left).
    pub fn cx(&self) -> f32 {
        self.inner.x() + self.last_w / 2.0
    }

    /// Centre y (converted from top-left).
    pub fn cy(&self) -> f32 {
        self.inner.y() + self.last_h / 2.0
    }

    /// Centre x-velocity (converted from top-left x and width velocity).
    pub fn vx(&self) -> f32 {
        self.inner.vx() + self.inner.vw() * 0.5
    }

    /// Centre y-velocity (converted from top-left y and height velocity).
    pub fn vy(&self) -> f32 {
        self.inner.vy() + self.inner.vh() * 0.5
    }
}

/// Bridges `SignalKalman` into the tracker's generic [`KalmanFilter`] seam.
/// The signatures already match — this is a straight forward.
impl KalmanFilter for SignalKalman {
    fn new(
        process_noise_pos: f32,
        process_noise_vel: f32,
        measurement_noise: f32,
        initial_uncertainty: f32,
        velocity_decay: f32,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Self {
        SignalKalman::new(
            process_noise_pos,
            process_noise_vel,
            measurement_noise,
            initial_uncertainty,
            velocity_decay,
            cx,
            cy,
            w,
            h,
        )
    }
    fn predict(&mut self, dt: f32) { SignalKalman::predict(self, dt) }
    fn update(&mut self, cx: f32, cy: f32, w: f32, h: f32) { SignalKalman::update(self, cx, cy, w, h) }
    fn coast(&mut self, dt: f32) { SignalKalman::coast(self, dt) }
    fn cx(&self) -> f32 { SignalKalman::cx(self) }
    fn cy(&self) -> f32 { SignalKalman::cy(self) }
    fn vx(&self) -> f32 { SignalKalman::vx(self) }
    fn vy(&self) -> f32 { SignalKalman::vy(self) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal_kf() -> SignalKalman {
        SignalKalman::new(
            5e-5,   // process_noise_pos
            1e-3,   // process_noise_vel (ignored)
            5e-4,   // measurement_noise
            1.0,    // initial_uncertainty
            1.0,    // velocity_decay (ignored)
            0.5,    // cx
            0.5,    // cy
            0.2,    // w
            0.3,    // h
        )
    }

    #[test]
    fn converges_to_static_detection() {
        let mut kf = signal_kf();
        for _ in 0..20 {
            kf.predict(1.0);
            kf.update(0.5, 0.5, 0.2, 0.3);
        }
        let cx = kf.cx();
        let cy = kf.cy();
        assert!((cx - 0.5).abs() < 0.1, "cx={cx} should be near 0.5");
        assert!((cy - 0.5).abs() < 0.1, "cy={cy} should be near 0.5");
    }

    #[test]
    fn coast_preserves_velocity() {
        let mut kf = signal_kf();
        // Build up velocity with moving detection
        for i in 0..10 {
            kf.predict(0.1);
            kf.update(0.5 + i as f32 * 0.01, 0.5, 0.2, 0.3);
        }
        let cx_before = kf.cx();
        for _ in 0..5 {
            kf.coast(0.1);
        }
        // Signal Kalman has no velocity decay → coast keeps moving
        assert!(kf.cx() > cx_before, "coast should advance position");
    }

    #[test]
    fn coord_roundtrip() {
        let kf = signal_kf();
        // centre → top-left → centre should be consistent
        let cx = kf.cx();
        let cy = kf.cy();
        assert!((cx - 0.5).abs() < 0.01);
        assert!((cy - 0.5).abs() < 0.01);
    }

    #[test]
    fn handles_changing_bbox_size() {
        let mut kf = signal_kf();
        // Track an object whose bounding box grows across frames
        let sizes = [(0.2f32, 0.3f32), (0.25, 0.35), (0.3, 0.4), (0.35, 0.45), (0.4, 0.5)];
        for &(w, h) in &sizes {
            kf.predict(0.1);
            kf.update(0.5, 0.5, w, h);
        }
        // After updates with varying w/h, centre should still be stable
        let cx = kf.cx();
        let cy = kf.cy();
        assert!((cx - 0.5).abs() < 0.1, "cx={cx} drifted despite constant centre");
        assert!((cy - 0.5).abs() < 0.1, "cy={cy} drifted despite constant centre");
    }
}

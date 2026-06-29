//! Bounding-box Kalman tracker — four independent 1-D Kalman filters
//! for `(x, y, w, h)`, composed into a single stateful struct.

use crate::kalman::{Kalman1D, KalmanConfig};

/// 4-axis Kalman tracker for a bounding box `(x, y, w, h)`.
///
/// Runs one [`Kalman1D`] per coordinate axis with a shared
/// [`KalmanConfig`]. This is the standard approach in SORT and
/// DeepSORT trackers, where each axis is modelled as a
/// constant-velocity linear system.
///
/// # Example
///
/// ```ignore
/// use mana_signal::{BboxKalman, KalmanConfig};
/// let cfg = KalmanConfig::new(100.0, 500.0, 0.5, 2.0);
/// let mut tracker = BboxKalman::new(cfg, 10.0, 20.0, 50.0, 80.0);
/// tracker.predict_and_update(0.1, 12.0, 22.0, 51.0, 81.0);
/// ```
#[derive(Debug, Clone)]
pub struct BboxKalman {
    kx: Kalman1D,
    ky: Kalman1D,
    kw: Kalman1D,
    kh: Kalman1D,
}

impl BboxKalman {
    #[must_use]
    pub fn new(config: KalmanConfig, x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            kx: Kalman1D::new(config.clone(), x),
            ky: Kalman1D::new(config.clone(), y),
            kw: Kalman1D::new(config.clone(), w),
            kh: Kalman1D::new(config, h),
        }
    }

    /// Advance all four axes by `dt` seconds (prediction step).
    pub fn predict(&mut self, dt: f32) {
        self.kx.predict(dt);
        self.ky.predict(dt);
        self.kw.predict(dt);
        self.kh.predict(dt);
    }

    /// Incorporate a full bbox measurement (update step).
    pub fn update(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.kx.update(x);
        self.ky.update(y);
        self.kw.update(w);
        self.kh.update(h);
    }

    /// Predict + update in one call.
    pub fn predict_and_update(&mut self, dt: f32, x: f32, y: f32, w: f32, h: f32) {
        self.predict(dt);
        self.update(x, y, w, h);
    }

    /// Coast without a measurement — only the prediction step runs.
    pub fn coast(&mut self, dt: f32) {
        self.predict(dt);
    }

    // ── Accessors ────────────────────────────────────────────────

    #[must_use]
    pub fn x(&self) -> f32 { self.kx.position() }

    #[must_use]
    pub fn y(&self) -> f32 { self.ky.position() }

    #[must_use]
    pub fn w(&self) -> f32 { self.kw.position() }

    #[must_use]
    pub fn h(&self) -> f32 { self.kh.position() }

    #[must_use]
    pub fn bbox(&self) -> (f32, f32, f32, f32) {
        (self.x(), self.y(), self.w(), self.h())
    }

    #[must_use]
    pub fn vx(&self) -> f32 { self.kx.velocity() }

    #[must_use]
    pub fn vy(&self) -> f32 { self.ky.velocity() }

    #[must_use]
    pub fn vw(&self) -> f32 { self.kw.velocity() }

    #[must_use]
    pub fn vh(&self) -> f32 { self.kh.velocity() }

    /// Re-initialise the tracker to a new bbox (e.g. on re-id).
    pub fn reset(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.kx.reset(x);
        self.ky.reset(y);
        self.kw.reset(w);
        self.kh.reset(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kalman::KalmanConfig;

    fn tracking_cfg() -> KalmanConfig {
        KalmanConfig::new(100.0, 1.0, 0.01, 1.0)
    }

    #[test]
    fn converges_to_static_bbox() {
        let mut t = BboxKalman::new(tracking_cfg(), 10.0, 20.0, 50.0, 80.0);
        for _ in 0..30 {
            t.predict_and_update(0.1, 10.0, 20.0, 50.0, 80.0);
        }
        assert!((t.x() - 10.0).abs() < 0.5);
        assert!((t.y() - 20.0).abs() < 0.5);
        assert!((t.w() - 50.0).abs() < 0.5);
        assert!((t.h() - 80.0).abs() < 0.5);
    }

    #[test]
    fn coast_moves_bbox() {
        let cfg = KalmanConfig::new(0.1, 1.0, 0.0, 1.0);
        let mut t = BboxKalman::new(cfg, 0.0, 0.0, 10.0, 10.0);
        for i in 1..=20 {
            t.predict_and_update(0.1, i as f32 * 0.5, 0.0, 10.0, 10.0);
        }
        let x_before = t.x();
        for _ in 0..10 {
            t.coast(0.1);
        }
        assert!(t.x() > x_before + 0.3);
    }

    #[test]
    fn reset_clears_state() {
        let mut t = BboxKalman::new(tracking_cfg(), 10.0, 20.0, 50.0, 80.0);
        t.predict_and_update(0.1, 15.0, 25.0, 55.0, 85.0);
        t.reset(0.0, 0.0, 100.0, 100.0);
        assert!((t.x() - 0.0).abs() < 0.001);
        assert!((t.y() - 0.0).abs() < 0.001);
        assert!((t.w() - 100.0).abs() < 0.001);
        assert!((t.h() - 100.0).abs() < 0.001);
    }
}

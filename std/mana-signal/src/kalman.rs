//! 1-D Kalman filter with constant-velocity motion model.
//!
//! One instance per coordinate axis is the standard building block
//! for bounding-box and keypoint tracking in computer vision.

/// Configuration bundle for [`Kalman1D`] and [`BboxKalman`](super::BboxKalman).
///
/// # Tuning for 1–2 fps
///
/// - `initial_variance` — large (e.g. 100.0): "I don't know where".
/// - `initial_vel_variance` — large (e.g. 500.0): a person can move
///   hundreds of px/s; seed big so the filter acquires velocity fast.
/// - `process_noise` — expected acceleration (e.g. 0.5 body-lengths/s²).
/// - `measurement_noise` — detector jitter in px (e.g. 2.0).
#[derive(Debug, Clone)]
pub struct KalmanConfig {
    pub initial_variance: f32,
    pub initial_vel_variance: f32,
    pub process_noise: f32,
    pub measurement_noise: f32,
}

impl KalmanConfig {
    #[must_use]
    pub const fn new(
        initial_variance: f32,
        initial_vel_variance: f32,
        process_noise: f32,
        measurement_noise: f32,
    ) -> Self {
        Self { initial_variance, initial_vel_variance, process_noise, measurement_noise }
    }
}

/// 1-D Kalman filter with constant-velocity motion model.
///
/// Tracks a single coordinate (x, y, w, or h) across frames.
/// One `Kalman1D` per axis is the standard building block for
/// bounding-box tracking in computer vision.
///
/// State: `[position, velocity]`. Measurement: `position` only.
#[derive(Debug, Clone)]
pub struct Kalman1D {
    pos: f32,
    vel: f32,
    /// 2×2 covariance matrix, stored as (a, b, c) where:
    ///   a = P[0,0] (position variance)
    ///   b = P[0,1] = P[1,0] (position-velocity covariance)
    ///   c = P[1,1] (velocity variance)
    cov_a: f32,
    cov_b: f32,
    cov_c: f32,
    config: KalmanConfig,
}

impl Kalman1D {
    #[must_use]
    pub fn new(config: KalmanConfig, initial_position: f32) -> Self {
        Self {
            pos: initial_position,
            vel: 0.0,
            cov_a: config.initial_variance,
            cov_b: 0.0,
            cov_c: config.initial_vel_variance,
            config,
        }
    }

    /// Advance the state by `dt` seconds (prediction step).
    ///
    /// Call this before each `update()` — even if there is no
    /// measurement to apply (coasting on the model).
    pub fn predict(&mut self, dt: f32) {
        debug_assert!(dt >= 0.0, "dt must be non-negative");

        self.pos += self.vel * dt;

        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;

        let a = self.cov_a;
        let b = self.cov_b;
        let c = self.cov_c;

        self.cov_a = a + 2.0 * b * dt + c * dt2 + self.config.process_noise * dt4 / 4.0;
        self.cov_b = b + c * dt + self.config.process_noise * dt3 / 2.0;
        self.cov_c = c + self.config.process_noise * dt2;
    }

    /// Incorporate a position measurement (update step).
    ///
    /// Returns the corrected position.
    pub fn update(&mut self, measurement: f32) -> f32 {
        let a = self.cov_a;
        let b = self.cov_b;
        let c = self.cov_c;
        let r = self.config.measurement_noise;

        let s = a + r;
        let k0 = a / s;
        let k1 = b / s;

        let y = measurement - self.pos;

        self.pos += k0 * y;
        self.vel += k1 * y;

        self.cov_a = (1.0 - k0) * a;
        self.cov_b = (1.0 - k0) * b;
        self.cov_c = c - k1 * b;

        self.pos
    }

    /// Predict + update in one call (vision hot-path convenience).
    pub fn predict_and_update(&mut self, dt: f32, measurement: f32) -> f32 {
        self.predict(dt);
        self.update(measurement)
    }

    /// Coast without a measurement: only the prediction step.
    pub fn coast(&mut self, dt: f32) {
        self.predict(dt);
    }

    #[must_use]
    pub fn position(&self) -> f32 { self.pos }

    #[must_use]
    pub fn velocity(&self) -> f32 { self.vel }

    pub fn reset(&mut self, position: f32) {
        self.pos = position;
        self.vel = 0.0;
        self.cov_a = self.config.initial_variance;
        self.cov_b = 0.0;
        self.cov_c = self.config.initial_vel_variance;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converges_to_constant() {
        let cfg = KalmanConfig::new(100.0, 1.0, 0.01, 1.0);
        let mut kf = Kalman1D::new(cfg, 0.0);
        for _ in 0..50 {
            kf.predict_and_update(0.1, 10.0);
        }
        assert!((kf.position() - 10.0).abs() < 0.5);
        assert!(kf.velocity().abs() < 0.5);
    }

    #[test]
    fn tracks_constant_velocity() {
        let cfg = KalmanConfig::new(0.1, 1.0, 0.001, 0.1);
        let mut kf = Kalman1D::new(cfg, 0.0);
        for i in 1..=30 {
            let t = i as f32 * 0.1;
            kf.predict_and_update(0.1, 2.0 * t);
        }
        assert!((kf.velocity() - 2.0).abs() < 0.3);
    }

    #[test]
    fn coasts_without_measurement() {
        let cfg = KalmanConfig::new(0.1, 1.0, 0.001, 0.1);
        let mut kf = Kalman1D::new(cfg, 0.0);
        for i in 1..=20 {
            kf.predict_and_update(0.1, i as f32 * 1.0);
        }
        let vel_before = kf.velocity();
        for _ in 0..5 {
            kf.coast(0.1);
        }
        assert!(kf.position() > 22.0);
        assert!((kf.velocity() - vel_before).abs() < 0.1);
    }

    #[test]
    fn reset_clears_velocity() {
        let cfg = KalmanConfig::new(100.0, 1.0, 0.01, 1.0);
        let mut kf = Kalman1D::new(cfg, 0.0);
        kf.predict_and_update(0.1, 100.0);
        kf.reset(50.0);
        assert!((kf.position() - 50.0).abs() < 0.001);
        assert_eq!(kf.velocity(), 0.0);
    }
}

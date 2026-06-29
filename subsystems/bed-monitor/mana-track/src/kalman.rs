// mana-track/src/kalman.rs — 4-state Kalman filter for bbox centre.
//
// State: [cx, cy, vx, vy] in normalised coordinates.
// Measurement: [cx, cy] (observer only sees position).
//
// Model: constant-velocity with configurable process noise.

/// Threshold for treating a covariance determinant as numerically singular.
/// Below this value the Kalman gain is ill-conditioned and we skip the update.
/// Chosen for normalised 0..1 coordinates; would need re-tuning for pixel coords.
const DET_NEAR_SINGULAR: f32 = 1e-12;

/// Initial velocity variance multiplier relative to position variance.
/// Velocity is inherently harder to know at birth — 10× is a conservative
/// default that lets the filter acquire velocity quickly without overshooting.
const INITIAL_VEL_UNCERTAINTY_FACTOR: f32 = 10.0;

#[derive(Clone)]
pub struct BboxKalman {
    x: [f32; 4],
    cov: [f32; 16],
    process_noise: [f32; 2],
    measurement_noise: f32,
    velocity_decay: f32,
}

#[allow(clippy::erasing_op, clippy::identity_op)]
impl BboxKalman {
    pub fn new(
        process_noise_pos: f32,
        process_noise_vel: f32,
        measurement_noise: f32,
        initial_uncertainty: f32,
        velocity_decay: f32,
        cx: f32,
        cy: f32,
    ) -> Self {
        let mut kalman = Self {
            x: [cx, cy, 0.0, 0.0],
            cov: [0.0f32; 16],
            process_noise: [process_noise_pos, process_noise_vel],
            measurement_noise,
            velocity_decay,
        };
        kalman.cov[0 * 4 + 0] = initial_uncertainty;
        kalman.cov[1 * 4 + 1] = initial_uncertainty;
        kalman.cov[2 * 4 + 2] = initial_uncertainty * INITIAL_VEL_UNCERTAINTY_FACTOR;
        kalman.cov[3 * 4 + 3] = initial_uncertainty * INITIAL_VEL_UNCERTAINTY_FACTOR;
        kalman
    }

    /// Advance state by `dt` seconds. Velocity decays so the bbox
    /// drifts back toward its last known position during coasting.
    pub fn predict(&mut self, dt: f32) {
        let dv = self.velocity_decay * dt;
        let vel_retain = 1.0f32 / (1.0 + dv);

        // ── State transition ────────────────────────────
        self.x[0] += self.x[2] * dt;
        self.x[1] += self.x[3] * dt;
        self.x[2] *= vel_retain;
        self.x[3] *= vel_retain;

        // ── Covariance predict: P = F P Fᵀ + Q ───────
        let qp = self.process_noise[0] * dt * dt;
        let qv = self.process_noise[1] * dt * dt;

        let p = &mut self.cov;

        // P[0,0], P[0,1], P[1,1] += v*dt contribution
        p[0] += 2.0 * dt * p[2] + dt * dt * p[10] + qp;
        p[1] += dt * (p[3] + p[6]) + dt * dt * p[11];
        p[4] = p[1]; // symmetric
        p[5] += 2.0 * dt * p[7] + dt * dt * p[15] + qp;

        p[2] += dt * p[10];
        p[8] = p[2]; // symmetric
        p[3] += dt * p[11];
        p[12] = p[3]; // symmetric

        p[6] += dt * p[14];
        p[9] = p[6]; // symmetric
        p[7] += dt * p[15];
        p[13] = p[7]; // symmetric

        p[10] = p[10] * vel_retain * vel_retain + qv;
        p[15] = p[15] * vel_retain * vel_retain + qv;
    }

    /// Correct the filter with a measurement (cx, cy).
    pub fn update(&mut self, cx: f32, cy: f32) {
        let r = self.measurement_noise;

        let s00 = self.cov[0 * 4 + 0] + r;
        let s01 = self.cov[0 * 4 + 1];
        let s10 = self.cov[1 * 4 + 0];
        let s11 = self.cov[1 * 4 + 1] + r;
        let det = s00 * s11 - s01 * s10;
        if det.is_nan() || det.abs() < DET_NEAR_SINGULAR {
            return;
        }
        let inv_det = 1.0 / det;

        // Kalman gain K = P Hᵀ (H P Hᵀ + R)⁻¹
        // H = [[1,0,0,0],[0,1,0,0]]
        let k00 = self.cov[0 * 4 + 0] * s11 - self.cov[0 * 4 + 1] * s10;
        let k01 = self.cov[0 * 4 + 1] * s00 - self.cov[0 * 4 + 0] * s01;
        let k10 = self.cov[1 * 4 + 0] * s11 - self.cov[1 * 4 + 1] * s10;
        let k11 = self.cov[1 * 4 + 1] * s00 - self.cov[1 * 4 + 0] * s01;
        let k20 = self.cov[2 * 4 + 0] * s11 - self.cov[2 * 4 + 1] * s10;
        let k21 = self.cov[2 * 4 + 1] * s00 - self.cov[2 * 4 + 0] * s01;
        let k30 = self.cov[3 * 4 + 0] * s11 - self.cov[3 * 4 + 1] * s10;
        let k31 = self.cov[3 * 4 + 1] * s00 - self.cov[3 * 4 + 0] * s01;

        let y0 = cx - self.x[0];
        let y1 = cy - self.x[1];

        self.x[0] += (k00 * y0 + k01 * y1) * inv_det;
        self.x[1] += (k10 * y0 + k11 * y1) * inv_det;
        self.x[2] += (k20 * y0 + k21 * y1) * inv_det;
        self.x[3] += (k30 * y0 + k31 * y1) * inv_det;

        // P = (I - KH) P
        // Cache the H-rows we subtract (P[0,*] and P[1,*])
        let p0: [f32; 4] = [self.cov[0], self.cov[1], self.cov[2], self.cov[3]];
        let p1: [f32; 4] = [self.cov[4], self.cov[5], self.cov[6], self.cov[7]];
        let k_rows = [(k00, k01), (k10, k11), (k20, k21), (k30, k31)];
        for (i, &(ki0, ki1)) in k_rows.iter().enumerate() {
            for j in 0..4 {
                self.cov[i * 4 + j] -= (ki0 * p0[j] + ki1 * p1[j]) * inv_det;
            }
        }
    }

    /// Coast without measurement — velocity decays toward zero.
    pub fn coast(&mut self, dt: f32) {
        self.predict(dt);
    }

    pub fn cx(&self) -> f32 { self.x[0] }
    pub fn cy(&self) -> f32 { self.x[1] }
    pub fn vx(&self) -> f32 { self.x[2] }
    pub fn vy(&self) -> f32 { self.x[3] }
}

/// Smoother abstraction so the tracker is generic over its Kalman filter.
///
/// Implemented by the in-tree [`BboxKalman`] (default, production) and by
/// `kalman_signal::SignalKalman` (the `mana-signal`-backed filter, behind the
/// `signal-primitives` feature). This is the **swap seam**: production runs on
/// `BboxKalman`; the parity bench runs the same tracker logic on each filter to
/// prove MOTA/IDF1 parity *before* any swap (roadmap P0.4 — additive, no swap).
///
/// The unified `update`/`new` signatures carry `w`/`h` because the signal
/// filter needs bbox dimensions for its centre↔top-left conversion; the in-tree
/// centre-only filter ignores them.
pub trait KalmanFilter {
    /// Construct seeded at centre `(cx, cy)` with bbox size `(w, h)`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Self
    where
        Self: Sized;
    /// Advance state by `dt` seconds.
    fn predict(&mut self, dt: f32);
    /// Correct with a centre-format measurement and its bbox dimensions.
    fn update(&mut self, cx: f32, cy: f32, w: f32, h: f32);
    /// Advance without a measurement.
    fn coast(&mut self, dt: f32);
    /// Current smoothed centre x.
    fn cx(&self) -> f32;
    /// Current smoothed centre y.
    fn cy(&self) -> f32;
    /// Current smoothed x-velocity (normalised coords / s).
    fn vx(&self) -> f32;
    /// Current smoothed y-velocity (normalised coords / s).
    fn vy(&self) -> f32;
}

impl KalmanFilter for BboxKalman {
    fn new(
        process_noise_pos: f32,
        process_noise_vel: f32,
        measurement_noise: f32,
        initial_uncertainty: f32,
        velocity_decay: f32,
        cx: f32,
        cy: f32,
        _w: f32,
        _h: f32,
    ) -> Self {
        // Centre-only filter — bbox dimensions are not part of its state.
        BboxKalman::new(
            process_noise_pos,
            process_noise_vel,
            measurement_noise,
            initial_uncertainty,
            velocity_decay,
            cx,
            cy,
        )
    }
    fn predict(&mut self, dt: f32) { BboxKalman::predict(self, dt) }
    fn update(&mut self, cx: f32, cy: f32, _w: f32, _h: f32) { BboxKalman::update(self, cx, cy) }
    fn coast(&mut self, dt: f32) { BboxKalman::coast(self, dt) }
    fn cx(&self) -> f32 { BboxKalman::cx(self) }
    fn cy(&self) -> f32 { BboxKalman::cy(self) }
    fn vx(&self) -> f32 { BboxKalman::vx(self) }
    fn vy(&self) -> f32 { BboxKalman::vy(self) }
}

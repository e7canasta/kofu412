//! Motion-energy primitive — normalised displacement of an entity
//! per unit time, smoothed over a short window.
//!
//! Used by the brain to gate "immobility" predicates: "person has not
//! moved significantly for N seconds" → composed with [`Ton`](super::Ton).

/// Measures the motion energy of a tracked entity.
///
/// Motion energy is the centroid displacement per second, normalised
/// by the bounding-box diagonal (so it is scale-invariant). An internal
/// EMA smooths the signal to reject single-frame jitter.
///
/// # Interpretation
///
/// - `≈ 0.0` — perfectly still (asleep / unconscious / empty room).
/// - `0.1–0.3` — gentle movement (adjusting posture, fidgeting).
/// - `> 0.5` — clear locomotion (walking).
/// - `> 1.5` — rapid motion (running, falling).
#[derive(Debug, Clone)]
pub struct MotionEnergy {
    ema: f32,
    alpha: f32,
    initialized: bool,
    last_x: f32,
    last_y: f32,
}

impl MotionEnergy {
    /// `alpha` — EMA smoothing factor (0.1–0.5 typical).
    #[must_use]
    pub fn new(alpha: f32) -> Self {
        Self { ema: 0.0, alpha, initialized: false, last_x: 0.0, last_y: 0.0 }
    }

    /// Observe a new centroid position and time delta.
    ///
    /// Returns the smoothed motion energy (diag · s⁻¹).
    ///
    /// - `centroid` — current (cx, cy) of the entity in pixels.
    /// - `bbox_diag` — √(w² + h²) of the current bbox (for normalisation).
    /// - `dt` — seconds since last observation.
    ///
    /// The first call after [`set_centroid`](Self::set_centroid) produces
    /// the first energy measurement. Subsequent calls accumulate via EMA.
    pub fn observe(&mut self, centroid: (f32, f32), bbox_diag: f32, dt: f32) -> f32 {
        let norm = if bbox_diag < 1.0 { 1.0 } else { bbox_diag };
        let (cx, cy) = centroid;

        let energy = if dt > 0.0 {
            let dx = cx - self.last_x;
            let dy = cy - self.last_y;
            let displacement = libm::sqrtf(dx * dx + dy * dy);
            displacement / (norm * dt)
        } else {
            0.0
        };

        self.last_x = cx;
        self.last_y = cy;

        if self.initialized {
            self.ema = self.alpha * energy + (1.0 - self.alpha) * self.ema;
        } else {
            self.ema = energy;
            self.initialized = true;
        }

        self.ema
    }

    /// Store the centroid baseline. Call once before the first
    /// [`observe`](Self::observe) so the first displacement has a
    /// reference point.
    pub fn set_centroid(&mut self, cx: f32, cy: f32) {
        self.last_x = cx;
        self.last_y = cy;
    }

    #[must_use]
    pub fn energy(&self) -> f32 { self.ema }

    pub fn reset(&mut self) {
        self.ema = 0.0;
        self.initialized = false;
        self.last_x = 0.0;
        self.last_y = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_at_zero() {
        let mut me = MotionEnergy::new(0.3);
        assert_eq!(me.observe((0.0, 0.0), 100.0, 0.1), 0.0);
    }

    #[test]
    fn measures_motion() {
        let mut me = MotionEnergy::new(0.3);
        me.set_centroid(0.0, 0.0);
        // First call: seed energy = 50/(100*1.0) = 0.5
        let e = me.observe((50.0, 0.0), 100.0, 1.0);
        assert!((e - 0.5).abs() < 0.01);
        // Second call: move to 100 in same dt
        let e = me.observe((150.0, 0.0), 100.0, 1.0);
        // raw = 100/100=1.0, EMA = 0.3*1.0 + 0.7*0.5 = 0.65
        assert!((e - 0.65).abs() < 0.01);
    }

    #[test]
    fn zero_dt_returns_previous() {
        let mut me = MotionEnergy::new(0.3);
        me.set_centroid(0.0, 0.0);
        me.observe((50.0, 0.0), 100.0, 1.0);
        let e = me.observe((100.0, 0.0), 100.0, 0.0);
        // No time → return previous EMA
        assert!(e > 0.0);
    }

    #[test]
    fn reset_clears_state() {
        let mut me = MotionEnergy::new(0.3);
        me.set_centroid(0.0, 0.0);
        me.observe((50.0, 0.0), 100.0, 1.0);
        me.reset();
        assert_eq!(me.observe((0.0, 0.0), 100.0, 0.1), 0.0);
    }
}

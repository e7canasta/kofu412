//! Self-tuning signal adapters — primitives that adjust to the
//! *observed* quality of the signal.
//!
//! Mechanism, not policy: no clinical knowledge, no domain types, and
//! — critically — **no baked tuning defaults**. Every threshold and
//! alpha bound is supplied by the caller. See the crate-level invariant.
//!
//! # Observed, not derived
//!
//! Adaptation here is driven by quantities the detector *reports*
//! (confidence, normalised displacement), never by quantities the
//! filter *derives* (Kalman velocity). At 1–2 fps the velocity estimate
//! is too noisy to gate another filter: a single data-association spike
//! produces a huge apparent velocity and would open the smoother on
//! garbage — the exact failure mode that dominates this frame rate.
//!
//! Velocity-adaptive smoothing (the One-Euro family) is therefore
//! **deferred until field replay** shows the velocity estimate is
//! trustworthy at the deployed frame rate. See ADR-005.

// ── Motion classification ───────────────────────────────────────

/// Motion state derived from a velocity estimate.
///
/// This is a discrete *predicate* for a decision path (e.g. a brain FSM
/// asking "was the motion `Fast` just before the entity went `Static`?"
/// as a fall cue). It is **not** meant to drive a filter's gain at low
/// frame rates — see the module note on observed-vs-derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionState {
    /// Near-zero velocity — entity is still.
    Static,
    /// Gentle movement (e.g. shifting in bed, adjusting posture).
    Slow,
    /// Normal movement (e.g. walking across the room).
    Moving,
    /// Rapid movement (e.g. running, falling).
    Fast,
}

/// Classifies a **scale-normalised** velocity into a [`MotionState`].
///
/// Velocity is normalised by the bounding-box diagonal, so thresholds
/// are in *body-lengths per second* and survive a change of camera
/// distance — the same scale-invariance trick [`oks`](crate::oks) uses
/// with `sqrt(area)`. Raw px/s thresholds are meaningless: a person far
/// from the camera moves few px/s, close up many.
///
/// # Thresholds (body-lengths/s)
///
/// - `static` — below this is treated as still (e.g. 0.1).
/// - `slow` — below this is gentle motion (e.g. 0.5).
/// - `fast` — above this is rapid (e.g. 2.0).
/// - Between `slow` and `fast` is normal `Moving`.
#[derive(Debug, Clone)]
pub struct MotionGauge {
    static_threshold: f32,
    slow_threshold: f32,
    fast_threshold: f32,
}

impl MotionGauge {
    #[must_use]
    pub const fn new(static_threshold: f32, slow_threshold: f32, fast_threshold: f32) -> Self {
        Self { static_threshold, slow_threshold, fast_threshold }
    }

    /// Classify an already-normalised velocity (body-lengths/s).
    #[must_use]
    pub fn classify(&self, norm_velocity: f32) -> MotionState {
        if norm_velocity <= self.static_threshold {
            MotionState::Static
        } else if norm_velocity <= self.slow_threshold {
            MotionState::Slow
        } else if norm_velocity >= self.fast_threshold {
            MotionState::Fast
        } else {
            MotionState::Moving
        }
    }

    /// Classify a 2D velocity `(vx, vy)` in px/s, normalising by the
    /// bounding-box diagonal `bbox_diag = sqrt(w² + h²)`.
    ///
    /// A non-positive diagonal yields [`MotionState::Static`] (no scale
    /// to normalise against — treat as no usable motion).
    #[must_use]
    pub fn classify_2d(&self, vx: f32, vy: f32, bbox_diag: f32) -> MotionState {
        if bbox_diag <= 0.0 {
            return MotionState::Static;
        }
        let mag = libm::sqrtf(vx * vx + vy * vy);
        self.classify(mag / bbox_diag)
    }
}

// ── Confidence gate (ingest floor) ──────────────────────────────

/// Stateless confidence floor for the ingest path.
///
/// The counterpart to [`ConfidenceHysteresis`](crate::ConfidenceHysteresis):
/// use this gate per-measurement in ingest (stateless, drops low-quality
/// detections before they reach the FSM); use `ConfidenceHysteresis` in
/// the decision path (per-track, stateful latch). The floor is supplied
/// by the caller — no baked default.
#[derive(Debug, Clone)]
pub struct ConfidenceGate {
    floor: f32,
}

impl ConfidenceGate {
    #[must_use]
    pub const fn new(floor: f32) -> Self {
        Self { floor }
    }

    /// If `conf >= floor`, returns `Some(measurement)`; otherwise `None`.
    #[must_use]
    pub fn filter(&self, measurement: f32, conf: f32) -> Option<f32> {
        if conf >= self.floor { Some(measurement) } else { None }
    }

    #[must_use]
    pub fn floor(&self) -> f32 { self.floor }
}

// ── Confidence-adaptive smoother ────────────────────────────────

/// An EMA whose alpha tracks the detector's reported confidence.
///
/// High confidence → trust the measurement → high alpha (track tightly).
/// Low confidence → distrust the measurement → low alpha (smooth heavily,
/// lean on the prior). Unlike velocity-adaptive smoothing, the gain is
/// driven by an **observed** per-detection quantity, so it is sound at
/// 1–2 fps where the velocity estimate is not.
///
/// `min_alpha` / `max_alpha` are the gains at `conf = 0` and `conf = 1`;
/// the caller supplies both (no baked profile). Effective alpha is the
/// linear interpolation `min + (max - min) · clamp(conf, 0, 1)`.
#[derive(Debug, Clone)]
pub struct ConfidenceAdaptiveEma {
    value: f32,
    min_alpha: f32,
    max_alpha: f32,
    initialized: bool,
}

impl ConfidenceAdaptiveEma {
    /// `min_alpha` ≤ `max_alpha`, both in `(0.0, 1.0]`.
    #[must_use]
    pub fn new(min_alpha: f32, max_alpha: f32) -> Self {
        debug_assert!(min_alpha <= max_alpha, "min_alpha ({min_alpha}) must be <= max_alpha ({max_alpha})");
        debug_assert!((0.0..=1.0).contains(&min_alpha) && (0.0..=1.0).contains(&max_alpha), "alpha bounds must be in (0.0, 1.0]");
        Self { value: 0.0, min_alpha, max_alpha, initialized: false }
    }

    /// Feed a sample with its confidence. Returns the smoothed value.
    ///
    /// The first call seeds the filter directly (no smoothing), as with
    /// [`Ema`](crate::Ema).
    pub fn update(&mut self, sample: f32, conf: f32) -> f32 {
        if !self.initialized {
            self.value = sample;
            self.initialized = true;
            return sample;
        }
        let c = conf.clamp(0.0, 1.0);
        let alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * c;
        self.value = alpha * sample + (1.0 - alpha) * self.value;
        self.value
    }

    #[must_use]
    pub fn value(&self) -> f32 { self.value }

    /// Re-seed the filter (e.g. on track re-identification).
    pub fn reset(&mut self, value: f32) {
        self.value = value;
        self.initialized = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── MotionGauge (normalised) ─────────────────────────────────

    fn gauge() -> MotionGauge {
        // body-lengths/s
        MotionGauge::new(0.1, 0.5, 2.0)
    }

    #[test]
    fn motion_static() {
        let g = gauge();
        assert_eq!(g.classify(0.0), MotionState::Static);
        assert_eq!(g.classify(0.1), MotionState::Static);
    }

    #[test]
    fn motion_slow() {
        let g = gauge();
        assert_eq!(g.classify(0.3), MotionState::Slow);
        assert_eq!(g.classify(0.5), MotionState::Slow);
    }

    #[test]
    fn motion_moving_then_fast() {
        let g = gauge();
        assert_eq!(g.classify(1.0), MotionState::Moving);
        assert_eq!(g.classify(2.0), MotionState::Fast);
        assert_eq!(g.classify(5.0), MotionState::Fast);
    }

    #[test]
    fn motion_2d_normalises_by_diagonal() {
        let g = gauge();
        // mag = 50 px/s, diag = 100 px → norm = 0.5 → Slow
        assert_eq!(g.classify_2d(30.0, 40.0, 100.0), MotionState::Slow);
        // same px/s on a small box (diag 20) → norm = 2.5 → Fast
        assert_eq!(g.classify_2d(30.0, 40.0, 20.0), MotionState::Fast);
    }

    #[test]
    fn motion_2d_zero_diagonal_is_static() {
        let g = gauge();
        assert_eq!(g.classify_2d(100.0, 100.0, 0.0), MotionState::Static);
    }

    // ── ConfidenceGate ───────────────────────────────────────────

    #[test]
    fn confidence_passes_above_floor() {
        let gate = ConfidenceGate::new(0.5);
        assert_eq!(gate.filter(100.0, 0.6), Some(100.0));
        assert_eq!(gate.filter(100.0, 0.5), Some(100.0));
    }

    #[test]
    fn confidence_blocks_below_floor() {
        let gate = ConfidenceGate::new(0.5);
        assert_eq!(gate.filter(100.0, 0.49), None);
        assert_eq!(gate.filter(100.0, 0.0), None);
    }

    // ── ConfidenceAdaptiveEma ────────────────────────────────────

    #[test]
    fn seeds_first_sample() {
        let mut e = ConfidenceAdaptiveEma::new(0.1, 0.6);
        assert_eq!(e.update(10.0, 0.9), 10.0);
    }

    #[test]
    fn high_confidence_tracks_tightly() {
        let mut e = ConfidenceAdaptiveEma::new(0.1, 0.6);
        e.update(10.0, 1.0);
        // alpha = 0.6 → 0.6*20 + 0.4*10 = 16
        let v = e.update(20.0, 1.0);
        assert!((v - 16.0).abs() < 0.001);
    }

    #[test]
    fn low_confidence_smooths_heavily() {
        let mut e = ConfidenceAdaptiveEma::new(0.1, 0.6);
        e.update(10.0, 0.0);
        // alpha = 0.1 → 0.1*20 + 0.9*10 = 11
        let v = e.update(20.0, 0.0);
        assert!((v - 11.0).abs() < 0.001);
    }

    #[test]
    fn confidence_clamped() {
        let mut e = ConfidenceAdaptiveEma::new(0.1, 0.6);
        e.update(10.0, 0.5);
        // conf > 1.0 clamps to 1.0 → alpha = 0.6 → 16
        let v = e.update(20.0, 5.0);
        assert!((v - 16.0).abs() < 0.001);
    }

    #[test]
    fn reset_re_seeds() {
        let mut e = ConfidenceAdaptiveEma::new(0.1, 0.6);
        e.update(42.0, 0.9);
        e.reset(0.0);
        assert_eq!(e.update(7.0, 0.9), 7.0);
    }
}

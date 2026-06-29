//! Exponential Moving Average — low-pass filter for scalar signals.

/// Exponential Moving Average — smooths a stream of samples so that
/// noise (jitter, flicker) is attenuated while the trend passes through.
///
/// `alpha` controls the smoothing factor:
/// - `alpha = 1.0` → no smoothing (output = raw)
/// - `alpha = 0.0` → frozen (output never changes after init)
/// - `alpha = 0.2` → moderate smoothing (vision default)
///
/// The first call to [`update`](Self::update) seeds the filter —
/// no smoothing is applied to the very first sample.
#[derive(Debug, Clone, Copy)]
pub struct Ema {
    alpha: f32,
    value: f32,
    initialized: bool,
}

impl Ema {
    /// `alpha` in (0.0, 1.0]. Typical vision range: 0.1–0.3.
    #[must_use]
    pub fn new(alpha: f32) -> Self {
        debug_assert!((0.0..=1.0).contains(&alpha), "alpha ({alpha}) must be in (0.0, 1.0]");
        Self { alpha, value: 0.0, initialized: false }
    }

    /// Seed the filter with a known starting value (skips the first-sample
    /// bootstrap so the output is defined from tick 0).
    #[must_use]
    pub fn new_seeded(alpha: f32, initial: f32) -> Self {
        debug_assert!((0.0..=1.0).contains(&alpha), "alpha ({alpha}) must be in (0.0, 1.0]");
        Self { alpha, value: initial, initialized: true }
    }

    /// Feed a new sample. Returns the smoothed value.
    ///
    /// On the first call (un-seeded), the sample is stored directly with
    /// no smoothing.
    pub fn update(&mut self, sample: f32) -> f32 {
        if self.initialized {
            self.value = self.alpha * sample + (1.0 - self.alpha) * self.value;
        } else {
            self.value = sample;
            self.initialized = true;
        }
        self.value
    }

    #[must_use]
    pub fn value(&self) -> f32 { self.value }

    /// Reset to uninitialized. Next `update()` will re-seed.
    pub fn reset(&mut self) {
        self.initialized = false;
        self.value = 0.0;
    }

    /// Change the smoothing factor at runtime.
    ///
    /// Useful when alpha is recomputed per-sample from a time
    /// constant via [`alpha_for_rate`].
    pub fn set_alpha(&mut self, alpha: f32) {
        debug_assert!((0.0..=1.0).contains(&alpha), "alpha ({alpha}) must be in (0.0, 1.0]");
        self.alpha = alpha;
    }
}

/// Compute the EMA smoothing factor for a given time constant and
/// inter-sample interval.
///
/// ```text
/// α = 1 − exp(−dt / τ)
/// ```
///
/// This makes smoothing robust under irregular frame arrival (common
/// at 1–2 fps with variable inference time). When `dt` ≪ `τ`, α ≈ 0
/// (heavy smoothing). When `dt` ≫ `τ`, α ≈ 1 (trust the measurement).
///
/// # Example
///
/// ```
/// use mana_signal::{Ema, alpha_for_rate};
///
/// let mut ema = Ema::new(0.3); // default, will be overridden
/// let tau = 0.5; // time constant = 500 ms
/// let dt = 0.2;  // 200 ms since last frame
/// ema.set_alpha(alpha_for_rate(tau, dt));
/// ema.update(42.0);
/// ```
#[must_use]
pub fn alpha_for_rate(tau: f32, dt: f32) -> f32 {
    debug_assert!(tau > 0.0, "tau must be > 0");
    debug_assert!(dt >= 0.0, "dt must be >= 0");
    if dt <= 0.0 { return 0.0; }
    1.0 - libm::expf(-dt / tau)
}

/// Convenience wrapper around [`alpha_for_rate`] that accepts the time
/// constant in **milliseconds** (the unit most config files use) and
/// converts it to seconds internally.
///
/// When `tau_ms <= 0` or `dt <= 0`, returns `1.0` (passthrough — no
/// smoothing).
#[must_use]
pub fn alpha_for_rate_ms(tau_ms: f32, dt: f32) -> f32 {
    if tau_ms <= 0.0 || dt <= 0.0 {
        1.0
    } else {
        alpha_for_rate(tau_ms / 1000.0, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_first_sample() {
        let mut e = Ema::new(0.3);
        assert_eq!(e.update(5.0), 5.0);
    }

    #[test]
    fn smooths_after_seed() {
        let mut e = Ema::new(0.5);
        e.update(10.0);
        let v = e.update(20.0); // 0.5*20 + 0.5*10 = 15
        assert!((v - 15.0).abs() < 0.001);
    }

    #[test]
    fn converges_to_constant() {
        let mut e = Ema::new(0.3);
        e.update(100.0);
        for _ in 0..100 {
            e.update(100.0);
        }
        assert!((e.value() - 100.0).abs() < 0.5);
    }

    #[test]
    fn seeded_starts_at_value() {
        let e = Ema::new_seeded(0.3, 42.0);
        assert!((e.value() - 42.0).abs() < 0.001);
    }

    #[test]
    fn reset_re_seeds() {
        let mut e = Ema::new(0.3);
        e.update(10.0);
        e.reset();
        assert_eq!(e.update(7.0), 7.0);
    }
}

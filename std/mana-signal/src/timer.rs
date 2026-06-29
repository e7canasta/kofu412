//! PLC temporal-hysteresis primitives — stateful, per-FSM.
//!
//! Evaluated inside `feed()` using wall-clock `elapsed` from the
//! superloop. These are the time-axis analogues of [`ConfidenceHysteresis`].

use core::time::Duration;

/// Timer ON-delay: output `q` becomes `true` after `input` has been
/// continuously `true` for at least `threshold`.
#[derive(Debug, Clone)]
pub struct Ton {
    threshold: Duration,
    accumulated: Duration,
    q: bool,
    input: bool,
}

impl Ton {
    #[must_use]
    pub fn new(threshold: Duration) -> Self {
        Self { threshold, accumulated: Duration::ZERO, q: false, input: false }
    }

    /// Feed the raw signal (called by the FSM during `feed()`).
    pub fn set_input(&mut self, input: bool) {
        self.input = input;
    }

    /// Set input AND advance the timer in one call (PLC hot-path convenience).
    pub fn check(&mut self, input: bool, elapsed: Duration) {
        self.input = input;
        self.eval(elapsed);
    }

    /// Advance the timer by `elapsed` (called by the superloop before `scan()`).
    pub fn eval(&mut self, elapsed: Duration) {
        if self.input {
            self.accumulated = self.accumulated.saturating_add(elapsed);
            if self.accumulated >= self.threshold {
                self.q = true;
            }
        } else {
            self.accumulated = Duration::ZERO;
            self.q = false;
        }
    }

    /// Debounced output — `true` when input has been true for ≥ threshold.
    #[must_use]
    pub fn q(&self) -> bool { self.q }

    pub fn reset(&mut self) {
        self.accumulated = Duration::ZERO;
        self.q = false;
        self.input = false;
    }
}

/// Timer OFF-delay: output `q` stays `true` for `threshold` after `input`
/// goes `false`.
#[derive(Debug, Clone)]
pub struct Tof {
    threshold: Duration,
    accumulated: Duration,
    q: bool,
    input: bool,
}

impl Tof {
    #[must_use]
    pub fn new(threshold: Duration) -> Self {
        Self { threshold, accumulated: Duration::ZERO, q: false, input: false }
    }

    pub fn set_input(&mut self, input: bool) {
        self.input = input;
    }

    /// Set input AND advance the timer in one call.
    pub fn check(&mut self, input: bool, elapsed: Duration) {
        self.input = input;
        self.eval(elapsed);
    }

    pub fn eval(&mut self, elapsed: Duration) {
        if self.input {
            self.accumulated = Duration::ZERO;
            self.q = true;
        } else if self.q {
            self.accumulated = self.accumulated.saturating_add(elapsed);
            if self.accumulated >= self.threshold {
                self.q = false;
            }
        }
    }

    #[must_use]
    pub fn q(&self) -> bool { self.q }

    pub fn reset(&mut self) {
        self.accumulated = Duration::ZERO;
        self.q = false;
        self.input = false;
    }
}

/// Debounce on both edges: `q` changes only after the raw signal has
/// remained stable (≠ current `q`) for at least `threshold`.
#[derive(Debug, Clone)]
pub struct Debounce {
    threshold: Duration,
    accumulated: Duration,
    stable: bool,
    input: bool,
}

impl Debounce {
    #[must_use]
    pub fn new(threshold: Duration, initial: bool) -> Self {
        Self { threshold, accumulated: Duration::ZERO, stable: initial, input: initial }
    }

    pub fn set_input(&mut self, input: bool) {
        self.input = input;
    }

    /// Set input AND advance the timer in one call.
    pub fn check(&mut self, input: bool, elapsed: Duration) {
        self.input = input;
        self.eval(elapsed);
    }

    pub fn eval(&mut self, elapsed: Duration) {
        if self.input == self.stable {
            self.accumulated = Duration::ZERO;
            return;
        }
        self.accumulated = self.accumulated.saturating_add(elapsed);
        if self.accumulated >= self.threshold {
            self.stable = self.input;
            self.accumulated = Duration::ZERO;
        }
    }

    #[must_use]
    pub fn q(&self) -> bool { self.stable }

    pub fn reset(&mut self, value: bool) {
        self.stable = value;
        self.input = value;
        self.accumulated = Duration::ZERO;
    }
}

/// Tagged union so a single `BTreeMap` can hold heterogeneous timer types.
#[derive(Debug, Clone)]
pub enum Timer {
    Ton(Ton),
    Tof(Tof),
    Debounce(Debounce),
}

impl Timer {
    /// Evaluate the stored timer with elapsed wall time.
    pub fn eval(&mut self, elapsed: Duration) {
        match self {
            Self::Ton(t) => t.eval(elapsed),
            Self::Tof(t) => t.eval(elapsed),
            Self::Debounce(d) => d.eval(elapsed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ton_fires_after_threshold() {
        let mut t = Ton::new(Duration::from_millis(500));
        t.set_input(true);
        t.eval(Duration::from_millis(300));
        assert!(!t.q());
        t.eval(Duration::from_millis(250));
        assert!(t.q());
    }

    #[test]
    fn ton_accumulates_across_evals() {
        let mut t = Ton::new(Duration::from_millis(100));
        t.set_input(true);
        t.eval(Duration::from_millis(60));
        t.eval(Duration::from_millis(50));
        assert!(t.q());
    }

    #[test]
    fn ton_resets_on_falling_edge() {
        let mut t = Ton::new(Duration::from_millis(100));
        t.set_input(true);
        t.eval(Duration::from_millis(80));
        t.set_input(false);
        t.eval(Duration::from_millis(50));
        assert!(!t.q());
    }

    #[test]
    fn ton_stays_high_while_input_true() {
        let mut t = Ton::new(Duration::from_millis(100));
        t.set_input(true);
        t.eval(Duration::from_millis(120));
        assert!(t.q());
        t.eval(Duration::from_millis(50));
        assert!(t.q());
    }

    #[test]
    fn tof_high_on_input() {
        let mut t = Tof::new(Duration::from_millis(300));
        t.set_input(true);
        t.eval(Duration::from_millis(50));
        assert!(t.q());
    }

    #[test]
    fn tof_drops_after_threshold_from_falling_edge() {
        let mut t = Tof::new(Duration::from_millis(300));
        t.set_input(true);
        t.eval(Duration::from_millis(50));
        assert!(t.q());
        t.set_input(false);
        t.eval(Duration::from_millis(200));
        assert!(t.q());
        t.eval(Duration::from_millis(150));
        assert!(!t.q());
    }

    #[test]
    fn debounce_stable_ignores_brief_changes() {
        let mut d = Debounce::new(Duration::from_millis(500), true);
        d.set_input(false);
        d.eval(Duration::from_millis(200));
        assert!(d.q());
        d.set_input(true);
        d.eval(Duration::from_millis(50));
        assert!(d.q());
    }

    #[test]
    fn debounce_flips_after_sustained_change() {
        let mut d = Debounce::new(Duration::from_millis(500), true);
        d.set_input(false);
        d.eval(Duration::from_millis(300));
        d.eval(Duration::from_millis(250));
        assert!(!d.q());
    }

    #[test]
    fn debounce_rising_edge() {
        let mut d = Debounce::new(Duration::from_millis(300), false);
        d.set_input(true);
        d.eval(Duration::from_millis(100));
        d.eval(Duration::from_millis(100));
        assert!(!d.q());
        d.eval(Duration::from_millis(150));
        assert!(d.q());
    }

    #[test]
    fn debounce_reset() {
        let mut d = Debounce::new(Duration::from_millis(300), true);
        d.set_input(false);
        d.eval(Duration::from_millis(400));
        assert!(!d.q());
        d.reset(true);
        assert!(d.q());
    }

    #[test]
    fn timer_enum_dispatches() {
        let mut t = Timer::Debounce(Debounce::new(Duration::from_millis(200), false));
        if let Timer::Debounce(d) = &mut t { d.set_input(true) }
        t.eval(Duration::from_millis(250));
        match &t {
            Timer::Debounce(d) => assert!(d.q()),
            _ => unreachable!(),
        }
    }
}

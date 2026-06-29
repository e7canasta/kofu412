//! Amplitude-hysteresis primitive — stateful, per-FSM/track.
//!
//! This is the confidence-axis twin of [`Ton`](super::Ton). Both
//! are evaluated inside `feed()`. The difference is the signal axis:
//! time (Ton) vs. confidence (ConfidenceHysteresis).

/// Confidence-driven latch — enters at ≥ `enter`, exits only below `exit`.
///
/// # Example
///
/// ```ignore
/// let mut h = ConfidenceHysteresis::new(0.8, 0.4);
/// assert!(!h.update(0.5)); // below enter — still out
/// assert!(h.update(0.85));  // crosses enter → latched
/// assert!(h.update(0.45));  // still above exit → stays latched
/// assert!(!h.update(0.3));  // below exit → unlatches
/// ```
#[derive(Debug, Clone)]
pub struct ConfidenceHysteresis {
    enter: f32,
    exit: f32,
    latched: bool,
}

impl ConfidenceHysteresis {
    /// Un-latched at start (entity not yet accepted).
    #[must_use]
    pub fn new(enter: f32, exit: f32) -> Self {
        assert!(enter >= exit, "enter ({enter}) must be >= exit ({exit})");
        Self { enter, exit, latched: false }
    }

    /// Pre-latched (warm start: entity already tracked).
    #[must_use]
    pub fn new_latched(enter: f32, exit: f32) -> Self {
        assert!(enter >= exit, "enter ({enter}) must be >= exit ({exit})");
        Self { enter, exit, latched: true }
    }

    /// Feed the current confidence. Returns the hysteresis decision.
    ///
    /// When `latched` is `false`, the input must reach `enter` to latch.
    /// Once `latched`, the input must drop below `exit` to unlatch.
    pub fn update(&mut self, conf: f32) -> bool {
        self.latched = if self.latched { conf >= self.exit } else { conf >= self.enter };
        self.latched
    }

    /// Query the output without feeding new confidence.
    #[must_use]
    pub fn q(&self) -> bool { self.latched }

    /// Reset to un-latched (entity rejected).
    pub fn reset(&mut self) {
        self.latched = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn does_not_latch_below_enter() {
        let mut h = ConfidenceHysteresis::new(0.8, 0.4);
        assert!(!h.update(0.5));
        assert!(!h.update(0.79));
    }

    #[test]
    fn latches_at_enter_and_holds() {
        let mut h = ConfidenceHysteresis::new(0.8, 0.4);
        assert!(h.update(0.85));
        assert!(h.update(0.6));
        assert!(h.update(0.41));
        assert!(h.q());
    }

    #[test]
    fn unlatches_below_exit() {
        let mut h = ConfidenceHysteresis::new(0.8, 0.4);
        h.update(0.9);
        assert!(!h.update(0.39));
        assert!(!h.q());
    }

    #[test]
    fn warm_start_latched() {
        let h = ConfidenceHysteresis::new_latched(0.8, 0.4);
        assert!(h.q());
    }

    #[test]
    fn reset_unlatches() {
        let mut h = ConfidenceHysteresis::new_latched(0.8, 0.4);
        assert!(h.q());
        h.reset();
        assert!(!h.q());
    }

    #[test]
    #[should_panic]
    fn panics_on_inverted_thresholds() {
        let _ = ConfidenceHysteresis::new(0.3, 0.7);
    }
}

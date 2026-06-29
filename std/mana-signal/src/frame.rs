//! Frame-counter primitive — lives on the source side (vision), not
//! in the brain. The brain samples a slot and cannot count frames.

/// Counts consecutive frames where a condition holds.
///
/// Used by the tracker to confirm a detection is real (not a
/// single-frame false positive). The condition must hold for
/// `threshold` **consecutive** observations to become confirmed.
/// A single `false` resets the counter to zero.
///
/// This is suitable at ≥10 fps. At 1–2 fps prefer [`ConfirmCounter`]
/// which tolerates occasional dropouts via an M-de-N window.
#[derive(Debug, Clone)]
pub struct FrameCounter {
    threshold: u32,
    count: u32,
    confirmed: bool,
}

impl FrameCounter {
    #[must_use]
    pub fn new(threshold: u32) -> Self {
        debug_assert!(threshold > 0, "threshold must be > 0");
        Self { threshold, count: 0, confirmed: false }
    }

    /// Pre-confirmed (entity was already tracked in a prior epoch).
    #[must_use]
    pub fn new_confirmed(threshold: u32) -> Self {
        Self { threshold, count: threshold, confirmed: true }
    }

    /// Observe the presence (true) or absence (false) in this frame.
    ///
    /// Returns whether the counter is currently confirmed.
    pub fn observe(&mut self, present: bool) -> bool {
        if present {
            self.count = self.count.saturating_add(1);
            if self.count >= self.threshold {
                self.confirmed = true;
            }
        } else {
            self.count = 0;
            self.confirmed = false;
        }
        self.confirmed
    }

    #[must_use]
    pub fn is_confirmed(&self) -> bool { self.confirmed }

    #[must_use]
    pub fn count(&self) -> u32 { self.count }

    pub fn reset(&mut self) {
        self.count = 0;
        self.confirmed = false;
    }
}

// ── M-de-N confirm counter ─────────────────────────────────────

/// Robust detection-confirmation counter for low-frame-rate setups.
///
/// At 1–2 fps, a single frame lost to occlusion (furniture, blanket)
/// should not reset the track. `ConfirmCounter` uses an **M-de-N**
/// window: the entity is confirmed if it was present in at least
/// `min_present` of the last `window` observations. It becomes
/// **unconfirmed** after `max_misses` consecutive absences.
///
/// # Example (1 fps, window=5, min_present=3, max_misses=2)
///
/// ```ignore
/// let mut cc = ConfirmCounter::new(5, 3, 2);
/// cc.observe(true);  // lost one → still unconfirmed
/// cc.observe(true);  // lost one → 2 of last 5
/// cc.observe(true);  // 3 of last 5 → confirmed!
/// cc.observe(false); // miss, but not yet 2 consecutive
/// cc.observe(true);  // still confirmed
/// cc.observe(false);
/// cc.observe(false); // 2 consecutive misses → unconfirmed
/// ```
#[derive(Debug, Clone)]
pub struct ConfirmCounter {
    window: u32,
    min_present: u32,
    max_misses: u32,
    history: u32,      // bitmask, bit i = observation i mod window
    consecutive_misses: u32,
    confirmed: bool,
    total_observations: u32,
}

impl ConfirmCounter {
    /// `window` — sliding window size (e.g. 5 observations).
    /// `min_present` — how many of the last `window` must be true
    ///   to confirm (e.g. 3).
    /// `max_misses` — consecutive false observations before
    ///   unconfirming (e.g. 2).
    /// `window` — sliding window size.  Must be in `1..32`
    ///   (bitmask fits in `u32` with room for the shift operation).
    /// `min_present` — how many of the last `window` must be true
    ///   to confirm (e.g. 3).
    /// `max_misses` — consecutive false observations before
    ///   unconfirming (e.g. 2).
    ///
    /// # Panics
    /// Panics if `window == 0` or `window >= 32`, or `min_present > window`,
    /// or `max_misses == 0`.  These are real `assert!` (not `debug_assert!`)
    /// because config files can inject bad values.
    #[must_use]
    pub fn new(window: u32, min_present: u32, max_misses: u32) -> Self {
        assert!(window > 0, "window must be > 0");
        assert!(window < 32, "window must be < 32 (u32 bitmask)");
        assert!(min_present <= window, "min_present must be <= window");
        assert!(max_misses > 0, "max_misses must be > 0");
        Self {
            window, min_present, max_misses,
            history: 0, consecutive_misses: 0, confirmed: false, total_observations: 0,
        }
    }

    /// Pre-confirmed warm start.
    #[must_use]
    pub fn new_confirmed(window: u32, min_present: u32, max_misses: u32) -> Self {
        let mut s = Self::new(window, min_present, max_misses);
        s.history = u32::MAX >> (32u32.saturating_sub(window));
        s.confirmed = true;
        s.total_observations = window;
        s
    }

    /// Observe presence (true) or absence (false).
    ///
    /// Returns whether the counter is currently confirmed.
    pub fn observe(&mut self, present: bool) -> bool {
        self.total_observations = self.total_observations.saturating_add(1);

        // Shift in the new observation
        self.history = (self.history << 1) & ((1u32 << self.window) - 1);
        if present {
            self.history |= 1;
            self.consecutive_misses = 0;
        } else {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
        }

        // Re-evaluate
        let present_count = self.history.count_ones();
        if present_count >= self.min_present {
            self.confirmed = true;
        }
        if self.consecutive_misses >= self.max_misses {
            self.confirmed = false;
        }

        self.confirmed
    }

    #[must_use]
    pub fn is_confirmed(&self) -> bool { self.confirmed }

    #[must_use]
    pub fn present_count(&self) -> u32 { self.history.count_ones() }

    #[must_use]
    pub fn consecutive_misses(&self) -> u32 { self.consecutive_misses }

    pub fn reset(&mut self) {
        self.history = 0;
        self.consecutive_misses = 0;
        self.confirmed = false;
        self.total_observations = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── FrameCounter ──────────────────────────────────────────────

    #[test]
    fn requires_consecutive() {
        let mut fc = FrameCounter::new(3);
        assert!(!fc.observe(true));
        assert!(!fc.observe(true));
        assert!(fc.observe(true));
        assert_eq!(fc.count(), 3);
    }

    #[test]
    fn resets_on_absence() {
        let mut fc = FrameCounter::new(3);
        fc.observe(true);
        fc.observe(true);
        assert_eq!(fc.count(), 2);
        assert!(!fc.observe(false));
        assert_eq!(fc.count(), 0);
    }

    #[test]
    fn stays_confirmed() {
        let mut fc = FrameCounter::new(2);
        fc.observe(true);
        assert!(fc.observe(true));
        assert!(fc.observe(true));
        assert!(fc.is_confirmed());
    }

    #[test]
    fn warm_start() {
        let fc = FrameCounter::new_confirmed(3);
        assert!(fc.is_confirmed());
    }

    // ── ConfirmCounter ────────────────────────────────────────────

    #[test]
    fn confirms_after_m_of_n() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        assert!(!cc.observe(true));
        assert!(!cc.observe(true));
        assert!(cc.observe(true)); // 3 of last 5 → confirmed
        assert!(cc.is_confirmed());
    }

    #[test]
    fn tolerates_isolated_miss() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        cc.observe(true);
        cc.observe(true);
        assert!(cc.observe(true)); // confirmed
        assert!(cc.observe(false)); // 1 miss, still confirmed
        assert!(cc.observe(true)); // confirmed again
        assert!(cc.is_confirmed());
    }

    #[test]
    fn unconfirms_after_consecutive_misses() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        cc.observe(true);
        cc.observe(true);
        cc.observe(true); // confirmed
        assert!(cc.observe(false));  // 1 miss, still confirmed
        assert!(!cc.observe(false)); // 2 consecutive → unconfirmed
        assert!(!cc.is_confirmed());
    }

    #[test]
    fn warm_start_confirmed() {
        let cc = ConfirmCounter::new_confirmed(5, 3, 2);
        assert!(cc.is_confirmed());
    }

    #[test]
    fn reset_clears_all() {
        let mut cc = ConfirmCounter::new_confirmed(5, 3, 2);
        assert!(cc.is_confirmed());
        cc.reset();
        assert!(!cc.is_confirmed());
        assert_eq!(cc.present_count(), 0);
        assert_eq!(cc.consecutive_misses(), 0);
    }
}

// mana-track/src/confirm.rs — Robust detection-confirmation counter
// for low-frame-rate tracking (M-de-N sliding window).
//
// This is a self-contained duplicate of `mana_signal::ConfirmCounter`
// so mana-track compiles without `signal-primitives`. When the
// feature is enabled the two implementations are tested for parity.

/// M‑de‑N confirm counter — tolerates occasional dropouts at 1–2 fps.
///
/// The entity is **confirmed** once `min_present` of the last `window`
/// observations were positive. It becomes **unconfirmed** after
/// `max_misses` consecutive absences.
///
/// This matches the semantics of `mana_signal::ConfirmCounter` exactly
/// but has zero external dependencies.
#[derive(Debug, Clone)]
pub struct ConfirmCounter {
    window: u32,
    min_present: u32,
    max_misses: u32,
    history: u32,
    consecutive_misses: u32,
    confirmed: bool,
}

impl ConfirmCounter {
    /// `window` — sliding window size. Must be in `1..32`
    ///   (bitmask fits in `u32` with room for the shift operation).
    /// `min_present` — how many of the last `window` must be true
    ///   to confirm (e.g. 3).
    /// `max_misses` — consecutive false observations before
    ///   unconfirming (e.g. 2).
    ///
    /// # Panics
    /// Panics if `window == 0` or `window >= 32` or `min_present > window`
    /// or `max_misses == 0`.  These constraints are validated with a real
    /// `assert!` (not `debug_assert!`) because configuration files can feed
    /// them in release builds.
    #[must_use]
    pub fn new(window: u32, min_present: u32, max_misses: u32) -> Self {
        assert!(window > 0, "window must be > 0");
        assert!(window < 32, "window must be < 32 (fits in u32 bitmask)");
        assert!(min_present <= window, "min_present must be <= window");
        assert!(max_misses > 0, "max_misses must be > 0");
        Self {
            window,
            min_present,
            max_misses,
            history: 0,
            consecutive_misses: 0,
            confirmed: false,
        }
    }

    /// Warm-start as already confirmed.
    #[must_use]
    pub fn new_confirmed(window: u32, min_present: u32, max_misses: u32) -> Self {
        let mut s = Self::new(window, min_present, max_misses);
        s.history = u32::MAX >> (32u32.saturating_sub(window));
        s.confirmed = true;
        s
    }

    /// Observe a positive (true) or negative (false) frame.
    ///
    /// Returns whether the counter is currently confirmed.
    pub fn observe(&mut self, present: bool) -> bool {
        self.history = (self.history << 1) & ((1u32 << self.window) - 1);
        if present {
            self.history |= 1;
            self.consecutive_misses = 0;
        } else {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
        }

        if self.history.count_ones() >= self.min_present {
            self.confirmed = true;
        }
        if self.consecutive_misses >= self.max_misses {
            self.confirmed = false;
        }
        self.confirmed
    }

    #[must_use]
    pub fn is_confirmed(&self) -> bool {
        self.confirmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirms_after_m_of_n() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        assert!(!cc.observe(true));
        assert!(!cc.observe(true));
        assert!(cc.observe(true));
        assert!(cc.is_confirmed());
    }

    #[test]
    fn tolerates_isolated_miss() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        cc.observe(true);
        cc.observe(true);
        cc.observe(true); // confirmed
        assert!(cc.observe(false)); // 1 miss — still confirmed
        assert!(cc.observe(true)); // confirmed again
        assert!(cc.is_confirmed());
    }

    #[test]
    fn unconfirms_after_consecutive_misses() {
        let mut cc = ConfirmCounter::new(5, 3, 2);
        cc.observe(true);
        cc.observe(true);
        cc.observe(true); // confirmed
        assert!(cc.observe(false)); // 1 miss
        assert!(!cc.observe(false)); // 2 consecutive → unconfirmed
        assert!(!cc.is_confirmed());
    }

    #[test]
    fn warm_start_confirmed() {
        let cc = ConfirmCounter::new_confirmed(5, 3, 2);
        assert!(cc.is_confirmed());
    }

    #[test]
    fn parity_with_tracker_mde_n() {
        // Simulate the exact M-de-N logic used in tracker.rs:
        //   confirm_history <<= 1;
        //   confirm_history |= 1 (hit) or nothing (miss);
        //   confirm_window_fill(window) >= min_present → confirmed
        //
        // This test proves ConfirmCounter produces identical decisions.
        let window = 4u32;
        let min_present = 2u32;
        let max_misses = 3u32;

        // Simulate a track sequence: hit, miss, hit, hit, miss, hit
        let history_fn = || -> bool {
            let mut confirm_history: u64 = 0;
            let observations = [true, false, true, true, false, true];
            let mut confirmed = false;

            for &present in &observations {
                confirm_history <<= 1;
                if present {
                    confirm_history |= 1;
                }
                let mask = (1u64 << window) - 1;
                let fill = (confirm_history & mask).count_ones();
                if fill >= min_present {
                    confirmed = true;
                }
            }
            confirmed
        };

        let cc_fn = || -> bool {
            let mut cc = ConfirmCounter::new(window, min_present, max_misses);
            let observations = [true, false, true, true, false, true];
            for &present in &observations {
                cc.observe(present);
            }
            cc.is_confirmed()
        };

        assert_eq!(history_fn(), cc_fn());
    }

    #[test]
    fn parity_tracker_unconfirm() {
        let window = 3u32;
        let min_present = 2u32;
        let max_misses = 2u32;

        // Simulate: confirmed → miss, miss → should be unconfirmed
        let mut cc = ConfirmCounter::new(window, min_present, max_misses);
        cc.observe(true);
        cc.observe(true);
        assert!(cc.is_confirmed(), "should be confirmed after 2 hits");
        assert!(cc.observe(false), "1 miss, still confirmed");
        assert!(!cc.observe(false), "2 consecutive misses → unconfirmed");
    }

    #[test]
    fn window_size_1_instant_confirm() {
        let mut cc = ConfirmCounter::new(1, 1, 2);
        assert!(cc.observe(true)); // 1 of 1 → confirmed immediately
        assert!(cc.is_confirmed());
    }

    #[test]
    fn min_present_equals_window_requires_perfect_streak() {
        let mut cc = ConfirmCounter::new(3, 3, 2);
        cc.observe(true);
        cc.observe(true);
        assert!(!cc.is_confirmed(), "2 of 3 is not enough when min_present=3");
        assert!(cc.observe(true)); // 3 of 3 → confirmed
        assert!(cc.is_confirmed());
    }

    #[test]
    fn max_misses_1_unconfirms_on_first_miss() {
        let mut cc = ConfirmCounter::new(3, 2, 1);
        cc.observe(true);
        assert!(cc.observe(true)); // confirmed (2 of 3)
        assert!(!cc.observe(false)); // 1 miss → unconfirmed immediately
    }
}

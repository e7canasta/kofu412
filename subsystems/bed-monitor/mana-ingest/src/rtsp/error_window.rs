// mana-ingest/src/rtsp/error_window.rs — Sliding-window error rate
// =======================================================================
// Tracks the number of errors over the last `window` observations. When the
// count exceeds `threshold`, the caller treats the stream as unhealthy and
// triggers a reconnect — a few transient decode errors are tolerated, a flood
// is not.

pub(crate) struct ErrorWindow {
    counts: Vec<u32>,
    pos: usize,
    total: u32,
    threshold: u32,
}

impl ErrorWindow {
    pub(crate) fn new(window: usize, threshold: u32) -> Self {
        Self {
            counts: vec![0; window],
            pos: 0,
            total: 0,
            threshold,
        }
    }

    /// Record one observation. Returns true if the error count in the window
    /// now exceeds the threshold.
    pub(crate) fn record(&mut self, is_err: bool) -> bool {
        let old = self.counts[self.pos];
        let new: u32 = if is_err { 1 } else { 0 };
        self.total = self.total - old + new;
        self.counts[self.pos] = new;
        self.pos = (self.pos + 1) % self.counts.len();
        self.total > self.threshold
    }

    #[allow(dead_code)] // API symmetry: available for explicit reset on reconnect
    pub(crate) fn reset(&mut self) {
        self.counts.fill(0);
        self.pos = 0;
        self.total = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn err_window_triggers_above_threshold() {
        let mut w = ErrorWindow::new(8, 3);
        assert!(!w.record(true)); // total=1
        assert!(!w.record(true)); // total=2
        assert!(!w.record(true)); // total=3, threshold=3 → not triggered (> not >=)
        assert!(w.record(true)); // total=4 → triggered
    }

    #[test]
    fn err_window_does_not_trigger_below_threshold() {
        let mut w = ErrorWindow::new(8, 3);
        assert!(!w.record(true));
        assert!(!w.record(true));
        assert!(!w.record(true));
        // total = 3, threshold = 3 — not triggered (must be > threshold)
    }

    #[test]
    fn err_window_wraps_and_forgets_old_errors() {
        let mut w = ErrorWindow::new(4, 3);
        w.record(true); // [1,0,0,0] total=1
        w.record(true); // [1,1,0,0] total=2
        w.record(true); // [1,1,1,0] total=3 → not triggered (>3, not >=3)
        w.record(false); // [0,1,1,0] total=2
        w.record(false); // [0,0,1,0] total=1 — old errors aged out
        assert!(!w.record(true)); // [1,0,1,0] total=2
    }

    #[test]
    fn err_window_reset_clears_all() {
        let mut w = ErrorWindow::new(8, 2);
        for _ in 0..10 {
            w.record(true);
        }
        w.reset();
        assert!(!w.record(true));
        assert!(!w.record(true));
    }
}

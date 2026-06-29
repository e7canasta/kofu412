// mana-pulse/src/metric.rs — The metric primitives: counters and histograms.
//
// These are pure, self-contained data types with no global state. The hot
// paths (`inc`/`add`/`observe`) are single `Relaxed` atomic ops and stay
// `#[inline]` across the module boundary.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// ── Lock-free monotone min/max ───────────────────────────────

/// Store `value` into `slot` if it is below the current minimum.
#[inline]
pub(crate) fn atomic_min_relaxed(slot: &AtomicU64, value: u64) {
    let mut current = slot.load(Ordering::Relaxed);
    while value < current {
        match slot.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(prev) => {
                std::hint::spin_loop();
                current = prev;
            }
        }
    }
}

/// Store `value` into `slot` if it is above the current maximum.
#[inline]
pub(crate) fn atomic_max_relaxed(slot: &AtomicU64, value: u64) {
    let mut current = slot.load(Ordering::Relaxed);
    while value > current {
        match slot.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(prev) => {
                std::hint::spin_loop();
                current = prev;
            }
        }
    }
}

// ── Counter ─────────────────────────────────────────────────

/// A monotonic u64 counter registered with a static label.
///
/// Hot path: `inc()` is a single `Relaxed` atomic fetch-add (~0.5 ns on x86).
pub struct Counter {
    pub label: &'static str,
    pub(crate) value: AtomicU64,
}

impl Counter {
    /// Create a fresh counter for `label`, value zeroed.
    pub(crate) fn new(label: &'static str) -> Self {
        Self {
            label,
            value: AtomicU64::new(0),
        }
    }
}

/// A handle to a registered counter — cheap to clone (Arc bump).
///
/// Hold a local handle and call `.inc()` in the hot path. The handle
/// points to the same `Counter` across the entire process lifetime.
#[derive(Clone)]
pub struct CounterHandle {
    pub(crate) inner: Arc<Counter>,
}

impl CounterHandle {
    #[inline]
    pub fn inc(&self) {
        self.inner.value.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add(&self, n: u64) {
        self.inner.value.fetch_add(n, Ordering::Relaxed);
    }

    pub fn get(&self) -> u64 {
        self.inner.value.load(Ordering::Relaxed)
    }
}

impl std::fmt::Debug for CounterHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CounterHandle")
            .field("label", &self.inner.label)
            .field("value", &self.get())
            .finish()
    }
}

// ── Histogram ───────────────────────────────────────────────

/// A simple histogram tracking sum, count, min, max as u64.
///
/// All values are stored as raw u64 — the caller decides the unit
/// (nanoseconds, microseconds, millis). Hot path: `observe(value_ns)`.
pub struct Histogram {
    pub label: &'static str,
    pub(crate) sum: AtomicU64,
    pub(crate) count: AtomicU64,
    pub(crate) min: AtomicU64,
    pub(crate) max: AtomicU64,
}

impl Histogram {
    /// Create a fresh histogram for `label`.
    ///
    /// `min` is seeded to `u64::MAX` so the first observation always wins; it
    /// is only meaningful when `count > 0` (an unobserved histogram reports
    /// `u64::MAX`).
    pub(crate) fn new(label: &'static str) -> Self {
        Self {
            label,
            sum: AtomicU64::new(0),
            count: AtomicU64::new(0),
            min: AtomicU64::new(u64::MAX),
            max: AtomicU64::new(0),
        }
    }
}

#[derive(Clone)]
pub struct HistogramHandle {
    pub(crate) inner: Arc<Histogram>,
}

impl HistogramHandle {
    /// Record an observation. `value` is a raw u64 (caller-scales units).
    ///
    /// Lock-free: atomics for sum/count, monotone CAS for min/max.
    /// `min` is seeded to `u64::MAX` (see `Histogram::new`), so it needs no
    /// "unset" sentinel — a real 0 observation is a valid minimum.
    /// Note: the four atomics are not updated as one transaction; a concurrent
    /// `snapshot()` may see a torn aggregate (acceptable for /proc-style stats).
    #[inline]
    pub fn observe(&self, value: u64) {
        self.inner.sum.fetch_add(value, Ordering::Relaxed);
        self.inner.count.fetch_add(1, Ordering::Relaxed);
        atomic_min_relaxed(&self.inner.min, value);
        atomic_max_relaxed(&self.inner.max, value);
    }

    pub fn label(&self) -> &'static str {
        self.inner.label
    }
}

impl std::fmt::Debug for HistogramHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistogramHandle")
            .field("label", &self.inner.label)
            .field("count", &self.inner.count.load(Ordering::Relaxed))
            .field("sum", &self.inner.sum.load(Ordering::Relaxed))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counter(label: &'static str) -> CounterHandle {
        CounterHandle {
            inner: Arc::new(Counter::new(label)),
        }
    }

    fn histogram(label: &'static str) -> HistogramHandle {
        HistogramHandle {
            inner: Arc::new(Histogram::new(label)),
        }
    }

    #[test]
    fn counter_inc_and_get() {
        let c = counter("test.inc");
        assert_eq!(c.get(), 0);
        c.inc();
        c.inc();
        c.inc();
        assert_eq!(c.get(), 3);
    }

    #[test]
    fn counter_add() {
        let c = counter("test.add");
        c.add(100);
        c.add(200);
        assert_eq!(c.get(), 300);
    }

    #[test]
    fn counter_handle_shares_inner() {
        let a = counter("test.same");
        let b = CounterHandle {
            inner: Arc::clone(&a.inner),
        };
        a.inc();
        assert_eq!(b.get(), 1);
    }

    #[test]
    fn histogram_observe_min_max() {
        let h = histogram("test.latency");
        h.observe(10_000);
        h.observe(5_000);
        h.observe(20_000);
        assert_eq!(h.inner.sum.load(Ordering::Relaxed), 35_000);
        assert_eq!(h.inner.count.load(Ordering::Relaxed), 3);
        assert_eq!(h.inner.min.load(Ordering::Relaxed), 5_000);
        assert_eq!(h.inner.max.load(Ordering::Relaxed), 20_000);
    }

    #[test]
    fn histogram_zero_is_valid_min() {
        // Regression for the removed `0 == unset` sentinel: a genuine 0
        // observation must register as the minimum, not be ignored.
        let h = histogram("test.zero_min");
        h.observe(50);
        h.observe(0);
        assert_eq!(h.inner.count.load(Ordering::Relaxed), 2);
        assert_eq!(h.inner.max.load(Ordering::Relaxed), 50);
        assert_eq!(
            h.inner.min.load(Ordering::Relaxed),
            0,
            "a real 0 observation is the minimum"
        );
    }
}

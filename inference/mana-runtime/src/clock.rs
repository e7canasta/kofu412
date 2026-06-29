// mana-runtime/src/clock.rs — Wall-clock helpers for frame timestamps.
// ====================================================================
// The Engine stamps and ages frames against the system wall clock. A clock that
// sits before the UNIX epoch is pathological (misconfigured RTC, fuzzing); we
// degrade to zero rather than panic, warning exactly once.

/// Nanoseconds since the UNIX epoch, or `0` (warned once) if the clock predates it.
pub(crate) fn now_wall_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or_else(|_| {
            clock_before_epoch_warn();
            0
        })
}

#[cold]
fn clock_before_epoch_warn() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "system clock is before UNIX epoch — frame timestamps and age computations will be zero"
        );
    }
}

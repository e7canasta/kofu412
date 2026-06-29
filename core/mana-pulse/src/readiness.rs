// mana-pulse/src/readiness.rs — The readiness / liveness state machine.
//
// Readiness combines two *freshness* signals once a component's loop is active:
//   - liveness:  the loop is iterating at all      (`main_loop_ping`)
//   - readiness: it produced fresh output recently (`mark_produced`)
//
// Both are freshness windows, NOT instantaneous per-tick flags: a bursty
// component (publishes once per frame, idle in between) stays ready as long as
// it produced within the window. An instantaneous flag sampled by the 1 Hz
// snapshot would read not-ready during idle gaps and trigger false watchdog
// escalation.
//
// All of that state used to live as six loose module statics with the decision
// logic buried inside `snapshot()`. It is now a self-contained `Readiness`
// type: tests construct their own instance, while a single process-global —
// `READINESS` — backs the free functions and the `Tick` guard.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// The readiness / liveness state for one process (or one test).
pub(crate) struct Readiness {
    /// Monotonic timer epoch shared by the two freshness signals. Initialised
    /// on the first `main_loop_ping` OR `mark_produced`.
    ///
    /// While unset (no managed loop has ticked yet) the component is reported
    /// READY: a one-shot or pre-loop process that publishes pulse but never
    /// runs a managed loop must appear ready (backward compatible).
    ///
    /// DESIGN NOTE (deferred): this means a component with a long warm-up
    /// (e.g. model load before the first tick) reports ready during warm-up.
    /// A fail-safe "not-ready until first produce" would need an explicit
    /// opt-in API (so one-shots stay ready) — intentionally not added here to
    /// avoid changing the readiness contract under everyone's feet.
    epoch: OnceLock<Instant>,

    /// Nanoseconds since `epoch` of the last `main_loop_ping` — the **liveness**
    /// signal (is the loop iterating at all?).
    main_loop_last_ns: AtomicU64,

    /// Seconds without a `main_loop_ping` before the loop is considered hung.
    /// Default 5 s (matches the watchdog timeout).
    main_loop_stale_secs: AtomicU32,

    /// Nanoseconds since `epoch` of the last `mark_produced` — the
    /// **readiness** signal (is the component producing fresh output?). `0`
    /// (the initial value) gives a startup grace window of exactly
    /// `readiness_stale_secs` before the component must have produced.
    last_produced_ns: AtomicU64,

    /// Seconds without a `mark_produced` before the component is reported
    /// not-ready (alive but not producing — starved/degraded). Default 5 s.
    readiness_stale_secs: AtomicU32,
}

impl Readiness {
    pub(crate) const fn new() -> Self {
        Self {
            epoch: OnceLock::new(),
            main_loop_last_ns: AtomicU64::new(0),
            main_loop_stale_secs: AtomicU32::new(5),
            last_produced_ns: AtomicU64::new(0),
            readiness_stale_secs: AtomicU32::new(5),
        }
    }

    /// Record that the component produced fresh output (the readiness signal).
    pub(crate) fn mark_produced(&self) {
        let epoch = self.epoch.get_or_init(Instant::now);
        let ns = epoch.elapsed().as_nanos() as u64;
        self.last_produced_ns.store(ns, Ordering::Release);
    }

    /// Record that the main loop completed one full iteration (liveness).
    pub(crate) fn main_loop_ping(&self) {
        let epoch = self.epoch.get_or_init(Instant::now);
        let ns = epoch.elapsed().as_nanos() as u64;
        self.main_loop_last_ns.store(ns, Ordering::Release);
    }

    /// Set the liveness staleness threshold (seconds). 0 keeps the default.
    pub(crate) fn set_main_loop_timeout_secs(&self, secs: u32) {
        if secs > 0 {
            self.main_loop_stale_secs.store(secs, Ordering::Relaxed);
        }
    }

    /// Set the readiness staleness threshold (seconds). 0 keeps the default.
    pub(crate) fn set_readiness_timeout_secs(&self, secs: u32) {
        if secs > 0 {
            self.readiness_stale_secs.store(secs, Ordering::Relaxed);
        }
    }

    /// Compute the current readiness for the wire snapshot.
    ///
    /// Once the loop epoch exists, readiness is liveness AND production
    /// freshness. Before the epoch exists (pre-loop / one-shot), report ready
    /// (see the `epoch` field doc). This is the producer's *binary* verdict;
    /// the supervisor maps it (and its own escalation states) onto the wire
    /// `ready` byte via [`mana_types::pulse::PulseReady`].
    pub(crate) fn is_ready(&self) -> bool {
        match self.epoch.get() {
            Some(epoch) => {
                let now = epoch.elapsed().as_nanos() as u64;

                let live_threshold_ns =
                    self.main_loop_stale_secs.load(Ordering::Relaxed) as u64 * 1_000_000_000;
                let last_ping = self.main_loop_last_ns.load(Ordering::Acquire);
                let main_loop_ok = now.saturating_sub(last_ping) < live_threshold_ns;

                let prod_threshold_ns =
                    self.readiness_stale_secs.load(Ordering::Relaxed) as u64 * 1_000_000_000;
                let last_prod = self.last_produced_ns.load(Ordering::Acquire);
                let produced_ok = now.saturating_sub(last_prod) < prod_threshold_ns;

                main_loop_ok && produced_ok
            }
            None => true,
        }
    }
}

/// The process-global readiness state.
pub(crate) static READINESS: Readiness = Readiness::new();

/// Record that the component produced fresh output (the **readiness** signal).
/// Call once per tick that did meaningful work.
///
/// Readiness is freshness-based: [`crate::snapshot`] reports ready as long as a
/// `mark_produced` happened within the readiness window. Components using the
/// [`Tick`] guard or `mana_component::run` get this automatically.
pub fn mark_produced() {
    READINESS.mark_produced();
}

/// Notify the observability subsystem that the main loop completed one full
/// iteration — the **liveness** signal.
///
/// Call this at the **bottom** of each tick so the pulse publisher can detect
/// a hung loop. If the loop stops pinging for longer than the liveness window,
/// [`crate::snapshot`] reports `ready = 0` regardless of production freshness.
///
/// Components using `mana_component::run` (or the [`Tick`] guard) get this
/// automatically. Standalone loops must call it manually.
pub fn main_loop_ping() {
    READINESS.main_loop_ping();
}

/// Set the staleness threshold for the main-loop ping (liveness).
///
/// If the loop hasn't pinged in this many seconds, [`crate::snapshot`] reports
/// `ready = 0`. Default 5 s. A value of 0 keeps the default.
pub fn set_main_loop_timeout_secs(secs: u32) {
    READINESS.set_main_loop_timeout_secs(secs);
}

/// Set the staleness threshold for production (readiness).
///
/// If no [`mark_produced`] happens within this many seconds, [`crate::snapshot`]
/// reports the component not-ready (alive but starved/degraded). Default 5 s.
/// Bump it for services whose normal tick is longer than the default window.
/// A value of 0 keeps the default.
pub fn set_readiness_timeout_secs(secs: u32) {
    READINESS.set_readiness_timeout_secs(secs);
}

/// **Deprecated** — readiness is now a freshness signal driven by
/// [`mark_produced`]. Prefer the [`Tick`] guard (or `mana_component::run`).
///
/// Retained as a shim: `set_ready(true)` records a production (equivalent to
/// [`mark_produced`]); `set_ready(false)` is a no-op (staleness of
/// [`mark_produced`] reports not-ready on its own). This keeps any stray
/// caller behaving sanely without reintroducing the instantaneous-flag
/// oscillation that caused false not-ready escalations.
#[deprecated(
    since = "0.8.0",
    note = "use the Tick guard / mark_produced(); readiness is freshness-based. Will be removed in v0.10."
)]
pub fn set_ready(ready: bool) {
    if ready {
        mark_produced();
    }
}

/// RAII guard for one iteration of a component main loop.
///
/// This is the single primitive that makes the two safety-critical
/// per-iteration invariants **impossible to forget**, regardless of loop
/// shape (sync poll, async source, or engine superloop):
///
/// - **Liveness:** [`main_loop_ping`] fires on `Drop` — even on early
///   `return`/`continue`/`?`/panic. A loop that holds a `Tick` cannot go
///   watchdog-blind.
/// - **Readiness:** defaults to `false` (fail-safe). Call [`Tick::produced`]
///   only when the iteration published fresh output. Forgetting means the
///   supervisor sees `ready=0` and escalates — it never silently masks a
///   stalled component.
///
/// Synchronous components get this for free via `mana_component::run`.
/// Bespoke loops (async ingest, the inference engine superloop) construct
/// a `Tick` at the top of each iteration and call [`Tick::produced`] on the
/// success path:
///
/// ```ignore
/// loop {
///     if mana_pulse::is_shutdown_requested() { break; }
///     let mut tick = mana_pulse::Tick::begin();
///     // ... do work ...
///     if published { tick.produced(); }
///     // tick drops here → main_loop_ping() (+ mark_produced() if produced)
/// }
/// ```
///
/// Liveness (the ping) fires unconditionally on `Drop`; readiness
/// ([`mark_produced`]) only when [`Tick::produced`] was called. Both are
/// freshness signals — see [`mark_produced`] and [`main_loop_ping`].
#[must_use = "hold the Tick for the whole loop iteration; dropping it pings the watchdog and reports readiness"]
pub struct Tick {
    produced: bool,
}

impl Tick {
    /// Begin one loop iteration.
    pub fn begin() -> Self {
        Self { produced: false }
    }

    /// Mark this iteration as having produced fresh output.
    pub fn produced(&mut self) {
        self.produced = true;
    }
}

impl Drop for Tick {
    fn drop(&mut self) {
        if self.produced {
            mark_produced();
        }
        main_loop_ping();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_before_epoch() {
        let r = Readiness::new();
        // No ping/produced yet → epoch unset → pre-loop/one-shot reports ready.
        assert!(r.is_ready());
    }

    /// Oscillation immunity: the readiness signal must be a freshness window,
    /// not an instantaneous per-tick flag. A bursty component (publishes once,
    /// idle between frames) MUST report ready=1 for the entire window after
    /// production, even if snapshots are sampled during idle gaps between
    /// `produced()` calls.
    #[test]
    fn freshness_window_immunity() {
        let r = Readiness::new();

        // Generous windows so real-time drift doesn't affect the test.
        r.set_main_loop_timeout_secs(3600);
        r.set_readiness_timeout_secs(3600);

        // Initialize the loop epoch (override applies only before the epoch).
        r.main_loop_ping();
        r.mark_produced();

        // Immediately after production: ready.
        assert!(r.is_ready(), "must be ready immediately after mark_produced");

        // Without any new production: still ready. This IS the oscillation
        // immunity — the freshness window holds the signal high.
        assert!(
            r.is_ready(),
            "must stay ready during freshness window — oscillation immunity"
        );

        // Simulate production going stale by collapsing the window to 0.
        r.set_readiness_timeout_secs(1);
        r.readiness_stale_secs.store(0, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(!r.is_ready(), "must be not-ready after freshness window expires");

        // A new production restores readiness.
        r.set_readiness_timeout_secs(3600);
        r.mark_produced();
        assert!(r.is_ready(), "must be ready after a fresh mark_produced");
    }

    #[test]
    fn stale_liveness_reports_not_ready() {
        let r = Readiness::new();
        r.set_readiness_timeout_secs(3600);
        r.main_loop_ping();
        r.mark_produced();
        assert!(r.is_ready());

        // Collapse the liveness window: a hung loop must report not-ready even
        // if production was recent.
        r.main_loop_stale_secs.store(0, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(!r.is_ready(), "stale liveness must report not-ready");
    }
}

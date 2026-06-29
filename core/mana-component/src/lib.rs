// mana-component — Managed component lifecycle contract
// ============================================================
//
// The contract every long-running, synchronous pipeline stage of Mana
// implements. A component defines four things — how to configure, how to
// build state, how to do one unit of work, and (optionally) how to shut
// down / enter a safe state — and `run()` owns everything else:
//
//   - tracing + pulse init (keyed by `NAME`, prefix from config)
//   - the iceoryx2 node singleton
//   - SIGTERM/SIGINT → graceful shutdown, SIGUSR1 → hot-reconfigure
//   - the per-iteration safety invariants (watchdog ping + readiness),
//     enforced via [`mana_pulse::Tick`] so a component *cannot* go
//     watchdog-blind or silently mask a stall.
//
// This is the "convention as code". Before this was wired, every binary
// hand-rolled the same loop and had to *remember* to call
// `set_ready()` / `main_loop_ping()` — a latent fail-operational bug in a
// clinical system. Now the framework holds those invariants.
//
// # Scope: synchronous poll components
//
// `run::<C>()` drives a synchronous `tick()`. This fits the pure
// transform stages (track, scene-spatial, scene-clinical, world).
//
// Two component shapes are deliberately NOT driven by `run()` and own
// their own loop — but still enforce the same invariants directly via
// [`mana_pulse::Tick`]:
//
//   - **ingest** — the sensor driver. Async I/O (RTSP/file decode) over a
//     tokio runtime; like a kernel IRQ/DMA path, it owns its loop.
//   - **inference** — the engine superloop lives in `mana-runtime`,
//     driving borrowed `Driver` + `Dialect` trait objects.
//
// # Quick start (synchronous component)
//
// ```ignore
// use mana_component::ManaComponent;
// use anyhow::Result;
//
// struct MyComponent { /* publishers, subscribers, state */ }
//
// impl ManaComponent for MyComponent {
//     const NAME: &'static str = "my-component";
//     type Config = MyConfig;
//
//     fn configure() -> Result<(MyConfig, String)> {
//         let args = Args::parse();
//         let cfg = MyConfig::from_file(&args.config)?;
//         let prefix = cfg.bus.service_prefix.clone();
//         Ok((cfg, prefix))
//     }
//
//     fn init(node: &iceoryx2::node::Node<ipc::Service>, cfg: MyConfig) -> Result<Self> {
//         // create publishers/subscribers + register counters here
//         Ok(Self { ... })
//     }
//
//     fn tick(&mut self) -> Result<bool> {
//         // receive → process → publish; return true iff fresh output produced
//         Ok(true)
//     }
// }
//
// fn main() -> Result<()> {
//     mana_component::run::<MyComponent>()
// }
// ```

#![deny(unsafe_code)]

pub mod graceful_shutdown;

use anyhow::Result;
use iceoryx2::service::ipc;
use mana_types::pulse::PulseSnapshotV1;

// ── Trait ────────────────────────────────────────────────────

/// Contract for a lifecycle-managed synchronous pipeline component.
///
/// Implement this on your component struct and call [`run`] from `main()`.
/// The runtime ([`run`]) provides config-aware pulse init, the iceoryx2
/// node, signal handling, and the enforced per-iteration safety invariants
/// (watchdog ping + readiness) — see the module docs.
// NOTE: no `Send`/`'static` bound — the component owns iceoryx2 ports
// (publishers/subscribers) which are `!Send`. A component is created and
// driven entirely on the thread that calls `run()`; it never crosses a
// thread boundary.
pub trait ManaComponent: Sized {
    /// Unique, stable name for observability.
    ///
    /// Used as `source_id` in `/Pulse` heartbeats and as the display name
    /// in `mana-node list` / `mana-ctl status`. Supervisors key health
    /// state by this name — it must be stable across releases.
    const NAME: &'static str;

    /// Parsed configuration for this component.
    type Config;

    /// Parse CLI args + load configuration.
    ///
    /// Returns the parsed config and the **bus service prefix** (used to
    /// derive the `/Pulse` service name). Runs before pulse/node init —
    /// this is the only hook allowed to fail before the component exists.
    fn configure() -> Result<(Self::Config, String)>;

    /// Create publishers, subscribers, and initial component state.
    ///
    /// Called once after pulse is running and the node is created. Register
    /// counters/histograms here via `mana_pulse::counter()` /
    /// `mana_pulse::histogram()` — registration order must be stable
    /// (consumers decode by index).
    fn init(node: &iceoryx2::node::Node<ipc::Service>, config: Self::Config) -> Result<Self>;

    /// Process one unit of work.
    ///
    /// Return `Ok(true)` iff fresh output was produced this tick (sets
    /// readiness `true`). Return `Ok(false)` for an idle tick (no input
    /// available) — [`run`] sleeps briefly to avoid busy-waiting. Return
    /// `Err(...)` for a non-fatal error — [`run`] logs and continues; the
    /// readiness flag stays `false` for that iteration. The process only
    /// exits on an error returned from [`run`] itself.
    ///
    /// Components that hot-reconfigure should check
    /// [`mana_pulse::is_reconfigure_requested`] here and re-apply their
    /// own config (reconfigure semantics are component policy).
    fn tick(&mut self) -> Result<bool>;

    /// Graceful shutdown — flush state, close connections.
    ///
    /// Called by [`run`] on SIGTERM/SIGINT, after [`enter_safe_state`].
    /// Default: no-op.
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    /// Enter a safe state on the way down.
    ///
    /// Called by [`run`] before [`shutdown`]. A component should stop
    /// emitting potentially-stale output here rather than letting the last
    /// batch linger (e.g. the tracker stops coasting, inference marks its
    /// last batch stale). Default: no-op.
    fn enter_safe_state(&mut self) {}
}

// ── Runtime ──────────────────────────────────────────────────

/// Drive the standard synchronous component lifecycle.
///
/// Sequence: install signal handlers → [`ManaComponent::configure`] →
/// pulse init (prefix from config) → node → [`ManaComponent::init`] →
/// loop of [`ManaComponent::tick`] guarded by [`mana_pulse::Tick`] →
/// on shutdown: [`ManaComponent::enter_safe_state`] →
/// [`ManaComponent::shutdown`].
///
/// # Tracing
///
/// Initializes a `tracing_subscriber` via `try_init()` — if the process
/// already installed one, that is kept (no panic).
pub fn run<C: ManaComponent>() -> Result<()> {
    // Best-effort: keep any subscriber the binary installed itself.
    let _ = tracing_subscriber::fmt::try_init();

    // SIGTERM/SIGINT → graceful shutdown; SIGUSR1 → hot-reconfigure.
    graceful_shutdown::install_handlers();
    // Clear any reconfigure latch left over from a previous incarnation.
    mana_pulse::clear_reconfigure();

    let (config, prefix) = C::configure()?;

    let pulse_service = mana_bus::Topic::<PulseSnapshotV1>::service(&prefix)
        .name()
        .to_string();
    let _pulse = mana_pulse::init(C::NAME, &pulse_service);

    let node = mana_bus::current_node();
    let mut comp = C::init(node, config)?;

    tracing::info!(
        component = C::NAME,
        prefix = %prefix,
        "component started — entering main loop"
    );

    // Count of consecutive failing ticks. A lone transient fault retries with
    // no added latency; a *persistent* fault (e.g. malformed input every tick)
    // must not become a 100% CPU spin or a log flood on a 24/7 clinical box.
    let mut consecutive_errors: u32 = 0;

    loop {
        if mana_pulse::is_shutdown_requested() {
            tracing::info!(component = C::NAME, "shutdown requested — entering safe state");
            comp.enter_safe_state();
            if let Err(e) = comp.shutdown() {
                tracing::error!(error = %e, component = C::NAME, "shutdown hook failed");
            }
            tracing::info!(component = C::NAME, "shutdown complete");
            return Ok(());
        }

        // The guard enforces the per-iteration invariants on every exit
        // path: on Drop it pings the watchdog and publishes readiness
        // (false unless `produced()` was called this tick).
        let mut tick = mana_pulse::Tick::begin();
        match comp.tick() {
            Ok(true) => {
                tick.produced();
                consecutive_errors = 0;
            }
            Ok(false) => {
                // Idle tick — drop the guard (ping + ready=false) before
                // sleeping so liveness is reported promptly, then back off
                // to avoid a 100% CPU spin while upstream is down.
                drop(tick);
                consecutive_errors = 0;
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(e) => {
                consecutive_errors = consecutive_errors.saturating_add(1);
                // Sample the log: every error for the first few, then decimate to
                // powers of two so a sustained fault leaves ~log2(n) lines, not n.
                if consecutive_errors <= 3 || consecutive_errors.is_power_of_two() {
                    tracing::error!(
                        error = %e,
                        component = C::NAME,
                        consecutive = consecutive_errors,
                        "tick error — continuing (component self-recovers next tick)"
                    );
                }
                // Drop the guard first (ready=false + ping), then back off. The
                // first error retries immediately so a transient fault adds no
                // latency; sustained errors back off exponentially, capped at
                // 500 ms, to bound CPU and log rate.
                drop(tick);
                if consecutive_errors >= 2 {
                    let shift = (consecutive_errors - 2).min(7);
                    let backoff_ms = (5u64 << shift).min(500);
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                }
            }
        }
    }
}

// ── Tests ────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    struct Dummy;
    impl ManaComponent for Dummy {
        const NAME: &'static str = "dummy";
        type Config = ();
        fn configure() -> Result<((), String)> {
            Ok(((), "mana".to_string()))
        }
        fn init(_node: &iceoryx2::node::Node<ipc::Service>, _cfg: ()) -> Result<Self> {
            Ok(Dummy)
        }
        fn tick(&mut self) -> Result<bool> {
            Ok(true)
        }
    }

    #[test]
    fn trait_is_object_safe_enough_to_compile() {
        // Compile-time: Dummy satisfies the contract with only the
        // four required hooks (shutdown/enter_safe_state defaulted).
        assert_eq!(Dummy::NAME, "dummy");
    }
}

// mana-launch/src/supervisor — Process lifecycle management
//
// The supervisor is split by axis-of-change into focused submodules:
//
//   node           — per-node supervision state (one record per node)
//   ctl_listener   — control-plane subscriber thread (iceoryx2)
//   pulse_monitor  — heartbeat subscriber thread (iceoryx2)
//   pipeline       — topology assembly from the launch TOML
//   health         — pure watchdog escalation logic (unit-testable)
//   restart        — the unified, non-blocking restart policy
//   run            — the async run loop, child launch and quick reap
//   control        — mana-ctl command handling
//   watchdog       — the graduated health check
//   shutdown       — ordered teardown of all children
//
// This module owns the `Supervisor` state and the `ChildHandle` record;
// the behavior lives in `impl Supervisor` blocks across the submodules.
// Rust grants descendant modules access to these private fields, so the
// split is purely organizational — the external API (`Pipeline`,
// `Supervisor`) is unchanged.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use tokio::process::Child;
use tokio::signal::unix::{signal, SignalKind};

use crate::config::LifecycleConfig;
use crate::process;

mod control;
mod ctl_listener;
mod health;
mod node;
mod pipeline;
mod pulse_monitor;
mod restart;
mod run;
mod shutdown;
mod watchdog;

pub use pipeline::{Pipeline, ProcessSpec};

use ctl_listener::CtlListener;
use node::{NodeState, Pending, Status};
use pulse_monitor::PulseMonitor;

// ── Tunables that are deliberately *not* config-driven ──────────────────
// These are mechanism, not policy (north-star invariant #2): they bound the
// supervisor's own internal timing, not the operator-facing behavior, which
// lives in `[lifecycle]`.

/// Max time to wait for a child to be reaped after SIGKILL before giving up
/// (a process stuck in D-state — uninterruptible I/O — never exits).
pub(super) const KILL_REAP_TIMEOUT: Duration = Duration::from_secs(5);
/// Fallback health-check cadence (SIGCHLD handles exits faster).
pub(super) const HEALTH_TICK: Duration = Duration::from_secs(1);
/// Idle poll interval for the background subscriber threads.
pub(super) const POLL_INTERVAL: Duration = Duration::from_millis(200);
/// Minimum spacing between iceoryx2 shared-memory cleanup hints.
pub(super) const CLEANUP_HINT_INTERVAL: Duration = Duration::from_secs(30);
/// Exponential-backoff ceiling: restart delay maxes at `2^SHIFT` seconds.
pub(super) const BACKOFF_MAX_SHIFT: u32 = 6;
/// Long-term failure budget: a node restarted this many times over its
/// whole lifetime is declared degraded (safe-state) even if each burst
/// stayed within the sliding window. Catches slow crash-loops that crash
/// just slower than `restart_window_secs`.
pub(super) const ABSOLUTE_RESTART_CAP: u32 = 100;
/// How often (in health ticks) to re-emit the alarm for a degraded node.
pub(super) const DEGRADED_ALARM_EVERY: u64 = 30;
/// How often (in health ticks) to re-emit the visibility line for a paused node.
pub(super) const PAUSED_LOG_EVERY: u64 = 30;

pub struct Supervisor {
    pipeline: Pipeline,
    lifecycle: LifecycleConfig,
    bus_prefix: String,
    /// Single source of truth for per-node state. Pre-populated from the
    /// pipeline at construction, so every spec always has an entry.
    nodes: HashMap<String, NodeState>,
    pulse: Option<PulseMonitor>,
    /// Throttle iceoryx2 cleanup hints during crash-loops.
    last_cleanup_hint: Instant,
    /// Set by the SHUTDOWN ctl command; the main loop breaks on next tick.
    shutdown_requested: bool,
    /// Optional system flight recorder (BlackBox) — lifecycle event log.
    blackbox: Option<crate::blackbox::BlackBox>,
}

struct ChildHandle {
    child: Child,
    pgid: i32,
    /// Child process ID — used by signal_process_group_safe to probe
    /// existence before signalling a possibly-recycled pgid.
    pid: u32,
}

impl ChildHandle {
    /// Signal the whole process group, then await the child's exit up to
    /// `timeout`. Returns true if the child was reaped within the window.
    async fn signal_and_wait(&mut self, sig: i32, timeout: Duration) -> bool {
        process::signal_process_group_safe(self.pgid, self.pid, sig);
        tokio::time::timeout(timeout, self.child.wait()).await.is_ok()
    }

    /// Graceful stop: SIGTERM, wait `grace`, then SIGKILL if still alive.
    async fn terminate(&mut self, grace: Duration) {
        if !self.signal_and_wait(libc::SIGTERM, grace).await {
            self.signal_and_wait(libc::SIGKILL, KILL_REAP_TIMEOUT).await;
        }
    }

    /// Hard stop: SIGKILL and reap.
    async fn kill(&mut self) {
        self.signal_and_wait(libc::SIGKILL, KILL_REAP_TIMEOUT).await;
    }
}

impl Supervisor {
    pub fn new(pipeline: Pipeline, lifecycle: LifecycleConfig, bus_prefix: &str) -> Self {
        let pulse = PulseMonitor::new(bus_prefix)
            .map_err(|e| tracing::warn!(error = %e, "failed to start pulse monitor, heartbeat check disabled"))
            .ok();
        let blackbox = lifecycle.blackbox_path.as_deref().and_then(|path| {
            match crate::blackbox::BlackBox::open(path, bus_prefix, lifecycle.blackbox_max_bytes) {
                Ok(bb) => {
                    tracing::info!(path, "blackbox flight recorder enabled");
                    Some(bb)
                }
                Err(e) => {
                    tracing::warn!(error = %e, path, "failed to open blackbox — forensics disabled");
                    None
                }
            }
        });
        // One state record per node, up front: every lookup is infallible.
        let nodes = pipeline
            .processes
            .iter()
            .map(|p| (p.name.clone(), NodeState::default()))
            .collect();
        Self {
            pipeline,
            lifecycle,
            bus_prefix: bus_prefix.to_string(),
            nodes,
            pulse,
            last_cleanup_hint: Instant::now(),
            shutdown_requested: false,
            blackbox,
        }
    }

    /// Record a lifecycle event to the blackbox (no-op when disabled).
    fn blackbox_event(&mut self, event: &str, process: &str, detail: serde_json::Value) {
        if let Some(bb) = self.blackbox.as_mut() {
            bb.record(event, process, detail);
        }
    }
}

async fn shutdown_signal() {
    match signal(SignalKind::terminate()) {
        Ok(mut sigterm) => {
            sigterm.recv().await;
        }
        Err(e) => {
            tracing::warn!(
                "SIGTERM handler unavailable ({}), shutdown only via SIGINT or SIGKILL",
                e
            );
            std::future::pending::<()>().await;
        }
    }
}

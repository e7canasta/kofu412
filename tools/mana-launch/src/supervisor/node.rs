// mana-launch/src/supervisor/node.rs — per-node supervision state
//
// Before this, a node's state lived as the *intersection* of eight parallel
// maps/sets keyed by name (children, stale_count, not_ready_count,
// restart_history, pending_restarts, stopped, paused, paused_ticks). That
// fragmentation was the root cause of "forgot to clean up one map" bugs.
//
// Now every node has exactly one `NodeState`, modelled after a ROS2 managed
// node: one explicit `Status`, one place for every counter. Cleaning up a
// node is dropping/resetting one record, not seven.

use std::time::{Duration, Instant};

use super::ChildHandle;

/// Explicit lifecycle status for a supervised node. Exactly one at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Status {
    /// Created from the pipeline spec but never launched yet.
    Idle,
    /// A live process is running and under health supervision.
    Running,
    /// Process is gone; a backoff-delayed relaunch is scheduled (`pending`).
    Restarting,
    /// Operator paused it (SIGSTOP). Excluded from health checks.
    Paused,
    /// Operator stopped it (mana-ctl stop). Not auto-restarted.
    Stopped,
    /// Crash-loop budget exhausted. Degraded safe-state — alarmed, not
    /// silently abandoned. Only an operator `mana-ctl restart` recovers it.
    GaveUp,
}

/// A scheduled, backoff-delayed relaunch.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pending {
    /// Earliest instant the node may be relaunched.
    pub(super) at: Instant,
    /// Monotonic restart number to stamp on the new incarnation.
    pub(super) attempt: u32,
}

/// All supervision state for a single node.
pub(super) struct NodeState {
    pub(super) status: Status,
    /// The live process handle — `Some` only while `Running`/`Paused`.
    pub(super) handle: Option<ChildHandle>,
    /// Current incarnation's restart number — drives the backoff exponent.
    pub(super) restarts: u32,
    /// Lifetime restart count — the long-term failure budget that catches
    /// slow crash-loops which evade the sliding window.
    pub(super) total_restarts: u32,
    /// Consecutive checks with no pulse at all.
    pub(super) stale_count: u32,
    /// Consecutive checks alive-but-not-ready.
    pub(super) not_ready_count: u32,
    /// Sliding window of restart timestamps (crash-loop guard).
    pub(super) restart_history: Vec<Instant>,
    /// A scheduled relaunch, if `Restarting`.
    pub(super) pending: Option<Pending>,
    /// Throttle counter for the periodic "paused" log line.
    pub(super) paused_ticks: u64,
    /// Throttle counter for the periodic degraded/alarm log line.
    pub(super) degraded_ticks: u64,
}

impl Default for NodeState {
    fn default() -> Self {
        Self {
            status: Status::Idle,
            handle: None,
            restarts: 0,
            total_restarts: 0,
            stale_count: 0,
            not_ready_count: 0,
            restart_history: Vec::new(),
            pending: None,
            paused_ticks: 0,
            degraded_ticks: 0,
        }
    }
}

impl NodeState {
    /// Record a restart attempt at `now`, expiring entries older than
    /// `window`. Returns the number of restarts within the window — the
    /// value the crash-loop guard compares against `max_restarts`.
    pub(super) fn record_restart(&mut self, now: Instant, window: Duration) -> u32 {
        self.restart_history.retain(|t| now.duration_since(*t) < window);
        self.restart_history.push(now);
        self.restart_history.len() as u32
    }

    /// Reset all crash-loop bookkeeping — used on operator-initiated restart
    /// so a manual intervention counts as a clean slate.
    pub(super) fn reset_restart_bookkeeping(&mut self) {
        self.restarts = 0;
        self.total_restarts = 0;
        self.restart_history.clear();
        self.pending = None;
    }

    /// Clear the transient health counters (on stop / exit).
    pub(super) fn clear_health_counters(&mut self) {
        self.stale_count = 0;
        self.not_ready_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_restart_expires_entries_outside_window() {
        let mut n = NodeState::default();
        let now = Instant::now();
        let window = Duration::from_secs(30);

        // An old restart, well outside the window, must be dropped.
        if let Some(old) = now.checked_sub(Duration::from_secs(60)) {
            n.restart_history.push(old);
        }
        assert_eq!(n.record_restart(now, window), 1);
    }

    #[test]
    fn record_restart_counts_within_window() {
        let mut n = NodeState::default();
        let now = Instant::now();
        let window = Duration::from_secs(30);

        if let Some(recent) = now.checked_sub(Duration::from_secs(5)) {
            n.restart_history.push(recent);
        }
        // One recent + this one = 2 in the window.
        assert_eq!(n.record_restart(now, window), 2);
    }

    #[test]
    fn reset_clears_everything() {
        let mut n = NodeState {
            restarts: 4,
            total_restarts: 9,
            pending: Some(Pending { at: Instant::now(), attempt: 5 }),
            ..Default::default()
        };
        n.restart_history.push(Instant::now());
        n.reset_restart_bookkeeping();
        assert_eq!(n.restarts, 0);
        assert_eq!(n.total_restarts, 0);
        assert!(n.restart_history.is_empty());
        assert!(n.pending.is_none());
    }
}

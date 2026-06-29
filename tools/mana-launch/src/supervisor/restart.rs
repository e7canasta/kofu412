// mana-launch/src/supervisor/restart.rs — unified, non-blocking restart policy
//
// Every way a node can die — clean exit (SIGCHLD or tick), lost heartbeat
// (pulse-dead), or alive-but-not-ready (isolated) — funnels through
// `schedule_restart`. That single chokepoint enforces the crash-loop guard
// (both a sliding window and a lifetime budget) and computes exponential
// backoff. The relaunch itself happens later, in `drain_pending_restarts`,
// on the health tick — so the event loop never blocks on a backoff sleep
// and stays responsive to SIGTERM / mana-ctl.

use std::time::{Duration, Instant};

use super::{
    Pending, ProcessSpec, Status, Supervisor, ABSOLUTE_RESTART_CAP, BACKOFF_MAX_SHIFT,
    CLEANUP_HINT_INTERVAL,
};

impl Supervisor {
    /// Funnel a dead/terminated node into the restart policy. The caller has
    /// already disposed of the old process handle (clean exit needs no kill;
    /// pulse paths call `terminate`/`kill` first). Reads the node's current
    /// restart counter to drive backoff and the next incarnation's number.
    pub(super) fn schedule_restart(&mut self, spec: ProcessSpec) {
        let name = spec.name.clone();
        let now = Instant::now();
        let window = Duration::from_secs(self.lifecycle.restart_window_secs as u64);

        let (count_in_window, total_restarts, prev_restarts) = {
            let node = self.nodes.entry(name.clone()).or_default();
            node.total_restarts += 1;
            let count = node.record_restart(now, window);
            (count, node.total_restarts, node.restarts)
        };

        // ── Crash-loop guard ────────────────────────────────────────────
        // Three independent reasons to stop: auto-restart disabled, too many
        // restarts inside the sliding window (fast loop), or too many over
        // the whole lifetime (slow loop that evades the window).
        let over_window = count_in_window > self.lifecycle.max_restarts;
        let over_lifetime = total_restarts > ABSOLUTE_RESTART_CAP;
        if !self.lifecycle.auto_restart || over_window || over_lifetime {
            // SAFE-STATE: do not silently abandon a clinical-box component.
            // Latch a degraded status and raise a loud, externally-visible
            // alarm (re-emitted periodically by the health check).
            tracing::error!(
                target: "alarm",
                process = %name,
                restarts_in_window = count_in_window,
                lifetime_restarts = total_restarts,
                max_restarts = self.lifecycle.max_restarts,
                lifetime_cap = ABSOLUTE_RESTART_CAP,
                auto_restart = self.lifecycle.auto_restart,
                "DEGRADED safe-state: giving up restarts — operator intervention required \
                 (`mana-ctl restart {}` to recover)",
                name
            );
            self.blackbox_event(
                "degraded",
                &name,
                serde_json::json!({
                    "restarts_in_window": count_in_window,
                    "lifetime_restarts": total_restarts,
                    "max_restarts": self.lifecycle.max_restarts,
                    "lifetime_cap": ABSOLUTE_RESTART_CAP,
                    "auto_restart": self.lifecycle.auto_restart,
                    "reason": if !self.lifecycle.auto_restart {
                        "auto_restart_disabled"
                    } else if over_lifetime {
                        "lifetime_budget_exhausted"
                    } else {
                        "window_budget_exhausted"
                    },
                }),
            );
            if let Some(node) = self.nodes.get_mut(&name) {
                node.status = Status::GaveUp;
                node.handle = None;
                node.pending = None;
                node.restart_history.clear();
                node.degraded_ticks = 0;
            }
            return;
        }

        let backoff = Duration::from_secs(1u64 << prev_restarts.min(BACKOFF_MAX_SHIFT));
        let attempt = prev_restarts + 1;

        // After a couple of failures, nudge the operator about leftover
        // iceoryx2 shared-memory state (throttled).
        if prev_restarts >= 2 && now.duration_since(self.last_cleanup_hint) >= CLEANUP_HINT_INTERVAL {
            self.last_cleanup_hint = now;
            tracing::error!(
                "{} has failed {} times. If the error involves iceoryx2\n\
                 (e.g. ExceedsMaxSupportedPublishers, ServiceInCorruptedState),\n\
                 clean up leftover shared-memory state:\n\
                 \n  rm -rf /tmp/iceoryx2\n",
                name, attempt
            );
        }

        tracing::warn!(
            process = %name,
            attempt,
            backoff_secs = backoff.as_secs(),
            "scheduling restart"
        );
        if let Some(node) = self.nodes.get_mut(&name) {
            node.status = Status::Restarting;
            node.pending = Some(Pending { at: now + backoff, attempt });
        }
    }

    /// Launch any scheduled restarts whose backoff has elapsed. Called once
    /// per health tick. Nodes the operator stopped/paused since scheduling
    /// are silently dropped.
    pub(super) async fn drain_pending_restarts(&mut self) {
        let now = Instant::now();
        let due: Vec<String> = self
            .nodes
            .iter()
            .filter(|(_, n)| n.status == Status::Restarting)
            .filter(|(_, n)| n.pending.is_some_and(|p| p.at <= now))
            .map(|(name, _)| name.clone())
            .collect();

        for name in due {
            let attempt = match self.nodes.get_mut(&name) {
                Some(n) if n.status == Status::Restarting => n.pending.take().map(|p| p.attempt),
                _ => None,
            };
            let Some(attempt) = attempt else { continue };

            let spec = self.pipeline.processes.iter().find(|p| p.name == name).cloned();
            let Some(spec) = spec else {
                tracing::warn!(process = %name, "scheduled restart has no spec — dropping");
                continue;
            };
            if let Err(e) = self.launch_with_restarts(&spec, attempt).await {
                tracing::error!(process = %name, error = %e, "scheduled restart failed — re-scheduling");
                // Re-funnel through the guard so repeated launch failures
                // eventually trip the budget instead of looping silently.
                self.schedule_restart(spec);
            }
        }
    }

    /// Detect children that have exited (cleanly, or with a wait error) and
    /// route them into the restart policy. Triggered both by SIGCHLD (fast)
    /// and by the health tick (fallback), so a process can never die and be
    /// silently dropped without being restarted.
    pub(super) async fn reap_and_restart_exited(&mut self) {
        let exited: Vec<String> = self
            .nodes
            .iter_mut()
            .filter_map(|(name, node)| {
                let handle = node.handle.as_mut()?;
                match handle.child.try_wait() {
                    Ok(Some(status)) => {
                        tracing::warn!(process = %name, ?status, "process exited");
                        Some(name.clone())
                    }
                    Ok(None) => None,
                    Err(e) => {
                        tracing::error!(process = %name, error = %e, "failed to check process, treating as exited");
                        Some(name.clone())
                    }
                }
            })
            .collect();

        for name in exited {
            // Drop the dead handle.
            let was_stopped = match self.nodes.get_mut(&name) {
                Some(node) => {
                    node.handle = None;
                    node.status == Status::Stopped
                }
                None => continue,
            };

            // An explicitly stopped node must not be auto-restarted.
            if was_stopped {
                tracing::info!(process = %name, "node stopped — not auto-restarting");
                if let Some(node) = self.nodes.get_mut(&name) {
                    node.clear_health_counters();
                }
                continue;
            }

            match self.pipeline.processes.iter().find(|p| p.name == name).cloned() {
                Some(spec) => self.schedule_restart(spec),
                None => tracing::warn!(process = %name, "exited node has no spec — cannot restart"),
            }
        }
    }
}

// mana-launch/src/supervisor/watchdog.rs — graduated health check
//
// Per tick this: (1) launches any due scheduled restarts, (2) reaps orphans,
// (3) escalates per-component health from the pulse stream, (4) terminates
// isolated/dead nodes and hands them to the restart policy, (5) re-emits
// alarms for degraded/paused nodes, and (6) reaps children that exited on
// their own. All the *decisions* live in `health`; all the *restart
// bookkeeping* lives in `restart`. This file is the glue.

use std::time::Duration;

use super::health::{classify_not_ready, is_dead, NotReady};
use super::{ProcessSpec, Status, Supervisor, DEGRADED_ALARM_EVERY, PAUSED_LOG_EVERY};

impl Supervisor {
    pub(super) async fn health_check(&mut self) {
        // Launch restarts whose backoff has elapsed (non-blocking: the wait
        // happened as wall-clock time between ticks, not as a sleep here).
        self.drain_pending_restarts().await;

        // Reap any orphaned grandchildren before checking known children.
        crate::process::reap_orphans();

        // ── Graduated watchdog ────────────────────────────────
        //
        //   Healthy  ← pulse fresh AND ready=true
        //   Warning  ← alive, ready=false for warning_threshold checks
        //   Unhealthy← alive, ready=false for unhealthy_threshold checks
        //   Isolated ← alive, ready=false for isolated_threshold checks → SIGTERM
        //   Dead     ← no pulse for dead_threshold checks → SIGKILL + restart
        //
        // Thresholds are multiplied by heartbeat_timeout_secs to get the
        // wall-clock time before escalation. For pipelines with long tick
        // durations, raise timeout/thresholds so normal operation doesn't
        // trigger false escalations.
        let mut pulse_dead: Vec<ProcessSpec> = Vec::new();
        let mut pulse_isolated: Vec<ProcessSpec> = Vec::new();
        // Watchdog transitions to record in the blackbox, collected here to
        // avoid borrowing `self.blackbox` while iterating other fields.
        let mut bb_events: Vec<(&'static str, String, serde_json::Value)> = Vec::new();

        // Snapshot the lifecycle config so the escalation loop borrows only
        // `self.nodes` mutably (no entangled borrow of `self.lifecycle`).
        let cfg = self.lifecycle.clone();
        let timeout = Duration::from_secs(cfg.heartbeat_timeout_secs as u64);
        let timeout_secs = cfg.heartbeat_timeout_secs;

        if let Some(ref pulse) = self.pulse {
            for spec in &self.pipeline.processes {
                let Some(node) = self.nodes.get_mut(&spec.name) else { continue };
                match node.status {
                    // Excluded from supervision entirely.
                    Status::Paused | Status::Stopped | Status::GaveUp => continue,
                    // Not currently running — no pulse expected; reset streaks.
                    Status::Idle | Status::Restarting => {
                        node.clear_health_counters();
                        continue;
                    }
                    Status::Running => {}
                }
                if node.handle.is_none() {
                    node.clear_health_counters();
                    continue;
                }

                if pulse.is_alive(&spec.source_id, timeout) {
                    // Component is alive — check readiness.
                    node.stale_count = 0;
                    if pulse.is_ready(&spec.source_id) {
                        node.not_ready_count = 0;
                        continue;
                    }
                    // Alive but NOT ready — escalate gradually.
                    node.not_ready_count += 1;
                    let count = node.not_ready_count;
                    match classify_not_ready(count, &cfg) {
                        NotReady::Isolated => {
                            tracing::error!(
                                process = %spec.name,
                                source_id = %spec.source_id,
                                not_ready_count = count,
                                "component ISOLATED — sending SIGTERM for graceful shutdown"
                            );
                            node.not_ready_count = 0;
                            bb_events.push((
                                "isolated",
                                spec.name.clone(),
                                serde_json::json!({ "source_id": spec.source_id, "not_ready_count": count }),
                            ));
                            pulse_isolated.push(spec.clone());
                        }
                        NotReady::Unhealthy => {
                            tracing::error!(
                                process = %spec.name,
                                source_id = %spec.source_id,
                                not_ready_count = count,
                                "component UNHEALTHY — alive but not ready for {}s; operator should investigate",
                                count * timeout_secs
                            );
                            bb_events.push((
                                "unhealthy",
                                spec.name.clone(),
                                serde_json::json!({ "source_id": spec.source_id, "not_ready_count": count }),
                            ));
                        }
                        NotReady::Warning => {
                            tracing::warn!(
                                process = %spec.name,
                                source_id = %spec.source_id,
                                not_ready_count = count,
                                "component WARNING — alive but not ready for {}s",
                                count * timeout_secs
                            );
                            bb_events.push((
                                "warning",
                                spec.name.clone(),
                                serde_json::json!({ "source_id": spec.source_id, "not_ready_count": count }),
                            ));
                        }
                        NotReady::Below => {}
                    }
                } else {
                    // No pulse at all — stale → dead path.
                    node.not_ready_count = 0;
                    node.stale_count += 1;
                    let current_count = node.stale_count;
                    if is_dead(current_count, &cfg) {
                        tracing::error!(
                            process = %spec.name,
                            source_id = %spec.source_id,
                            stale_count = current_count,
                            "component DEAD — no pulse for {}s, restarting\n\
                             If restarts loop, the process may be deadlocked inside iceoryx2.\n\
                             Clean up shared-memory state before re-launching:\n\
                             \n  rm -rf /tmp/iceoryx2 /dev/shm/iox2_*\n",
                            current_count * timeout_secs
                        );
                        node.stale_count = 0;
                        bb_events.push((
                            "dead",
                            spec.name.clone(),
                            serde_json::json!({ "source_id": spec.source_id, "stale_count": current_count }),
                        ));
                        pulse_dead.push(spec.clone());
                    } else {
                        tracing::warn!(
                            process = %spec.name,
                            source_id = %spec.source_id,
                            stale_count = current_count,
                            "heartbeat stale — no pulse for {}s",
                            timeout_secs
                        );
                    }
                }
            }
        }

        // Flush collected watchdog transitions to the blackbox.
        for (event, process, detail) in bb_events {
            self.blackbox_event(event, &process, detail);
        }

        // ── Paused / degraded visibility ────────────────────────
        // Re-emit throttled lines so operators keep seeing paused and
        // degraded (gave-up) nodes in the supervisor's output.
        for spec in &self.pipeline.processes {
            let Some(node) = self.nodes.get_mut(&spec.name) else { continue };
            match node.status {
                Status::Paused => {
                    node.paused_ticks += 1;
                    if node.paused_ticks == 1 || node.paused_ticks.is_multiple_of(PAUSED_LOG_EVERY) {
                        tracing::info!(
                            process = %spec.name,
                            source_id = %spec.source_id,
                            paused_ticks = node.paused_ticks,
                            "node is PAUSED (SIGSTOP) — excluded from health checks; \
                             use `mana-ctl resume {}` to resume",
                            spec.name
                        );
                    }
                }
                Status::GaveUp => {
                    node.degraded_ticks += 1;
                    if node.degraded_ticks == 1 || node.degraded_ticks.is_multiple_of(DEGRADED_ALARM_EVERY) {
                        tracing::error!(
                            target: "alarm",
                            process = %spec.name,
                            source_id = %spec.source_id,
                            degraded_ticks = node.degraded_ticks,
                            "node DEGRADED (safe-state) — restarts exhausted; \
                             recover with `mana-ctl restart {}`",
                            spec.name
                        );
                    }
                }
                _ => {
                    node.paused_ticks = 0;
                    node.degraded_ticks = 0;
                }
            }
        }

        // ── Isolated nodes: graceful SIGTERM, then hand to the restart policy.
        let grace = Duration::from_secs(cfg.graceful_timeout_secs as u64);
        for spec in pulse_isolated {
            if let Some(mut handle) = self.nodes.get_mut(&spec.name).and_then(|n| n.handle.take()) {
                handle.terminate(grace).await;
                self.schedule_restart(spec);
            }
        }

        // ── Dead nodes: hard SIGKILL, then hand to the restart policy.
        for spec in pulse_dead {
            if let Some(mut handle) = self.nodes.get_mut(&spec.name).and_then(|n| n.handle.take()) {
                handle.kill().await;
                self.schedule_restart(spec);
            }
        }

        // Catch children that exited on their own (the fallback for any death
        // not driven by the pulse watchdog or a SIGCHLD that we missed).
        self.reap_and_restart_exited().await;
    }
}

// mana-launch/src/supervisor/control.rs — mana-ctl command handling

use mana_types::ctl::{CtlCommandV1, CtlReplyV1};

use crate::process;

use super::{Status, Supervisor, KILL_REAP_TIMEOUT};

impl Supervisor {
    /// Process a control-plane command from mana-ctl.
    pub(super) async fn handle_ctl_command(
        &mut self,
        request_id: u64,
        target: &str,
        command: u8,
        reply_tx: tokio::sync::oneshot::Sender<CtlReplyV1>,
    ) {
        // Unknown command tag — reject explicitly.
        if command != CtlCommandV1::RESTART
            && command != CtlCommandV1::STOP
            && command != CtlCommandV1::SHUTDOWN
            && command != CtlCommandV1::PAUSE
            && command != CtlCommandV1::RESUME
            && command != CtlCommandV1::RECONFIGURE
        {
            tracing::warn!(command, request_id, "ctl: unknown command tag");
            let _ = reply_tx.send(CtlReplyV1::error(request_id));
            return;
        }

        if command == CtlCommandV1::SHUTDOWN {
            tracing::info!("ctl: shutdown command received — stopping all children and exiting");
            let _ = reply_tx.send(CtlReplyV1::ack(request_id));
            self.shutdown_requested = true;
            return;
        }

        if command == CtlCommandV1::STOP {
            tracing::info!(process = %target, request_id, "ctl: stop command received");
            // Operator intent overrides any pending auto-restart.
            let handle = self.nodes.get_mut(target).and_then(|node| {
                node.status = Status::Stopped;
                node.pending = None;
                node.restart_history.clear();
                node.clear_health_counters();
                node.handle.take()
            });
            if let Some(mut handle) = handle {
                handle.terminate(KILL_REAP_TIMEOUT).await;
                tracing::info!(process = %target, "ctl: stopped");
            }
            let _ = reply_tx.send(CtlReplyV1::ack(request_id));
        } else if command == CtlCommandV1::PAUSE {
            tracing::info!(process = %target, request_id, "ctl: pause command received");
            match self.nodes.get_mut(target) {
                Some(node) if node.handle.is_some() => {
                    node.status = Status::Paused;
                    let h = node.handle.as_ref().expect("checked is_some");
                    process::signal_process_group_safe(h.pgid, h.pid, libc::SIGSTOP);
                    tracing::info!(process = %target, "ctl: paused");
                    let _ = reply_tx.send(CtlReplyV1::ack(request_id));
                }
                _ => {
                    tracing::warn!(process = %target, "ctl: pause — unknown or not-running node");
                    let _ = reply_tx.send(CtlReplyV1::unknown_node(request_id));
                }
            }
        } else if command == CtlCommandV1::RESUME {
            tracing::info!(process = %target, request_id, "ctl: resume command received");
            match self.nodes.get_mut(target) {
                Some(node) if node.handle.is_some() => {
                    node.status = Status::Running;
                    node.paused_ticks = 0;
                    let h = node.handle.as_ref().expect("checked is_some");
                    process::signal_process_group_safe(h.pgid, h.pid, libc::SIGCONT);
                    tracing::info!(process = %target, "ctl: resumed");
                    let _ = reply_tx.send(CtlReplyV1::ack(request_id));
                }
                _ => {
                    tracing::warn!(process = %target, "ctl: resume — unknown or not-running node");
                    let _ = reply_tx.send(CtlReplyV1::unknown_node(request_id));
                }
            }
        } else if command == CtlCommandV1::RECONFIGURE {
            tracing::info!(process = %target, request_id, "ctl: reconfigure — sending SIGUSR1");
            match self.nodes.get(target) {
                Some(node) if node.handle.is_some() => {
                    let h = node.handle.as_ref().expect("checked is_some");
                    process::signal_process_group_safe(h.pgid, h.pid, libc::SIGUSR1);
                    tracing::info!(process = %target, "ctl: SIGUSR1 sent for hot-reconfigure");
                    let _ = reply_tx.send(CtlReplyV1::ack(request_id));
                }
                _ => {
                    tracing::warn!(process = %target, "ctl: reconfigure — unknown or not-running node");
                    let _ = reply_tx.send(CtlReplyV1::unknown_node(request_id));
                }
            }
        } else if command == CtlCommandV1::RESTART {
            tracing::info!(process = %target, request_id, "ctl: restart command received");

            // Match by node name or pulse source_id.
            let spec_opt = self.pipeline.processes.iter()
                .find(|p| p.name == target || p.source_id == target)
                .cloned();

            match spec_opt {
                Some(spec) => {
                    // Operator-initiated restart resets the crash-loop guard
                    // and recovers a degraded (GaveUp) node — a clean slate.
                    let handle = self.nodes.get_mut(&spec.name).and_then(|node| {
                        node.reset_restart_bookkeeping();
                        node.clear_health_counters();
                        node.status = Status::Idle;
                        node.handle.take()
                    });
                    if let Some(mut handle) = handle {
                        handle.kill().await;
                    }
                    match self.launch_with_restarts(&spec, 0).await {
                        Ok(()) => {
                            tracing::info!(process = %target, "ctl: restarted");
                            let _ = reply_tx.send(CtlReplyV1::ack(request_id));
                        }
                        Err(e) => {
                            tracing::error!(process = %target, error = %e, "ctl: restart failed");
                            let _ = reply_tx.send(CtlReplyV1::error(request_id));
                        }
                    }
                }
                None => {
                    tracing::warn!(process = %target, "ctl: unknown node");
                    let _ = reply_tx.send(CtlReplyV1::unknown_node(request_id));
                }
            }
        }
    }
}

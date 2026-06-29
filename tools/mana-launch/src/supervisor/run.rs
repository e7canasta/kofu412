// mana-launch/src/supervisor/run.rs — async run loop, child launch, quick reap

use anyhow::Result;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::signal;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::oneshot;

use mana_types::ctl::CtlReplyV1;

use crate::process;

use super::{shutdown_signal, ChildHandle, CtlListener, ProcessSpec, Status, Supervisor, HEALTH_TICK};

/// Stream a child's stdout/stderr line-by-line into the tracing log.
///
/// On the first line received it fires `ready_tx` (readiness signal — proof
/// the child got far enough to write output). iceoryx2's harmless two-line
/// "no config file" warning is suppressed to keep operator logs clean.
fn spawn_line_logger<R>(reader: R, name: String, is_stderr: bool, ready_tx: Option<oneshot::Sender<()>>)
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut ready_tx = ready_tx;
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        let mut skip_next = false;
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(tx) = ready_tx.take() {
                let _ = tx.send(());
            }
            // iceoryx2 prints a two-line warning on first Config::global_config():
            //   0 [W] "Config::global_config()"
            //   | No config file was loaded...
            // Suppress both lines — harmless noise, confuses operators.
            if line.contains("Config::global_config") {
                skip_next = true;
                continue;
            }
            if skip_next && line.contains("No config file was loaded") {
                skip_next = false;
                continue;
            }
            skip_next = false;
            if is_stderr {
                tracing::warn!(target: "child", name = %name, "[stderr] {}", line);
            } else {
                tracing::info!(target: "child", name = %name, "[stdout] {}", line);
            }
        }
    });
}

impl Supervisor {
    pub async fn run(&mut self) -> Result<()> {
        // Become a subreaper: orphaned grandchildren are reparented here,
        // not to init. Prevents zombie accumulation across crash cycles.
        process::become_subreaper()?;

        // Clone specs to avoid borrowing self.pipeline while self.launch needs &mut self.
        let specs: Vec<ProcessSpec> = self.pipeline.processes.clone();
        for spec in &specs {
            tracing::info!(process = %spec.name, order = spec.order, "launching");
            self.launch(spec).await?;
        }

        tracing::info!(
            stream = %self.pipeline.stream_id,
            processes = self.running_count(),
            "pipeline running — Ctrl-C to stop"
        );

        // Control-plane listener: subscribes to {prefix}/CtlCommand on a
        // background thread and forwards commands to this loop via a channel.
        let (ctl_tx, mut ctl_rx) = tokio::sync::mpsc::unbounded_channel::<(u64, String, u8, tokio::sync::oneshot::Sender<CtlReplyV1>)>();
        let prefix = self.bus_prefix.clone();
        let _ctl_listener = CtlListener::new(&prefix, ctl_tx)
            .map_err(|e| tracing::warn!(error = %e, "control-plane listener unavailable — mana-ctl restart/stop will not work"))
            .ok();

        // SIGCHLD-driven reaping: the signal fires when any child dies,
        // so we reap immediately instead of waiting for the next tick.
        // Signals are coalesced (standard UNIX); the timer is the fallback
        // for any zombies that slipped between signal deliveries.
        let mut sigchld = match signal(SignalKind::child()) {
            Ok(s) => {
                tracing::debug!("SIGCHLD handler installed");
                Some(s)
            }
            Err(e) => {
                tracing::warn!("SIGCHLD handler unavailable ({}), falling back to polling", e);
                None
            }
        };

        loop {
            tokio::select! {
                _ = signal::ctrl_c() => {
                    tracing::info!("SIGINT received, shutting down pipeline...");
                    self.shutdown_all().await;
                    break;
                }
                _ = shutdown_signal() => {
                    tracing::info!("SIGTERM received, shutting down pipeline...");
                    self.shutdown_all().await;
                    break;
                }
                _ = async {
                    if let Some(ref mut s) = sigchld {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    // Quick reap: detect exits and route them into the restart
                    // policy (scheduled, non-blocking). Pulse/escalation logic
                    // still runs on the health tick.
                    self.quick_reap().await;
                }
                Some((request_id, target, command, reply_tx)) = ctl_rx.recv() => {
                    self.handle_ctl_command(request_id, &target, command, reply_tx).await;
                }
                _ = tokio::time::sleep(HEALTH_TICK) => {
                    self.health_check().await;
                }
            }

            if self.shutdown_requested {
                tracing::info!("ctl shutdown — stopping all children");
                self.shutdown_all().await;
                break;
            }
        }

        // After all children stop, log completion.
        // ── DO NOT rm -rf /tmp/iceoryx2 here ──
        // Other pipelines may be running on the same host. Only --force-clean
        // (which runs before any children start) should clear stale state.
        tracing::info!("shutdown complete");

        Ok(())
    }

    /// Number of nodes with a live process handle.
    fn running_count(&self) -> usize {
        self.nodes.values().filter(|n| n.handle.is_some()).count()
    }

    async fn launch(&mut self, spec: &ProcessSpec) -> Result<()> {
        self.launch_with_restarts(spec, 0).await
    }

    pub(super) async fn launch_with_restarts(&mut self, spec: &ProcessSpec, restarts: u32) -> Result<()> {
        if spec.binary.contains('/') && !std::path::Path::new(&spec.binary).exists() {
            anyhow::bail!("binary not found: '{}' (name={})", spec.binary, spec.name);
        }

        let pdeathsig_required = self.lifecycle.pdeathsig_required;
        let mut child = process::spawn_in_process_group(&spec.binary, &spec.args, pdeathsig_required)?;
        let pgid = process::child_pgid(&child);
        let pid = child.id().unwrap_or(0);

        let name = spec.name.clone();
        let ready_timeout = Duration::from_secs(self.lifecycle.ready_timeout_secs as u64);

        let (ready_tx, ready_rx) = oneshot::channel::<()>();

        if let Some(stdout) = child.stdout.take() {
            spawn_line_logger(stdout, name.clone(), false, Some(ready_tx));
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_line_logger(stderr, name.clone(), true, None);
        }

        {
            let node = self.nodes.entry(name.clone()).or_default();
            node.handle = Some(ChildHandle { child, pgid, pid });
            node.status = Status::Running;
            node.restarts = restarts;
            node.clear_health_counters();
        }

        self.blackbox_event(
            if restarts == 0 { "spawn" } else { "restart" },
            &spec.name,
            serde_json::json!({ "pid": pid, "binary": spec.binary, "restarts": restarts }),
        );

        // Wait for child readiness (first stdout line) or timeout.
        // A child that writes nothing to stdout within the timeout
        // is still considered launched — the health check catches it.
        match tokio::time::timeout(ready_timeout, ready_rx).await {
            Ok(_) => tracing::debug!(process = %spec.name, "ready signal received"),
            Err(_) => tracing::debug!(process = %spec.name, "no stdout within {}s, assuming alive", self.lifecycle.ready_timeout_secs),
        }

        Ok(())
    }

    /// SIGCHLD-triggered quick reap: reap orphaned grandchildren and route
    /// any exited supervised children into the restart policy. The richer
    /// pulse-based escalation runs on the health tick.
    async fn quick_reap(&mut self) {
        process::reap_orphans();
        self.reap_and_restart_exited().await;
    }
}

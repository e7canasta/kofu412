// mana-launch/src/supervisor/shutdown.rs — ordered teardown of all children

use std::time::Duration;

use crate::process;

use super::{ChildHandle, Status, Supervisor};

impl Supervisor {
    pub(super) async fn shutdown_all(&mut self) {
        // Drain every live process handle out of the node table.
        let mut ordered: Vec<(String, ChildHandle)> = Vec::new();
        for (name, node) in self.nodes.iter_mut() {
            if let Some(handle) = node.handle.take() {
                node.status = Status::Stopped;
                ordered.push((name.clone(), handle));
            }
        }

        self.blackbox_event(
            "shutdown",
            "supervisor",
            serde_json::json!({ "children": ordered.len() }),
        );
        let global_grace = Duration::from_secs(self.lifecycle.graceful_timeout_secs as u64);

        // Shut down in reverse launch order (consumers before producers).
        let mut ordered: Vec<(String, ChildHandle, u32)> = ordered
            .into_iter()
            .map(|(name, handle)| {
                let order = self
                    .pipeline
                    .processes
                    .iter()
                    .find(|p| p.name == name)
                    .map(|p| p.order)
                    .unwrap_or_else(|| {
                        tracing::warn!(process = %name, "no order in pipeline spec, shutting down first");
                        u32::MAX
                    });
                (name, handle, order)
            })
            .collect();
        ordered.sort_by_key(|(_, _, order)| std::cmp::Reverse(*order));

        let count = ordered.len().max(1) as u32;
        let per_node = (global_grace / count).max(Duration::from_secs(1));

        for (name, mut handle, order) in ordered {
            tracing::info!(process = %name, order, "sending SIGTERM");
            process::signal_process_group_safe(handle.pgid, handle.pid, libc::SIGTERM);

            let wait = tokio::time::timeout(per_node, handle.child.wait());
            match wait.await {
                Ok(Ok(status)) => tracing::info!(process = %name, ?status, "stopped"),
                Ok(Err(e)) => tracing::error!(process = %name, error = %e, "failed to stop"),
                Err(_) => {
                    tracing::warn!(process = %name, "timeout, force killing");
                    process::signal_process_group_safe(handle.pgid, handle.pid, libc::SIGKILL);
                    // Wait for the kill to take effect, with a timeout.
                    // A process stuck in D-state (uninterruptible sleep —
                    // faulty driver, NFS hang) will never exit and would
                    // block shutdown forever without this timeout.
                    let kill_wait = tokio::time::timeout(Duration::from_secs(5), handle.child.wait());
                    match kill_wait.await {
                        Ok(Ok(status)) => tracing::info!(process = %name, ?status, "killed"),
                        Ok(Err(e)) => tracing::error!(process = %name, error = %e, "failed to reap after SIGKILL"),
                        Err(_) => {
                            tracing::error!(
                                process = %name,
                                "still alive 5s after SIGKILL — likely stuck in D-state (uninterruptible I/O), abandoning"
                            );
                        }
                    }
                }
            }
        }

        tracing::info!("all processes stopped");

        if let Some(ref dir) = self.pipeline.temp_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

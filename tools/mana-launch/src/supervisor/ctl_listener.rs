// mana-launch/src/supervisor/ctl_listener.rs — control-plane subscriber

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use iceoryx2::prelude::*;
use mana_bus::{SchemaVersioned, SliceSubscriber};
use mana_types::ctl::{CtlCommandV1, CtlReplyV1};

use super::POLL_INTERVAL;

/// Background listener for control-plane commands.
///
/// Subscribes to `{prefix}/CtlCommand` on its own thread and forwards
/// commands to the supervisor loop via an unbounded mpsc channel.
/// Reply publishing is handled by the supervisor loop (via oneshot)
/// and the CtlListener publishes the result on `{prefix}/CtlReply`.
pub(super) struct CtlListener {
    _stop: Arc<AtomicBool>,
}

impl CtlListener {
    pub(super) fn new(
        service_prefix: &str,
        ctl_tx: tokio::sync::mpsc::UnboundedSender<(
            u64,
            String,
            u8,
            tokio::sync::oneshot::Sender<CtlReplyV1>,
        )>,
    ) -> anyhow::Result<Self> {
        let cmd_service = format!("{service_prefix}/CtlCommand");
        let rpy_service = format!("{service_prefix}/CtlReply");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = stop.clone();

        std::thread::Builder::new()
            .name("ctl-listener".into())
            .spawn(move || {
                let node = mana_bus::current_node();

                let sub = match SliceSubscriber::for_type::<CtlCommandV1>(node, &cmd_service) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(error = %e, service = %cmd_service, "ctl listener: failed to create command subscriber");
                        return;
                    }
                };

                // Open reply publisher (reused for all replies)
                let rpy_name = match ServiceName::new(&rpy_service) {
                    Ok(n) => n,
                    Err(e) => {
                        tracing::warn!(error = %e, "ctl listener: invalid reply service name");
                        return;
                    }
                };

                let rpy_svc = match node
                    .service_builder(&rpy_name)
                    .publish_subscribe::<[u8]>()
                    .payload_alignment(
                        Alignment::new(std::mem::align_of::<CtlReplyV1>())
                            .expect("align_of::<CtlReplyV1>() is a power of two"),
                    )
                    .open_or_create()
                {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(error = %e, "ctl listener: failed to create reply service");
                        return;
                    }
                };

                let reply_pub = match rpy_svc.publisher_builder().create() {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!(error = %e, "ctl listener: failed to create reply publisher");
                        return;
                    }
                };

                tracing::info!("ctl listener: ready");

                while !stop_clone.load(Ordering::Acquire) {
                    match sub.receive() {
                        Ok(Some(sample)) => {
                            let cmd = match bytemuck::try_from_bytes::<CtlCommandV1>(sample.payload()) {
                                Ok(c) => c,
                                Err(e) => {
                                    tracing::warn!(error = %e, "ctl listener: malformed CtlCommand payload");
                                    continue;
                                }
                            };
                            if cmd.schema_version() != CtlCommandV1::CURRENT_SCHEMA_VERSION {
                                tracing::warn!(
                                    schema_version = cmd.schema_version(),
                                    request_id = cmd.request_id,
                                    "ctl listener: unsupported schema version"
                                );
                                let reply = CtlReplyV1::error(cmd.request_id);
                                let bytes = bytemuck::bytes_of(&reply);
                                if let Ok(mut sample) = reply_pub.loan_slice(bytes.len()) {
                                    sample.payload_mut().copy_from_slice(bytes);
                                    let _ = sample.send();
                                }
                                continue;
                            }
                            let target = cmd.target_name_str().to_string();
                            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();

                            if ctl_tx.send((cmd.request_id, target, cmd.command, reply_tx)).is_err() {
                                tracing::warn!("ctl listener: supervisor channel closed");
                                break;
                            }

                            // Wait for supervisor to process the command
                            match reply_rx.blocking_recv() {
                                Ok(reply) => {
                                    let bytes = bytemuck::bytes_of(&reply);
                                    if let Ok(mut sample) = reply_pub.loan_slice(bytes.len()) {
                                        sample.payload_mut().copy_from_slice(bytes);
                                        let _ = sample.send();
                                    }
                                }
                                Err(_) => {
                                    tracing::warn!("ctl listener: supervisor dropped reply sender");
                                }
                            }
                        }
                        Ok(None) => {
                            std::thread::sleep(POLL_INTERVAL);
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "ctl listener: receive error, stopping");
                            break;
                        }
                    }
                }
            })?;

        Ok(Self { _stop: stop })
    }
}

impl Drop for CtlListener {
    fn drop(&mut self) {
        // Signal-only teardown (no join): the worker may be parked in
        // `reply_rx.blocking_recv()` awaiting a supervisor reply that will
        // never come once the loop has exited, so joining here could hang.
        // The thread exits on its own once `receive()` next returns and it
        // observes `stop` (≤ POLL_INTERVAL after the next idle poll).
        self._stop.store(true, Ordering::Release);
    }
}

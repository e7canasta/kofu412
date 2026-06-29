// mana-launch/src/supervisor/pulse_monitor.rs — heartbeat subscriber

use anyhow::Result;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mana_bus::SliceSubscriber;
use mana_types::pulse::PulseSnapshotV1;
use mana_utils::source_id_to_str;

use super::POLL_INTERVAL;

/// Lock a mutex, recovering its data if a previous holder panicked.
///
/// A poisoned heartbeat map is far better read-through than treated as "no
/// data" (which would falsely declare every node dead). The contents are a
/// plain `HashMap`; a panic cannot leave it structurally inconsistent.
fn lock_recover<'a, T>(m: &'a Mutex<T>, what: &str) -> MutexGuard<'a, T> {
    m.lock().unwrap_or_else(|poisoned| {
        tracing::debug!(map = what, "pulse monitor: mutex was poisoned, recovering inner data");
        poisoned.into_inner()
    })
}

/// Subscribes to {prefix}/Pulse on a background thread.
/// Tracks the last wall-clock instant each source_id posted a snapshot
/// AND the latest readiness flag (alive vs producing-fresh-data).
///
/// # iceoryx2 open / open_or_create convention
///
/// Publishers always use `open_or_create()` — they are the authority, creating
/// the service if it doesn't exist.
///
/// Subscribers have two patterns:
///   - **Pipeline components** (mana-track, mana-scene-*, mana-bag record):
///     use `open_or_create()` so they can start before their publishers and
///     wait for data. The supervisor handles ordering; `open()` would cause
///     spurious startup failures during ordered boots.
///   - **Diagnostic-only tools** (mana-node, mana-topic, mana-ctl):
///     use `open()` — they should fail fast when the service doesn't exist
///     because "nothing to observe" is the correct user-facing error, not a
///     silent hang. `mana_pulse::collect_snapshots()` uses `open()` for this
///     reason.
///
/// PulseMonitor is special: it starts BEFORE children, so it uses
/// `open_or_create()` to create the `/Pulse` service early. Children's
/// pulse publishers also use `open_or_create()` and reuse the same
/// service. Both patterns are intentional and consistent.
pub(super) struct PulseMonitor {
    /// source_id → last-seen instant
    last_seen: Arc<Mutex<HashMap<String, Instant>>>,
    /// source_id → last readiness flag (true = producing fresh data)
    ///
    /// Grows with each new source_id but is bounded in practice by the
    /// deployment size (O(10) nodes). No explicit pruning — source_ids
    /// are stable for the lifetime of a supervised pipeline.
    last_ready: Arc<Mutex<HashMap<String, bool>>>,
    stop: Arc<AtomicBool>,
    /// Join handle for the worker thread — joined on `Drop` for a clean,
    /// deterministic teardown (the worker checks `stop` every poll).
    worker: Option<std::thread::JoinHandle<()>>,
}

impl PulseMonitor {
    pub(super) fn new(service_prefix: &str) -> Result<Self> {
        let last_seen = Arc::new(Mutex::new(HashMap::new()));
        let last_ready = Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let pulse_service = format!("{service_prefix}/Pulse");
        let last_seen_clone = last_seen.clone();
        let last_ready_clone = last_ready.clone();
        let stop_clone = stop.clone();

        let worker = std::thread::Builder::new()
            .name("pulse-monitor".into())
            .spawn(move || {
                let node = mana_bus::current_node();

                let sub = match SliceSubscriber::for_type::<PulseSnapshotV1>(node, &pulse_service) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(error = %e, service = %pulse_service, "pulse monitor: failed to subscribe");
                        return;
                    }
                };

                tracing::info!(service = %pulse_service, "pulse monitor: subscribed");

                while !stop_clone.load(Ordering::Acquire) {
                    match sub.receive_checked::<PulseSnapshotV1>() {
                        Ok(Some(validated)) => {
                            let snap = *validated.typed();
                            let sid = source_id_to_str(&snap.source_id).to_string();
                            let now = Instant::now();
                            let ready = snap.ready_state().is_ready();
                            lock_recover(&last_seen_clone, "last_seen").insert(sid.clone(), now);
                            lock_recover(&last_ready_clone, "last_ready").insert(sid, ready);
                        }
                        Ok(None) => {
                            std::thread::sleep(POLL_INTERVAL);
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "pulse monitor: receive error, stopping");
                            break;
                        }
                    }
                }
            })?;

        Ok(Self { last_seen, last_ready, stop, worker: Some(worker) })
    }

    /// Check whether a source_id has published within the given timeout.
    /// Returns true if the source was seen recently.
    pub(super) fn is_alive(&self, source_id: &str, timeout: Duration) -> bool {
        lock_recover(&self.last_seen, "last_seen")
            .get(source_id)
            .map(|instant| instant.elapsed() < timeout)
            .unwrap_or(false)
    }

    /// Check whether a source_id last reported ready (producing fresh data).
    /// Returns true if the source has published and its `ready` flag was set.
    pub(super) fn is_ready(&self, source_id: &str) -> bool {
        lock_recover(&self.last_ready, "last_ready")
            .get(source_id)
            .copied()
            .unwrap_or(false)
    }
}

impl Drop for PulseMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // The worker checks `stop` every POLL_INTERVAL and has no blocking
        // dependency on the supervisor, so this join is bounded (~200ms).
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

// mana-pulse/src/lifecycle.rs — Process lifecycle: init, shutdown, reconfigure.
//
// `init()` wires up the global registry and spawns the publisher + watchdog
// threads; `PulseHandle` owns those threads and flushes a final snapshot on
// drop. The shutdown / reconfigure / watchdog functions are the public face of
// the control signals implemented in `publisher`.

use std::sync::Mutex;
use std::thread::JoinHandle;

use crate::publisher;
use crate::registry::{Registry, REGISTRY};

/// Lifecycle handle returned by [`init()`].
///
/// Owns the background publisher and watchdog threads. When dropped,
/// signals the publisher to stop, then joins both threads to flush
/// the final snapshot before the process exits.
///
/// Store this handle in `main()` for the lifetime of the process:
///
/// ```no_run
/// let _pulse = mana_pulse::init("my-node", "mana/Pulse");
/// ```
///
/// Dropping the handle prematurely stops pulse publication.
#[must_use = "PulseHandle stops the publisher on drop — store it in main()"]
pub struct PulseHandle {
    publisher_thread: Option<JoinHandle<()>>,
    watchdog_thread: Option<JoinHandle<()>>,
}

impl Drop for PulseHandle {
    fn drop(&mut self) {
        publisher::request_shutdown();
        // Join publisher to flush the final snapshot (max 1s wait).
        if let Some(h) = self.publisher_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.watchdog_thread.take() {
            let _ = h.join();
        }
    }
}

/// Initialize the observability subsystem.
///
/// Must be called once at process startup, before any `counter()` or
/// `histogram()` calls. Spawns a background thread that publishes
/// `PulseSnapshotV1` on `/Pulse` every second.
///
/// Returns a [`PulseHandle`] — store it in `main()` (it stops the
/// publisher thread when dropped).
///
/// Panics if called more than once (the publisher thread is spawned exactly once).
pub fn init(source_id: &str, pulse_service: &str) -> PulseHandle {
    // Self-heal before opening any service: reclaim resources of nodes that died
    // ungracefully in a previous incarnation of this component (crash / SIGKILL /
    // watchdog abort), which would otherwise resurface as ServiceInCorruptedState
    // when the pulse publisher opens its service below. Only confirmed-dead nodes
    // are reaped — never a live peer's — so this is safe alongside other
    // pipelines. Lives here (the component-startup seam) rather than in
    // mana_bus::current_node, so read-only diagnostic tools — which never call
    // init() — don't mutate bus state as a side effect of connecting.
    let report = mana_bus::cleanup_dead_nodes();
    if report.cleaned > 0 || report.failed > 0 {
        tracing::info!(
            source_id,
            cleaned = report.cleaned,
            failed = report.failed,
            "reclaimed stale iceoryx2 resources from dead nodes at startup"
        );
    }

    // Store at most 31 bytes so byte 31 is always `\0` — the source_id field is
    // guaranteed NUL-terminated (uapi convention; a reader doing strlen never
    // runs off the 32-byte field).
    let mut sid = [0u8; 32];
    let len = source_id.len().min(31);
    sid[..len].copy_from_slice(&source_id.as_bytes()[..len]);
    if source_id.len() > 31 {
        tracing::warn!(%source_id, "pulse source_id truncated to 31 bytes (+ NUL)");
    }

    REGISTRY
        .set(Mutex::new(Registry::new(sid)))
        .expect("mana_pulse::init() called more than once");

    let (pub_handle, wd_handle) = publisher::spawn(pulse_service.to_string());

    PulseHandle {
        publisher_thread: Some(pub_handle),
        watchdog_thread: Some(wd_handle),
    }
}

/// Stop the background pulse publisher after its current cycle.
///
/// The lifecycle seam for a supervised shutdown (mechanism). The supervisor
/// decides *when* (policy); a daemon terminated by signal never calls this.
pub fn shutdown() {
    publisher::request_shutdown();
}

/// Returns true if [`shutdown`] has been called (e.g. by a signal handler).
///
/// Main loops should check this at the top of each iteration and break
/// cleanly: final snapshot → shutdown publishers → exit.
pub fn is_shutdown_requested() -> bool {
    publisher::is_shutdown_requested()
}

/// Signal the component to reload its TOML config from disk.
///
/// Called by the SIGUSR1 handler (see `mana_component::graceful_shutdown`).
/// The component's main loop checks [`is_reconfigure_requested`] and calls
/// its reload routine (e.g. re-reading the config file and replacing state).
/// After reload, call [`clear_reconfigure`] to reset the flag.
pub fn request_reconfigure() {
    publisher::request_reconfigure();
}

/// Returns true if a reconfigure has been requested (SIGUSR1 received).
pub fn is_reconfigure_requested() -> bool {
    publisher::is_reconfigure_requested()
}

/// Clear the reconfigure flag after a reload attempt.
/// Call this after both successful and failed reloads to prevent retry storms.
pub fn clear_reconfigure() {
    publisher::clear_reconfigure();
}

/// Set the watchdog timeout in seconds. The watchdog aborts the process if
/// the pulse publisher thread stops pinging for longer than this duration.
/// Call after `init()` — default is 5s. A value of 0 keeps the default.
pub fn set_watchdog_timeout_secs(secs: u32) {
    publisher::set_watchdog_timeout_secs(secs);
}

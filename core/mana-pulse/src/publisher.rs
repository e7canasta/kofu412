// mana-pulse/src/publisher.rs — Background thread that snapshots and
// publishes PulseSnapshotV1 on /Pulse every ~1 second.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::snapshot::snapshot;
use mana_bus::{current_node, SlicePublisher};
use mana_types::pulse::PulseSnapshotV1;

/// Lifecycle seam: a supervisor (policy) flips this to stop the publisher
/// after its current cycle. A daemon killed by signal simply never sets it.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// Signals the component to reload its configuration from disk.
/// Set by the SIGUSR1 handler (see mana_component::graceful_shutdown).
static RECONFIGURE: AtomicBool = AtomicBool::new(false);

/// Monotonic epoch shared by the publisher heartbeat and the watchdog. Set once
/// in [`spawn`] so both threads measure against the same zero.
static PUBLISHER_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Nanoseconds (since [`PUBLISHER_EPOCH`]) of the publisher's last completed
/// iteration — a *timestamp*, not a toggle. The watchdog compares it against the
/// elapsed time so a momentarily slow-but-alive publisher near the threshold is
/// never mistaken for a deadlock (the old boolean toggle was flaky there).
static PUBLISHER_LAST_NS: AtomicU64 = AtomicU64::new(0);

/// Default watchdog timeout in seconds. Override with `set_watchdog_timeout_secs()`.
static WATCHDOG_TIMEOUT_SECS: AtomicU32 = AtomicU32::new(5);

/// Set the watchdog timeout. Call once after `init()` before the main loop.
/// A value of 0 keeps the default (5s).
pub fn set_watchdog_timeout_secs(secs: u32) {
    if secs > 0 {
        WATCHDOG_TIMEOUT_SECS.store(secs, Ordering::Release);
    }
}

/// Request the pulse publisher thread to stop after its current cycle.
pub(crate) fn request_shutdown() {
    SHUTDOWN.store(true, Ordering::Release);
}

/// Returns true if [`crate::shutdown`] has been called.
///
/// Components should check this at the top of each tick and gracefully
/// exit: flush state → shutdown publishers → exit process. The signal
/// handler (see `mana_component::graceful_shutdown`) calls `shutdown()`
/// on SIGTERM/SIGINT.
pub fn is_shutdown_requested() -> bool {
    SHUTDOWN.load(Ordering::Acquire)
}

/// Signal the component to reload its TOML config from disk.
/// Called by the SIGUSR1 handler (see `mana_component::graceful_shutdown`).
/// The component's main loop checks this flag and calls its reload routine.
pub(crate) fn request_reconfigure() {
    RECONFIGURE.store(true, Ordering::Release);
}

/// Returns true if [`crate::request_reconfigure`] has been called
/// (e.g. by the SIGUSR1 handler responding to `mana-ctl reconfigure`).
/// The component should clear the flag after reload succeeds (or fails
/// — clearing prevents retry storms).
pub fn is_reconfigure_requested() -> bool {
    RECONFIGURE.load(Ordering::Acquire)
}

/// Clear the reconfigure flag after a reload attempt (success or failure).
/// Prevents retry storms if the TOML is invalid.
pub fn clear_reconfigure() {
    RECONFIGURE.store(false, Ordering::Release);
}

/// Spawn the publisher and watchdog threads. Returns their JoinHandles so
/// the PulseHandle can join them on drop (flushing the final snapshot).
pub fn spawn(pulse_service: String) -> (JoinHandle<()>, JoinHandle<()>) {
    // Establish the shared monotonic epoch before either thread reads it.
    PUBLISHER_EPOCH.get_or_init(Instant::now);

    let pub_handle = std::thread::Builder::new()
        .name("pulse-publisher".into())
        .spawn(move || {
            if let Err(e) = run(&pulse_service) {
                tracing::error!(error = %e, "pulse publisher thread exited");
            }
        })
        .expect("spawn pulse publisher thread");

    // Watchdog: if the publisher thread deadlocks inside iceoryx2's
    // publisher.loan() (which holds an SHM lock), the process must exit.
    //
    // We use abort() rather than a graceful exit because:
    //   1. The publisher thread is already deadlocked — graceful shutdown
    //      (setting SHUTDOWN and joining) would never complete.
    //   2. panic!() unwinds stacks and runs Drop, but a deadlocked thread
    //      won't unwind — we'd hang in join().
    //   3. abort() is the only guaranteed path to terminate a deadlocked
    //      thread on all platforms.
    //
    // TRADE-OFF: abort() bypasses iceoryx2 destructors, which may leave the
    // service in CorruptedState in /dev/shm. The mana-launch supervisor
    // detects this and logs a cleanup hint on restart. Multi-stream
    // deployments should use distinct service_prefix values so one stream's
    // abort doesn't poison another's services.
    //
    // Cleanup command (run BEFORE re-launching):
    //   rm -rf /tmp/iceoryx2 /dev/shm/iox2_*
    let wd_handle = std::thread::Builder::new()
        .name("pulse-watchdog".into())
        .spawn(move || {
            let epoch = *PUBLISHER_EPOCH.get_or_init(Instant::now);

            // Require several CONSECUTIVE missed intervals before aborting.
            //
            // A single missed beat is almost always CPU starvation (e.g. the
            // decoder running flat out) rather than a deadlock. Aborting a
            // healthy node for scheduling jitter is a self-inflicted outage, so
            // we only fire on *sustained* lack of progress: a true iceoryx2
            // deadlock never recovers, so it trips this reliably, while a
            // transient stall lets `missed` reset to zero on the next beat.
            const MAX_MISSED_INTERVALS: u32 = 3;
            let mut missed: u32 = 0;

            // MEMORY ORDERING: SHUTDOWN.store(Release) in Drop → this Acquire
            // load establishes a happens-before edge on ARM/aarch64 where
            // Relaxed would be insufficient. Prevents the watchdog from missing
            // a shutdown request indefinitely. (No `unsafe` here — this is an
            // ordering rationale, not a soundness claim.)
            while !SHUTDOWN.load(Ordering::Acquire) {
                let timeout = WATCHDOG_TIMEOUT_SECS.load(Ordering::Acquire).max(1);
                std::thread::sleep(Duration::from_secs(timeout as u64));

                let last = PUBLISHER_LAST_NS.load(Ordering::Acquire);
                let now = epoch.elapsed().as_nanos() as u64;
                let stale = now.saturating_sub(last) > timeout as u64 * 1_000_000_000;

                if stale {
                    missed += 1;
                } else {
                    missed = 0;
                    continue;
                }

                if missed >= MAX_MISSED_INTERVALS {
                    tracing::error!(
                        "pulse publisher watchdog: no progress for ~{}s ({} missed intervals) — aborting process\n\
                         \n  The publisher thread is deadlocked inside iceoryx2.\n\
                         \n  After this abort, iceoryx2 may be in CorruptedState.\n\
                         \n  Clean up before re-launching:\n\
                         \n    rm -rf /tmp/iceoryx2 /dev/shm/iox2_*\n",
                        timeout * MAX_MISSED_INTERVALS,
                        MAX_MISSED_INTERVALS
                    );
                    std::process::abort();
                }
            }
        })
        .expect("spawn pulse watchdog thread");

    (pub_handle, wd_handle)
}

fn run(pulse_service: &str) -> anyhow::Result<()> {
    let node = current_node();
    let publisher = SlicePublisher::for_type::<PulseSnapshotV1>(
        node,
        pulse_service,
        16, // slack
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    tracing::info!(
        service = %pulse_service,
        "pulse publisher started — publishing every 1s"
    );

    let interval = Duration::from_secs(1);
    let mut next = Instant::now() + interval;
    let epoch = *PUBLISHER_EPOCH.get_or_init(Instant::now);

    while !SHUTDOWN.load(Ordering::Acquire) {
        // Heartbeat: record the start of this iteration. If we then deadlock in
        // loan()/send() below, this timestamp stops advancing and the watchdog
        // detects sustained staleness.
        PUBLISHER_LAST_NS.store(epoch.elapsed().as_nanos() as u64, Ordering::Release);

        let snap = snapshot();
        let snap_bytes: &[u8] = bytemuck::bytes_of(&snap);

        match publisher.loan_slice(snap_bytes.len()) {
            Ok(mut sample) => {
                sample.payload_mut().copy_from_slice(snap_bytes);
                if let Err(e) = sample.send() {
                    tracing::warn!("pulse publish error: {e:#}");
                }
            }
            Err(e) => {
                tracing::warn!("pulse loan error: {e:#}");
            }
        }

        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        }
        next += interval;
        if next < Instant::now() {
            next = Instant::now() + interval;
        }
    }

    tracing::info!("pulse publisher stopped");
    Ok(())
}

// mana-pulse/src/snapshot.rs — Assemble the wire snapshot.
//
// `snapshot()` is the producer-side join point: it stitches together the
// registry's metric values, the readiness state machine's verdict, and a
// wall-clock timestamp into a single `PulseSnapshotV1` for publication.

use mana_types::pulse::{PulseReady, PulseSnapshotV1, PULSE_CURRENT_SCHEMA_VERSION};

use crate::readiness::READINESS;
use crate::registry::lock_registry;

/// Take a snapshot of all counters and histograms for wire publication.
///
/// Called by the PulsePublisher thread. Acquires the registry lock briefly
/// to copy atomic values into the wire struct.
///
/// # Timestamp monotonicity
///
/// `timestamp_ns` uses [`std::time::SystemTime::now()`] (wall-clock), which can
/// jump backwards on NTP adjustment. Consumers that need strict monotonic
/// ordering MUST use the `sequence` field instead. The sequence is a
/// per-process atomic counter that never wraps in practice (u64 at 1 Hz = 584
/// billion years). `timestamp_ns` is retained for human-readable age display
/// and cross-process correlation — it is NOT a monotonic clock.
pub fn snapshot() -> PulseSnapshotV1 {
    let now_ns = {
        use std::time::SystemTime;
        let now = SystemTime::now();
        match now.duration_since(SystemTime::UNIX_EPOCH) {
            Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "system clock is before UNIX_EPOCH (1970-01-01) — \
                     pulse timestamps will be invalid; fix the system clock"
                );
                0
            }
        }
    };

    let metrics = {
        // INVARIANT: `snapshot()` is only ever called from the publisher thread,
        // which `lifecycle::init()` spawns *after* `REGISTRY.set()`. A `None`
        // here is therefore a broken internal invariant (programmer error), not
        // a runtime/external fault — so we panic loud rather than emit a
        // nameless degraded snapshot. The "degrade, don't crash" rule applies to
        // external faults (bad input, missing peer, SHM corruption), not to
        // init-ordering bugs we want surfaced immediately.
        let reg = lock_registry().expect(
            "pulse registry not initialized — snapshot() called before lifecycle::init()",
        );
        reg.collect()
    };

    // The producer's verdict is binary; the supervisor layers its own
    // escalation states (2..=5) onto synthetic pulses. Route through
    // `PulseReady` so the enum is the single source of the wire byte mapping
    // on both producer and consumer sides (no bare 0/1 literal here).
    let ready: u8 = if READINESS.is_ready() {
        PulseReady::Ready
    } else {
        PulseReady::NotReady
    }
    .into();

    PulseSnapshotV1 {
        timestamp_ns: now_ns,
        sequence: metrics.sequence,
        source_id: metrics.source_id,
        schema_version: PULSE_CURRENT_SCHEMA_VERSION,
        counter_count: metrics.counter_count,
        histogram_count: metrics.histogram_count,
        ready,
        _pad: [0u8; 4],
        counters: metrics.counters,
        keys: metrics.keys,
        histograms: metrics.histograms,
        histogram_keys: metrics.histogram_keys,
        _trailing_pad: [0u8; 8],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{Registry, REGISTRY};
    use std::sync::{Mutex, Once};

    static INIT: Once = Once::new();

    fn ensure_init() {
        INIT.call_once(|| {
            let _ = REGISTRY.set(Mutex::new(Registry::new([0u8; 32])));
        });
    }

    #[test]
    fn snapshot_increments_sequence() {
        ensure_init();
        let a = snapshot();
        let b = snapshot();
        assert_eq!(b.sequence, a.sequence + 1);
    }

    #[test]
    fn snapshot_schema_version() {
        ensure_init();
        let snap = snapshot();
        assert_eq!(snap.schema_version, PULSE_CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn snapshot_is_valid_pod() {
        ensure_init();
        crate::counter("test.pod_unique").inc();
        let snap = snapshot();
        let bytes = bytemuck::bytes_of(&snap);
        let roundtrip: &PulseSnapshotV1 = bytemuck::from_bytes(bytes);
        assert_eq!(roundtrip.schema_version, snap.schema_version);
        assert_eq!(roundtrip.sequence, snap.sequence);
    }

    #[test]
    fn snapshot_reflects_registered_counter() {
        ensure_init();
        crate::counter("test.snapshot_counter_unique").add(7);
        let snap = snapshot();
        let found = snap
            .counters
            .iter()
            .take(snap.counter_count as usize)
            .any(|&v| v == 7);
        assert!(found, "registered counter value must appear in the snapshot");
    }
}

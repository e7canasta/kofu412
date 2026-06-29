// mana-pulse/src/collect.rs — Consumer side: subscribe to /Pulse and collect
// the latest snapshot per source_id.
//
// This is the only consumer-facing code in the crate (everything else is the
// producer). Isolating it here keeps the subscriber dependencies — iceoryx2,
// bytemuck deserialization, mana_utils — out of the hot producer path.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use mana_types::pulse::PulseSnapshotV1;

/// Subscribe to `{prefix}/Pulse` for `duration` and collect the latest
/// snapshot per source_id. Returns a BTreeMap keyed by source_id string.
///
/// Used by `mana-node` and `mana-ctl` — the shared subscribe-collect-dedup
/// pattern extracted from their individual implementations.
///
/// Callers handle Ctrl-C themselves — this function runs for the full duration.
pub fn collect_snapshots(
    prefix: &str,
    duration: Duration,
) -> anyhow::Result<BTreeMap<String, (PulseSnapshotV1, Instant)>> {
    let pulse_service = format!("{prefix}/Pulse");

    let node = mana_bus::current_node();
    let name = iceoryx2::prelude::ServiceName::new(&pulse_service)
        .map_err(|e| anyhow::anyhow!("invalid service name '{pulse_service}': {e}"))?;
    let alignment = iceoryx2::prelude::Alignment::new(std::mem::align_of::<PulseSnapshotV1>())
        .ok_or_else(|| anyhow::anyhow!("invalid alignment"))?;
    let svc = match node
        .service_builder(&name)
        .publish_subscribe::<[u8]>()
        .payload_alignment(alignment)
        .open()
    {
        Ok(svc) => svc,
        Err(e) => {
            let msg = format!("{e:#}");
            if msg.contains("DoesNotExist") {
                return Ok(BTreeMap::new());
            }
            if msg.contains("CorruptedState") {
                tracing::warn!(
                    "Service {} is in corrupted state — try: rm -rf /tmp/iceoryx2 /dev/shm/iox2_*",
                    pulse_service
                );
            }
            return Err(e.into());
        }
    };
    let sub = svc.subscriber_builder().create()?;

    let mut latest: BTreeMap<String, (PulseSnapshotV1, Instant)> = BTreeMap::new();
    // De-duplicate validation warnings: a single misbehaving producer (stale
    // schema, truncated payload) would otherwise flood the log at receive rate.
    // Warn once per distinct fault signature for this collection window.
    let mut warned: BTreeSet<String> = BTreeSet::new();
    let deadline = Instant::now() + duration;

    while Instant::now() < deadline {
        match sub.receive() {
            Ok(Some(sample)) => {
                // Single source of truth for bounds + alignment + schema
                // (uapi invariant #3) lives in `mana_bus::validate_wire`.
                let snap = match mana_bus::validate_wire::<PulseSnapshotV1>(sample.payload()) {
                    Ok(s) => *s,
                    Err(e) => {
                        let sig = e.to_string();
                        if warned.insert(sig.clone()) {
                            tracing::warn!(
                                error = %sig,
                                len = sample.payload().len(),
                                "ignoring invalid pulse snapshot (identical warnings suppressed)"
                            );
                        }
                        continue;
                    }
                };
                let name = mana_utils::source_id_to_str(&snap.source_id).to_string();
                latest.insert(name, (snap, Instant::now()));
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => {
                tracing::warn!(error = %e, "pulse receive error");
                break;
            }
        }
    }

    Ok(latest)
}

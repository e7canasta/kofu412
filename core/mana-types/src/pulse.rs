// mana-types/src/pulse.rs — Pulse / telemetry wire format
// ========================================================
//
// Self-describing telemetry snapshot published by each service on `/Pulse`
// every ~1s. Counters and histograms are indexed by registration order, with
// parallel `keys` arrays carrying the FNV-1a-64 hash of each metric label so
// consumers can map a metric by *name* instead of relying on slot position.
//
// Produced by the `mana-pulse` crate; consumed by operator tooling
// (mana-node, mana-topic, mana-ctl) and the supervisor (mana-launch).
//
// Byte order: all multi-byte fields are HOST-endian. The wire travels only over
// single-host SHM (iceoryx2) — there is intentionally no cross-architecture
// transport, so no network byte-order conversion is performed. `label_key`
// hashes are likewise host-computed constants.

/// Maximum number of counters in a [`PulseSnapshotV1`].
/// Index 0..counter_count is the registration order.
pub const MAX_PULSE_COUNTERS: usize = 16;

/// Maximum number of histograms in a [`PulseSnapshotV1`].
pub const MAX_PULSE_HISTOGRAMS: usize = 4;

/// A single histogram snapshot — summary statistics.
/// Values are raw u64; the producer decides the unit (nanos, micros, millis).
///
/// Only `sum`/`count`/`min`/`max` are carried — there is deliberately no
/// percentile (p95/p99) data. Tail latency therefore is NOT observable from a
/// pulse; `max` is the only tail signal. Adding percentiles is a wire-ABI
/// change (MAJOR + RFC, see north-star invariant 3) and is intentionally
/// deferred rather than bolted on.
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct HistogramSnapshotV1 {
    /// Sum of all observed values (producer-chosen unit).
    pub sum: u64,
    /// Number of observations. `min`/`max` are only meaningful when `count > 0`.
    pub count: u64,
    /// Minimum observed value. Seeded to `u64::MAX` by the producer, so an
    /// unobserved histogram (`count == 0`) reports `u64::MAX` here — consumers
    /// MUST gate on `count > 0` before trusting `min`.
    pub min: u64,
    /// Maximum observed value (`0` when `count == 0`).
    pub max: u64,
}
const _: () = assert!(
    core::mem::size_of::<HistogramSnapshotV1>() == 32,
    "ABI BREAK: HistogramSnapshotV1 must be 32 bytes",
);

/// Pulse snapshot published by each service on `/Pulse` every ~1s.
///
/// Counters and histograms are indexed by registration order — index 0 is the
/// first `counter("...")` call made at startup. The parallel `keys` /
/// `histogram_keys` arrays carry the [`label_key`] (FNV-1a-64 hash) of each
/// metric's label, so consumers can map a metric by *name* via
/// [`PulseSnapshotV1::counter`] / [`PulseSnapshotV1::histogram`] instead of
/// relying on registration order — the mapping survives a producer reordering
/// its `counter("…")` calls.
///
/// `ready` distinguishes liveness (heartbeat is ticking) from readiness
/// (producing fresh data). `ready=0` means the component is alive but stale —
/// the supervisor should escalate per its graduated watchdog policy.
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct PulseSnapshotV1 {
    pub timestamp_ns: i64,
    pub sequence: u64,
    pub source_id: [u8; 32],
    pub schema_version: u8,
    pub counter_count: u8,
    pub histogram_count: u8,
    /// Component readiness / lifecycle state (ROS2 parity):
    ///   0 = not ready (alive but stale — liveness only)
    ///   1 = ready (producing fresh data — full liveness+readiness)
    ///   2 = PAUSED (SIGSTOP — supervisor-managed, heartbeat absent;
    ///       reserved for synthetic pulses from supervisor)
    ///   3 = WARNING (graduated watchdog — alive, ready=false, early)
    ///   4 = UNHEALTHY (graduated watchdog — alive, ready=false, late)
    ///   5 = ISOLATED (graduated watchdog — alive, ready=false, terminal)
    /// Values 6..=u8::MAX reserved for future lifecycle extensions.
    ///
    /// Decode via [`PulseSnapshotV1::ready_state`] / [`PulseReady`] instead of
    /// comparing the raw byte. NOTE (design debt, deferred): this single field
    /// conflates two authorities — values 0/1 are self-reported by the component
    /// (`mana-pulse`), while 2..=5 are stamped by the supervisor on synthetic
    /// pulses. Splitting "self-reported readiness" from "supervisor verdict" into
    /// two fields is a wire-ABI change (MAJOR + RFC) and is intentionally not
    /// done here.
    pub ready: u8,
    /// Reserved padding — MUST be zero on the wire (kept for field alignment).
    #[doc(hidden)]
    pub _pad: [u8; 4],
    pub counters: [u64; MAX_PULSE_COUNTERS],
    /// Stable label keys for `counters`, parallel by index: `keys[i]` is the
    /// [`label_key`] (FNV-1a-64) of the i-th counter's label. Lets consumers
    /// map a counter by name instead of registration order. `0` for unused
    /// slots (`i >= counter_count`).
    pub keys: [u64; MAX_PULSE_COUNTERS],
    pub histograms: [HistogramSnapshotV1; MAX_PULSE_HISTOGRAMS],
    /// Stable label keys for `histograms`, parallel by index (see [`keys`]).
    ///
    /// [`keys`]: PulseSnapshotV1::keys
    pub histogram_keys: [u64; MAX_PULSE_HISTOGRAMS],
    /// Reserved padding — MUST be zero on the wire (pads the struct to 480 bytes).
    #[doc(hidden)]
    pub _trailing_pad: [u8; 8],
}
const _: () = assert!(
    core::mem::size_of::<PulseSnapshotV1>() == 480,
    "ABI BREAK: PulseSnapshotV1 must be 480 bytes",
);

/// Current wire schema version for PulseSnapshotV1.
/// - v2 (BC-003): added `ready` field at offset 51 (was `_pad[0]`).
/// - v3 (BC-008): added `keys`/`histogram_keys` so metrics are self-describing
///   by label hash instead of positional-only (size 320 -> 480).
pub const PULSE_CURRENT_SCHEMA_VERSION: u8 = 3;

impl crate::SchemaVersioned for PulseSnapshotV1 {
    const CURRENT_SCHEMA_VERSION: u32 = PULSE_CURRENT_SCHEMA_VERSION as u32;
    fn schema_version(&self) -> u32 {
        self.schema_version as u32
    }
}

/// Typed view of the raw [`PulseSnapshotV1::ready`] lifecycle byte.
///
/// This is the single place that decodes the `ready` wire values, so consumers
/// stop hard-coding the magic integers (`enum -> raw` pattern, same as
/// `MaskEncoding`). Wire values `6..=255` are reserved and decode to
/// [`PulseReady::Unknown`] — forward-compatible, never panics.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PulseReady {
    /// `0` — alive but stale (liveness only; not producing fresh data).
    NotReady,
    /// `1` — fully ready (liveness + producing fresh data).
    Ready,
    /// `2` — SIGSTOP, supervisor-managed (heartbeat absent; synthetic pulse).
    Paused,
    /// `3` — graduated watchdog: alive, not ready, early escalation.
    Warning,
    /// `4` — graduated watchdog: alive, not ready, late escalation.
    Unhealthy,
    /// `5` — graduated watchdog: alive, not ready, terminal escalation.
    Isolated,
    /// `6..=255` — reserved wire value not known to this build.
    Unknown(u8),
}

impl PulseReady {
    /// True only for [`PulseReady::Ready`] — i.e. the component is producing
    /// fresh data. Paused and every escalation state are explicitly NOT ready
    /// (matching the `ready` field's documented semantics).
    pub fn is_ready(self) -> bool {
        matches!(self, PulseReady::Ready)
    }

    /// True for the supervisor's graduated-watchdog escalation states
    /// (`Warning`/`Unhealthy`/`Isolated`).
    pub fn is_supervisor_escalation(self) -> bool {
        matches!(
            self,
            PulseReady::Warning | PulseReady::Unhealthy | PulseReady::Isolated
        )
    }

    /// Stable human-readable label for status/diagnostic output.
    pub fn label(self) -> &'static str {
        match self {
            PulseReady::NotReady => "not-ready",
            PulseReady::Ready => "ready",
            PulseReady::Paused => "PAUSED",
            PulseReady::Warning => "WARNING",
            PulseReady::Unhealthy => "UNHEALTHY",
            PulseReady::Isolated => "ISOLATED",
            PulseReady::Unknown(_) => "unknown",
        }
    }
}

impl From<u8> for PulseReady {
    fn from(v: u8) -> Self {
        match v {
            0 => PulseReady::NotReady,
            1 => PulseReady::Ready,
            2 => PulseReady::Paused,
            3 => PulseReady::Warning,
            4 => PulseReady::Unhealthy,
            5 => PulseReady::Isolated,
            other => PulseReady::Unknown(other),
        }
    }
}

impl From<PulseReady> for u8 {
    fn from(r: PulseReady) -> u8 {
        match r {
            PulseReady::NotReady => 0,
            PulseReady::Ready => 1,
            PulseReady::Paused => 2,
            PulseReady::Warning => 3,
            PulseReady::Unhealthy => 4,
            PulseReady::Isolated => 5,
            PulseReady::Unknown(v) => v,
        }
    }
}

/// FNV-1a 64-bit hash of a metric label — the stable wire key for a counter or
/// histogram in [`PulseSnapshotV1`].
///
/// Deterministic and `const`, so a consumer can compute the key of a known label
/// at compile time and match it against `keys` / `histogram_keys` without
/// depending on the producer's registration order.
pub const fn label_key(label: &str) -> u64 {
    let bytes = label.as_bytes();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a 64-bit offset basis
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3); // FNV-1a 64-bit prime
        i += 1;
    }
    hash
}

impl PulseSnapshotV1 {
    /// Decode the raw [`ready`](PulseSnapshotV1::ready) byte into a typed
    /// [`PulseReady`]. Prefer this over comparing the raw integer.
    pub fn ready_state(&self) -> PulseReady {
        PulseReady::from(self.ready)
    }

    /// Value of the counter whose label hashes to `label_key(label)`, or `None`
    /// if this snapshot carries no such counter. Matches by name, not index, so
    /// it is robust to the producer reordering its counters.
    pub fn counter(&self, label: &str) -> Option<u64> {
        let key = label_key(label);
        let n = (self.counter_count as usize).min(MAX_PULSE_COUNTERS);
        self.keys[..n].iter().position(|&k| k == key).map(|i| self.counters[i])
    }

    /// Histogram whose label hashes to `label_key(label)`, or `None`. See
    /// [`counter`](PulseSnapshotV1::counter).
    pub fn histogram(&self, label: &str) -> Option<HistogramSnapshotV1> {
        let key = label_key(label);
        let n = (self.histogram_count as usize).min(MAX_PULSE_HISTOGRAMS);
        self.histogram_keys[..n].iter().position(|&k| k == key).map(|i| self.histograms[i])
    }
}

// ── iceoryx2 ZeroCopySend (shared memory safety) ──────────

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields (four u64) — no pointers, no
// alloc, no padding, no interior mutability. Safe for SHM placement.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for HistogramSnapshotV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields and fixed-size arrays of
// primitives — no pointers, no alloc, no interior mutability. Safe for SHM placement.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for PulseSnapshotV1 {}

// ── Layout Tests ────────────────────────────────────────────

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    #[test]
    fn layout_histogram_snapshot_v1() {
        assert_eq!(
            mem::size_of::<HistogramSnapshotV1>(),
            32,
            "ABI BREAK: HistogramSnapshotV1 size"
        );
        let h = HistogramSnapshotV1 {
            sum: 1,
            count: 2,
            min: 3,
            max: 4,
        };
        let p = &h as *const HistogramSnapshotV1;
        assert_eq!(offset_of(p, &h.sum as *const u64 as *const u8), 0, "sum");
        assert_eq!(offset_of(p, &h.count as *const u64 as *const u8), 8, "count");
        assert_eq!(offset_of(p, &h.min as *const u64 as *const u8), 16, "min");
        assert_eq!(offset_of(p, &h.max as *const u64 as *const u8), 24, "max");
    }

    #[test]
    fn layout_pulse_snapshot_v1() {
        let snap = PulseSnapshotV1 {
            timestamp_ns: 1,
            sequence: 2,
            source_id: [0u8; 32],
            schema_version: 3,
            counter_count: 3,
            histogram_count: 1,
            ready: 1,
            _pad: [0u8; 4],
            counters: [0u64; MAX_PULSE_COUNTERS],
            keys: [0u64; MAX_PULSE_COUNTERS],
            histograms: [HistogramSnapshotV1::default(); MAX_PULSE_HISTOGRAMS],
            histogram_keys: [0u64; MAX_PULSE_HISTOGRAMS],
            _trailing_pad: [0u8; 8],
        };
        let p = &snap as *const PulseSnapshotV1;

        assert_eq!(offset_of(p, &snap.timestamp_ns as *const i64 as *const u8), 0, "timestamp_ns");
        assert_eq!(offset_of(p, &snap.sequence as *const u64 as *const u8), 8, "sequence");
        assert_eq!(offset_of(p, &snap.source_id as *const [u8; 32] as *const u8), 16, "source_id");
        assert_eq!(offset_of(p, &snap.schema_version as *const u8), 48, "schema_version");
        assert_eq!(offset_of(p, &snap.counter_count as *const u8), 49, "counter_count");
        assert_eq!(offset_of(p, &snap.histogram_count as *const u8), 50, "histogram_count");
        assert_eq!(offset_of(p, &snap.ready as *const u8), 51, "ready");
        assert_eq!(offset_of(p, &snap._pad as *const [u8; 4] as *const u8), 52, "_pad");
        assert_eq!(offset_of(p, snap.counters.as_ptr() as *const u8), 56, "counters");
        assert_eq!(offset_of(p, snap.keys.as_ptr() as *const u8), 184, "keys");
        assert_eq!(
            offset_of(p, snap.histograms.as_ptr() as *const u8),
            312,
            "histograms"
        );
        assert_eq!(
            offset_of(p, snap.histogram_keys.as_ptr() as *const u8),
            440,
            "histogram_keys"
        );
        assert_eq!(
            mem::size_of::<PulseSnapshotV1>(),
            480,
            "ABI BREAK: PulseSnapshotV1 size = {}",
            mem::size_of::<PulseSnapshotV1>()
        );
    }

    #[test]
    fn label_key_is_deterministic_and_distinct() {
        assert_eq!(label_key("frames.ingested"), label_key("frames.ingested"));
        assert_ne!(label_key("frames.ingested"), label_key("frames.dropped"));
        // Known FNV-1a-64 vector for the empty string is the offset basis.
        assert_eq!(label_key(""), 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn lookup_by_label_is_index_independent() {
        let mut snap = PulseSnapshotV1 {
            schema_version: PULSE_CURRENT_SCHEMA_VERSION,
            counter_count: 2,
            histogram_count: 1,
            ..Default::default()
        };
        // Register "b" at index 0 and "a" at index 1 — reversed vs. lexical
        // order — to prove lookup follows the key, not the slot.
        snap.keys[0] = label_key("frames.dropped");
        snap.counters[0] = 7;
        snap.keys[1] = label_key("frames.ingested");
        snap.counters[1] = 42;
        snap.histogram_keys[0] = label_key("decode_us");
        snap.histograms[0] = HistogramSnapshotV1 { sum: 100, count: 4, min: 10, max: 40 };

        assert_eq!(snap.counter("frames.ingested"), Some(42));
        assert_eq!(snap.counter("frames.dropped"), Some(7));
        assert_eq!(snap.counter("nonexistent"), None);
        assert_eq!(snap.histogram("decode_us").map(|h| h.count), Some(4));
        assert!(snap.histogram("missing").is_none());
    }

    #[test]
    fn pulse_ready_roundtrips_through_u8() {
        for v in 0u8..=8 {
            let decoded = PulseReady::from(v);
            assert_eq!(u8::from(decoded), v, "ready byte {v} must round-trip");
        }
        assert_eq!(PulseReady::from(0), PulseReady::NotReady);
        assert_eq!(PulseReady::from(1), PulseReady::Ready);
        assert_eq!(PulseReady::from(5), PulseReady::Isolated);
        assert_eq!(PulseReady::from(200), PulseReady::Unknown(200));
        assert_eq!(u8::from(PulseReady::Unknown(200)), 200);
    }

    #[test]
    fn pulse_ready_semantics() {
        // Only `Ready` is ready — Paused and every escalation state are NOT.
        assert!(PulseReady::Ready.is_ready());
        for s in [
            PulseReady::NotReady,
            PulseReady::Paused,
            PulseReady::Warning,
            PulseReady::Unhealthy,
            PulseReady::Isolated,
            PulseReady::Unknown(99),
        ] {
            assert!(!s.is_ready(), "{s:?} must not report ready");
        }
        // Escalation set is exactly Warning/Unhealthy/Isolated.
        assert!(PulseReady::Warning.is_supervisor_escalation());
        assert!(PulseReady::Unhealthy.is_supervisor_escalation());
        assert!(PulseReady::Isolated.is_supervisor_escalation());
        assert!(!PulseReady::Ready.is_supervisor_escalation());
        assert!(!PulseReady::Paused.is_supervisor_escalation());
    }

    #[test]
    fn ready_state_accessor_matches_raw_byte() {
        let snap = PulseSnapshotV1 {
            ready: 4,
            ..Default::default()
        };
        assert_eq!(snap.ready_state(), PulseReady::Unhealthy);
        assert!(!snap.ready_state().is_ready());
        assert!(snap.ready_state().is_supervisor_escalation());
    }

    #[test]
    fn pulse_snapshot_is_pod() {
        let snap = PulseSnapshotV1::default();
        let bytes = bytemuck::bytes_of(&snap);
        let roundtrip: &PulseSnapshotV1 = bytemuck::from_bytes(bytes);
        assert_eq!(roundtrip.schema_version, snap.schema_version);
        assert_eq!(roundtrip.sequence, snap.sequence);
    }
}

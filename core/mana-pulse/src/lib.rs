// mana-pulse — System observability collector for the mana operating system.
// ============================================================================
//
// Analogous to Linux /proc/stat: raw counters, zero interpretation.
// Sinks (monitor, supervisor, recorder) consume /Pulse and decide what to do.
//
// Architecture:
//   init() → Setup Registry + spawn PulsePublisher thread
//   counter("label") → CounterHandle (Arc clone, ~10ns)
//   CounterHandle::inc() → AtomicU64::fetch_add (single atomic op)
//   PulsePublisher: every 1s → snapshot() → publish /Pulse
//
// This file is a thin facade. The implementation is split by responsibility:
//   - metric    : Counter / Histogram primitives + their handles
//   - registry  : the producer-side metric store + counter()/histogram()
//   - readiness : the liveness/readiness state machine + Tick guard
//   - snapshot  : assembles the wire PulseSnapshotV1
//   - lifecycle : init(), shutdown, reconfigure, watchdog control
//   - publisher : the background publish + watchdog threads
//   - collect   : consumer side (subscribe + dedup snapshots)

#![forbid(unsafe_code)]

mod collect;
mod lifecycle;
mod metric;
mod publisher;
mod readiness;
mod registry;
mod snapshot;

// ── Public API ──────────────────────────────────────────────

pub use metric::{Counter, CounterHandle, Histogram, HistogramHandle};

pub use registry::{counter, histogram};

pub use snapshot::snapshot;

#[allow(deprecated)]
pub use readiness::set_ready;
pub use readiness::{
    main_loop_ping, mark_produced, set_main_loop_timeout_secs, set_readiness_timeout_secs, Tick,
};

pub use lifecycle::{
    clear_reconfigure, init, is_reconfigure_requested, is_shutdown_requested, request_reconfigure,
    set_watchdog_timeout_secs, shutdown, PulseHandle,
};

pub use collect::collect_snapshots;

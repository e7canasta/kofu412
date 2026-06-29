//! mana-types — Wire format contracts for the Mana platform.
//!
//! Every struct in this crate is `#[repr(C)]`, `bytemuck::Pod`, and
//! `bytemuck::Zeroable`. They travel through iceoryx2 shared memory as
//! raw bytes with zero serialization overhead.
//!
//! # ABI Stability
//!
//! Changing field order, adding/removing fields, or changing field types
//! is a **MAJOR version bump** and requires an RFC approved by two subsystem
//! maintainers. Every struct has a compile-time `size_of` assert to catch
//! accidental layout changes.
//!
//! # Clock Convention
//!
//! All `timestamp_ns: i64` fields carry wall-clock time (`CLOCK_REALTIME`)
//! in nanoseconds since the Unix epoch (1970-01-01T00:00:00Z). This is the
//! clock returned by `std::time::SystemTime::now()` on Linux.
//!
//! **Why CLOCK_REALTIME (not CLOCK_MONOTONIC)?** Multi-process pipelines
//! across different hosts need a shared temporal reference for event
//! correlation (e.g., "did the clinical event at camera-1 happen before
//! or after the nurse entered at camera-2?"). Monotonic clocks would drift
//! apart across reboots and machines.
//!
//! **Caveat:** `CLOCK_REALTIME` is subject to NTP adjustments and leap
//! seconds. Timestamps may jump backward by milliseconds during NTP slew.
//! Consumers that require strict monotonicity should compare against their
//! own `std::time::Instant` for intra-process ordering, using the wire
//! timestamp only for cross-process correlation. In practice, a healthy
//! NTP client keeps the clock within ±1ms of true time; the i64 nanosecond
//! field preserves sub-microsecond precision for relative ordering within
//! that window.
//!
//! **Future:** ADR-010 may standardize on `CLOCK_TAI` (monotonic by
//! construction) if the pipeline requires nanosecond-accurate distributed
//! clock sync (PTP / IEEE 1588).
//!
//! # Safety
//!
//! All types are Plain Old Data (POD): no pointers, no fat pointers,
//! no vtables, no custom `Drop`. All fields are primitives or fixed-size
//! arrays of primitives. This guarantees zero-copy transfer through
//! iceoryx2 shared memory.
//!
//! The crate is `no_std` compatible (optional `std` feature for `proptest`).
//!
//! # Types
//!
//! | Module | Key types | Purpose |
//! |---|---|---|
//! | [`frame`] | `RawFrameV1` | Video frame header (32 bytes) — published by ingest |
//! | [`detection`] | `DetectionV1`, `DetectionBatchV1` | Bounding box detections (max 128) |
//! | [`pose`] | `PoseV1`, `PoseBatchV1` | COCO-17 keypoints (max 32 poses) |
//! | [`segmentation`] | `SegmentV1`, `SegmentationBatchV1` | Instance masks (RLE/CompactMask) |
//! | [`entity`] | `EntityV1`, `EntityBatchV1` | Tracked entities (HeaderTail wire, max 16) |
//! | [`tracked_detection`] | `TrackedDetectionV1` | Tracker-internal per-track output (no wire channel) |
//! | [`scene_msg`] | `SceneMsgV1`, `SceneEntityV1`, `EntityRole` | Spatial scene state |
//! | [`event`] | `SceneEventV1`, `SceneEventType` | Clinical events (PatientInBed, FallDetected, ...) |
//! | [`health`] | `HeartbeatV1` | Liveness heartbeat (hang detection) |
//! | [`pulse`] | `PulseSnapshotV1`, `HistogramSnapshotV1` | Self-describing telemetry snapshot |
//! | [`roi`] | `RoiConfigV1`, `ZoneV1` | Region-of-interest configuration |
//! | [`bbox`] | `BboxV1` | Shared bounding-box utilities |

#![cfg_attr(not(feature = "std"), no_std)]
// Unsafe is allowed ONLY for impl Send+Sync on #[repr(C)] POD types.
// Each block must have a // SAFETY: comment. New unsafe requires review.
#![deny(unsafe_code)]

/// Trait for wire types that carry a schema version field.
///
/// Enables centralized bounds + alignment + schema validation via
/// [`mana_bus::SliceSubscriber::receive_latest_checked`].
///
/// Every `#[repr(C)]` publishable type that has a `schema_version` field
/// SHOULD implement this trait. The trait is the uapi contract: consumers
/// use the trait method, not the raw field, so a future layout change
/// (e.g. `u32` → `u16`) is encapsulated behind one impl.
pub trait SchemaVersioned: bytemuck::Pod {
    /// The schema version this binary was compiled against.
    const CURRENT_SCHEMA_VERSION: u32;
    /// Returns the schema version embedded in this wire message.
    fn schema_version(&self) -> u32;
}

/// Nanoseconds since the Unix epoch (1970-01-01T00:00:00Z), safe for the
/// wire-format `timestamp_ns: i64` fields.
///
/// Uses `i64::try_from(u128)` instead of `as i64` to document the
/// truncation contract — `u128` nanosecond values fit in `i64` until
/// June 2262, well past the expected lifetime of this wire format.
///
/// Returns `0` if the system clock is before the Unix epoch (pathological:
/// broken RTC, fuzzing, VM clock skew). Callers that require distinct
/// handling for this case should use `SystemTime` directly.
#[cfg(feature = "std")]
pub fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Monotonic nanosecond clock for ordering and duration measurement.
///
/// Unlike [`now_ns`] (wall-clock, which can jump backwards on an NTP step or a
/// corrected RTC), this is backed by a process-start `Instant` epoch and never
/// goes backwards. Use it for event ordering, latency measurement, and anything
/// that must stay correct across clock adjustments.
///
/// The epoch is per-process, so values are only comparable within the same
/// process — they are NOT a wall-clock timestamp and must not be put on the wire
/// as one.
#[cfg(feature = "std")]
pub fn now_mono_ns() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Plausible upper bound for an end-to-end pipeline latency: 1 hour in ns.
/// A measured delta outside `[0, this]` is a clock anomaly, not real latency.
pub const MAX_PLAUSIBLE_LATENCY_NS: i64 = 3_600_000_000_000;

/// Microseconds elapsed from a wire `timestamp_ns` ([`now_ns`], `CLOCK_REALTIME`)
/// to now — **hardened against the wall clock stepping** (NTP correction, leap
/// second, RTC fix).
///
/// End-to-end latency is inherently cross-process, so it can't use the
/// per-process [`now_mono_ns`] epoch; it must diff two wall-clock readings. A
/// clock step between producer and consumer then yields a negative delta (folds
/// to a false `0` under `saturating_sub`) or an implausible spike (poisons the
/// p99). Returns `None` for any delta outside `[0, MAX_PLAUSIBLE_LATENCY_NS]` so
/// the caller can count it as an anomaly instead of recording garbage in a
/// latency histogram. This is the right fix until a boot-monotonic wire
/// timestamp lands (a wire BC — see `10-breaking-changes.md`).
#[cfg(feature = "std")]
pub fn elapsed_us_since(timestamp_ns: i64) -> Option<u64> {
    let delta = now_ns().checked_sub(timestamp_ns)?;
    if (0..=MAX_PLAUSIBLE_LATENCY_NS).contains(&delta) {
        Some((delta / 1000) as u64)
    } else {
        None
    }
}

pub mod bbox;
pub mod ctl;
pub mod detection;
pub mod entity;
pub mod event;
pub mod frame;
pub mod health;
pub mod pose;
pub mod pulse;
pub mod roi;
pub mod scene_msg;
pub mod segmentation;
pub mod tracked_detection;
pub mod world_event;

#[cfg(all(test, feature = "std"))]
mod proptest;

#[cfg(all(test, feature = "std"))]
mod clock_tests {
    use super::*;

    #[test]
    fn elapsed_us_recent_is_some_and_small() {
        // A timestamp ~1 ms in the past yields a small, present latency.
        let ts = now_ns() - 1_000_000;
        let us = elapsed_us_since(ts).expect("recent timestamp is plausible");
        assert!(us < 60_000_000, "≈1ms should not read as minutes ({us}us)");
    }

    #[test]
    fn elapsed_us_future_timestamp_is_none() {
        // Producer clock ahead of consumer (backward step on the reader): the
        // delta is negative → anomaly, not a false 0.
        let ts = now_ns() + 10_000_000_000;
        assert_eq!(elapsed_us_since(ts), None);
    }

    #[test]
    fn elapsed_us_implausibly_old_is_none() {
        // A forward clock jump inflates the delta past the plausible bound.
        let ts = now_ns() - (MAX_PLAUSIBLE_LATENCY_NS + 1);
        assert_eq!(elapsed_us_since(ts), None);
    }
}

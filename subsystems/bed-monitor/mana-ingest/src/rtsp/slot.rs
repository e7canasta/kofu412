// mana-ingest/src/rtsp/slot.rs — Producer/consumer frame handoff
// =======================================================================
// A background thread owns the retina Session (which is !Send) and produces
// decoded frames into the shared slot; the main thread consumes them via an
// async Notify.
//
// Shared state contract:
//   Producer: lock → write (header, pixels) tuple → increment generation → notify_one
//   Consumer: check generation (lock-free) → if new, lock once → take frame → return
//
// Lock ordering: there is exactly one Mutex (data), so no ordering conflicts exist.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mana_pulse::CounterHandle;
use mana_types::frame::{PixelFormat, RawFrameV1};

use crate::buffer_pool::BufferPool;

/// Sentinel stored in [`RtspSlot::fps`] until the SDP framerate is known.
pub(crate) const FPS_UNSET: u32 = u32::MAX;

/// Sink for decoded frames — decouples the decode pipeline from the concrete
/// shared slot. The decoder acquires a pooled buffer, fills it with scaled
/// pixels, and publishes a frame; it never needs to know about generations,
/// notifies, or atomics.
pub(crate) trait FrameSink {
    /// Borrow a reusable pixel buffer from the pool (or a fresh one).
    fn acquire_buf(&self) -> Vec<u8>;
    /// Publish a fully-decoded frame to consumers.
    fn publish(&self, header: RawFrameV1, pixels: Vec<u8>);
    /// Output pixel format the consumer expects.
    fn pixel_format(&self) -> PixelFormat;
}

pub(crate) struct RtspSlot {
    /// Single lock holding the latest decoded (header, pixels) pair.
    /// The producer writes a full frame atomically; the consumer reads atomically.
    ///
    /// Poison recovery: [`put`] replaces the entire value in one assignment
    /// (`*guard = Some((hdr, px))`). If the producer panics mid-`put`, the
    /// guard was either not yet assigned (→ `None`, safe) or already assigned
    /// (→ `Some(frame)`, consistent). The consumer uses `take()` which always
    /// replaces with `None`, so the invariant holds even after poison recovery.
    /// Same pattern applies to `error` (string-only, no structural invariants).
    pub(crate) data: Mutex<Option<(RawFrameV1, Vec<u8>)>>,
    pub(crate) buf_pool: BufferPool,
    /// Monotonic generation counter — [`Release`] on write, [`Acquire`] on read.
    /// Synchronises the producer's frame write with the consumer's observation:
    /// the consumer sees the frame header + pixels iff it sees gen ≥ its last read.
    pub(crate) generation: AtomicU64,
    pub(crate) notify: tokio::sync::Notify,
    pub(crate) error: Mutex<Option<String>>,
    pub(crate) alive: AtomicBool,
    /// Camera framerate encoded as `f32::to_bits`, or [`FPS_UNSET`] if unknown.
    fps: AtomicU32,
    pixel_format: PixelFormat,
    /// Frames produced but overwritten before the consumer read them — the
    /// producer outpaced the consumer (backpressure / starved main loop).
    frames_dropped: CounterHandle,
}

/// Lock a slot mutex, recovering from poison. A poisoned mutex means a thread
/// panicked *while holding the lock* — an event worth surfacing, not a silent
/// `into_inner()`. The slot's payloads are plain `Option`s with no cross-field
/// invariant, so recovery is safe: log it (once — `clear_poison` resets the flag
/// so the next lock succeeds cleanly) and keep serving frames instead of
/// wedging the stream.
pub(crate) fn lock_recover<'a, T>(m: &'a Mutex<T>, what: &str) -> std::sync::MutexGuard<'a, T> {
    m.lock().unwrap_or_else(|p| {
        tracing::warn!(mutex = what, "RTSP slot mutex poisoned (a thread panicked holding it) — recovering");
        m.clear_poison();
        p.into_inner()
    })
}

impl RtspSlot {
    pub(crate) fn new(pixel_format: PixelFormat) -> Self {
        Self {
            data: Mutex::new(None),
            buf_pool: BufferPool::new(3),
            generation: AtomicU64::new(0),
            notify: tokio::sync::Notify::new(),
            error: Mutex::new(None),
            alive: AtomicBool::new(true),
            fps: AtomicU32::new(FPS_UNSET),
            pixel_format,
            frames_dropped: mana_pulse::counter("rtsp.frames_dropped"),
        }
    }

    fn put(&self, header: RawFrameV1, pixels: Vec<u8>) {
        {
            let mut guard = lock_recover(&self.data, "data");
            if guard.is_some() {
                // Previous frame never consumed — count it as dropped.
                self.frames_dropped.inc();
            }
            *guard = Some((header, pixels));
        }
        self.generation.fetch_add(1, Ordering::Release);
        self.notify.notify_one();
    }

    /// Surface a fatal/terminal error to the consumer side ([`next_frame`]).
    pub(crate) fn set_error(&self, msg: String) {
        lock_recover(&self.error, "error").replace(msg);
    }

    /// Store the camera framerate reported by the RTSP SDP.
    pub(crate) fn store_fps(&self, fps: f32) {
        self.fps.store(f32::to_bits(fps), Ordering::Release);
    }

    /// Read the camera framerate, returning 0 when unknown/variable.
    pub(crate) fn load_fps(&self) -> u32 {
        let bits = self.fps.load(Ordering::Acquire);
        if bits == FPS_UNSET {
            0
        } else {
            f32::from_bits(bits) as u32
        }
    }
}

impl FrameSink for RtspSlot {
    fn acquire_buf(&self) -> Vec<u8> {
        self.buf_pool.acquire()
    }

    fn publish(&self, header: RawFrameV1, pixels: Vec<u8>) {
        self.put(header, pixels);
    }

    fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
}

/// Result of connecting to an RTSP stream — bundles the shared slot,
/// background thread handle, and stop signal for clean shutdown.
pub(crate) struct RtspConnection {
    pub(crate) slot: Arc<RtspSlot>,
    pub(crate) thread: std::thread::JoinHandle<()>,
    pub(crate) stop_flag: Arc<AtomicBool>,
}

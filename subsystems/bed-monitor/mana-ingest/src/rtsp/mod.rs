// mana-ingest/src/rtsp/ — RTSP source via retina + ffmpeg H.264 decode
// =======================================================================
// Architecture: A background thread owns the retina Session (which is !Send)
// and runs its own tokio current-thread runtime. Decoded frames are placed in
// a shared slot that the main thread reads via async Notify.
//
// Module layout:
//   config        — RtspSourceConfig
//   slot          — RtspSlot producer/consumer handoff + FrameSink trait
//   supervisor    — connect(): background thread, reconnect/backoff, panic
//   session       — establish() + pump(): one RTSP session lifecycle
//   decode        — H264Decoder backends (software/vaapi) + scale pipeline
//   h264          — Annex-B IDR detection
//   error_window  — sliding-window error rate
//
// This module exposes the `RtspSource` facade implementing `FrameDecoder`.
mod config;
mod decode;
mod error_window;
mod h264;
mod session;
mod slot;
mod supervisor;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use mana_types::frame::PixelFormat;
use mana_video::{DecodedFrame, FrameDecoderError};

pub(crate) use config::RtspSourceConfig;
use slot::RtspSlot;

pub(crate) struct RtspSource {
    pub(crate) slot: Arc<RtspSlot>,
    stop_flag: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    last_generation: u64,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
}

impl Drop for RtspSource {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.slot.notify.notify_one();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl RtspSource {
    pub fn new(cfg: &RtspSourceConfig) -> Self {
        // pixel_format is validated at config load (IngestConfig::validate), so
        // a parse failure here is a broken invariant, not user error.
        let pf = crate::source::parse_pixel_format(&cfg.pixel_format)
            .map(|(pf, _)| pf)
            .expect("pixel_format validated at config load");

        let conn = supervisor::connect(cfg);

        Self {
            slot: conn.slot,
            stop_flag: conn.stop_flag,
            thread: Some(conn.thread),
            last_generation: 0,
            width: cfg.width,
            height: cfg.height,
            pixel_format: pf,
        }
    }
}

impl mana_video::FrameDecoder for RtspSource {
    async fn next_frame(&mut self) -> Result<DecodedFrame, FrameDecoderError> {
        const NOTIFY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
        loop {
            if let Some(err) = slot::lock_recover(&self.slot.error, "error").take() {
                return Err(FrameDecoderError::Rtsp(err));
            }
            if !self.slot.alive.load(Ordering::Acquire) {
                return Err(FrameDecoderError::EndOfStream);
            }

            let gen = self.slot.generation.load(Ordering::Acquire);
            if gen > self.last_generation {
                let mut guard = slot::lock_recover(&self.slot.data, "data");
                if let Some((header, pixels)) = guard.take() {
                    self.last_generation = gen;
                    return Ok(DecodedFrame { header, pixels });
                }
            }

            match tokio::time::timeout(NOTIFY_TIMEOUT, self.slot.notify.notified()).await {
                Ok(()) => {}
                Err(_elapsed) => {
                    return Err(FrameDecoderError::Rtsp(
                        "connection timeout — no frame received for 30s".into(),
                    ));
                }
            }
        }
    }

    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
    fn fps(&self) -> u32 {
        self.slot.load_fps()
    }
}

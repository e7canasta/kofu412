// mana-ingest — Video Source → iceoryx2 "Frame"
// =======================================================
// Responsibility: Read frames from a video source (file or RTSP),
// decode them to RGB, and publish them on the iceoryx2 "Frame" service.
//
// This is the sensor driver of the operating system. It is the only place
// where pixel data enters shared memory. All downstream consumers read
// that same SHM chunk — zero copies after this point.
//
// Architecture Decision (0002): Single process, async tokio runtime.
// The RTSP source needs async I/O via its background thread; the file
// source uses ffmpeg-next which has its own internal threading.
// Publishing to iceoryx2 is synchronous (lock-free SHM write).
//
// # Safety
//
// Unsafe is confined to rtsp.rs (VA-API hardware decoder FFI) and source.rs
// (unsafe impl Send for ffmpeg-owned buffers). All blocks carry SAFETY
// documentation and are explicitly allowed. The rest of the crate is safe Rust.
#![deny(unsafe_code)]

mod buffer_pool;
mod config;
mod publisher;
mod rtsp;
mod source;

use clap::Parser;
use mana_video::{DecodedFrame, FrameDecoder};

#[derive(Parser)]
#[command(name = "mana-ingest", about = "Video source → iceoryx2 Frame")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    mana_component::graceful_shutdown::install_handlers();
    mana_pulse::clear_reconfigure();

    let args = Args::parse();
    let cfg = config::IngestConfig::from_file(&args.config)?;

    // ── Pulse observability ──────────────────────────────
    let pulse_service = mana_bus::Topic::<mana_types::pulse::PulseSnapshotV1>::service(&cfg.bus.service_prefix).name().to_string();
    let _pulse = mana_pulse::init("mana-ingest", &pulse_service);
    let pulse_ingested = mana_pulse::counter("frames.ingested");
    let pulse_published = mana_pulse::counter("frames.published");
    let pulse_eof = mana_pulse::counter("frames.eof");
    let pulse_decode_errors = mana_pulse::counter("decode.errors");
    let pulse_publish_errors = mana_pulse::counter("publish.errors");

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;

    rt.block_on(async move {
        let (w, h, pf) = cfg.source.frame_dims();
        let bus = publisher::FramePublisher::new(&cfg.bus, cfg.qos.profile_for("Frame"), w, h, pf)?;
        let mut src = source::open(&cfg.source)?;

        tracing::info!(stream = %cfg.stream.id, "mana-ingest started");

        let ingest_loop = async {
            loop {
                if mana_pulse::is_shutdown_requested() {
                    tracing::info!("shutdown requested — stopping ingest");
                    break;
                }
                // Per-iteration safety guard: on Drop it pings the watchdog
                // and publishes readiness. `produced()` is called only on a
                // successful frame publish — a decoder stuck in an error
                // retry loop correctly reports ready=false (it used to default
                // to ready=true and mask the stall).
                let mut tick = mana_pulse::Tick::begin();
                let frame = match src.next_frame().await {
                    Ok(frame) => frame,
                    Err(mana_video::FrameDecoderError::EndOfStream) => {
                        pulse_eof.inc();
                        tracing::info!("video source exhausted");
                        break;
                    }
                    Err(e) => {
                        pulse_decode_errors.inc();
                        tracing::error!(error = %e, "frame source error — retrying");
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                        continue;
                    }
                };
                pulse_ingested.inc();
                match bus.publish(&frame) {
                    Ok(_) => {
                        pulse_published.inc();
                        tick.produced();
                    }
                    Err(e) => {
                        pulse_publish_errors.inc();
                        tracing::error!(error = %e, "frame publish error — frame dropped");
                    }
                }
                // Destructure the frame to reclaim the pixel buffer for the
                // pool — eliminates the 6 MB allocation churn on every frame.
                let DecodedFrame { header: _, pixels } = frame;
                src.reclaim_pixels(pixels);
                // Rate limit to the configured max_fps. Without this, the decoder
                // runs at full CPU speed and publishes frames as fast as it can.
                // If the source doesn't report FPS (e.g. live RTSP), cap at max_fps.
                // Cap at max_fps even if the camera reports higher — downstream
                // consumers (iceoryx2 SHM, ML models) have limits.
                let max_fps = cfg.max_fps;
                let src_fps = if src.fps() > 0 {
                    src.fps().min(max_fps)
                } else {
                    max_fps
                };
                tokio::time::sleep(std::time::Duration::from_secs_f32(1.0 / src_fps as f32)).await;
                // `tick` drops here → main_loop_ping() (+ mark_produced() on publish).
            }
            Ok::<_, anyhow::Error>(())
        };

        tokio::select! {
            result = ingest_loop => { result?; }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("SIGINT — shutting down");
            }
        }

        Ok::<_, anyhow::Error>(())
    })
}

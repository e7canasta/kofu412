// mana-bag/src/play.rs — Frame replay ("rosbag play").
// =====================================================
// Sources:
//   --scenario <dir>   replay pre-recorded .raw frames
//   --image <file.jpg> publish a single still image in a loop

use anyhow::{Context, Result};
use clap::Parser;
use mana_bus::{current_node, SlicePublisher};
use mana_types::frame::{PixelFormat, RawFrameV1};
use mana_video::raw::RawFrameReader;
use mana_video::{DecodedFrame, FrameDecoder};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
pub struct Args {
    /// Replay a recorded scenario directory of .raw frames.
    #[arg(long)]
    pub scenario: Option<PathBuf>,

    /// Publish a single still image (JPEG/PNG) in a loop.
    #[arg(long)]
    pub image: Option<PathBuf>,

    #[arg(long, default_value = "1.0")]
    pub speed: f32,

    #[arg(long)]
    pub r#loop: bool,

    #[arg(long, default_value = "mana")]
    pub service_prefix: String,

    #[arg(long, default_value = "0")]
    pub max_frames: u64,

    /// Frames per second for the --image source.
    #[arg(long, default_value = "10")]
    pub fps: u32,
}

pub async fn run(args: Args) -> Result<()> {
    match (&args.image, &args.scenario) {
        (Some(image), _) => run_image(image, &args).await,
        (None, Some(scenario)) => run_scenario(scenario.clone(), &args).await,
        (None, None) => anyhow::bail!("provide --image <file> or --scenario <dir>"),
    }
}

// ── Iceoryx2 Frame publisher ──────────────────────────────

fn create_publisher(prefix: &str, width: u32, height: u32) -> Result<SlicePublisher> {
    let service_name = format!("{prefix}/Frame");
    let pixel_bytes = (width as usize) * (height as usize) * 3; // worst-case RGB8
    let node = current_node();
    let publisher = SlicePublisher::for_type::<RawFrameV1>(node, &service_name, pixel_bytes)
        .context("create Frame publisher")?;

    tracing::info!(service = %service_name, pixel_bytes, "iceoryx2 Frame publisher ready");
    Ok(publisher)
}

fn publish(publisher: &SlicePublisher, frame: &DecodedFrame) -> Result<()> {
    let header_bytes: &[u8] = bytemuck::bytes_of(&frame.header);
    let total = header_bytes.len() + frame.pixels.len();

    let mut sample = publisher.loan_slice(total)?;
    let buf = sample.payload_mut();
    buf[..header_bytes.len()].copy_from_slice(header_bytes);
    buf[header_bytes.len()..].copy_from_slice(&frame.pixels);
    sample.send()?;

    tracing::debug!(frame_id = frame.header.frame_id, bytes = total, "frame published");
    Ok(())
}

// ── Still-image source ────────────────────────────────────

async fn run_image(image: &std::path::Path, args: &Args) -> Result<()> {
    let rgb = image::open(image)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    let pixels = rgb.into_raw();

    let publisher = create_publisher(&args.service_prefix, w, h)?;

    let _pulse = mana_pulse::init("mana-bag", &format!("{}/Pulse", args.service_prefix));

    let fps = args.fps.max(1);
    let frame_delay = Duration::from_secs_f32(1.0 / (fps as f32 * args.speed.max(0.01)));

    tracing::info!(?image, width = w, height = h, fps, "replay (image) starting");

    let mut frame_id = 0u64;
    loop {
        if args.max_frames > 0 && frame_id >= args.max_frames {
            tracing::info!(frames = frame_id, "max_frames reached, stopping");
            break;
        }
        let header = RawFrameV1 {
            frame_id,
            timestamp_ns: frame_id as i64 * 1_000_000_000 / fps as i64,
            width: w,
            height: h,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        let frame = DecodedFrame { header, pixels: pixels.clone() };
        publish(&publisher, &frame)?;
        frame_id += 1;
        tokio::time::sleep(frame_delay).await;
    }
    Ok(())
}

// ── Scenario source ───────────────────────────────────────

async fn run_scenario(scenario: PathBuf, args: &Args) -> Result<()> {
    let mut decoder = RawFrameReader::new(&scenario.to_string_lossy(), args.r#loop)?;

    tracing::info!(
        frames = decoder.frame_count(),
        width = decoder.width(),
        height = decoder.height(),
        fps = decoder.fps(),
        speed = args.speed,
        "replay (scenario) starting"
    );

    let publisher = create_publisher(&args.service_prefix, decoder.width(), decoder.height())?;

    let _pulse = mana_pulse::init("mana-bag", &format!("{}/Pulse", args.service_prefix));

    let frame_delay = Duration::from_secs_f32(1.0 / (decoder.fps() as f32 * args.speed));
    let mut frames_sent = 0u64;

    loop {
        if args.max_frames > 0 && frames_sent >= args.max_frames {
            break;
        }
        match decoder.next_frame().await {
            Ok(frame) => {
                publish(&publisher, &frame)?;
                frames_sent += 1;
            }
            Err(mana_video::FrameDecoderError::EndOfStream) => {
                tracing::info!("source exhausted after {frames_sent} frames");
                break;
            }
            Err(e) => return Err(anyhow::anyhow!("frame decode error: {e}")),
        }
        tokio::time::sleep(frame_delay).await;
    }
    Ok(())
}

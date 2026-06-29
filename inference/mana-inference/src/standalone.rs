// mana-inference-standalone — offline tester for the Driver/Dialect path.
// ========================================================================
// Runs the SAME factory + `infer_frame` the live `mana-inference` service runs,
// but on a single image and WITHOUT iceoryx2. Supports detect, pose, segment.
//
// Usage:
//   cargo run -p mana-inference --bin mana-inference-standalone -- \
//     --task detect --config config/test-rfdetr-detect.toml --image media/101.jpg
#![forbid(unsafe_code)]

use anyhow::Context;
use clap::Parser;
use mana_inference::factory;
use mana_runtime::{infer_frame, InferenceTiming, ScratchBufs, ServiceConfig};
use mana_types::frame::{PixelFormat, RawFrameV1};
use mana_yolo::config::{DetectConfig, PoseConfig, SegmentConfig};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "mana-inference-standalone",
    about = "Offline tester: runs the factory's Driver+Dialect on one image"
)]
struct Args {
    #[arg(long, default_value = "detect")]
    task: String,
    #[arg(long)]
    config: String,
    #[arg(long)]
    image: PathBuf,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    mana_ort::init("mana-inference-standalone")?;

    match args.task.as_str() {
        "detect" => run_detect(&args.config, &args.image),
        "pose" => run_pose(&args.config, &args.image),
        "segment" => run_segment(&args.config, &args.image),
        other => anyhow::bail!("unknown --task '{other}' (detect | pose | segment)"),
    }
}

// ── Detect ──────────────────────────────────────────────────────

fn run_detect(config_path: &str, image_path: &PathBuf) -> anyhow::Result<()> {
    let cfg = DetectConfig::from_file(config_path)?;
    let (pixels, header) = load_image(image_path)?;

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_detect_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Detection")
        .with_roi(cfg.roi());

    let batch = infer_frame(driver.as_mut(), dialect.as_mut(), &svc, &header, &pixels, &mut ScratchBufs { crop: Vec::new(), tensor: Vec::new() }, &InferenceTiming::off())?
        .ok_or_else(|| anyhow::anyhow!("too few output heads"))?;

    println!("{} detections", batch.count);
    for det in batch.detections.iter().take(batch.count as usize) {
        println!(
            "  class={:<3} conf={:.3} box=({:.3},{:.3},{:.3},{:.3})",
            det.class_id, det.confidence, det.cx, det.cy, det.w, det.h
        );
    }
    Ok(())
}

// ── Pose ────────────────────────────────────────────────────────

fn run_pose(config_path: &str, image_path: &PathBuf) -> anyhow::Result<()> {
    let cfg = PoseConfig::from_file(config_path)?;
    let (pixels, header) = load_image(image_path)?;

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_pose_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Pose")
        .with_roi(cfg.roi());

    let batch = infer_frame(driver.as_mut(), dialect.as_mut(), &svc, &header, &pixels, &mut ScratchBufs { crop: Vec::new(), tensor: Vec::new() }, &InferenceTiming::off())?
        .ok_or_else(|| anyhow::anyhow!("too few output heads"))?;

    println!("{} poses", batch.count);
    for pose in batch.poses.iter().take(batch.count as usize) {
        let valid = pose.keypoints.iter().filter(|k| k.confidence > 0.0).count();
        println!("  conf={:.3} valid_kp={}", pose.confidence, valid);
    }
    Ok(())
}

// ── Segment ─────────────────────────────────────────────────────

fn run_segment(config_path: &str, image_path: &PathBuf) -> anyhow::Result<()> {
    let cfg = SegmentConfig::from_file(config_path)?;
    let (pixels, header) = load_image(image_path)?;

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_segment_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Segmentation")
        .with_roi(cfg.roi());

    let batch = infer_frame(driver.as_mut(), dialect.as_mut(), &svc, &header, &pixels, &mut ScratchBufs { crop: Vec::new(), tensor: Vec::new() }, &InferenceTiming::off())?
        .ok_or_else(|| anyhow::anyhow!("too few output heads"))?;

    println!("{} segments", batch.count);
    for seg in batch.segments.iter().take(batch.count as usize) {
        println!("  class={:<3} conf={:.3}", seg.class_id, seg.confidence);
    }
    Ok(())
}

// ── Image loading ───────────────────────────────────────────────

fn load_image(path: &PathBuf) -> anyhow::Result<(Vec<u8>, RawFrameV1)> {
    let rgb = image::open(path)
        .with_context(|| format!("cannot open image: {}", path.display()))?
        .to_rgb8();
    let (w, h) = rgb.dimensions();
    let pixels = rgb.as_raw().to_vec();
    let header = RawFrameV1 {
        frame_id: 0,
        timestamp_ns: 0,
        width: w,
        height: h,
        pixel_format: PixelFormat::Rgb8 as u32,
    };
    Ok((pixels, header))
}

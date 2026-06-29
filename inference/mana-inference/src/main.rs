// mana-inference — the unified inference engine binary.
// ======================================================
// Mounts a Driver (backend) + Dialect (family/task) chosen by the stream TOML
// onto the Engine superloop. Replaces the ~9 per-(family×task) binaries with one
// configurable process — "al runtime se le monta el backend". One model per
// process (ADR-0003) is still the default DEPLOYMENT policy decided by mana-boot,
// not a code constraint.
#![forbid(unsafe_code)]

use clap::Parser;
use mana_bus::current_node;
use mana_inference::factory;
use mana_runtime::{run_dialect_service, run_segment_service, ServiceConfig};
use mana_yolo::config::{DetectConfig, PoseConfig, PulseTimeouts, SegmentConfig};

/// Apply per-component `/Pulse` staleness windows from the stream TOML. A slow
/// CPU inference tick can legitimately exceed the 5 s default and would
/// otherwise be falsely escalated by the watchdog; 0 keeps the default.
fn apply_pulse_timeouts(t: PulseTimeouts) {
    if t.readiness_secs > 0 {
        mana_pulse::set_readiness_timeout_secs(t.readiness_secs);
    }
    if t.liveness_secs > 0 {
        mana_pulse::set_main_loop_timeout_secs(t.liveness_secs);
    }
}

#[derive(Parser)]
#[command(
    name = "mana-inference",
    about = "Unified inference engine: mounts driver+dialect from stream TOML"
)]
struct Args {
    #[arg(long)]
    config: String,
    #[arg(long, default_value = "detect")]
    task: String,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    mana_component::graceful_shutdown::install_handlers();
    mana_pulse::clear_reconfigure();
    let args = Args::parse();

    match args.task.as_str() {
        "detect" => run_detect(&args.config),
        "pose" => run_pose(&args.config),
        "segment" => run_segment(&args.config),
        other => anyhow::bail!("unknown --task '{other}' (detect | pose | segment)"),
    }
}

fn run_detect(config_path: &str) -> anyhow::Result<()> {
    let cfg = DetectConfig::from_file(config_path)?;
    tracing::info!(
        backend = cfg.backend(),
        family = cfg.family(),
        device = cfg.device().as_str(),
        model = %cfg.model_path(),
        "mana-inference: mounting detect slot"
    );

    mana_ort::init("mana-inference")?;

    let pulse_service = mana_bus::Topic::<mana_types::pulse::PulseSnapshotV1>::service(cfg.bus_prefix()).name().to_string();
    let _pulse = mana_pulse::init("mana-inference-detect", &pulse_service);
    apply_pulse_timeouts(cfg.pulse_timeouts());

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_detect_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Detection")
        .with_roi(cfg.roi())
        .with_output_qos(cfg.qos().profile_for("Detection"))
        .with_frame_qos(cfg.qos().profile_for("Frame"));
    let node = current_node();
    run_dialect_service(node, driver.as_mut(), dialect.as_mut(), &svc)
}

fn run_pose(config_path: &str) -> anyhow::Result<()> {
    let cfg = PoseConfig::from_file(config_path)?;
    tracing::info!(
        backend = cfg.backend(),
        family = cfg.family(),
        device = cfg.device().as_str(),
        model = %cfg.model_path(),
        "mana-inference: mounting pose slot"
    );

    mana_ort::init("mana-inference")?;

    let pulse_service = mana_bus::Topic::<mana_types::pulse::PulseSnapshotV1>::service(cfg.bus_prefix()).name().to_string();
    let _pulse = mana_pulse::init("mana-inference-pose", &pulse_service);
    apply_pulse_timeouts(cfg.pulse_timeouts());

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_pose_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Pose")
        .with_roi(cfg.roi())
        .with_output_qos(cfg.qos().profile_for("Pose"))
        .with_frame_qos(cfg.qos().profile_for("Frame"));
    let node = current_node();
    run_dialect_service(node, driver.as_mut(), dialect.as_mut(), &svc)
}

fn run_segment(config_path: &str) -> anyhow::Result<()> {
    let cfg = SegmentConfig::from_file(config_path)?;
    tracing::info!(
        backend = cfg.backend(),
        family = cfg.family(),
        device = cfg.device().as_str(),
        model = %cfg.model_path(),
        "mana-inference: mounting segment slot"
    );

    mana_ort::init("mana-inference")?;

    let pulse_service = mana_bus::Topic::<mana_types::pulse::PulseSnapshotV1>::service(cfg.bus_prefix()).name().to_string();
    let _pulse = mana_pulse::init("mana-inference-segment", &pulse_service);
    apply_pulse_timeouts(cfg.pulse_timeouts());

    let mut driver = factory::build_driver(cfg.backend(), cfg.model_path(), cfg.device())?;
    let mut dialect = factory::build_segment_dialect(cfg.family(), &cfg, driver.as_ref())?;
    let svc = ServiceConfig::new(cfg.input_w(), cfg.input_h(), cfg.bus_prefix(), "Segmentation")
        .with_roi(cfg.roi())
        .with_output_qos(cfg.qos().profile_for("Segmentation"))
        .with_frame_qos(cfg.qos().profile_for("Frame"));
    let node = current_node();
    run_segment_service(node, driver.as_mut(), dialect.as_mut(), &svc)
}

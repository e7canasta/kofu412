// mana-viz — Rerun visualization consumer
// =======================================================
// Subscribes to ALL services and renders them in Rerun.
// This is a read-only consumer. If it's not running, the
// pipeline continues unaffected.
//
// Entity hierarchy:
//   /stream/{id}/camera/frame        ← RawFrameV1 (image)
//   /stream/{id}/Entity              ← EntityBatchV1 (tracked entities, ADR-005)
//   /stream/{id}/pose/keypoints      ← PoseBatchV1 (points)
//   /stream/{id}/segmentation/masks  ← SegmentationBatchV1 (stub)
//   /stream/{id}/scene/events        ← SceneEventV1 (text log)
//
// # Safety
// Rerun SDK uses its own FFI. All unsafe is confined to the rerun crate.
#![forbid(unsafe_code)]

use clap::Parser;
use mana_bus::{current_node, SliceSubscriber};
use mana_types::entity::EntityBatchV1;
use mana_types::event::SceneEventV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;
use std::time::Duration;

/// Sleep between loop iterations — short enough for real-time at any fps.
/// Keep-last QoS: we want the freshest frame, not every frame.
const POLL_IDLE: Duration = Duration::from_millis(10);

mod config;
mod viewer;

#[derive(Parser)]
#[command(name = "mana-viz", about = "Rerun visualization consumer")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    let cfg = config::VizConfig::from_file(&args.config)?;

    tracing::info!(
        stream = %cfg.stream.id,
        rerun_addr = %cfg.rerun_addr(),
        record = cfg.record(),
        "mana-viz starting"
    );

    let pulse_service = format!("{}/Pulse", cfg.bus.service_prefix);
    let _pulse = mana_pulse::init("mana-viz", &pulse_service);

    let mut viewer = viewer::RerunViewer::new(&cfg)?;

    let node = current_node();

    let prefix = &cfg.bus.service_prefix;
    let frame_topic = format!("{prefix}/Frame");
    let entity_topic = format!("{prefix}/Entity");
    // Match the actual producer service names: mana-inference publishes
    // PoseBatchV1 on {prefix}/Pose and SegmentationBatchV1 on {prefix}/Segmentation
    // (ServiceConfig output_service = "{prefix}/{task}"). The old
    // "pose/keypoints" / "segmentation/masks" names matched no publisher, so
    // these subscriptions were silently dead.
    let pose_topic = format!("{prefix}/Pose");
    let seg_topic = format!("{prefix}/Segmentation");
    let scene_topic = format!("{prefix}/SceneEvent");

    // Per-topic QoS (ADR-016): resolve by logical topic name. For shared topics
    // (Frame/Entity/SceneEvent) this must match the producer's profile — both
    // read the same propagated [qos] section, so they agree.
    let frame_sub = SliceSubscriber::for_type_with_qos::<RawFrameV1>(node, &frame_topic, cfg.qos.profile_for("Frame"))?;
    let entity_sub = SliceSubscriber::for_type_with_qos::<EntityBatchV1>(node, &entity_topic, cfg.qos.profile_for("Entity"))?;
    let pose_sub = SliceSubscriber::for_type_with_qos::<PoseBatchV1>(node, &pose_topic, cfg.qos.profile_for("Pose"));
    let seg_sub = SliceSubscriber::for_type_with_qos::<SegmentationBatchV1>(node, &seg_topic, cfg.qos.profile_for("Segmentation"));
    let scene_sub = SliceSubscriber::for_type_with_qos::<SceneEventV1>(node, &scene_topic, cfg.qos.profile_for("SceneEvent"));

    tracing::info!(
        frame = %frame_topic, entity = %entity_topic,
        pose = pose_sub.is_ok(),
        seg = seg_sub.is_ok(),
        scene = scene_sub.is_ok(),
        "subscribed to services"
    );

    // Warn if ALL optional subscribers failed — the viewer runs degraded
    // with only Frame + Entity, which may look like a silent bug.
    if pose_sub.is_err() && seg_sub.is_err() && scene_sub.is_err() {
        tracing::warn!(
            "mana-viz running in DEGRADED mode — all optional services \
             (Pose, Segmentation, SceneEvent) failed to subscribe. \
             The viewer will only show frames and entities. \
             Check that scene-spatial and tracking are running."
        );
    }

    let mut tick = 0u64;
    loop {
        if mana_pulse::is_shutdown_requested() {
            tracing::info!("shutdown requested — stopping");
            return Ok(());
        }
        // Per-iteration guard: pings the watchdog on drop; readiness is
        // recorded only when a frame is actually logged this tick.
        let mut beat = mana_pulse::Tick::begin();

        // ── Frame (required) ──────────────────────────────
        match frame_sub.receive_latest() {
            Ok(Some(sample)) => {
                let data = sample.payload();
                let header_size = std::mem::size_of::<RawFrameV1>();
                if data.len() >= header_size {
                    if let Some(frame) = RawFrameV1::try_from_bytes(&data[..header_size]) {
                        let pixel_data = &data[header_size..];
                        if let Err(e) = viewer.log_frame(&frame, pixel_data) {
                            tracing::warn!(error = %e, "frame logging failed");
                        } else {
                            beat.produced();
                        }
                        tick += 1;
                    }
                }
            }
            Ok(None) => {}
            Err(e) => tracing::warn!(error = %e, "frame receive error"),
        }

        // ── Entity ────────────────────────────────────────
        match entity_sub.receive_latest() {
                Ok(Some(sample)) => {
                    match bytemuck::try_from_bytes::<EntityBatchV1>(sample.payload()) {
                        Ok(batch) => {
                            if let Err(e) = viewer.log_entities(batch) {
                                tracing::warn!(error = %e, "entity logging failed");
                            }
                        }
                        Err(e) => tracing::warn!(error = %e, "entity parse error"),
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(error = %e, "entity receive error"),
            }

        // ── Pose (optional) ───────────────────────────────
        if let Ok(ref sub) = pose_sub {
            match sub.receive_latest() {
                Ok(Some(sample)) => {
                    match bytemuck::try_from_bytes::<PoseBatchV1>(sample.payload()) {
                        Ok(batch) => {
                            if let Err(e) = viewer.log_poses(batch) {
                                tracing::warn!(error = %e, "pose logging failed");
                            }
                        }
                        Err(e) => tracing::warn!(error = %e, "pose parse error"),
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(error = %e, "pose receive error"),
            }
        }

        // ── Segmentation (optional) ───────────────────────
        if let Ok(ref sub) = seg_sub {
            match sub.receive_latest() {
                Ok(Some(sample)) => {
                    if let Some((batch, payloads)) = mana_types::segmentation::unpack_chunk(sample.payload()) {
                        if let Err(e) = viewer.log_segments(batch, &payloads) {
                            tracing::warn!(error = %e, "segment logging failed");
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(error = %e, "segment receive error"),
            }
        }

        // ── SceneEvent (optional) ─────────────────────────
        if let Ok(ref sub) = scene_sub {
            match sub.receive_latest() {
                Ok(Some(sample)) => {
                    let data = sample.payload();
                    if let Ok(event) = bytemuck::try_from_bytes::<SceneEventV1>(data) {
                        if let Err(e) = viewer.log_scene_event(event.event_type, event.frame_id) {
                            tracing::warn!(error = %e, "scene event logging failed");
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(error = %e, "scene event receive error"),
            }
        }

        if tick > 0 && tick.is_multiple_of(100) {
            tracing::info!(tick, "rendered");
        }

        viewer.tick()?;
        // `beat` drops at end of iteration → main_loop_ping() (+ readiness
        // if a frame was logged). Drop it before the idle sleep so liveness
        // is reported promptly.
        drop(beat);
        // Polling sleep (not blocking receive): keep-last QoS means we
        // want the freshest frame, not every frame. At 30 fps (33 ms budget),
        // 10 ms idle = 30% worst-case idle overhead — acceptable for a
        // read-only observer that must not backpressure the pipeline.
        std::thread::sleep(POLL_IDLE);
    }
}

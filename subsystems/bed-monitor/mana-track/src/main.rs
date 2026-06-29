// mana-track — Object tracker service
// =======================================================
// Subscribes to DetectionBatchV1, PoseBatchV1, and
// SegmentationBatchV1 on the iceoryx2 bus, associates
// detections across frames via IoU + Kalman smoothing +
// M-de-N confirmation, fuses pose keypoints and
// segmentation masks, and publishes consolidated
// EntityBatchV1 with variable-length tail.
//
// P1 (Entity Consolidation): publishes /Entity as a
// HeaderTail-coded Slice<u8> — the consolidated, role-free
// entity batch (ADR-005, ADR-006). /TrackedDetection is
// DEPRECATED (P1.5) — retained only for transitional backward
// compatibility; all consumers MUST use /Entity.
//
// P1.1 (Multi-Modal Fusion): subscribes to /Pose, assigns
// keypoints to tracks via bbox IoU.
//
// P1-post (Segmentation Fusion): subscribes to
// /Segmentation, assigns CompactMask payloads to tracks via
// bbox IoU, ships masks in the EntityBatchV1 variable tail.
//
// This is a read-only observer that adds temporal identity.
// If it's not running, raw detections still flow through
// the bus unaffected.
//
// Lifecycle is owned by `mana_component::run` — see the
// `ManaComponent` impl below. The framework enforces the
// per-iteration watchdog ping + readiness invariants.
#![forbid(unsafe_code)]

use anyhow::Context;
use clap::Parser;
use iceoryx2::node::Node;
use iceoryx2::service::ipc;
use mana_bus::{ManaBusError, SlicePublisher, SliceSubscriber};
use mana_component::ManaComponent;
use mana_pulse::{CounterHandle, HistogramHandle};
use mana_types::detection::DetectionBatchV1;
use mana_types::entity::EntityBatchV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::{unpack_chunk, SegmentationBatchV1};
use mana_track::config;
use mana_track::tracker::Tracker as Tkr;

#[derive(Parser)]
#[command(name = "mana-track",
    about = "Object tracker: Detection + Pose → Entity over iceoryx2")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    mana_component::run::<TrackComponent>()
}

/// Tracker component: fuses Detection + Pose + Segmentation into /Entity.
struct TrackComponent {
    detection_sub: SliceSubscriber,
    pose_sub: SliceSubscriber,
    segmentation_sub: SliceSubscriber,
    entity_publisher: SlicePublisher,
    tkr: Tkr,
    gauge: mana_track::scene_gauge::SceneGauge,

    pulse_detections: CounterHandle,
    pulse_schema_rejected: CounterHandle,
    pulse_pose: CounterHandle,
    pulse_segment: CounterHandle,
    pulse_entities: CounterHandle,
    pulse_latency: HistogramHandle,
    pulse_stage: HistogramHandle,

    last_frame_meta: Option<(u64, i64)>,
    last_data_time: Option<std::time::Instant>,
    starved: bool,
}

impl ManaComponent for TrackComponent {
    const NAME: &'static str = "mana-track";
    type Config = config::TrackConfig;

    fn configure() -> anyhow::Result<(Self::Config, String)> {
        let args = Args::parse();
        let cfg = config::TrackConfig::from_file(&args.config)?;
        if cfg.bus.backend != "iceoryx2" {
            anyhow::bail!(
                "unsupported bus.backend = \"{}\" — only \"iceoryx2\" is supported",
                cfg.bus.backend
            );
        }
        let prefix = cfg.bus.service_prefix.clone();
        Ok((cfg, prefix))
    }

    fn init(node: &Node<ipc::Service>, cfg: Self::Config) -> anyhow::Result<Self> {
        if let Err(errs) = cfg.tracker.validate() {
            for e in &errs {
                tracing::error!(error = %e, "tracker config validation failed");
            }
            anyhow::bail!("tracker config validation: {}", errs.join("; "));
        }
        let prefix = &cfg.bus.service_prefix;
        let detection_svc = format!("{prefix}/Detection");
        let pose_svc = format!("{prefix}/Pose");
        let segmentation_svc = format!("{prefix}/Segmentation");
        let entity_svc = format!("{prefix}/Entity");

        tracing::info!(
            prefix = %prefix,
            detection_svc = %detection_svc,
            pose_svc = %pose_svc,
            segmentation_svc = %segmentation_svc,
            entity_svc = %entity_svc,
            "mana-track wiring transport"
        );

        // ── Subscribe to raw detections (via mana-bus Slice<u8>) ──────
        // Per-topic QoS (ADR-016): resolve by logical topic name from [qos].
        let detection_sub = SliceSubscriber::for_type_with_qos::<DetectionBatchV1>(
            node, &detection_svc, cfg.qos.profile_for("Detection"))
            .context("subscribe /Detection")?;

        // ── Subscribe to pose keypoints (P1.1, Slice<u8>) ──────────────
        let pose_sub = SliceSubscriber::for_type_with_qos::<PoseBatchV1>(
            node, &pose_svc, cfg.qos.profile_for("Pose")).context("subscribe /Pose")?;

        // ── Subscribe to segmentation masks (P1-post) ────────
        let segmentation_sub = SliceSubscriber::for_type_with_qos::<SegmentationBatchV1>(
            node, &segmentation_svc, cfg.qos.profile_for("Segmentation"))
            .context("create segmentation SliceSubscriber")?;

        // ── Publish consolidated /Entity (P1 — HeaderTail wire) ──
        // Loan budget = header + per-entity mask budget × entity cap (~1 MiB).
        let entity_publisher = SlicePublisher::new_with_qos(
            node,
            &entity_svc,
            core::mem::align_of::<EntityBatchV1>(),
            Some(mana_track::tracker::ENTITY_BATCH_MAX_PAYLOAD),
            cfg.qos.profile_for("Entity"),
        )
        .context("create entity SlicePublisher")?;

        // Regression guard: the service above is created with
        // `payload_alignment(align_of::<EntityBatchV1>())`, so the SHM payload is
        // GUARANTEED aligned for the HeaderTail cast. This probe verifies the
        // guarantee actually held (defense-in-depth; should never fire).
        {
            let probe = entity_publisher
                .loan_slice(mana_track::tracker::ENTITY_BATCH_HEADER_SIZE)
                .context("entity alignment probe")?;
            let addr = probe.payload().as_ptr() as usize;
            let need = core::mem::align_of::<EntityBatchV1>();
            anyhow::ensure!(
                addr.is_multiple_of(need),
                "iceoryx2 /Entity payload is {need}-byte-misaligned (addr {addr:#x}); \
                 HeaderTail consumers cannot decode it — over-align the slice or pin iceoryx2",
            );
            // probe dropped without send → slot returns to the pool
        }

        let tkr = Tkr::new(cfg.tracker.clone());
        let gauge = mana_track::scene_gauge::SceneGauge::new(cfg.scene_gauge.clone(), cfg.tracker.clone());

        Ok(Self {
            detection_sub,
            pose_sub,
            segmentation_sub,
            entity_publisher,
            tkr,
            gauge,
            pulse_detections: mana_pulse::counter("detections.received"),
            pulse_schema_rejected: mana_pulse::counter("schema.rejected"),
            pulse_pose: mana_pulse::counter("pose.received"),
            pulse_segment: mana_pulse::counter("segment.received"),
            pulse_entities: mana_pulse::counter("entities.published"),
            pulse_latency: mana_pulse::histogram("entity_latency_us"),
            pulse_stage: mana_pulse::histogram("track.stage_us"),
            last_frame_meta: None,
            last_data_time: None,
            starved: false,
        })
    }

    fn tick(&mut self) -> anyhow::Result<bool> {
        let tick_start = std::time::Instant::now();
        let mut any = false;
        let mut det_stamp: Option<(u64, i64)> = None;
        let mut pose_stamp: Option<(u64, i64)> = None;

        // ── Detection path ──────────────────────────────
        // Real-time: drain to the freshest detection frame; schema-check centralised
        // in mana-bus via receive_latest_checked (uapi invariant #3).
        match self.detection_sub.receive_latest_checked::<DetectionBatchV1>() {
            Ok(Some(validated)) => {
                let batch = validated.typed();
                det_stamp = Some((batch.frame_id, batch.timestamp_ns));
                self.last_frame_meta = Some((batch.frame_id, batch.timestamp_ns));
                self.last_data_time = Some(std::time::Instant::now());

                if self.starved {
                    tracing::info!("tracker recovered: new data after starvation");
                    self.starved = false;
                }

                self.pulse_detections.inc();

                // /Entity (EntityBatchV1) is the canonical perception output;
                // the legacy /TrackedDetection channel was removed (BC-007).
                // update_count_only runs the full Kalman/M-of-N state machine
                // without materializing a per-track output Vec.
                let tracked_count = self.tkr.update_count_only(batch.timestamp_ns, batch.valid());

                let max_vel = self.tkr.max_confirmed_velocity();
                if let Some(new_params) = self.gauge.update(max_vel) {
                    self.tkr.set_params(new_params);
                }

                any = true;
                tracing::trace!(
                    frame_id = batch.frame_id,
                    raw = batch.count,
                    tracked = tracked_count,
                    "detection processed"
                );
            }
            Ok(None) => {}
            Err(ManaBusError::Receive(e)) => {
                tracing::error!("detection receive error: {e}");
            }
            Err(ManaBusError::UnknownSchemaVersion(v)) => {
                self.pulse_schema_rejected.inc();
                // Sample: a stale producer mismatches every frame — log 1,2,4,…
                // not the flood. Counter `schema.rejected` carries the full count.
                if self.pulse_schema_rejected.get().is_power_of_two() {
                    tracing::warn!(schema = v, expected = DetectionBatchV1::CURRENT_SCHEMA_VERSION,
                        total_rejected = self.pulse_schema_rejected.get(),
                        "/Detection schema mismatch — peer likely a stale binary (rebuild + --force-clean)");
                }
                return Ok(false);
            }
            Err(e) => {
                tracing::error!(error = %e, "/Detection validation failed — skipping frame");
                return Ok(false);
            }
        }

        // ── Pose path (P1.1) ────────────────────────────
        match self.pose_sub.receive_latest_checked::<PoseBatchV1>() {
            Ok(Some(validated)) => {
                let batch = validated.typed();
                pose_stamp = Some((batch.frame_id, batch.timestamp_ns));
                if self.last_frame_meta.is_none() {
                    self.last_frame_meta = Some((batch.frame_id, batch.timestamp_ns));
                }
                self.last_data_time = Some(std::time::Instant::now());
                self.pulse_pose.inc();
                self.tkr.associate_poses(batch.timestamp_ns, batch.valid());
                any = true;
                tracing::trace!(frame_id = batch.frame_id, poses = batch.count, "pose processed");
            }
            Ok(None) => {}
            Err(ManaBusError::Receive(e)) => {
                tracing::error!("pose receive error: {e}");
            }
            Err(ManaBusError::UnknownSchemaVersion(v)) => {
                self.pulse_schema_rejected.inc();
                if self.pulse_schema_rejected.get().is_power_of_two() {
                    tracing::warn!(schema = v, expected = PoseBatchV1::CURRENT_SCHEMA_VERSION,
                        total_rejected = self.pulse_schema_rejected.get(),
                        "/Pose schema mismatch — peer likely a stale binary (rebuild + --force-clean)");
                }
                return Ok(false);
            }
            Err(e) => {
                tracing::error!(error = %e, "/Pose validation failed — skipping frame");
                return Ok(false);
            }
        }

        // ── Segmentation path (P1-post) ──────────────────
        // Real-time drain: keep only the freshest segmentation batch (latest-wins).
        let latest_seg = match self.segmentation_sub.receive_latest() {
            Ok(latest) => latest,
            Err(e) => {
                tracing::warn!("segmentation receive error: {e:#}");
                None
            }
        };
        if let Some(sample) = latest_seg {
            let data = sample.payload();
            if let Some((header, payloads)) = unpack_chunk(data) {
                self.pulse_segment.inc();
                self.tkr.associate_segments(
                    header.timestamp_ns,
                    header.frame_w,
                    header.frame_h,
                    header.valid(),
                    &payloads,
                );
                any = true;
                tracing::trace!(frame_id = header.frame_id, segments = header.count, "segmentation processed");
            } else {
                tracing::warn!("malformed segmentation chunk (too short for header)");
            }
        }

        // ── Publish Entity batch ─────────────────────────
        // Publish when any data arrived OR when starve-coasting has tracks.
        let has_data = any;
        let should_publish = if has_data { true } else { self.tkr.starve_tick() };

        let mut produced = false;
        if should_publish {
            let (frame_id, ts_ns) = if has_data {
                det_stamp.or(pose_stamp).unwrap_or((0, 0))
            } else {
                self.last_frame_meta.unwrap_or((0, 0))
            };
            let tail = self.tkr.entity_tail_bytes();
            let total = mana_track::tracker::ENTITY_BATCH_HEADER_SIZE + tail;
            match self.entity_publisher.loan_slice(total) {
                Ok(mut entity_sample) => {
                    self.tkr
                        .fill_entity_batch_with_tail(entity_sample.payload_mut(), frame_id, ts_ns);
                    if let Err(e) = entity_sample.send() {
                        tracing::warn!("entity send error: {e:#}");
                    } else {
                        self.pulse_entities.inc();
                        // Skip the sample on a wall-clock step rather than record
                        // a false 0 / spike (see mana_types::elapsed_us_since).
                        if let Some(latency_us) = mana_types::elapsed_us_since(ts_ns) {
                            self.pulse_latency.observe(latency_us);
                        }
                        let stage_us = tick_start.elapsed().as_micros() as u64;
                        self.pulse_stage.observe(stage_us);
                        produced = true;
                    }
                }
                Err(e) => {
                    tracing::warn!("entity loan error: {e:#}");
                }
            }
        }

        // ── Starvation detection (Tesla: fail-operational) ─
        if !has_data {
            if let Some(last_data) = self.last_data_time {
                let elapsed = last_data.elapsed().as_secs_f64();
                if elapsed > self.tkr.params().starvation_timeout_secs && !self.starved {
                    tracing::warn!(
                        elapsed_secs = elapsed,
                        timeout_secs = self.tkr.params().starvation_timeout_secs,
                        "tracker starved — no data received, coasting tracks"
                    );
                    self.starved = true;
                }
            }
        }

        Ok(produced)
    }
}

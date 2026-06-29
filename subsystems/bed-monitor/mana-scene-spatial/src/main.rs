// mana-scene-spatial/src/main.rs — Entry point for scene₀
// ===========================================================
// Scene₀ subscribes to /Entity (consolidated perception entities),
// evaluates spatial containment against ROIs, assigns EntityRole,
// and publishes role-enriched SceneMsgV1 on /Scene.
//
// ADR-002: /Scene is the public topic connecting scene₀ to scene₁.
// ADR-005: EntityRole lives in SceneEntityV1 (on /Scene), never in EntityV1.
//
// Lifecycle is owned by `mana_component::run` — see the `ManaComponent`
// impl. Scene₀ is a pure, stateless-per-frame geometric transform; the
// only retained state is the PoiLock hysteresis machine.

#![forbid(unsafe_code)]

use anyhow::Context;
use clap::Parser;
use iceoryx2::node::Node;
use iceoryx2::service::ipc;
use mana_bus::{EntityBatch, SlicePublisher, SliceSubscriber};
use mana_component::ManaComponent;
use mana_pulse::{CounterHandle, HistogramHandle};
use mana_types::entity::EntityBatchV1;
use mana_types::entity::MAX_ENTITIES;
use mana_types::scene_msg::{SceneMsgV1, MAX_SCENE_ENTITIES};

mod bbox;
mod config;
mod line_zone;
mod poi_lock;
mod polygon_zone;
mod roi;
mod role;

#[derive(Parser)]
#[command(name = "mana-scene-spatial", about = "Scene spatial: Entity → zones → /Scene")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    mana_component::run::<SpatialComponent>()
}

/// Scene₀ component: /Entity → zone containment + roles → /Scene.
struct SpatialComponent {
    subscriber: SliceSubscriber,
    publisher: SlicePublisher,
    rois: roi::RoiZones,
    poi_lock: poi_lock::PoiLock,
    source_id: [u8; 48],

    pulse_dropped: CounterHandle,
    pulse_entities: CounterHandle,
    pulse_scene_pub: CounterHandle,
    pulse_latency: HistogramHandle,
    pulse_stage: HistogramHandle,
    pulse_line_crossings: CounterHandle,
}

impl ManaComponent for SpatialComponent {
    const NAME: &'static str = "mana-scene-spatial";
    type Config = config::SpatialConfig;

    fn configure() -> anyhow::Result<(Self::Config, String)> {
        let args = Args::parse();
        let cfg = config::SpatialConfig::from_file(&args.config)?;
        let prefix = cfg.bus.service_prefix.clone();
        Ok((cfg, prefix))
    }

    fn init(node: &Node<ipc::Service>, cfg: Self::Config) -> anyhow::Result<Self> {
        tracing::info!(
            stream = %cfg.stream.id,
            rois = cfg.rois().len(),
            "mana-scene-spatial wiring transport"
        );

        // Build ROI zones from config.
        let rois = roi::RoiZones::from_config(&cfg)?;

        // Initialize PoiLock state machine (P3.2). Zone name comes from
        // TOML config — no hardcoded "bed" string.
        let bed_zone_idx = rois
            .ordered_zones()
            .iter()
            .position(|z| z.name == cfg.poi_lock.zone)
            .unwrap_or(0) as u8;
        let poi_lock = poi_lock::PoiLock::new(cfg.poi_lock, bed_zone_idx);

        let prefix = &cfg.bus.service_prefix;
        let entity_service = format!("{prefix}/Entity");
        let scene_service = format!("{prefix}/Scene");

        // Entity subscriber (HeaderTail wire — Slice<u8>). Per-topic QoS (ADR-016).
        let subscriber = SliceSubscriber::for_type_with_qos::<EntityBatchV1>(
            node,
            &entity_service,
            cfg.qos.profile_for("Entity"),
        )?;

        // SceneMsgV1 publisher (Slice<[u8]> via mana_bus — unified transport).
        let publisher = SlicePublisher::for_type_with_qos::<SceneMsgV1>(
            node,
            &scene_service,
            64,
            cfg.qos.profile_for("Scene"),
        )
        .context("create Scene SlicePublisher")?;

        // Build source_id from stream ID.
        let mut source_id = [0u8; 48];
        let sid_bytes = cfg.stream.id.as_bytes();
        let copy_len = sid_bytes.len().min(48);
        source_id[..copy_len].copy_from_slice(&sid_bytes[..copy_len]);
        if sid_bytes.len() > 48 {
            tracing::warn!(
                stream_id = %cfg.stream.id,
                "source_id truncated to 48 bytes — wire format limit"
            );
        }

        tracing::info!(entity_svc = %entity_service, scene_svc = %scene_service, "iceoryx2 services ready");

        Ok(Self {
            subscriber,
            publisher,
            rois,
            poi_lock,
            source_id,
            pulse_dropped: mana_pulse::counter("frames.dropped_malformed"),
            pulse_entities: mana_pulse::counter("entities.processed"),
            pulse_scene_pub: mana_pulse::counter("scene_msg.published"),
            pulse_latency: mana_pulse::histogram("scene.latency_us"),
            pulse_stage: mana_pulse::histogram("spatial.stage_us"),
            pulse_line_crossings: mana_pulse::counter("line.crossings"),
        })
    }

    fn tick(&mut self) -> anyhow::Result<bool> {
        let tick_start = std::time::Instant::now();
        // Realtime-native: keep-last QoS — always act on the freshest scene,
        // never drain a backlog of stale frames. Matches mana-track.
        let sample = match self.subscriber.receive_latest() {
            Ok(Some(s)) => s,
            Ok(None) => return Ok(false),
            Err(e) => {
                tracing::error!(error = %e, "entity receive error — retrying");
                return Ok(false);
            }
        };
        let payload: &[u8] = sample.payload();

        // Parse HeaderTail<EntityBatchV1> — cannot use receive_latest_checked
        // because EntityBatchV1 uses variable-length RLE encoding (CompactMask),
        // which is not a plain Pod struct. Schema validation is deferred to
        // EntityBatch::parse(), which rejects mismatched versions.
        // Malformed samples are logged and skipped — scene₀ must not crash on bad frames.
        let ht = match EntityBatch::parse(payload) {
            Ok(ht) => ht,
            Err(e) => {
                self.pulse_dropped.inc();
                let d = self.pulse_dropped.get();
                if d == 1 || d.is_multiple_of(100) {
                    tracing::warn!(error = %e, dropped_frames = d, "skipping malformed /Entity sample");
                }
                return Ok(false);
            }
        };
        let batch = ht.header();

        // Count person entities (class_id == 0).
        let person_count = batch.valid().iter().filter(|e| e.class_id == 0).count();
        let person_count = (person_count as u8).min(MAX_SCENE_ENTITIES as u8);

        // Build SceneMsgV1: zone containment + role assignment per entity.
        let msg = role::build_scene_msg(
            batch.valid(),
            batch.frame_id,
            batch.timestamp_ns,
            self.rois.ordered_zones(),
            &self.source_id,
            person_count,
            &mut self.poi_lock,
        );

        // ── Line zone crossing detection ───────────────
        // Slice tracker_ids from the entity batch — no Vec allocation.
        let valid = batch.valid();
        let n = valid.len().min(MAX_ENTITIES);
        let mut tid_buf: [u64; MAX_ENTITIES] = [0; MAX_ENTITIES];
        for i in 0..n {
            tid_buf[i] = valid[i].track_id;
        }
        let ids = &tid_buf[..n];
        for (name, lz) in self.rois.line_zones_mut() {
            for evt in &lz.trigger(valid, ids) {
                self.pulse_line_crossings.inc();
                tracing::info!(
                    zone = %name,
                    direction = ?evt.direction,
                    detection_index = evt.detection_index,
                    frame_id = batch.frame_id,
                    "line crossed"
                );
            }
        }

        self.pulse_entities.add(person_count as u64);

        // End-to-end latency from entity timestamp to now. Skip the sample on a
        // wall-clock step rather than record a false 0 / spike (see
        // mana_types::elapsed_us_since).
        if let Some(latency_us) = mana_types::elapsed_us_since(batch.timestamp_ns) {
            self.pulse_latency.observe(latency_us);
        }

        // Publish on /Scene — loan and send errors are non-fatal.
        let mut produced = false;
        let msg_bytes: &[u8] = bytemuck::bytes_of(&msg);
        match self.publisher.loan_slice(msg_bytes.len()) {
            Ok(mut sample) => {
                sample.payload_mut().copy_from_slice(msg_bytes);
                if let Err(e) = sample.send() {
                    tracing::warn!("scene send error: {e:#}");
                } else {
                    self.pulse_scene_pub.inc();
                    let stage_us = tick_start.elapsed().as_micros() as u64;
                    self.pulse_stage.observe(stage_us);
                    produced = true;
                }
            }
            Err(e) => {
                tracing::warn!("scene loan error: {e:#}");
            }
        }
        Ok(produced)
    }
}

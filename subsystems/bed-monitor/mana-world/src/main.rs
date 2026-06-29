// mana-world/src/main.rs — World model binary (BC-002)
// =====================================================
// Subscribes to /Entity and /Scene, maintains retained entity state and zone
// occupancy, publishes WorldEventV1 on /World.
//
// ADR-011: World Model Plane.
//
// Keep-last QoS on both inputs — always process the freshest data, never drain
// a backlog. /World events are sparse (~0.1–1 Hz in steady state).
//
// Multi-stream: when [world.correlation] is enabled, subscribes to per-stream
// /Entity and /Scene services, calls process_correlate() each tick to fuse
// streams, and publishes a unified /World event stream.
//
// Lifecycle is owned by `mana_component::run`. The on-shutdown tombstone
// snapshot (a final marker for consumers) is published from `shutdown()`.

#![forbid(unsafe_code)]

use anyhow::Context;
use clap::Parser;
use iceoryx2::node::Node;
use iceoryx2::service::ipc;
use mana_bus::{EntityBatch, ManaBusError, SlicePublisher, SliceSubscriber};
use mana_component::ManaComponent;
use mana_pulse::{CounterHandle, HistogramHandle};
use mana_types::entity::EntityBatchV1;
use mana_types::scene_msg::SceneMsgV1;
use mana_types::world_event::{
    EntityAddedPayload, EntityRemovedPayload, EntityUpdatedPayload, WorldEventPayload,
    WorldEventType, WorldEventV1, WorldSnapshotPayload, ZoneOccupiedPayload, ZoneVacatedPayload,
};
use mana_world::config::WorldConfig as Cfg;
use mana_world::engine::{CorrelationConfig, EngineConfig, StreamConfig, WorldEngine, WorldEngineEvent};

#[derive(Parser)]
#[command(name = "mana-world", about = "World model: retained entity state + zone occupancy (BC-002)")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    mana_component::run::<WorldComponent>()
}

/// Per-stream subscriber pair (multi-stream correlation).
struct StreamSubs {
    source_id: u32,
    entity_sub: SliceSubscriber,
    scene_sub: SliceSubscriber,
}

/// World model component: /Entity + /Scene → retained state → /World.
struct WorldComponent {
    engine: WorldEngine,
    streams: Vec<StreamSubs>,
    world_pub: SlicePublisher,

    pulse_entities: CounterHandle,
    pulse_scenes: CounterHandle,
    pulse_schema_rejected: CounterHandle,
    pulse_world_events: CounterHandle,
    pulse_snapshots: CounterHandle,
    pulse_stage: HistogramHandle,

    snapshot_interval_events: u64,
    snapshot_interval_secs: u64,
    events_since_snapshot: u64,
    last_snapshot: std::time::Instant,

    // Reusable per-tick buffers — allocate once, clear each iteration.
    events: Vec<WorldEngineEvent>,
    seen: std::collections::HashSet<(u32, u64)>,
    new_shadows: std::collections::HashSet<(u32, u64)>,
}

impl ManaComponent for WorldComponent {
    const NAME: &'static str = "mana-world";
    type Config = Cfg;

    fn configure() -> anyhow::Result<(Self::Config, String)> {
        let args = Args::parse();
        let cfg = Cfg::from_file(&args.config)?;
        let prefix = cfg.bus.service_prefix.clone();
        Ok((cfg, prefix))
    }

    fn init(node: &Node<ipc::Service>, cfg: Self::Config) -> anyhow::Result<Self> {
        if let Err(errs) = cfg.world.validate() {
            for e in &errs {
                tracing::error!(error = %e, "config validation failed");
            }
            anyhow::bail!("config validation: {}", errs.join("; "));
        }
        tracing::info!(
            streams = if cfg.world.correlation.enabled { cfg.world.correlation.streams.len() } else { 1 },
            zones = cfg.world.zones.len(),
            max_entities = cfg.world.max_entities,
            correlation = cfg.world.correlation.enabled,
            "mana-world wiring transport"
        );

        let engine_cfg = EngineConfig {
            max_entities: cfg.world.max_entities,
            history_frames: cfg.world.history_frames,
            confidence_halflife_secs: cfg.world.confidence_halflife_secs,
            lost_grace_secs: cfg.world.lost_grace_secs,
            missed_frame_decay: cfg.world.missed_frame_decay,
        };

        // ── Build correlation config from TOML ─────────────────
        let (correlation_config, stream_names) = if cfg.world.correlation.enabled {
            let mut source_ids = Vec::with_capacity(cfg.world.correlation.streams.len());
            let streams: Vec<StreamConfig> = cfg
                .world
                .correlation
                .streams
                .iter()
                .map(|s| {
                    let sid = hash_name(&s.name);
                    source_ids.push(sid);
                    StreamConfig { source_id: sid, affine: s.affine }
                })
                .collect();
            let cc = CorrelationConfig {
                enabled: true,
                match_distance: cfg.world.correlation.match_distance,
                streams,
            };
            (Some(cc), Some(source_ids))
        } else {
            (None, None)
        };

        let engine = WorldEngine::new_with_correlation(engine_cfg, &cfg.world.zones, correlation_config);

        let prefix = &cfg.bus.service_prefix;
        let world_service = format!("{prefix}/World");

        // World publisher. Per-topic QoS (ADR-016).
        let world_pub = SlicePublisher::new_with_qos(
            node,
            &world_service,
            std::mem::align_of::<WorldEventV1>(),
            Some(std::mem::size_of::<WorldEventV1>()),
            cfg.qos.profile_for("World"),
        )
        .context("create /World publisher")?;

        // ── Build per-stream subscribers ───────────────────────
        let entity_qos = cfg.qos.profile_for("Entity");
        let scene_qos = cfg.qos.profile_for("Scene");
        let streams: Vec<StreamSubs> = if let Some(ref sc_names) = stream_names {
            let mut subs = Vec::new();
            for (i, sc) in cfg.world.correlation.streams.iter().enumerate() {
                let source_id = sc_names[i];
                let entity_sub = SliceSubscriber::for_type_with_qos::<EntityBatchV1>(node, &sc.entity_service, entity_qos)
                    .with_context(|| format!("subscribe /Entity stream '{}'", sc.name))?;
                let scene_sub = SliceSubscriber::for_type_with_qos::<SceneMsgV1>(node, &sc.scene_service, scene_qos)
                    .with_context(|| format!("subscribe /Scene stream '{}'", sc.name))?;
                subs.push(StreamSubs { source_id, entity_sub, scene_sub });
            }
            subs
        } else {
            let source_id = hash_name(&cfg.stream.id);
            let entity_sub = SliceSubscriber::for_type_with_qos::<EntityBatchV1>(node, &format!("{prefix}/Entity"), entity_qos)
                .context("subscribe /Entity")?;
            let scene_sub = SliceSubscriber::for_type_with_qos::<SceneMsgV1>(node, &format!("{prefix}/Scene"), scene_qos)
                .context("subscribe /Scene")?;
            vec![StreamSubs { source_id, entity_sub, scene_sub }]
        };

        tracing::info!(stream_count = streams.len(), world_svc = %world_service, "iceoryx2 services ready");

        Ok(Self {
            engine,
            streams,
            world_pub,
            pulse_entities: mana_pulse::counter("entities.processed"),
            pulse_scenes: mana_pulse::counter("scenes.processed"),
            pulse_schema_rejected: mana_pulse::counter("schema.rejected"),
            pulse_world_events: mana_pulse::counter("world_events.published"),
            pulse_snapshots: mana_pulse::counter("world_snapshots.published"),
            pulse_stage: mana_pulse::histogram("world.stage_us"),
            snapshot_interval_events: cfg.world.snapshot_interval_events,
            snapshot_interval_secs: cfg.world.snapshot_interval_secs,
            events_since_snapshot: 0,
            last_snapshot: std::time::Instant::now(),
            events: Vec::with_capacity(mana_types::scene_msg::MAX_SCENE_ENTITIES + 16),
            seen: std::collections::HashSet::with_capacity(256),
            new_shadows: std::collections::HashSet::with_capacity(64),
        })
    }

    fn tick(&mut self) -> anyhow::Result<bool> {
        let tick_start = std::time::Instant::now();
        self.events.clear();
        self.seen.clear();
        let mut received_input = false;

        // shadow_keys from the PREVIOUS tick's correlation — suppresses events
        // for entities already known to be shadows during process_entity_batch.
        let old_shadow_keys = self.engine.shadow_keys();

        // ── Poll /Entity (keep-last) for each stream ───────
        for sub in &self.streams {
            match sub.entity_sub.receive_latest() {
                Ok(Some(sample)) => {
                    received_input = true;
                    let payload: &[u8] = sample.payload();
                    match EntityBatch::parse(payload) {
                        Ok(ht) => {
                            let batch = ht.header();
                            let person_count = batch.valid().iter().filter(|e| e.class_id == 0).count();
                            if person_count > 0 {
                                self.pulse_entities.add(person_count as u64);
                            }
                            let entity_events = self.engine.process_entity_batch(
                                sub.source_id,
                                batch.valid(),
                                &mut self.seen,
                                &old_shadow_keys,
                                tick_start,
                            );
                            self.events.extend(entity_events);
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, source_id = sub.source_id, "/Entity parse error");
                            let entity_events = self.engine.process_entity_batch(
                                sub.source_id,
                                &[],
                                &mut self.seen,
                                &old_shadow_keys,
                                tick_start,
                            );
                            self.events.extend(entity_events);
                        }
                    }
                }
                Ok(None) => { /* no new entity frame */ }
                Err(e) => {
                    tracing::warn!(error = %e, source_id = sub.source_id, "/Entity receive error");
                    let entity_events = self.engine.process_entity_batch(
                        sub.source_id,
                        &[],
                        &mut self.seen,
                        &old_shadow_keys,
                        tick_start,
                    );
                    self.events.extend(entity_events);
                }
            }
        }

        // ── Multi-stream correlation (recompute each tick) ──
        self.engine.process_correlate();

        // ── Decay missed entities (fair across all sources) ─
        let shadow_keys = self.engine.shadow_keys();
        let decay_events = self.engine.decay_missed_entities(&self.seen, &shadow_keys, tick_start);
        self.events.extend(decay_events);

        // Purge events for entities that BECAME shadows this tick.
        self.new_shadows.clear();
        self.new_shadows
            .extend(shadow_keys.difference(&old_shadow_keys).copied());
        if !self.new_shadows.is_empty() {
            self.events.retain(|ev| match ev {
                WorldEngineEvent::EntityAdded { source_id, track_id, .. }
                | WorldEngineEvent::EntityUpdated { source_id, track_id, .. }
                | WorldEngineEvent::EntityRemoved { source_id, track_id, .. } => {
                    !self.new_shadows.contains(&(*source_id, *track_id))
                }
                WorldEngineEvent::ZoneOccupied { .. } | WorldEngineEvent::ZoneVacated { .. } => true,
            });
        }

        // ── Poll /Scene (keep-last) for each stream ────────
        for sub in &self.streams {
            match sub.scene_sub.receive_latest_checked::<SceneMsgV1>() {
                Ok(Some(validated)) => {
                    received_input = true;
                    let msg = validated.typed();
                    self.pulse_scenes.inc();
                    let scene_events =
                        self.engine.process_scene(sub.source_id, msg, &shadow_keys, tick_start);
                    self.events.extend(scene_events);
                }
                Ok(None) => {}
                Err(ManaBusError::UnknownSchemaVersion(v)) => {
                    self.pulse_schema_rejected.inc();
                    if self.pulse_schema_rejected.get().is_power_of_two() {
                        tracing::warn!(schema = v, expected = SceneMsgV1::CURRENT_SCHEMA_VERSION,
                            source_id = sub.source_id, total_rejected = self.pulse_schema_rejected.get(),
                            "/Scene schema mismatch — peer likely a stale binary (rebuild + --force-clean)");
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, source_id = sub.source_id, "/Scene receive/validation error");
                }
            }
        }

        // ── Publish world events ───────────────────────────
        let mut produced = false;
        let now_ns = mana_types::now_ns();
        for i in 0..self.events.len() {
            let wire = build_world_event(&self.events[i], now_ns);
            match publish_world_event(&self.world_pub, &wire) {
                Ok(()) => {
                    self.pulse_world_events.inc();
                    self.events_since_snapshot += 1;
                    produced = true;
                }
                Err(e) => tracing::warn!(error = %e, "/World publish error"),
            }
        }

        // ── Periodic WorldSnapshot ─────────────────────────
        if self.events_since_snapshot >= self.snapshot_interval_events
            || self.last_snapshot.elapsed().as_secs() >= self.snapshot_interval_secs
        {
            let entity_count = u16::try_from(self.engine.state.entities.len()).unwrap_or(u16::MAX);
            let zone_count = u16::try_from(self.engine.state.zones.len()).unwrap_or(u16::MAX);
            let checksum = self.engine.compute_checksum();
            let snapshot = self.make_snapshot(entity_count, zone_count, checksum);
            if let Err(e) = publish_world_event(&self.world_pub, &snapshot) {
                tracing::warn!(error = %e, "/World snapshot publish error");
            } else {
                self.pulse_snapshots.inc();
                self.events_since_snapshot = 0;
                self.last_snapshot = std::time::Instant::now();
                produced = true;
            }
        }

        let stage_us = tick_start.elapsed().as_micros() as u64;
        self.pulse_stage.observe(stage_us);

        // Ready while we are actively maintaining state from fresh input (or
        // emitting). When starved (no input on any stream), report not-ready
        // so the supervisor can see the world plane has nothing to track.
        Ok(received_input || produced)
    }

    fn shutdown(&mut self) -> anyhow::Result<()> {
        // Tombstone snapshot: a final marker so consumers know the world
        // model went down cleanly (checksum = u32::MAX sentinel).
        let entity_count = u16::try_from(self.engine.entity_count()).unwrap_or(u16::MAX);
        let zone_count = u16::try_from(self.engine.zone_count()).unwrap_or(u16::MAX);
        let tombstone = self.make_snapshot(entity_count, zone_count, u32::MAX);
        let _ = publish_world_event(&self.world_pub, &tombstone);
        Ok(())
    }
}

impl WorldComponent {
    /// Build a WorldSnapshot WorldEventV1 carrying current counts + checksum.
    fn make_snapshot(&self, entity_count: u16, zone_count: u16, checksum: u32) -> WorldEventV1 {
        WorldEventV1 {
            timestamp_ns: mana_types::now_ns(),
            schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
            source_id: self.streams.first().map(|s| s.source_id).unwrap_or(0),
            event_type: WorldEventType::WorldSnapshot,
            _pad: [0u8; 4],
            payload: WorldEventPayload {
                world_snapshot: WorldSnapshotPayload {
                    entity_count,
                    zone_count,
                    checksum,
                    _pad: [0u8; 24],
                },
            },
        }
    }
}

/// Build a WorldEventV1 from an engine event.
fn build_world_event(event: &WorldEngineEvent, now_ns: i64) -> WorldEventV1 {

    let sid = match event {
        WorldEngineEvent::EntityAdded { source_id, .. } => *source_id,
        WorldEngineEvent::EntityUpdated { source_id, .. } => *source_id,
        WorldEngineEvent::EntityRemoved { source_id, .. } => *source_id,
        WorldEngineEvent::ZoneOccupied { .. } | WorldEngineEvent::ZoneVacated { .. } => {
            // Zone events carry track_id but not source_id — use unknown sentinel.
            // Consumers match zone events via track_id + zone_index, source_id is
            // less critical for zone occupancy (the zone itself disambiguates).
            0
        }
    };

    let timestamp_ns = match event {
        WorldEngineEvent::EntityAdded { source_timestamp_ns, .. } => *source_timestamp_ns,
        WorldEngineEvent::EntityUpdated { source_timestamp_ns, .. } => *source_timestamp_ns,
        _ => now_ns,
    };

    match event {
        WorldEngineEvent::EntityAdded { track_id, class_id, x, y, confidence, .. } => WorldEventV1 {
            timestamp_ns,
            schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
            source_id: sid,
            event_type: WorldEventType::EntityAdded,
            _pad: [0u8; 4],
            payload: WorldEventPayload {
                entity_added: EntityAddedPayload {
                    track_id: *track_id,
                    confidence: *confidence,
                    x: *x,
                    y: *y,
                    class_id: *class_id,
                    _pad: [0u8; 10],
                },
            },
        },
        WorldEngineEvent::EntityUpdated { track_id, x, y, vx, vy, confidence, zone_index, role, .. } => {
            WorldEventV1 {
                timestamp_ns,
                schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
                source_id: sid,
                event_type: WorldEventType::EntityUpdated,
                _pad: [0u8; 4],
                payload: WorldEventPayload {
                    entity_updated: EntityUpdatedPayload {
                        track_id: *track_id,
                        x: *x,
                        y: *y,
                        vx: *vx,
                        vy: *vy,
                        confidence: *confidence,
                        zone_index: *zone_index,
                        role: *role,
                        _pad: [0u8; 2],
                    },
                },
            }
        }
        WorldEngineEvent::EntityRemoved { track_id, reason, .. } => WorldEventV1 {
            timestamp_ns,
            schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
            source_id: sid,
            event_type: WorldEventType::EntityRemoved,
            _pad: [0u8; 4],
            payload: WorldEventPayload {
                entity_removed: EntityRemovedPayload {
                    track_id: *track_id,
                    reason: *reason,
                    _pad: [0u8; 23],
                },
            },
        },
        WorldEngineEvent::ZoneOccupied { zone_index, track_id, dwell_time_secs } => WorldEventV1 {
            timestamp_ns,
            schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
            source_id: sid,
            event_type: WorldEventType::ZoneOccupied,
            _pad: [0u8; 4],
            payload: WorldEventPayload {
                zone_occupied: ZoneOccupiedPayload {
                    track_id: *track_id,
                    zone_index: *zone_index,
                    _pad1: [0u8; 3],
                    dwell_time_secs: *dwell_time_secs,
                    _pad2: [0u8; 16],
                },
            },
        },
        WorldEngineEvent::ZoneVacated { zone_index, track_id, dwell_time_secs } => WorldEventV1 {
            timestamp_ns,
            schema_version: WorldEventV1::CURRENT_SCHEMA_VERSION,
            source_id: sid,
            event_type: WorldEventType::ZoneVacated,
            _pad: [0u8; 4],
            payload: WorldEventPayload {
                zone_vacated: ZoneVacatedPayload {
                    track_id: *track_id,
                    zone_index: *zone_index,
                    _pad1: [0u8; 3],
                    dwell_time_secs: *dwell_time_secs,
                    _pad2: [0u8; 16],
                },
            },
        },
    }
}

/// Publish a single WorldEventV1. `WorldEventV1` is `bytemuck::Pod`, so the
/// copy is a safe `bytes_of` — no `unsafe` (the only audited cast lives in
/// `mana-bus`).
fn publish_world_event(publisher: &SlicePublisher, wire: &WorldEventV1) -> anyhow::Result<()> {
    let mut sample = publisher.loan_slice(std::mem::size_of::<WorldEventV1>())?;
    sample.payload_mut().copy_from_slice(bytemuck::bytes_of(wire));
    sample.send()?;
    Ok(())
}

/// Hash a stream name string to a u32 source_id via FNV-1a (matching lib.rs).
fn hash_name(name: &str) -> u32 {
    let mut hash: u32 = 0x811c9dc5;
    for &byte in name.as_bytes() {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    hash
}

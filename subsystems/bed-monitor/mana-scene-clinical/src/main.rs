// mana-scene-clinical/src/main.rs — Entry point for scene₁
// ===========================================================
// Scene₁ evaluates clinical rules against zone-occupancy data and publishes
// SceneEventV1 on /SceneEvent when state transitions occur.
//
// ADR-002: /Scene is the public topic between scene₀ and scene₁.
// ADR-005: EntityRole lives in SceneEntityV1 (on /Scene), never in EntityV1.
// ADR-0006: Events fire ONCE per state transition (hysteresis, not per-frame).
// ADR-013: Dual-source — rules.source="scene" (poll-based) or "world" (event-driven).
//
// scene₁ has ZERO geometry code — zone containment is pre-computed by scene₀
// (or the world model, in world-source mode).
//
// Lifecycle is owned by `mana_component::run`. Hot-reconfigure (SIGUSR1) is
// component policy and handled at the top of `tick()`.

#![forbid(unsafe_code)]

use anyhow::Context;
use clap::Parser;
use iceoryx2::node::Node;
use iceoryx2::service::ipc;
use mana_bus::{ManaBusError, SlicePublisher, SliceSubscriber};
use mana_component::ManaComponent;
use mana_pulse::{CounterHandle, HistogramHandle};
use mana_types::event::SceneEventV1;
use mana_types::scene_msg::SceneMsgV1;
use mana_types::world_event::WorldEventV1;

mod config;
mod rules;
mod state;
mod world_eval;

#[derive(Parser)]
#[command(name = "mana-scene-clinical", about = "Scene clinical: rules → state machine → /SceneEvent")]
struct Args {
    #[arg(long)]
    config: String,
}

fn main() -> anyhow::Result<()> {
    mana_component::run::<ClinicalComponent>()
}

/// Boot payload: parsed config plus the path to re-read on hot-reconfigure.
struct ClinicalBoot {
    cfg: config::ClinicalConfig,
    config_path: String,
}

/// Scene₁ component: clinical rules → state machine → /SceneEvent.
struct ClinicalComponent {
    config_path: String,
    rules_source: config::RulesSource,
    cfg: config::ClinicalConfig,
    rule_index_map: Vec<(config::ClinicalRule, usize)>,
    publisher: SlicePublisher,
    scene_sub: Option<SliceSubscriber>,
    world_sub: Option<SliceSubscriber>,
    scene_state: Option<state::SceneState>,

    pulse_scenes: CounterHandle,
    pulse_world_events: CounterHandle,
    pulse_schema_rejected: CounterHandle,
    pulse_events: CounterHandle,
    pulse_latency: HistogramHandle,
    pulse_stage: HistogramHandle,
}

impl ManaComponent for ClinicalComponent {
    const NAME: &'static str = "mana-scene-clinical";
    type Config = ClinicalBoot;

    fn configure() -> anyhow::Result<(Self::Config, String)> {
        let args = Args::parse();
        let cfg = config::ClinicalConfig::from_file(&args.config)?;
        let prefix = cfg.bus.service_prefix.clone();
        Ok((ClinicalBoot { cfg, config_path: args.config }, prefix))
    }

    fn init(node: &Node<ipc::Service>, boot: Self::Config) -> anyhow::Result<Self> {
        let ClinicalBoot { cfg, config_path } = boot;
        let rules_source = cfg.rules.source;

        tracing::info!(stream = %cfg.stream.id, source = ?rules_source, "mana-scene-clinical wiring transport");

        // Map each clinical rule's zone name to its positional index
        // (0=bed, 1=bathroom, 2=room). Built once — world-source only.
        let rule_index_map: Vec<(config::ClinicalRule, usize)> = cfg
            .rules
            .clinical
            .iter()
            .take(config::MAX_CLINICAL_RULES)
            .enumerate()
            .map(|(i, r)| (r.clone(), i))
            .collect();

        let prefix = &cfg.bus.service_prefix;
        let scene_event_service = format!("{prefix}/SceneEvent");

        // SceneEventV1 publisher — shared by both source modes. Per-topic QoS
        // (ADR-016): resolve by logical topic name from the [qos] section.
        let publisher = SlicePublisher::new_with_qos(
            node,
            &scene_event_service,
            std::mem::align_of::<SceneEventV1>(),
            Some(std::mem::size_of::<SceneEventV1>()),
            cfg.qos.profile_for("SceneEvent"),
        )?;

        // Subscriber: /Scene or /World depending on rules.source.
        let scene_sub: Option<SliceSubscriber> = if rules_source == config::RulesSource::Scene {
            Some(
                SliceSubscriber::for_type_with_qos::<SceneMsgV1>(
                    node,
                    &format!("{prefix}/Scene"),
                    cfg.qos.profile_for("Scene"),
                )
                .context("subscribe /Scene")?,
            )
        } else {
            None
        };
        let world_sub: Option<SliceSubscriber> = if rules_source == config::RulesSource::World {
            Some(
                SliceSubscriber::for_type_with_qos::<WorldEventV1>(
                    node,
                    &format!("{prefix}/World"),
                    cfg.qos.profile_for("World"),
                )
                .context("subscribe /World")?,
            )
        } else {
            None
        };

        tracing::info!(
            scene_svc = format!("{prefix}/Scene"),
            world_svc = format!("{prefix}/World"),
            scene_event_svc = %scene_event_service,
            "iceoryx2 services ready"
        );

        let scene_state = if rules_source == config::RulesSource::Scene {
            Some(state::SceneState::new(&cfg.rules.clinical))
        } else {
            None
        };

        Ok(Self {
            config_path,
            rules_source,
            cfg,
            rule_index_map,
            publisher,
            scene_sub,
            world_sub,
            scene_state,
            pulse_scenes: mana_pulse::counter("scenes.received"),
            pulse_world_events: mana_pulse::counter("world_events.received"),
            pulse_schema_rejected: mana_pulse::counter("schema.rejected"),
            pulse_events: mana_pulse::counter("scene_events.published"),
            pulse_latency: mana_pulse::histogram("scene_event.latency_us"),
            pulse_stage: mana_pulse::histogram("clinical.stage_us"),
        })
    }

    fn tick(&mut self) -> anyhow::Result<bool> {
        // Hot-reconfigure: SIGUSR1 → re-read TOML, validate, replace rules.
        // NOTE: confirmation timers reset to zero — a patient mid-transition
        // restarts the full entry/exit confirm period under new thresholds.
        if mana_pulse::is_reconfigure_requested() {
            match config::ClinicalConfig::from_file(&self.config_path) {
                Ok(new_cfg) => {
                    // rules_source change on reconfigure is NOT supported — the
                    // subscriber would need recreation, which requires a restart.
                    if new_cfg.rules.source != self.rules_source {
                        tracing::warn!(
                            old = ?self.rules_source,
                            new = ?new_cfg.rules.source,
                            "rules_source changed — restart the component for it to take effect"
                        );
                    }
                    if self.rules_source == config::RulesSource::Scene {
                        self.scene_state = Some(state::SceneState::new(&new_cfg.rules.clinical));
                        tracing::info!(
                            rules = new_cfg.rules.clinical.len(),
                            "reconfigured clinical rules (confirmation timers reset)"
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reconfigure failed — keeping current rules");
                }
            }
            mana_pulse::clear_reconfigure();
        }

        let tick_start = std::time::Instant::now();
        let events: Vec<SceneEventV1> = match self.rules_source {
            config::RulesSource::Scene => {
                // ── Scene-source: per-frame polling with hysteresis ──
                let sub = match &self.scene_sub {
                    Some(s) => s,
                    None => {
                        tracing::error!("scene_sub not initialised for Scene rules_source");
                        return Ok(false);
                    }
                };
                let validated = match sub.receive_latest_checked::<SceneMsgV1>() {
                    Ok(Some(v)) => v,
                    Ok(None) => return Ok(false),
                    Err(ManaBusError::UnknownSchemaVersion(v)) => {
                        self.pulse_schema_rejected.inc();
                        if self.pulse_schema_rejected.get().is_power_of_two() {
                            tracing::warn!(schema = v, expected = SceneMsgV1::CURRENT_SCHEMA_VERSION,
                                total_rejected = self.pulse_schema_rejected.get(),
                                "/Scene schema mismatch — peer likely a stale binary (rebuild + --force-clean)");
                        }
                        return Ok(false);
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "/Scene receive/validation error — retrying");
                        return Ok(false);
                    }
                };
                let msg: &SceneMsgV1 = validated.typed();

                self.pulse_scenes.inc();

                // Skip the sample on a wall-clock step rather than record a
                // false 0 / spike (see mana_types::elapsed_us_since).
                if let Some(latency_us) = mana_types::elapsed_us_since(msg.timestamp_ns) {
                    self.pulse_latency.observe(latency_us);
                }

                let state = match &mut self.scene_state {
                    Some(s) => s,
                    None => {
                        tracing::error!("scene_state not initialised for Scene rules_source");
                        return Ok(false);
                    }
                };
                rules::evaluate(msg, state)
            }
            config::RulesSource::World => {
                // ── World-source: event-driven, no hysteresis ──
                let sub = match &self.world_sub {
                    Some(s) => s,
                    None => {
                        tracing::error!("world_sub not initialised for World rules_source");
                        return Ok(false);
                    }
                };
                let validated = match sub.receive_latest_checked::<WorldEventV1>() {
                    Ok(Some(v)) => v,
                    Ok(None) => return Ok(false),
                    Err(ManaBusError::UnknownSchemaVersion(v)) => {
                        self.pulse_schema_rejected.inc();
                        if self.pulse_schema_rejected.get().is_power_of_two() {
                            tracing::warn!(schema = v, expected = WorldEventV1::CURRENT_SCHEMA_VERSION,
                                total_rejected = self.pulse_schema_rejected.get(),
                                "/World schema mismatch — peer likely a stale binary (rebuild + --force-clean)");
                        }
                        return Ok(false);
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "/World receive/validation error");
                        return Ok(false);
                    }
                };
                let we: &WorldEventV1 = validated.typed();

                self.pulse_world_events.inc();
                world_eval::evaluate_world(
                    std::slice::from_ref(we),
                    &self.rule_index_map,
                    &self.cfg.rules.world_zones,
                )
            }
        };

        // ── Publish events (shared for both sources) ────
        let mut published = false;
        for wire in &events {
            tracing::info!(event_type = ?wire.event_type, frame_id = wire.frame_id, "scene event emitted");
            'event_pub: {
                // SceneEventV1 is `bytemuck::Pod`, so the copy is a safe
                // `bytes_of` — no `unsafe` (the only audited cast lives in
                // `mana-bus`).
                let mut sample = match self.publisher.loan_slice(std::mem::size_of::<SceneEventV1>()) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!("scene event loan error: {e:#}");
                        break 'event_pub;
                    }
                };
                sample.payload_mut().copy_from_slice(bytemuck::bytes_of(wire));
                if let Err(e) = sample.send() {
                    tracing::warn!("scene event send error: {e:#}");
                } else {
                    self.pulse_events.inc();
                    published = true;
                }
            }
        }
        if published {
            let stage_us = tick_start.elapsed().as_micros() as u64;
            self.pulse_stage.observe(stage_us);
        }
        Ok(published)
    }
}

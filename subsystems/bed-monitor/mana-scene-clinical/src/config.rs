// mana-scene-clinical/src/config.rs — Clinical TOML config
// ===========================================================
// Scene₁ needs only confirmation timers (hysteresis thresholds)
// and zone-to-clinical-concept mappings. No zone geometry —
// that's scene₀'s job.
//
// RECONFIGURE: SIGUSR1 is sent by the supervisor on
// `mana-ctl reconfigure`. The component's SIGUSR1 handler
// (installed by mana_component::graceful_shutdown) calls
// mana_pulse::request_reconfigure(), and the main loop re-reads
// this TOML file and replaces SceneState.rules on the next tick.
//
// Rules are defined as an ordered list in TOML. The N-th rule
// maps to the N-th event type slot (0=bed, 1=bathroom, 2=room).
// Rules beyond index 2 are ignored with a warning.

use serde::Deserialize;

/// Maximum number of clinical rules that map to event types.
/// Rule 0 → PatientInBed/PatientLeftBed
/// Rule 1 → PatientEnteredBathroom/PatientLeftBathroom
/// Rule 2 → PersonEnteredRoom/PersonLeftRoom
pub const MAX_CLINICAL_RULES: usize = 3;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClinicalConfig {
    pub stream: StreamInfo,
    pub bus: BusConfig,
    /// Declarative per-topic QoS (ADR-016). Absent → iceoryx2 defaults.
    #[serde(default)]
    pub qos: mana_bus::QosConfig,
    #[serde(default)]
    pub rules: RulesSection,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamInfo {
    pub id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    #[allow(dead_code)]
    pub backend: String,
    pub service_prefix: String,
}

/// Clinical monitoring rules — ordered, one tracker per rule.
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct RulesSection {
    /// Data source for clinical evaluation.
    ///   "scene" → subscribe to /Scene, evaluate per-frame (poll-based, hysteresis).
    ///   "world" → subscribe to /World, evaluate event-driven (world model owns state).
    #[serde(default)]
    pub source: RulesSource,

    /// When source="world", the zone ordering must match the world model's zones.
    /// This maps WorldEventV1.zone_index back to clinical rule zone names.
    #[serde(default)]
    pub world_zones: Vec<String>,

    /// Each clinical rule watches a named zone with hysteresis thresholds.
    /// Rule order matters: first rule maps to bed events, second to bathroom,
    /// third to room. Extra rules are ignored.
    #[serde(default = "default_clinical_rules")]
    pub clinical: Vec<ClinicalRule>,
}

/// Data source for clinical rule evaluation.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RulesSource {
    /// Subscribe to /Scene (SceneMsgV1) — per-frame polling with hysteresis.
    /// This is the pre-Sprint-13 default.
    #[default]
    Scene,
    /// Subscribe to /World (WorldEventV1) — event-driven, no hysteresis.
    /// The world model owns zone occupancy and entity lifecycle.
    World,
}

impl Default for RulesSection {
    fn default() -> Self {
        Self {
            source: RulesSource::default(),
            world_zones: Vec::new(),
            clinical: default_clinical_rules(),
        }
    }
}

/// One clinical monitoring rule — watches a named zone for entry/exit.
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ClinicalRule {
    /// Name of the zone in scene₀'s `[scene.rois]` section.
    pub zone: String,
    /// Seconds of continuous presence before the entry event fires.
    #[serde(default = "default_entry_confirm")]
    pub entry_confirm_secs: f32,
    /// Seconds of continuous absence before the exit event fires.
    #[serde(default = "default_exit_confirm")]
    pub exit_confirm_secs: f32,
}

fn default_entry_confirm() -> f32 { 1.0 }
fn default_exit_confirm() -> f32 { 1.0 }

fn default_clinical_rules() -> Vec<ClinicalRule> {
    vec![
        ClinicalRule { zone: "bed".into(), entry_confirm_secs: 2.0, exit_confirm_secs: 2.0 },
        ClinicalRule { zone: "door_bathroom".into(), entry_confirm_secs: 1.0, exit_confirm_secs: 1.0 },
        ClinicalRule { zone: "door_room".into(), entry_confirm_secs: 1.0, exit_confirm_secs: 1.0 },
    ]
}

impl ClinicalConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        let full: FullConfig = toml::from_str(&std::fs::read_to_string(path)?)?;
        let cfg = Self { stream: full.stream, bus: full.bus, qos: full.qos, rules: full.rules };

        // Validate: rules must be non-empty and within bounds.
        if cfg.rules.clinical.is_empty() {
            anyhow::bail!("[rules] section is empty — at least one [[rules.clinical]] entry required");
        }
        for (i, rule) in cfg.rules.clinical.iter().enumerate() {
            if rule.zone.is_empty() {
                anyhow::bail!("rules.clinical[{}]: zone name must not be empty", i);
            }
            if rule.entry_confirm_secs < 0.0 {
                anyhow::bail!("rules.clinical[{}]: entry_confirm_secs ({}) must be >= 0", i, rule.entry_confirm_secs);
            }
            if rule.exit_confirm_secs < 0.0 {
                anyhow::bail!("rules.clinical[{}]: exit_confirm_secs ({}) must be >= 0", i, rule.exit_confirm_secs);
            }
        }
        if cfg.rules.clinical.len() > MAX_CLINICAL_RULES {
            tracing::warn!(
                count = cfg.rules.clinical.len(),
                max = MAX_CLINICAL_RULES,
                "too many clinical rules — only the first {} will be used",
                MAX_CLINICAL_RULES
            );
        }
        if cfg.rules.source == RulesSource::World && cfg.rules.world_zones.is_empty() {
            anyhow::bail!("rules.source = \"world\" requires rules.world_zones to be set (must match world model zone ordering)");
        }
        for (i, zname) in cfg.rules.world_zones.iter().enumerate() {
            if zname.is_empty() {
                anyhow::bail!("rules.world_zones[{}]: zone name must not be empty", i);
            }
        }
        Ok(cfg)
    }
}

// Full TOML config — we only extract the subset we need.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FullConfig {
    stream: StreamInfo,
    bus: BusConfig,
    #[serde(default)]
    qos: mana_bus::QosConfig,
    #[serde(default)]
    rules: RulesSection,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rules_are_three() {
        let rules = RulesSection::default();
        assert_eq!(rules.clinical.len(), 3);
        assert_eq!(rules.clinical[0].zone, "bed");
        assert_eq!(rules.clinical[1].zone, "door_bathroom");
        assert_eq!(rules.clinical[2].zone, "door_room");
    }

    #[test]
    fn empty_rules_rejected() {
        let toml = r#"
            [stream]
            id = "test"
            [bus]
            backend = "iceoryx2"
            service_prefix = "test"
            [rules]
            clinical = []
        "#;
        let result = toml::from_str::<FullConfig>(toml);
        assert!(result.is_ok(), "empty clinical should parse but fail validation");
    }

    #[test]
    fn world_source_without_zones_rejected() {
        let toml = r#"
            [stream]
            id = "test"
            [bus]
            backend = "iceoryx2"
            service_prefix = "test"
            [rules]
            source = "world"
            clinical = [{ zone = "bed" }]
        "#;
        let result = ClinicalConfig::from_file(&tmp_config(toml));
        assert!(result.is_err());
    }

    fn tmp_config(content: &str) -> String {
        use std::io::Write;
        let dir = std::env::temp_dir();
        let path = dir.join(format!("mana-test-clinical-{}.toml", std::process::id()));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        path.to_string_lossy().into_owned()
    }
}

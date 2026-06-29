// mana-scene-spatial/src/config.rs — Spatial-specific TOML config
//
// Scene₀ owns zones and role assignment. Clinical confirm timers
// (RulesConfig) live in mana-scene-clinical, not here.

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialConfig {
    pub stream: StreamInfo,
    pub bus: BusConfig,
    /// Declarative per-topic QoS (ADR-016). Absent → iceoryx2 defaults.
    #[serde(default)]
    pub qos: mana_bus::QosConfig,
    pub scene: SceneSettings,
    #[allow(dead_code)] // Read by serde deserialization; wired via from_file.
    pub viz: Option<VizSettings>,
    #[serde(default)]
    pub poi_lock: PoiLockConfig,
}

/// PoiLock hysteresis config (TOML: `[poi_lock]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoiLockConfig {
    /// Name of the zone PoiLock locks onto (default: "bed").
    #[serde(default = "default_poi_zone_name")]
    pub zone: String,
    /// Consecutive frames consensus must hold to lock on (default: 5).
    #[serde(default = "default_lock_in_frames")]
    pub lock_in_frames: u32,
    /// Consecutive frames without consensus to unlock (default: 10).
    #[serde(default = "default_unlock_frames")]
    pub unlock_frames: u32,
    /// Minimum votes for consensus (default: 2, for 3-gate majority).
    #[serde(default = "default_consensus_threshold")]
    pub consensus_threshold: u8,
    /// Frames to calibrate bed geometry. 0 = skip calibration, use zone geometry.
    #[serde(default = "default_calibration_frames")]
    pub calibration_frames: u32,
}

fn default_poi_zone_name() -> String { "bed".into() }

fn default_lock_in_frames() -> u32 { 5 }
fn default_unlock_frames() -> u32 { 10 }
fn default_consensus_threshold() -> u8 { 2 }
fn default_calibration_frames() -> u32 { 0 }

impl Default for PoiLockConfig {
    fn default() -> Self {
        Self {
            zone: "bed".into(),
            lock_in_frames: 5,
            unlock_frames: 10,
            consensus_threshold: 2,
            calibration_frames: 0,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamInfo {
    pub id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    #[allow(dead_code)] // Read by serde deserialization; validated at runtime by iceoryx2 init.
    pub backend: String,
    pub service_prefix: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSettings {
    pub rois: HashMap<String, RoiDef>,
}

/// Zone geometry — internally tagged by `type`.
///
/// TOML examples:
/// ```toml
/// [scene.rois.bed]
/// type = "rect"
/// x = 0.1; y = 0.2; w = 0.8; h = 0.6
///
/// [scene.rois.doorway]
/// type = "line"
/// line = { start = [0.5, 0.0], end = [0.5, 1.0] }
/// line_threshold = 2
///
/// [scene.rois.play_area]
/// type = "polygon"
/// vertices = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
/// ```
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RoiDef {
    /// Axis-aligned rectangle (default).
    Rect { x: f32, y: f32, w: f32, h: f32 },
    /// Convex/concave polygon via ray-casting.
    #[serde(alias = "poly")]
    Polygon { vertices: Vec<[f32; 2]> },
    /// Directed line segment for crossing detection.
    Line {
        line: LineDef,
        /// Minimum crossing frames to trigger (default: 1).
        #[serde(default = "default_line_threshold")]
        line_threshold: usize,
    },
}

fn default_line_threshold() -> usize { 1 }

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // Deserialized by serde; validated at runtime via line crossing logic.
pub struct LineDef {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VizSettings {
    #[allow(dead_code)] // Read by serde deserialization; passed to viz subsystem via from_file.
    pub rerun_addr: String,
}

impl SpatialConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        let full: FullConfig = toml::from_str(&std::fs::read_to_string(path)?)?;
        Ok(Self { stream: full.stream, bus: full.bus, qos: full.qos, scene: full.scene, viz: full.viz, poi_lock: full.poi_lock })
    }
    pub fn rois(&self) -> &HashMap<String, RoiDef> {
        &self.scene.rois
    }
}

// Full TOML config (we only use subset of fields)
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FullConfig {
    stream: StreamInfo,
    bus: BusConfig,
    #[serde(default)]
    qos: mana_bus::QosConfig,
    scene: SceneSettings,
    viz: Option<VizSettings>,
    #[serde(default)]
    poi_lock: PoiLockConfig,
}

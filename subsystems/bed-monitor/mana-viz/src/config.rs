// mana-viz/src/config.rs
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VizConfig {
    pub stream: StreamInfo,
    pub bus: BusConfig,
    /// Declarative per-topic QoS (ADR-016). Must resolve to the same profile the
    /// producers use for shared topics (iceoryx2 participants must agree).
    #[serde(default)]
    pub qos: mana_bus::QosConfig,
    pub viz: VizSettings,
    #[serde(default)]
    pub recording: RecordingSettings,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamInfo {
    pub id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    #[allow(dead_code)] // Validated at runtime by iceoryx2 init; read by serde.
    pub backend: String,
    pub service_prefix: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VizSettings {
    #[serde(default = "default_rerun_addr")]
    pub rerun_addr: String,
}

fn default_rerun_addr() -> String {
    "0.0.0.0:9876".into()
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct RecordingSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub path: String,
    #[allow(dead_code)] // Read by serde; compression handled by rerun internally.
    #[serde(default = "default_compress")]
    pub compress: String,
}

fn default_compress() -> String {
    "zstd".into()
}

impl VizConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
    }
    pub fn rerun_addr(&self) -> &str {
        &self.viz.rerun_addr
    }
    pub fn record(&self) -> bool {
        self.recording.enabled
    }
}

// mana-ingest/src/config.rs — Ingest-specific TOML config slice
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestConfig {
    pub stream: StreamInfo,
    pub source: SourceConfig,
    pub bus: BusConfig,
    /// Declarative per-topic QoS (ADR-016). Absent → iceoryx2 defaults.
    #[serde(default)]
    pub qos: mana_bus::QosConfig,
    /// Safety cap on publish frame rate. The source's native FPS is
    /// clamped to this ceiling — protecting downstream consumers
    /// (iceoryx2 SHM, ML models) from unsustainable rates. Default 30.
    #[serde(default = "default_max_fps")]
    pub max_fps: u32,
}

fn default_max_fps() -> u32 { 30 }

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamInfo {
    pub id: String,
    #[serde(default)]
    #[allow(dead_code)] // Read by serde deserialization.
    pub description: String,
}

/// RTSP transport protocol.
#[derive(Debug, Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum Transport {
    #[default]
    Tcp,
    Udp,
}

/// H.264 decode backend. Software is always available; Vaapi requires the
/// `vaapi` compile-time feature and libva + intel-media-driver at runtime.
#[derive(Debug, Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum Decode {
    #[default]
    Software,
    #[cfg(feature = "vaapi")]
    Vaapi,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum SourceConfig {
    #[serde(rename = "file")]
    File {
        path: String,
        width: u32,
        height: u32,
        pixel_format: String,
        fps: u32,
        #[serde(default)]
        #[allow(dead_code)] // Read by serde deserialization.
        r#loop: bool,
        #[serde(default)]
        iframes_only: bool,
    },
    #[serde(rename = "rtsp")]
    Rtsp {
        uri: String,
        width: u32,
        height: u32,
        pixel_format: String,
        #[serde(default)]
        transport: Transport,
        #[serde(default)]
        decode: Decode,
        #[serde(default)]
        iframes_only: bool,
        #[serde(default)]
        username: Option<String>,
        #[serde(default)]
        password: Option<String>,
    },
}

impl SourceConfig {
    pub fn frame_dims(&self) -> (u32, u32, &str) {
        match self {
            Self::File { width, height, pixel_format, .. } => (*width, *height, pixel_format.as_str()),
            Self::Rtsp { width, height, pixel_format, .. } => (*width, *height, pixel_format.as_str()),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    #[allow(dead_code)] // Read by serde deserialization; validated at runtime by iceoryx2 init.
    pub backend: String,
    pub service_prefix: String,
}

impl IngestConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&content)?;
        if let Err(errs) = cfg.validate() {
            anyhow::bail!("config validation: {}", errs.join("; "));
        }
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.max_fps == 0 {
            errs.push("max_fps must be > 0".into());
        }
        // Fail fast on an unsupported pixel_format at load time instead of
        // silently falling back to RGB8 at decode time (which would publish
        // mislabelled frames). Single source of truth: the same parser the
        // decoders use.
        let (_, _, pixel_format) = self.source.frame_dims();
        if let Err(e) = crate::source::parse_pixel_format(pixel_format) {
            errs.push(format!("source.pixel_format: {e}"));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

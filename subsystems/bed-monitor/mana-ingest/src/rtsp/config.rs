// mana-ingest/src/rtsp/config.rs — RTSP source configuration
// =======================================================================
use crate::config::{Decode, Transport};

/// Builder-style config for RtspSource. Named struct prevents argument-order
/// bugs with positional parameters (uri, width, height, pixel_format are all
/// strings/u32 — easy to swap by accident).
#[derive(Debug, Clone)]
pub(crate) struct RtspSourceConfig {
    pub uri: String,
    pub width: u32,
    pub height: u32,
    pub pixel_format: String,
    pub transport: Transport,
    pub decode: Decode,
    pub iframes_only: bool,
    pub username: Option<String>,
    pub password: Option<String>,
}

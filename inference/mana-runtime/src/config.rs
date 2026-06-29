// mana-runtime/src/config.rs — Per-service bus configuration.
// ===========================================================
// [`ServiceConfig`] is the POLICY a single vision service runs under: which
// iceoryx2 topics it speaks, its inference ROI, latency budget and queue policy.

use mana_bus::{QosProfile, Topic};
use mana_types::frame::RawFrameV1;

use crate::roi::InferenceRoi;

/// Configuration for a single vision service on the iceoryx2 bus.
#[derive(Debug, Clone)]
pub struct ServiceConfig {
    pub input_w: u32,
    pub input_h: u32,
    pub frame_service: String,
    pub output_service: String,
    pub roi: InferenceRoi,
    /// Maximum age (ns) a frame can have before being dropped as stale.
    /// `u64::MAX` disables the check (default).
    pub latency_budget_ns: u64,
    /// Queue policy for the frame subscriber.
    /// `All` processes every frame; `Latest` drains to the most recent.
    pub queue_policy: QueuePolicy,
    /// Declarative QoS for the OUTPUT service this engine *creates*
    /// (Detection/Pose/Segmentation) — ADR-016.
    pub output_qos: QosProfile,
    /// Declarative QoS for the `/Frame` INPUT service (ADR-016). ingest creates
    /// the service; the engine resolves the same `[qos.topics.Frame]` profile so
    /// both agree on safe-overflow + buffer regardless of which starts first.
    pub frame_qos: QosProfile,
}

/// How the frame subscriber handles backlog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueuePolicy {
    All,
    #[default]
    Latest,
}

impl ServiceConfig {
    pub fn new(input_w: u32, input_h: u32, prefix: &str, task: &str) -> Self {
        Self {
            input_w,
            input_h,
            frame_service: Topic::<RawFrameV1>::service(prefix).name().to_string(),
            output_service: format!("{prefix}/{task}"),
            roi: InferenceRoi::Full,
            latency_budget_ns: u64::MAX,
            queue_policy: QueuePolicy::default(),
            output_qos: QosProfile::DEFAULT,
            frame_qos: QosProfile::DEFAULT,
        }
    }

    pub fn with_roi(mut self, roi: InferenceRoi) -> Self {
        self.roi = roi;
        self
    }

    /// Set the QoS profile for the output service (ADR-016).
    #[must_use]
    pub fn with_output_qos(mut self, qos: QosProfile) -> Self {
        self.output_qos = qos;
        self
    }

    /// Set the QoS profile for the `/Frame` input service (ADR-016).
    #[must_use]
    pub fn with_frame_qos(mut self, qos: QosProfile) -> Self {
        self.frame_qos = qos;
        self
    }

    #[must_use]
    pub fn with_latency_budget_ms(mut self, budget_ms: u64) -> Self {
        self.latency_budget_ns = budget_ms.saturating_mul(1_000_000);
        self
    }

    #[must_use]
    pub fn with_queue_policy(mut self, policy: QueuePolicy) -> Self {
        self.queue_policy = policy;
        self
    }
}

/// Derive the heartbeat service name `{prefix}/Health/{task}` from a service
/// config (whose `frame_service` is `{prefix}/Frame` and `output_service` is
/// `{prefix}/{task}`). Liveness is published here so an external watchdog can
/// distinguish a hung service (no heartbeat) from a merely starved one.
pub(crate) fn health_service_name(config: &ServiceConfig) -> String {
    let prefix = config
        .frame_service
        .strip_suffix("/Frame")
        .unwrap_or(&config.frame_service);
    let task = config.output_service.rsplit('/').next().unwrap_or("unknown");
    format!("{prefix}/Health/{task}")
}

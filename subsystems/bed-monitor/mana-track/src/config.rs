// mana-track/src/config.rs — TOML deserialization for [tracker] section.
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackConfig {
    pub bus: BusConfig,
    /// Declarative per-topic QoS (ADR-016). Absent → iceoryx2 defaults.
    #[serde(default)]
    pub qos: mana_bus::QosConfig,
    #[serde(default)]
    pub tracker: TrackerParams,
    #[serde(default)]
    pub scene_gauge: SceneGaugeConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    /// Transport backend. Currently only `"iceoryx2"` is supported;
    /// any other value causes the service to exit with an error at startup.
    /// Multi-backend support is deferred to a future release.
    pub backend: String,
    pub service_prefix: String,
}

/// Per-class tracking thresholds — tuned for 1–2 fps, single-room,
/// 1–2 person clinical monitoring.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackerParams {
    /// Minimum detector confidence to consider a detection for tracking.
    #[serde(default = "default_confidence")]
    pub confidence_floor: f32,
    /// IoU above this threshold → detection belongs to the same entity.
    #[serde(default = "default_iou")]
    pub iou_threshold: f32,
    /// Normalised centroid-distance fallback threshold
    /// (distance / bbox_diagonal).
    #[serde(default = "default_dist")]
    pub dist_threshold: f32,
    /// Kalman process-noise for position (normalised coords²).
    #[serde(default = "default_process_noise_pos")]
    pub process_noise_pos: f32,
    /// Kalman process-noise for velocity.
    #[serde(default = "default_process_noise_vel")]
    pub process_noise_vel: f32,
    /// Kalman measurement-noise (normalised coords²).
    #[serde(default = "default_measurement_noise")]
    pub measurement_noise: f32,
    /// Initial state uncertainty.
    #[serde(default = "default_initial_uncertainty")]
    pub initial_uncertainty: f32,
    /// Velocity decay per second.
    #[serde(default = "default_velocity_decay")]
    pub velocity_decay: f32,
    /// M‑de‑N window size.
    #[serde(default = "default_confirm_window")]
    pub confirm_window: u32,
    /// Minimum positive observations within the window.
    #[serde(default = "default_confirm_min_present")]
    pub confirm_min_present: u32,
    /// Consecutive misses before an unconfirmed track is garbage-collected.
    #[serde(default = "default_max_age")]
    pub max_age_frames: u32,
    /// Consecutive misses before a confirmed track is garbage-collected.
    #[serde(default = "default_max_misses")]
    pub max_misses: u32,
    /// Confidence EMA time constant in milliseconds. 0 = passthrough.
    #[serde(default = "default_confidence_ema_tau")]
    pub confidence_ema_tau_ms: f32,

    // ── Multi-modal thresholds (P1.1+) ──────────────────────
    /// Pose bbox-to-track IoU threshold for keypoint assignment.
    /// Pose keypoints are only assigned to tracks whose predicted
    /// bbox overlaps with the pose bbox by at least this IoU.
    /// Range 0.0–1.0. Default 0.3 matches common COCO pose tracking
    /// thresholds.
    #[serde(default = "default_pose_iou")]
    pub pose_iou_threshold: f32,
    // NOTE: pose staleness is intentionally NOT handled here. The tracker is
    // mechanism-pure — it ships keypoints + `pose_timestamp_ns` and a consumer
    // applies its own staleness policy (a fall detector wants 200ms, a logger
    // 5s). That threshold belongs in the consuming crate's config, not here
    // (mechanism vs policy — same reasoning as ADR-005's role-free Entity).

    // ── Multi-modal (P1-post) ──────────────────────────────
    /// Segment bbox-to-track IoU threshold for mask assignment.
    /// Range 0.0–1.0. Default 0.2 — masks are less precise than
    /// keypoints for IoU matching (the crop offset defines the bbox
    /// in pixel space, which can shift after normalisation).
    #[serde(default = "default_mask_iou")]
    pub mask_iou_threshold: f32,
    /// Wall-clock seconds without a fresh frame before the tracker
    /// enters starvation mode. While starved, tracks are coasted
    /// forward and `missed_frames` increments each tick, so tracks
    /// eventually get garbage-collected. readiness=false is published
    /// in the heartbeat for the supervisor's graduated watchdog.
    /// Default 5.0 s — 2× the expected max inter-frame gap at 2 fps.
    #[serde(default = "default_starvation_timeout")]
    pub starvation_timeout_secs: f64,
}

const DEFAULT_CONFIDENCE_FLOOR: f32 = 0.3;
const DEFAULT_IOU_THRESHOLD: f32 = 0.15;
const DEFAULT_DIST_THRESHOLD: f32 = 1.5;
const DEFAULT_PROCESS_NOISE_POS: f32 = 5e-5;
const DEFAULT_PROCESS_NOISE_VEL: f32 = 1e-3;
const DEFAULT_MEASUREMENT_NOISE: f32 = 5e-4;
const DEFAULT_INITIAL_UNCERTAINTY: f32 = 1.0;
const DEFAULT_VELOCITY_DECAY: f32 = 1.0;
const DEFAULT_CONFIRM_WINDOW: u32 = 4;
const DEFAULT_CONFIRM_MIN_PRESENT: u32 = 2;
const DEFAULT_MAX_AGE_FRAMES: u32 = 15;
const DEFAULT_MAX_MISSES: u32 = 8;
const DEFAULT_CONFIDENCE_EMA_TAU_MS: f32 = 500.0;
const DEFAULT_POSE_IOU_THRESHOLD: f32 = 0.3;
const DEFAULT_MASK_IOU_THRESHOLD: f32 = 0.2;
const DEFAULT_STARVATION_TIMEOUT: f64 = 5.0;

// Serde #[serde(default = "...")] requires fn pointers, not consts.
// These wrappers exist only to bridge that gap.
macro_rules! default_fn { ($name:ident: $ty:ty = $val:ident) => {
    #[doc(hidden)] #[allow(non_upper_case_globals)]
    fn $name() -> $ty { $val }
}}

default_fn!(default_confidence: f32 = DEFAULT_CONFIDENCE_FLOOR);
default_fn!(default_iou: f32 = DEFAULT_IOU_THRESHOLD);
default_fn!(default_dist: f32 = DEFAULT_DIST_THRESHOLD);
default_fn!(default_process_noise_pos: f32 = DEFAULT_PROCESS_NOISE_POS);
default_fn!(default_process_noise_vel: f32 = DEFAULT_PROCESS_NOISE_VEL);
default_fn!(default_measurement_noise: f32 = DEFAULT_MEASUREMENT_NOISE);
default_fn!(default_initial_uncertainty: f32 = DEFAULT_INITIAL_UNCERTAINTY);
default_fn!(default_velocity_decay: f32 = DEFAULT_VELOCITY_DECAY);
default_fn!(default_confirm_window: u32 = DEFAULT_CONFIRM_WINDOW);
default_fn!(default_confirm_min_present: u32 = DEFAULT_CONFIRM_MIN_PRESENT);
default_fn!(default_max_age: u32 = DEFAULT_MAX_AGE_FRAMES);
default_fn!(default_max_misses: u32 = DEFAULT_MAX_MISSES);
default_fn!(default_confidence_ema_tau: f32 = DEFAULT_CONFIDENCE_EMA_TAU_MS);
default_fn!(default_pose_iou: f32 = DEFAULT_POSE_IOU_THRESHOLD);
default_fn!(default_mask_iou: f32 = DEFAULT_MASK_IOU_THRESHOLD);
default_fn!(default_starvation_timeout: f64 = DEFAULT_STARVATION_TIMEOUT);

impl TrackerParams {
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.confidence_floor < 0.0 || self.confidence_floor > 1.0 {
            errs.push("tracker.confidence_floor must be in [0.0, 1.0]".into());
        }
        if self.iou_threshold < 0.0 || self.iou_threshold > 1.0 {
            errs.push("tracker.iou_threshold must be in [0.0, 1.0]".into());
        }
        if self.dist_threshold < 0.0 {
            errs.push("tracker.dist_threshold must be >= 0".into());
        }
        if self.confirm_window == 0 {
            errs.push("tracker.confirm_window must be > 0".into());
        }
        if self.confirm_min_present == 0 || self.confirm_min_present > self.confirm_window {
            errs.push("tracker.confirm_min_present must be in [1, confirm_window]".into());
        }
        if self.starvation_timeout_secs < 0.0 {
            errs.push("tracker.starvation_timeout_secs must be >= 0".into());
        }
        if self.pose_iou_threshold < 0.0 || self.pose_iou_threshold > 1.0 {
            errs.push("tracker.pose_iou_threshold must be in [0.0, 1.0]".into());
        }
        if self.mask_iou_threshold < 0.0 || self.mask_iou_threshold > 1.0 {
            errs.push("tracker.mask_iou_threshold must be in [0.0, 1.0]".into());
        }
        if self.max_misses == 0 {
            errs.push("tracker.max_misses must be > 0".into());
        }
        if self.max_age_frames == 0 {
            errs.push("tracker.max_age_frames must be > 0".into());
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

impl Default for TrackerParams {
    fn default() -> Self {
        Self {
            confidence_floor: DEFAULT_CONFIDENCE_FLOOR,
            iou_threshold: DEFAULT_IOU_THRESHOLD,
            dist_threshold: DEFAULT_DIST_THRESHOLD,
            process_noise_pos: DEFAULT_PROCESS_NOISE_POS,
            process_noise_vel: DEFAULT_PROCESS_NOISE_VEL,
            measurement_noise: DEFAULT_MEASUREMENT_NOISE,
            initial_uncertainty: DEFAULT_INITIAL_UNCERTAINTY,
            velocity_decay: DEFAULT_VELOCITY_DECAY,
            confirm_window: DEFAULT_CONFIRM_WINDOW,
            confirm_min_present: DEFAULT_CONFIRM_MIN_PRESENT,
            max_age_frames: DEFAULT_MAX_AGE_FRAMES,
            max_misses: DEFAULT_MAX_MISSES,
            confidence_ema_tau_ms: DEFAULT_CONFIDENCE_EMA_TAU_MS,
            pose_iou_threshold: DEFAULT_POSE_IOU_THRESHOLD,
            mask_iou_threshold: DEFAULT_MASK_IOU_THRESHOLD,
            starvation_timeout_secs: DEFAULT_STARVATION_TIMEOUT,
        }
    }
}

impl TrackConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
    }
}

// ── SceneGauge Config ────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneGaugeConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_hysteresis")]
    pub profile_hysteresis_frames: u32,
    #[serde(default = "default_static")]
    pub static_threshold: f32,
    #[serde(default = "default_dynamic")]
    pub dynamic_threshold: f32,
    #[serde(default = "default_chaotic")]
    pub chaotic_threshold: f32,
    /// EMA smoothing factor for the scene-velocity energy (0..1). Higher =
    /// faster response, lower = more jitter rejection. Policy, not mechanism:
    /// the smoothing window is per-stream tuning, same as the thresholds.
    #[serde(default = "default_ema_alpha")]
    pub ema_alpha: f32,
}

fn default_hysteresis() -> u32 { 15 }
fn default_static() -> f32 { 0.1 }
fn default_dynamic() -> f32 { 0.5 }
fn default_chaotic() -> f32 { 1.0 }
fn default_ema_alpha() -> f32 { 0.3 }

impl Default for SceneGaugeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            profile_hysteresis_frames: 15,
            static_threshold: 0.1,
            dynamic_threshold: 0.5,
            chaotic_threshold: 1.0,
            ema_alpha: 0.3,
        }
    }
}

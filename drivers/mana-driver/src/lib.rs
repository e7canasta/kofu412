// mana-driver — the inference backend seam (the "Driver" plane).
// ============================================================
// Three planes mount the inference superloop (see docs ADR-0009):
//   Engine  (mana-runtime) — owns the OS: iceoryx2, lifecycle, ROI, the loop.
//   Driver  (this crate)   — owns the matmul: ONNX Runtime / OpenVINO / TensorRT.
//   Dialect (family crates)— owns pre/post: YOLO / YOLO26 / RF-DETR × det/pose/seg.
//
// The Driver is MECHANISM only. It knows nothing about model families or tasks
// (that is the Dialect plane) and nothing about the bus or lifecycle (that is the
// Engine). It takes a preprocessed NCHW f32 tensor and returns raw output tensors.
//
// This is JPA's "Driver" (the JDBC vendor connection): Postgres/MySQL/Oracle ≈
// ONNX/OpenVINO/TensorRT. The axis is orthogonal to the Dialect (model family),
// which is what makes this MORE general than JPA — see [[inference-three-planes]].
#![forbid(unsafe_code)]

// ── Device (POLICY) ──────────────────────────────────────────────

/// Target compute device for an [`InferenceDriver`].
///
/// This is POLICY from the stream TOML. Each backend maps it to its own
/// implementation: ORT uses execution providers, OpenVINO uses its native
/// device string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Gpu,
    Npu,
    Auto,
}

impl Device {
    /// Parse a device string from TOML policy. Returns `None` for unknown values
    /// so callers can log a warning instead of silently falling back to CPU.
    ///
    /// Note: not a `FromStr` impl — this returns `Option`, not `Result`,
    /// because unrecognised strings are a policy error, not a parse error.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Some(Self::Cpu),
            "gpu" => Some(Self::Gpu),
            "npu" => Some(Self::Npu),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::Auto => "auto",
        }
    }
}

// ── Session model ────────────────────────────────────────────────

/// How a driver wants to be hosted by the engine — its concurrency / session model.
///
/// The engine and `mana-boot` use this to decide process topology
/// (`process-per-model` vs `composed`) without the driver code knowing or caring
/// (the ROS2 node-vs-executor split: topology is config, not code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionModel {
    /// One session pinned to one OS thread; `Send` but not `Sync`, no internal
    /// parallelism. The engine must not share it across threads, but several may
    /// share a vendor context (e.g. OpenVINO `Core`) within one process.
    ///
    /// **Thread-safety contract:** an `Exclusive` driver MUST NOT be accessed
    /// from multiple OS threads concurrently. The engine is responsible for
    /// pinning it to a single executor thread. No runtime check is performed;
    /// violation is UB (data race on the vendor's internal state).
    /// e.g. OpenVINO `InferRequest`.
    Exclusive,
    /// The driver owns an internal thread pool; a single session already
    /// saturates the device. It is `Send + Sync`-safe.
    /// e.g. ONNX Runtime.
    InternallyParallel,
}

// ── Driver trait ─────────────────────────────────────────────────

/// The inference backend seam: turn a preprocessed tensor into raw output tensors.
///
/// Vendor-specific implementations (`OrtSession`, `OpenVinoSession`, …) live in
/// their own crates and implement this trait. The engine is generic over it.
pub trait InferenceDriver: Send {
    /// Run inference on a flat **batch-1 NCHW** `f32` tensor, where
    /// `chw = [channels, height, width]`.
    ///
    /// Returns **every** output head as a flat `f32` buffer, in the model's output
    /// order. Single-output models return a one-element `Vec`; multi-head models
    /// (e.g. segmentation: detection head + mask protos) return several. This is
    /// the common denominator the engine's single- and multi-output loops share.
    fn infer(&mut self, input: &[f32], chw: [usize; 3]) -> anyhow::Result<Vec<Vec<f32>>>;

    /// Number of output tensors the loaded model produces.
    ///
    /// Returns 0 when unknown (default): the driver cannot introspect its model
    /// and callers should skip model↔dialect validation. Drivers that CAN
    /// introspect (ONNX Runtime, OpenVINO) override this with the actual count.
    fn output_count(&self) -> usize {
        0
    }

    /// Model input shape `(channels, height, width)` read from the model file.
    ///
    /// Returns `None` when unknown (default) or when the model has dynamic input
    /// dimensions. Drivers that CAN introspect (ONNX Runtime) override this.
    /// Used by the factory to validate model↔dialect input size at startup
    /// (US-PIPELINE-01): prevents the scenario where TOML says `input_w=320` but
    /// the ONNX model expects 640, producing silently wrong tensors on dynamic-shape
    /// models.
    fn input_shape(&self) -> Option<[usize; 3]> {
        None
    }

    /// How this driver wants to be hosted (concurrency / session model).
    fn session_model(&self) -> SessionModel;
}

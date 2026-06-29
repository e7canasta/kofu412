// mana-ort — Shared ONNX Runtime session abstraction.
// ================================================================
// Extracted from mana-detect's model.rs. Used by mana-detect-core,
// mana-pose-core, and mana-segment-core to avoid duplicating
// Session::builder()? → commit_from_file() → run() boilerplate.
//
// Design: zero mana-types dependency. Pure ORT wrapper.
// Input:  flat f32 slice (NCHW layout data).
// Output: flat f32 slice (raw model output).
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::OnceLock;

use ort::session::Session;

// ── Global ORT initialisation ───────────────────────────────────

/// Tracks the result of the one-time ONNX Runtime environment init so repeated
/// calls (e.g. one per test) are idempotent and never double-commit.
static ORT_READY: OnceLock<bool> = OnceLock::new();

/// Initialise ONNX Runtime once per process. Every binary MUST call this before
/// creating any [`OrtSession`].
///
/// `ort` is built with the `load-dynamic` feature, so the ONNX Runtime shared
/// library is `dlopen`'d at runtime. This function **requires** `ORT_DYLIB_PATH`
/// and deliberately does NOT fall back to a system search: an auto-discovered
/// `libonnxruntime.so` (e.g. the one bundled with Calibre) can be ABI-incompatible
/// and **hang the process** during init with no CPU activity. Failing fast with a
/// clear error is far better than that silent hang.
///
/// Returns an error (never panics, never hangs) when `ORT_DYLIB_PATH` is unset,
/// points at a missing file, or the library fails to load. The init itself runs
/// at most once; later calls return the cached result.
pub fn init(name: &str) -> anyhow::Result<()> {
    let path = std::env::var("ORT_DYLIB_PATH").map_err(|_| {
        anyhow::anyhow!(
            "ORT_DYLIB_PATH is not set. mana-ort loads ONNX Runtime dynamically and will \
             NOT auto-search the system (that can pick up an incompatible libonnxruntime.so \
             and hang). Point it at a compatible library, e.g.:\n  \
             export ORT_DYLIB_PATH=.../onnxruntime/capi/libonnxruntime.so.1.24.1"
        )
    })?;

    if !Path::new(&path).is_file() {
        return Err(anyhow::anyhow!(
            "ORT_DYLIB_PATH points at a file that does not exist:\n  {path}\n\
             Check the version suffix — the path must be an existing libonnxruntime.so \
             (e.g. ...libonnxruntime.so.1.24.1)."
        ));
    }

    let ready = *ORT_READY.get_or_init(|| {
        tracing::info!(%path, name, "loading ONNX Runtime shared library");
        match ort::init_from(&path) {
            Ok(builder) => {
                builder.with_name(name).commit();
                true
            }
            Err(e) => {
                tracing::error!(%path, error = %e, "failed to load ONNX Runtime dylib");
                false
            }
        }
    });

    if ready {
        Ok(())
    } else {
        Err(anyhow::anyhow!(
            "ONNX Runtime failed to initialise from ORT_DYLIB_PATH='{path}' (see log above). \
             Ensure it is a valid libonnxruntime.so compatible with ort 2.0 (api-24)."
        ))
    }
}

// ── Session ─────────────────────────────────────────────────────

pub struct OrtSession {
    session: Session,
    input_name: String,
    /// Model input shape `(c, h, w)` read from the ONNX file — the source of
    /// truth when `metadata.yaml` disagrees (e.g. yolo26x-pose-640 wants 320).
    /// `None` when the model has a dynamic input shape; callers must fall back
    /// to the metadata value.
    pub input_shape: Option<[usize; 3]>,
    /// Number of output tensors the loaded model produces. Used for model↔dialect
    /// validation at startup (US-PIPELINE-01).
    output_count: usize,
}

impl OrtSession {
    /// Load an ONNX model for CPU inference (backward-compat wrapper).
    pub fn load(path: &str) -> ort::Result<Self> {
        Self::load_with_device(path, mana_driver::Device::Cpu)
    }

    /// Load an ONNX model with a target execution provider device.
    pub fn load_with_device(path: &str, device: mana_driver::Device) -> ort::Result<Self> {
        tracing::info!(path, device = device.as_str(), "loading ONNX model");

        let mut builder = Session::builder()?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?;

        if device != mana_driver::Device::Cpu {
            let ov = ort::ep::OpenVINO::default()
                .with_device_type(device.as_str().to_uppercase())
                .build();
            builder = builder.with_execution_providers([ov])?;
            tracing::info!(device = device.as_str(), "registered OpenVINO EP");
        }

        let session = builder.commit_from_file(path)?;

        let input_name = session
            .inputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "images".to_string());

        let first_input = &session.inputs()[0];
        let output_count = session.outputs().len();

        let input_shape = first_input.dtype().tensor_shape().and_then(|s| {
            let dims: &[i64] = s;
            if dims.len() >= 4 && dims[1] > 0 && dims[2] > 0 && dims[3] > 0 {
                Some([dims[1] as usize, dims[2] as usize, dims[3] as usize])
            } else {
                None
            }
        });

        tracing::info!(
            input = %input_name,
            input_shape = ?input_shape,
            input_dtype = ?first_input.dtype(),
            outputs = output_count,
            "model loaded"
        );

        Ok(Self {
            session,
            input_name,
            input_shape,
            output_count,
        })
    }

    pub fn run(&mut self, input: &[f32], shape: [usize; 3]) -> ort::Result<Vec<f32>> {
        let [c, h, w] = shape;
        // Borrow the input view directly — no owned copy. The tensor only needs to
        // live for this run() call, so a borrow is sound and saves one full input
        // tensor memcpy (~3·H·W·4 bytes) per frame.
        let input_tensor = ort::value::TensorRef::from_array_view(([1usize, c, h, w], input))?;

        let outputs = self.session.run(ort::inputs![
            self.input_name.as_str() => input_tensor
        ])?;

        let output = &outputs[0];
        let (_shape, out_data) = output.try_extract_tensor::<f32>()?;
        Ok(out_data.to_vec())
    }

    /// Run inference and return ALL output tensors (for multi-head models like segmentation).
    pub fn run_all(&mut self, input: &[f32], shape: [usize; 3]) -> ort::Result<Vec<Vec<f32>>> {
        let [c, h, w] = shape;
        // Borrow the input view directly — no owned copy. The tensor only needs to
        // live for this run() call, so a borrow is sound and saves one full input
        // tensor memcpy (~3·H·W·4 bytes) per frame.
        let input_tensor = ort::value::TensorRef::from_array_view(([1usize, c, h, w], input))?;

        let outputs = self.session.run(ort::inputs![
            self.input_name.as_str() => input_tensor
        ])?;

        let mut result = Vec::with_capacity(outputs.len());
        for i in 0..outputs.len() {
            let (_shape, out_data) = outputs[i].try_extract_tensor::<f32>()?;
            result.push(out_data.to_vec());
        }
        Ok(result)
    }
}

// The Driver-plane seam (see mana-driver). ORT owns an internal thread pool, so a
// single session already saturates the device → `InternallyParallel`. `infer` is
// just `run_all` with the error mapped into the engine-neutral `anyhow`.
impl mana_driver::InferenceDriver for OrtSession {
    fn infer(&mut self, input: &[f32], chw: [usize; 3]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.run_all(input, chw)
            .map_err(|e| anyhow::anyhow!("ort inference: {e}"))
    }

    fn output_count(&self) -> usize {
        self.output_count
    }

    fn input_shape(&self) -> Option<[usize; 3]> {
        self.input_shape
    }

    fn session_model(&self) -> mana_driver::SessionModel {
        mana_driver::SessionModel::InternallyParallel
    }
}

//! OpenVINO inference session — the `OpenVinoSession` Driver.
//!
//! Single-threaded synchronous inference over an OpenVINO IR model. The
//! `InferRequest` is created lazily and reused (the documented fast path for
//! video streams). Reports `SessionModel::Exclusive`: OpenVINO requests are
//! `Send` but not `Sync`, so the engine must pin one session to one thread.

use std::borrow::Cow;

use mana_driver::{Device, InferenceDriver, SessionModel};
use openvino::{Core, DeviceType, ElementType, InferRequest, Shape, Tensor};

/// A compiled OpenVINO model ready for repeated inference.
pub struct OpenVinoSession {
    /// Kept alive for the session lifetime: the compiled model borrows from it.
    #[allow(dead_code)] // Lifetime guardian: the OpenVINO CompiledModel borrows from Core.
    core: Core,
    compiled: openvino::CompiledModel,
    /// Cached request — created on first `infer`, reused afterwards.
    request: Option<InferRequest>,
    /// Input tensor name, if the export named it (YOLO exports often don't).
    input_name: Option<String>,
    /// Number of output heads, queried from the compiled model at load time.
    output_count: usize,
}

impl OpenVinoSession {
    /// Load an IR model (`.xml` + `.bin`) and compile it for `device`.
    pub fn load(xml_path: &str, bin_path: &str, device: Device) -> anyhow::Result<Self> {
        let mut core = Core::new().map_err(|e| anyhow::anyhow!("openvino core: {e}"))?;

        let model = core
            .read_model_from_file(xml_path, bin_path)
            .map_err(|e| anyhow::anyhow!("openvino read model: {e}"))?;

        // Unnamed exports fall back to index-0 access in `infer`.
        let input_name = model
            .get_input_by_index(0)
            .ok()
            .and_then(|node| node.get_name().ok());

        let ov_device = map_device(device);
        let compiled = core
            .compile_model(&model, ov_device)
            .map_err(|e| anyhow::anyhow!("openvino compile: {e}"))?;

        let output_count = compiled
            .get_outputs_len()
            .map_err(|e| anyhow::anyhow!("openvino output count: {e}"))?;

        tracing::info!(xml = xml_path, device = device.as_str(), ?input_name, output_count, "openvino model loaded");

        Ok(Self {
            core,
            compiled,
            request: None,
            input_name,
            output_count,
        })
    }
}

impl InferenceDriver for OpenVinoSession {
    fn infer(&mut self, input: &[f32], chw: [usize; 3]) -> anyhow::Result<Vec<Vec<f32>>> {
        let [c, h, w] = chw;

        // Build the batch-1 NCHW F32 input tensor and fill it.
        let shape = Shape::new(&[1, c as i64, h as i64, w as i64])
            .map_err(|e| anyhow::anyhow!("openvino shape: {e}"))?;
        let mut tensor = Tensor::new(ElementType::F32, &shape)
            .map_err(|e| anyhow::anyhow!("openvino tensor alloc: {e}"))?;
        tensor
            .get_data_mut::<f32>()
            .map_err(|e| anyhow::anyhow!("openvino tensor data: {e}"))?
            .copy_from_slice(input);

        // Lazily create and reuse the request (fast path).
        if self.request.is_none() {
            self.request = Some(
                self.compiled
                    .create_infer_request()
                    .map_err(|e| anyhow::anyhow!("openvino request: {e}"))?,
            );
        }
        let req = self.request.as_mut().expect("request just set");

        match &self.input_name {
            Some(name) => req.set_tensor(name, &tensor),
            None => req.set_input_tensor_by_index(0, &tensor),
        }
        .map_err(|e| anyhow::anyhow!("openvino set input: {e}"))?;

        req.infer()
            .map_err(|e| anyhow::anyhow!("openvino infer: {e}"))?;

        // Collect every output head, in model order.
        let mut outputs = Vec::with_capacity(self.output_count);
        for i in 0..self.output_count {
            let t = req
                .get_output_tensor_by_index(i)
                .map_err(|e| anyhow::anyhow!("openvino output {i}: {e}"))?;
            outputs.push(extract_f32(&t)?);
        }
        Ok(outputs)
    }

    fn session_model(&self) -> SessionModel {
        SessionModel::Exclusive
    }
}

/// Extract an output tensor as `Vec<f32>`, converting F16 → F32 on read.
fn extract_f32(tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
    let elem = tensor
        .get_element_type()
        .map_err(|e| anyhow::anyhow!("openvino elem type: {e}"))?;
    match elem {
        ElementType::F32 => Ok(tensor
            .get_data::<f32>()
            .map_err(|e| anyhow::anyhow!("openvino f32 read: {e}"))?
            .to_vec()),
        ElementType::F16 => {
            let raw = tensor
                .get_data::<half::f16>()
                .map_err(|e| anyhow::anyhow!("openvino f16 read: {e}"))?;
            Ok(raw.iter().map(|&h| h.to_f32()).collect())
        }
        other => Err(anyhow::anyhow!("unsupported output element type: {other:?}")),
    }
}

/// Map a [`Device`] to an OpenVINO `DeviceType`.
fn map_device(device: Device) -> DeviceType<'static> {
    match device {
        Device::Gpu => DeviceType::GPU,
        Device::Npu => DeviceType::NPU,
        Device::Auto => DeviceType::Other(Cow::Borrowed("AUTO")),
        Device::Cpu => DeviceType::CPU,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test mirroring the legacy `test_model_inference`: load an IR model
    /// and run one inference. Skipped unless `MANA_OV_MODEL_XML` / `_BIN` point at
    /// a real model AND the OpenVINO runtime is installed.
    #[test]
    fn openvino_infer_smoke() {
        let (Ok(xml), Ok(bin)) = (
            std::env::var("MANA_OV_MODEL_XML"),
            std::env::var("MANA_OV_MODEL_BIN"),
        ) else {
            eprintln!("skipping: set MANA_OV_MODEL_XML / MANA_OV_MODEL_BIN to run");
            return;
        };

        // Default YOLO input geometry; override via env if needed.
        let side: usize = std::env::var("MANA_OV_MODEL_SIDE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(640);

        let mut session = OpenVinoSession::load(&xml, &bin, Device::Cpu).expect("load model");
        let input = vec![0.0f32; 3 * side * side];
        let outputs = session.infer(&input, [3, side, side]).expect("infer");

        assert!(!outputs.is_empty(), "model produced no output heads");
        assert!(
            outputs.iter().all(|o| !o.is_empty()),
            "an output head was empty"
        );
    }
}

// mana-inference/src/factory.rs — the driver-model registration table.
// ======================================================================
// Kernel doctrine: ONE place that maps (backend, family) → concrete (Driver,
// Dialect), like a driver registration table. Compile-time `match`, no `dlopen`.
// The two axes are ORTHOGONAL — backend and family are chosen independently, so
// they collapse into two small matches instead of a backend×family explosion.

use mana_driver::{Device, InferenceDriver};
use mana_runtime::Dialect;
use mana_types::detection::DetectionBatchV1;
use mana_types::pose::PoseBatchV1;

use mana_ort::OrtSession;
use mana_yolo::config::DetectConfig;
use mana_yolo::detect::{ClassicYoloDetect, DetectPolicy};
use mana_yolo::dialect::{YoloDetectDialect, YoloPoseDialect, YoloSegmentDialect};
use mana_yolo::pose::ClassicYoloPose;
use mana_yolo::segment::ClassicYoloSegment;
use mana_yolo26::detect::End2EndYoloDetect;
use mana_yolo26::dialect::{Yolo26DetectDialect, Yolo26PoseDialect, Yolo26SegmentDialect};
use mana_yolo26::pose::End2EndYoloPose;
use mana_yolo26::segment::End2EndYoloSegment;
use mana_rfdetr::detect::RFDetrDetect;
use mana_rfdetr::dialect::{RfDetrDetectDialect, RfDetrPoseDialect, RfDetrSegmentDialect};
use mana_rfdetr::pose::RFDetrPose;
use mana_rfdetr::segment::RFDetrSegment;

// ── Model↔dialect validation (US-PIPELINE-01) ────────────────────

/// Expected output-head count per (family, task). Kept in one table so the
/// "did you mean family X?" hint can look up the correct family from the
/// model's actual head count.
fn expected_heads(family: &str, task: &str) -> usize {
    match (family, task) {
        ("yolo" | "yolo8" | "yolo11", "detect") => 1,
        ("yolo" | "yolo8" | "yolo11", "pose") => 1,
        ("yolo" | "yolo8" | "yolo11", "segment") => 2,
        ("yolo26", "detect") => 1,
        ("yolo26", "pose") => 1,
        ("yolo26", "segment") => 2,
        ("rfdetr" | "rf-detr", "detect") => 2,
        ("rfdetr" | "rf-detr", "pose") => 3,
        ("rfdetr" | "rf-detr", "segment") => 3,
        _ => 0,
    }
}

/// Given the model's actual head count, suggest the most likely family.
fn suggest_family(actual_heads: usize, task: &str) -> &'static str {
    match (actual_heads, task) {
        (1, "detect") => "yolo or yolo26",
        (2, "detect") => "rfdetr",
        (1, "pose") => "yolo or yolo26",
        (3, "pose") => "rfdetr",
        (1, "segment") => "yolo11 (if single-head seg model)",
        (2, "segment") => "yolo or yolo26",
        (3, "segment") => "rfdetr",
        _ => "?",
    }
}

/// Validate that the loaded model's output head count matches the declared
/// dialect family. Fails fast at startup instead of producing garbage at
/// runtime (Linux-kernel doctrine: validate at the boundary).
fn validate_model_dialect(driver: &dyn InferenceDriver, family: &str, task: &str, config_w: u32, config_h: u32) -> anyhow::Result<()> {
    let model_heads = driver.output_count();
    if model_heads == 0 {
        return Ok(()); // driver cannot introspect — skip validation
    }
    let expected = expected_heads(family, task);
    if expected == 0 {
        return Ok(()); // unknown family — let the factory's own match handle it
    }
    if model_heads != expected {
        let hint = suggest_family(model_heads, task);
        anyhow::bail!(
            "model has {model_heads} output head(s), but family '{family}' expects {expected} for {task}.\n\
             hint: did you mean family '{hint}'?"
        );
    }
    tracing::info!(
        model_heads,
        family,
        task,
        "model↔dialect validated: {family}/{task} with {model_heads} head(s)"
    );
    validate_input_shape(driver, config_w, config_h, family, task)?;
    Ok(())
}

fn validate_input_shape(driver: &dyn InferenceDriver, config_w: u32, config_h: u32, family: &str, task: &str) -> anyhow::Result<()> {
    let Some([_c, model_h, model_w]) = driver.input_shape() else {
        return Ok(()); // dynamic shape or can't introspect — skip
    };
    let mw = model_w as u32;
    let mh = model_h as u32;
    if mw != config_w || mh != config_h {
        anyhow::bail!(
            "model input shape is {mw}×{mh}, but config says {config_w}×{config_h}.\n\
             {family}/{task}: update [models.{task}].input_w / input_h in your TOML to match the model,\n\
             or use a model exported at {config_w}×{config_h}."
        );
    }
    tracing::info!(mw, mh, "model input shape validated: {mw}×{mh}");
    Ok(())
}

// ── Driver ──────────────────────────────────────────────────────

pub fn build_driver(
    backend: &str,
    model_path: &str,
    device: Device,
) -> anyhow::Result<Box<dyn InferenceDriver + Send>> {
    match backend {
        "onnx" | "ort" => {
            let session = if device != Device::Cpu {
                OrtSession::load_with_device(model_path, device)
                    .map_err(|e| anyhow::anyhow!("ort load {model_path}: {e}"))?
            } else {
                OrtSession::load(model_path)
                    .map_err(|e| anyhow::anyhow!("ort load {model_path}: {e}"))?
            };
            Ok(Box::new(session))
        }
        "openvino" | "ov" => build_openvino(model_path, device),
        other => anyhow::bail!("unknown backend '{other}' (onnx | openvino)"),
    }
}

#[cfg(feature = "openvino")]
fn build_openvino(model_path: &str, device: Device) -> anyhow::Result<Box<dyn InferenceDriver + Send>> {
    let bin = std::path::Path::new(model_path).with_extension("bin");
    let session = mana_openvino::OpenVinoSession::load(model_path, &bin.to_string_lossy(), device)?;
    Ok(Box::new(session))
}

#[cfg(not(feature = "openvino"))]
fn build_openvino(_model_path: &str, _device: Device) -> anyhow::Result<Box<dyn InferenceDriver + Send>> {
    anyhow::bail!("backend 'openvino' not compiled in — rebuild with `--features openvino`")
}

// ── Detect ──────────────────────────────────────────────────────

pub fn build_detect_dialect(
    family: &str,
    cfg: &DetectConfig,
    driver: &dyn InferenceDriver,
) -> anyhow::Result<Box<dyn Dialect<Output = DetectionBatchV1>>> {
    validate_model_dialect(driver, family, "detect", cfg.input_w(), cfg.input_h())?;
    match family {
        "yolo" | "yolo8" | "yolo11" => {
            let mut decoder = ClassicYoloDetect::new(cfg.num_classes().unwrap_or(80));
            if cfg.extra() > 0 {
                decoder = decoder.with_extra_columns(cfg.extra());
            }
            let policy = DetectPolicy {
                classes: cfg.classes(),
                conf_threshold: cfg.confidence_threshold(),
                nms_threshold: cfg.nms_threshold(),
            };
            Ok(Box::new(YoloDetectDialect::new(decoder, policy)))
        }
        "yolo26" => {
            let decoder = End2EndYoloDetect::new(cfg.confidence_threshold()).with_imgsz(cfg.input_w());
            Ok(Box::new(Yolo26DetectDialect::new(decoder)))
        }
        "rfdetr" | "rf-detr" => {
            let decoder = RFDetrDetect::new(cfg.confidence_threshold()).with_imgsz(cfg.input_w());
            Ok(Box::new(RfDetrDetectDialect::new(decoder)))
        }
        other => anyhow::bail!("unknown family '{other}' (yolo | yolo26 | rfdetr)"),
    }
}

// ── Pose ────────────────────────────────────────────────────────

pub fn build_pose_dialect(
    family: &str,
    cfg: &mana_yolo::config::PoseConfig,
    driver: &dyn InferenceDriver,
) -> anyhow::Result<Box<dyn Dialect<Output = PoseBatchV1>>> {
    validate_model_dialect(driver, family, "pose", cfg.input_w(), cfg.input_h())?;
    match family {
        "yolo" | "yolo8" | "yolo11" => {
            let decoder = ClassicYoloPose::new(
                cfg.num_classes().unwrap_or(80),
                cfg.num_keypoints(),
                cfg.kpt_dim(),
                cfg.confidence_threshold(),
                cfg.nms_threshold(),
            );
            Ok(Box::new(YoloPoseDialect::new(decoder)))
        }
        "yolo26" => {
            let decoder = End2EndYoloPose::new(
                cfg.num_keypoints(),
                cfg.kpt_dim(),
                cfg.confidence_threshold(),
            ).with_kpt_threshold(cfg.kpt_threshold());
            Ok(Box::new(Yolo26PoseDialect::new(decoder)))
        }
        "rfdetr" | "rf-detr" => {
            let decoder = RFDetrPose::new(cfg.num_keypoints(), cfg.confidence_threshold())
                .with_kpt_threshold(cfg.kpt_threshold())
                .with_imgsz(cfg.input_w());
            Ok(Box::new(RfDetrPoseDialect::new(decoder)))
        }
        other => anyhow::bail!("unknown family '{other}' (yolo | yolo26 | rfdetr)"),
    }
}

// ── Segment ─────────────────────────────────────────────────────

pub fn build_segment_dialect(
    family: &str,
    cfg: &mana_yolo::config::SegmentConfig,
    driver: &dyn InferenceDriver,
) -> anyhow::Result<Box<dyn mana_runtime::SegmentDialect>> {
    validate_model_dialect(driver, family, "segment", cfg.input_w(), cfg.input_h())?;
    let policy = DetectPolicy {
        classes: vec![],
        conf_threshold: cfg.confidence_threshold(),
        nms_threshold: cfg.nms_threshold(),
    };
    match family {
        "yolo" | "yolo8" | "yolo11" => {
            let decoder = ClassicYoloSegment::new(
                cfg.num_classes().unwrap_or(80),
                cfg.nm().unwrap_or(32),
                cfg.confidence_threshold(),
                cfg.nms_threshold(),
            );
            Ok(Box::new(YoloSegmentDialect::new(decoder, policy)))
        }
        "yolo26" => {
            let decoder = End2EndYoloSegment::new(cfg.nm().unwrap_or(32), cfg.confidence_threshold())
                .with_polygon_simplify(cfg.polygon_simplify() as f64);
            Ok(Box::new(Yolo26SegmentDialect::new(decoder)))
        }
        "rfdetr" | "rf-detr" => {
            let decoder = RFDetrSegment::new(cfg.confidence_threshold())
                .with_polygon_simplify(cfg.polygon_simplify() as f64)
                .with_imgsz(cfg.input_w());
            Ok(Box::new(RfDetrSegmentDialect::new(decoder)))
        }
        other => anyhow::bail!("unknown family '{other}' (yolo | yolo26 | rfdetr)"),
    }
}

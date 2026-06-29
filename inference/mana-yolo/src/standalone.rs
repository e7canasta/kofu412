// mana-yolo-standalone — Offline test: image → ORT → decode → annotated + JSON.
// ============================================================================
// Supports --task detect|pose|segment. Runs ORT inference offline (no iceoryx2).
// Saves annotated JPEG and JSON results to --out directory.
//
// Usage:
//   cargo run -p mana-yolo --bin mana-yolo-standalone -- \
//     --task detect --image test.jpg --model models/public/yolo11x-seg-320/model.onnx \
//     --out /tmp/out --conf 0.4
#![forbid(unsafe_code)]

use clap::Parser;
use image::GenericImageView;
use mana_driver::InferenceDriver;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_yolo::detect::{ClassicYoloDetect, DetectPolicy};
use mana_yolo::pose::ClassicYoloPose;
use mana_yolo::segment::ClassicYoloSegment;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "mana-yolo-standalone", about = "Offline YOLO inference tester")]
struct Args {
    /// Task: detect, pose, or segment
    #[arg(long, default_value = "detect")]
    task: String,

    /// Input image (JPEG/PNG)
    #[arg(long)]
    image: PathBuf,

    /// ONNX model path
    #[arg(long)]
    model: PathBuf,

    /// Output directory
    #[arg(long, default_value = "/tmp/mana-yolo-standalone")]
    out: PathBuf,

    /// Confidence threshold (default 0.4)
    #[arg(long, default_value = "0.4")]
    conf: f32,

    /// NMS IoU threshold (default 0.5)
    #[arg(long, default_value = "0.5")]
    nms: f32,

    /// Number of classes (default 80 for detect/segment, 1 for pose)
    #[arg(long)]
    num_classes: Option<usize>,

    /// Extra columns beyond 4+nc (e.g. nm=32 for seg model used as detect)
    #[arg(long, default_value = "0")]
    extra: usize,

    /// Model input size (default 320)
    #[arg(long, default_value = "320")]
    imgsz: u32,

    /// Inference ROI: "full" (default), "center", or "x,y,w,h" (normalized).
    #[arg(long, default_value = "full")]
    roi: String,

    /// Model metadata.yaml (reads class names for annotation labels)
    #[arg(long)]
    metadata: Option<PathBuf>,

    /// Polygon simplification percentage [0.0, 1.0)
    #[arg(long, default_value = "0.75")]
    poly_pct: f64,

    /// Stream TOML (reads models.detect.classes or models.segment.classes for class filter)
    #[arg(long)]
    toml: Option<PathBuf>,

    /// Class IDs to keep (comma-separated, e.g. "0,56,57,59"). Overrides TOML.
    #[arg(long, value_delimiter = ',')]
    classes: Vec<u16>,

    /// Inference backend: "onnx" (default, model = .onnx) or "openvino"
    /// (model = .xml IR; the .bin sibling is loaded automatically).
    #[arg(long, default_value = "onnx")]
    backend: String,

    /// OpenVINO device (only with --backend openvino): "cpu" (default), "gpu",
    /// "npu", "auto". Maps to the OpenVINO device plugin.
    #[arg(long, default_value = "cpu")]
    device: String,
}

/// Build the inference driver for the chosen backend. Both `OrtSession` and
/// `OpenVinoSession` implement `InferenceDriver`, so the rest of the tool is
/// backend-agnostic.
fn build_driver(
    backend: &str,
    model_path: &str,
    device: &str,
) -> anyhow::Result<Box<dyn InferenceDriver>> {
    match backend {
        "onnx" | "ort" => {
            mana_ort::init("mana-yolo-standalone")?;
            Ok(Box::new(
                OrtSession::load(model_path).map_err(|e| anyhow::anyhow!("ort load: {e}"))?,
            ))
        }
        "openvino" | "ov" => {
            let dev = mana_driver::Device::from_str(device)
                .unwrap_or_else(|| {
                    tracing::warn!(%device, "unknown device, falling back to cpu");
                    mana_driver::Device::Cpu
                });
            build_openvino(model_path, dev)
        }
        other => anyhow::bail!("unknown backend '{other}' (onnx | openvino)"),
    }
}

#[cfg(feature = "openvino")]
fn build_openvino(model_path: &str, device: mana_driver::Device) -> anyhow::Result<Box<dyn InferenceDriver>> {
    let bin = std::path::Path::new(model_path).with_extension("bin");
    Ok(Box::new(mana_openvino::OpenVinoSession::load(
        model_path,
        &bin.to_string_lossy(),
        device,
    )?))
}

#[cfg(not(feature = "openvino"))]
fn build_openvino(_model_path: &str, _device: mana_driver::Device) -> anyhow::Result<Box<dyn InferenceDriver>> {
    anyhow::bail!("openvino backend not compiled in — rebuild with `--features openvino`")
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;

    // ── Class names: from metadata.yaml (no hardcoded defaults) ──────────
    let class_names = if let Some(ref p) = args.metadata {
        mana_yolo::load_class_names(p)
    } else {
        HashMap::new()
    };

    // ── Class filter: --classes flag > TOML > keep all ────────────────────
    let class_filter: Vec<u16> = if !args.classes.is_empty() {
        args.classes.clone()
    } else if let Some(ref p) = args.toml {
        let text = std::fs::read_to_string(p)?;
        let parsed: toml::Table = toml::from_str(&text)?;
        // Try both models.detect.classes and models.segment.classes
        let detect_cfg = parsed.get("models").and_then(|m| m.get("detect"));
        let seg_cfg = parsed.get("models").and_then(|m| m.get("segment"));
        let from_detect: Option<Vec<u16>> = detect_cfg
            .and_then(|d| d.get("classes"))
            .and_then(|c| c.clone().try_into::<Vec<u16>>().ok());
        let from_segment: Option<Vec<u16>> = seg_cfg
            .and_then(|d| d.get("classes"))
            .and_then(|c| c.clone().try_into::<Vec<u16>>().ok());
        from_detect.or(from_segment).unwrap_or_default()
    } else {
        vec![]
    };

    let img = image::open(&args.image)?;
    let (img_w, img_h) = img.dimensions();

    let model_path = args.model.to_string_lossy().to_string();
    let mut driver = build_driver(&args.backend, &model_path, &args.device)?;

    // Resolve inference ROI (POLICY) → crop (MECHANISM).
    let roi = mana_yolo::parse_roi(&args.roi).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (ox, oy, rw, rh) = roi.resolve(img_w, img_h);
    let roi_img = img.crop_imm(ox, oy, rw, rh);
    let geom = RoiGeom {
        frame_w: img_w,
        frame_h: img_h,
        ox,
        oy,
        rw,
        rh,
        input_w: args.imgsz,
        input_h: args.imgsz,
    };
    tracing::info!(?roi, ox, oy, rw, rh, "inference ROI");

    // Preprocess
    let pr = mana_image::preprocess::preprocess_yolo(&roi_img, args.imgsz, args.imgsz);
    let shape = [3usize, args.imgsz as usize, args.imgsz as usize];
    // One inference call returns all output heads (head 0 for detect/pose,
    // head 0 + proto head 1 for segment). Backend-agnostic via the driver.
    let outputs = driver.infer(&pr.tensor, shape)?;
    let output: &[f32] = &outputs[0];

    match args.task.as_str() {
        "detect" => {
            let nc = args.num_classes.unwrap_or(80);
            let mut decoder = ClassicYoloDetect::new(nc);
            if args.extra > 0 {
                decoder = decoder.with_extra_columns(args.extra);
            }
            let policy = DetectPolicy {
                classes: class_filter.clone(),
                conf_threshold: args.conf,
                nms_threshold: args.nms,
            };
            let detections = decoder.decode(output, &geom, &policy);

            // Detections are center-normalized in original space — exactly what
            // annotate_detections expects (it does (x - w/2) * width internally).
            let boxes: Vec<_> = detections
                .iter()
                .map(|d| (d.cx, d.cy, d.w, d.h, d.confidence, d.class_id))
                .collect();

            let annotated = mana_annotate::annotator::annotate_detections(&img, &boxes, &class_names);
            annotated.save(args.out.join("annotated.jpg"))?;
            println!("annotated → {}/annotated.jpg", args.out.display());

            let json = serde_json::json!({
                "task": "detect",
                "count": detections.len(),
                "detections": detections.iter().map(|d| serde_json::json!({
                    "x": d.cx, "y": d.cy, "w": d.w, "h": d.h,
                    "confidence": d.confidence,
                    "class_id": d.class_id,
                })).collect::<Vec<_>>(),
            });
            std::fs::write(args.out.join("detections.json"), serde_json::to_string_pretty(&json)?)?;
            println!("detections → {}/detections.json", args.out.display());
            println!("{} detections above conf={:.2}", detections.len(), args.conf);
        }

        "pose" => {
            let nc = args.num_classes.unwrap_or(1);
            let mut decoder = ClassicYoloPose::new(nc, 17, 3, args.conf, args.nms);
            let poses = decoder.decode(output, &geom);

            let mut annotated = img.to_rgb8();
            let pose_color = image::Rgb([255, 68, 79]);

            for pose in &poses {
                let kps: Vec<[f32; 3]> = pose.keypoints.iter()
                    .filter(|k| k.confidence > 0.0)
                    .map(|k| [k.x, k.y, k.confidence])
                    .collect();
                mana_annotate::annotate_poses(&mut annotated, &kps, 0.3, pose_color);
            }

            annotated.save(args.out.join("annotated.jpg"))?;
            println!("annotated → {}/annotated.jpg", args.out.display());

            let json = serde_json::json!({
                "task": "pose",
                "count": poses.len(),
                "poses": poses.iter().map(|p| serde_json::json!({
                    "confidence": p.confidence,
                    "keypoints": p.keypoints.iter().filter(|k| k.confidence > 0.0).map(|k| serde_json::json!({
                        "x": k.x, "y": k.y, "confidence": k.confidence,
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            });
            std::fs::write(args.out.join("poses.json"), serde_json::to_string_pretty(&json)?)?;
            println!("poses → {}/poses.json", args.out.display());
            println!("{} poses above conf={:.2}", poses.len(), args.conf);
        }

        "segment" => {
            let nc = args.num_classes.unwrap_or(80);
            let mut decoder = ClassicYoloSegment::new(nc, 32, args.conf, args.nms)
                .with_polygon_simplify(args.poly_pct);

            // Segment model has 2 outputs: detection head + proto masks —
            // both already in `outputs` from the single inference call above.
            let all_outputs = &outputs;
            anyhow::ensure!(all_outputs.len() >= 2, "segment model needs 2 outputs");

            decoder.infer_proto_shape(all_outputs[1].len());

            let policy = DetectPolicy {
                classes: vec![],
                conf_threshold: args.conf,
                nms_threshold: args.nms,
            };
            let results = decoder.decode(&all_outputs[0], &all_outputs[1], &geom, &policy);

            let count = mana_yolo::annotate_and_save_segments(
                &results, &img, img_w, img_h, &class_names, &args.out,
                serde_json::json!({}),
            )?;
            println!("{} segments above conf={:.2}", count, args.conf);
        }

        other => {
            anyhow::bail!("unknown --task '{other}'. Use detect, pose, or segment.");
        }
    }

    Ok(())
}

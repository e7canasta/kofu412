// mana-yolo26-standalone — Offline test: image → ORT → end2end decode → annotated + JSON.
// ====================================================================================
// Supports --task detect|pose|segment. Runs ORT inference offline (no iceoryx2).
// Uses end-to-end decoders (NMS baked into ONNX, no transpose needed).
//
// Usage:
//   cargo run -p mana-yolo26 --bin mana-yolo26-standalone -- \
//     --task detect --image test.jpg --model models/public/yolo26x-detect-640/yolo26x-detect-640.onnx \
//     --out /tmp/out --conf 0.4
#![forbid(unsafe_code)]

use clap::Parser;
use image::GenericImageView;
use mana_driver::InferenceDriver;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_yolo26::detect::End2EndYoloDetect;
use mana_yolo26::pose::End2EndYoloPose;
use mana_yolo26::segment::End2EndYoloSegment;
use std::path::PathBuf;

/// Parse a YAML metadata file for model info.
struct ModelMeta {
    imgsz: u32,
    nm: usize,
    kpt_shape: (usize, usize),
}

fn parse_metadata(path: &std::path::Path) -> ModelMeta {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut imgsz = 640u32;
    let mut nm = 32usize;
    let mut kpt_shape = (17usize, 3usize);

    for line in text.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("imgsz:") {
            // Parse [w, h] format
            let v = v.trim().trim_matches(|c| matches!(c, '[' | ']'));
            if let Some(w) = v.split(',').next() {
                if let Ok(w) = w.trim().parse() {
                    imgsz = w;
                }
            }
        } else if let Some(v) = t.strip_prefix("nm:") {
            if let Ok(n) = v.trim().parse() {
                nm = n;
            }
        } else if let Some(v) = t.strip_prefix("kpt_shape:") {
            if let Some(shape) = mana_decode_common::parse_kpt_shape(v.trim()) {
                kpt_shape = shape;
            }
        }
    }

    ModelMeta { imgsz, nm, kpt_shape }
}

#[derive(Parser)]
#[command(name = "mana-yolo26-standalone", about = "Offline YOLO26 end-to-end inference tester")]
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
    #[arg(long, default_value = "/tmp/mana-yolo26-standalone")]
    out: PathBuf,

    /// Confidence threshold (default 0.4)
    #[arg(long, default_value = "0.4")]
    conf: f32,

    /// Model metadata.yaml (reads task, imgsz, nm, kpt_shape, class names)
    #[arg(long)]
    metadata: Option<PathBuf>,

    /// Model input size (overrides metadata imgsz)
    #[arg(long)]
    imgsz: Option<u32>,

    /// Inference ROI: "full" (default), "center", or "x,y,w,h" (normalized).
    #[arg(long, default_value = "full")]
    roi: String,

    /// Class IDs to keep (comma-separated)
    #[arg(long, value_delimiter = ',')]
    classes: Vec<u16>,

    /// Keypoint threshold (default 0.3)
    #[arg(long, default_value = "0.3")]
    kpt_conf: f32,

    /// Polygon simplification percentage [0.0, 1.0)
    #[arg(long, default_value = "0.75")]
    poly_pct: f64,

    /// Inference backend: "onnx" (default, .onnx) or "openvino" (.xml IR).
    #[arg(long, default_value = "onnx")]
    backend: String,

    /// Device: cpu (default), gpu, npu, auto.
    #[arg(long, default_value = "cpu")]
    device: String,
}

/// Build the inference driver for the chosen backend (ORT or OpenVINO).
fn build_driver(backend: &str, model_path: &str, device: &str) -> anyhow::Result<Box<dyn InferenceDriver>> {
    match backend {
        "onnx" | "ort" => {
            mana_ort::init("mana-yolo26-standalone")?;
            let dev = mana_driver::Device::from_str(device)
                .unwrap_or_else(|| {
                    tracing::warn!(%device, "unknown device, falling back to cpu");
                    mana_driver::Device::Cpu
                });
            Ok(Box::new(
                OrtSession::load_with_device(model_path, dev).map_err(|e| anyhow::anyhow!("ort load: {e}"))?,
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

    let img = image::open(&args.image)?;
    let (img_w, img_h) = img.dimensions();

    // ── Load metadata ──────────────────────────────────────────
    let class_names = args.metadata.as_ref()
        .map(|p| mana_decode_common::load_class_names(p))
        .unwrap_or_default();

    let meta = args.metadata.as_ref()
        .map(|p| parse_metadata(p))
        .unwrap_or_else(|| ModelMeta {
            imgsz: 640,
            nm: 32,
            kpt_shape: (17, 3),
        });

    let imgsz = args.imgsz.unwrap_or(meta.imgsz);

    // ── Inference driver (ORT or OpenVINO) ─────────────────────
    let model_path = args.model.to_string_lossy().to_string();
    let mut driver = build_driver(&args.backend, &model_path, &args.device)?;

    // ── ROI geometry ───────────────────────────────────────────
    let roi = mana_decode_common::parse_roi(&args.roi).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (ox, oy, rw, rh) = roi.resolve(img_w, img_h);
    let roi_img = img.crop_imm(ox, oy, rw, rh);
    let geom = RoiGeom {
        frame_w: img_w,
        frame_h: img_h,
        ox, oy, rw, rh,
        input_w: imgsz,
        input_h: imgsz,
    };
    tracing::info!(?roi, ox, oy, rw, rh, imgsz, "inference ROI");

    // ── Preprocess ─────────────────────────────────────────────
    let pr = mana_image::preprocess::preprocess_yolo(&roi_img, imgsz, imgsz);
    let shape = [3usize, imgsz as usize, imgsz as usize];

    // ── Run model (backend-agnostic; all output heads in one call) ──
    let outputs = driver.infer(&pr.tensor, shape)?;
    let output: &[f32] = &outputs[0];
    let task = args.task.as_str();

    match task {
        "detect" => {
            let decoder = End2EndYoloDetect::new(args.conf).with_imgsz(imgsz);
            let detections = decoder.decode(output, &geom);

            let boxes: Vec<_> = detections.iter()
                .filter(|d| args.classes.is_empty() || args.classes.contains(&d.class_id))
                .map(|d| (d.cx, d.cy, d.w, d.h, d.confidence, d.class_id))
                .collect();

            let annotated = mana_annotate::annotator::annotate_detections(&img, &boxes, &class_names);
            annotated.save(args.out.join("annotated.jpg"))?;

            let json = serde_json::json!({
                "task": "detect",
                "end2end": true,
                "imgsz": imgsz,
                "count": boxes.len(),
                "detections": boxes.iter().map(|(x, y, w, h, conf, cls)| serde_json::json!({
                    "x": x, "y": y, "w": w, "h": h,
                    "confidence": conf, "class_id": cls,
                })).collect::<Vec<_>>(),
            });
            std::fs::write(args.out.join("detections.json"),
                serde_json::to_string_pretty(&json)?)?;

            println!("annotated → {}/annotated.jpg", args.out.display());
            println!("detections → {}/detections.json", args.out.display());
            println!("{} detections above conf={:.2}", boxes.len(), args.conf);
        }

        "pose" => {
            let (nk, kpt_dim) = meta.kpt_shape;
            let decoder = End2EndYoloPose::new(nk, kpt_dim, args.conf)
                .with_kpt_threshold(args.kpt_conf);
            let poses = decoder.decode(output, &geom);

            let mut annotated = img.to_rgb8();
            let pose_color = image::Rgb([255, 68, 79]);

            for pose in &poses {
                let kps: Vec<[f32; 3]> = pose.keypoints.iter()
                    .filter(|k| k.confidence > 0.0)
                    .map(|k| [k.x, k.y, k.confidence])
                    .collect();
                mana_annotate::annotate_poses(&mut annotated, &kps, args.kpt_conf, pose_color);
                mana_annotate::draw_posture_triangles(&mut annotated, &kps, args.kpt_conf, pose_color);
            }

            annotated.save(args.out.join("annotated.jpg"))?;

            let json = serde_json::json!({
                "task": "pose",
                "end2end": true,
                "imgsz": imgsz,
                "nk": nk,
                "kpt_dim": kpt_dim,
                "count": poses.len(),
                "poses": poses.iter().map(|p| serde_json::json!({
                    "confidence": p.confidence,
                    "valid_keypoints": p.count,
                    "keypoints": p.keypoints.iter().filter(|k| k.confidence > 0.0).map(|k| serde_json::json!({
                        "x": k.x, "y": k.y, "confidence": k.confidence,
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            });
            std::fs::write(args.out.join("poses.json"),
                serde_json::to_string_pretty(&json)?)?;

            println!("annotated → {}/annotated.jpg", args.out.display());
            println!("poses → {}/poses.json", args.out.display());
            println!("{} poses above conf={:.2}", poses.len(), args.conf);
        }

        "segment" => {
            // Both heads (detection + proto) already in `outputs`.
            let all_outputs = &outputs;
            anyhow::ensure!(all_outputs.len() >= 2, "segment model needs 2 outputs");

            let mut decoder = End2EndYoloSegment::new(meta.nm, args.conf)
                .with_polygon_simplify(args.poly_pct);
            decoder.infer_proto_shape(all_outputs[1].len());

            let results = decoder.decode(&all_outputs[0], &all_outputs[1], &geom);

            let count = mana_decode_common::annotate_and_save_segments(
                &results, &img, img_w, img_h, &class_names, &args.out,
                serde_json::json!({"end2end": true, "imgsz": imgsz, "nm": meta.nm}),
            )?;
            println!("{} segments above conf={:.2}", count, args.conf);
        }

        other => anyhow::bail!("unknown --task '{other}'. Use detect, pose, or segment."),
    }

    Ok(())
}

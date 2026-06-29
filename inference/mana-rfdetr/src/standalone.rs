// mana-rfdetr-standalone — Offline test: image → ORT → RF-DETR decode → annotated + JSON.
// ====================================================================================
// Supports --task detect|segment|pose. RF-DETR models always have 2+ ONNX outputs
// (dets + labels for detect; + masks/keypoints for segment/pose).
//
// Usage:
//   cargo run -p mana-rfdetr --bin mana-rfdetr-standalone -- \
//     --task detect --image test.jpg \
//     --model models/public/rf-detr-medium/rf-detr-medium.onnx \
//     --metadata models/public/rf-detr-medium/metadata.yaml \
//     --conf 0.4 --out /tmp/out
#![forbid(unsafe_code)]

use clap::Parser;
use image::GenericImageView;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_rfdetr::detect::RFDetrDetect;
use mana_rfdetr::pose::RFDetrPose;
use mana_rfdetr::segment::RFDetrSegment;
use std::path::PathBuf;

struct ModelMeta {
    imgsz: u32,
    kpt_shape: (usize, usize),
}

fn parse_metadata(path: &std::path::Path) -> ModelMeta {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut imgsz = 576u32;
    let mut kpt_shape = (17usize, 4usize);

    for line in text.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("imgsz:") {
            let v = v.trim().trim_matches(|c| matches!(c, '[' | ']'));
            if let Some(w) = v.split(',').next() {
                if let Ok(w) = w.trim().parse() {
                    imgsz = w;
                }
            }
        } else if let Some(v) = t.strip_prefix("kpt_shape:") {
            if let Some(shape) = mana_decode_common::parse_kpt_shape(v.trim()) {
                kpt_shape = shape;
            }
        }
    }

    ModelMeta { imgsz, kpt_shape }
}

#[derive(Parser)]
#[command(name = "mana-rfdetr-standalone", about = "Offline RF-DETR inference tester")]
struct Args {
    #[arg(long, default_value = "detect")]
    task: String,

    #[arg(long)]
    image: PathBuf,

    #[arg(long)]
    model: PathBuf,

    #[arg(long, default_value = "/tmp/mana-rfdetr-standalone")]
    out: PathBuf,

    #[arg(long, default_value = "0.4")]
    conf: f32,

    #[arg(long)]
    metadata: Option<PathBuf>,

    #[arg(long)]
    imgsz: Option<u32>,

    #[arg(long, default_value = "full")]
    roi: String,

    #[arg(long, value_delimiter = ',')]
    classes: Vec<u16>,

    #[arg(long, default_value = "0.3")]
    kpt_conf: f32,

    #[arg(long, default_value = "0.75")]
    poly_pct: f64,

    #[arg(long)]
    num_classes: Option<usize>,

    #[arg(long, default_value = "onnx")]
    backend: String,

    #[arg(long, default_value = "cpu")]
    device: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    mana_ort::init("mana-rfdetr-standalone")?;
    std::fs::create_dir_all(&args.out)?;

    let img = image::open(&args.image)?;
    let (img_w, img_h) = img.dimensions();

    let class_names = args.metadata.as_ref()
        .map(|p| mana_decode_common::load_class_names(p))
        .unwrap_or_default();

    let meta = args.metadata.as_ref()
        .map(|p| parse_metadata(p))
        .unwrap_or_else(|| ModelMeta {
            imgsz: 576,
            kpt_shape: (17, 4),
        });

    let imgsz = args.imgsz.unwrap_or(meta.imgsz);

    let model_path = args.model.to_string_lossy().to_string();
    let device = mana_driver::Device::from_str(&args.device)
        .unwrap_or_else(|| {
            tracing::warn!(device = %args.device, "unknown device, falling back to cpu");
            mana_driver::Device::Cpu
        });
    let mut session = OrtSession::load_with_device(&model_path, device)?;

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

    let pr = mana_image::preprocess_rfdetr(&roi_img, imgsz, imgsz);
    let shape = [3usize, imgsz as usize, imgsz as usize];

    let all_outputs = session.run_all(&pr.tensor, shape)
        .map_err(|e| anyhow::anyhow!("ort inference: {e}"))?;

    let task = args.task.as_str();

    match task {
        "detect" => {
            anyhow::ensure!(all_outputs.len() >= 2, "detect model needs 2 ONNX outputs");

            let num_classes = args.num_classes.unwrap_or_else(|| {
                let num_queries = all_outputs[0].len() / 4;
                all_outputs[1].len().checked_div(num_queries).unwrap_or(81)
            });

            let decoder = RFDetrDetect::new(args.conf).with_imgsz(imgsz);
            let detections = decoder.decode(&all_outputs[0], &all_outputs[1], &geom);

            let boxes: Vec<_> = detections.iter()
                .filter(|d| args.classes.is_empty() || args.classes.contains(&d.class_id))
                .map(|d| (d.cx, d.cy, d.w, d.h, d.confidence, d.class_id))
                .collect();

            let annotated = mana_annotate::annotator::annotate_detections(&img, &boxes, &class_names);
            annotated.save(args.out.join("annotated.jpg"))?;

            let json = serde_json::json!({
                "task": "detect",
                "family": "detr",
                "imgsz": imgsz,
                "num_classes": num_classes,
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

        "segment" => {
            anyhow::ensure!(all_outputs.len() >= 3, "segment model needs 3 ONNX outputs");

            let num_queries = all_outputs[0].len() / 4;
            let num_output_classes = all_outputs[1].len().checked_div(num_queries).unwrap_or(81);
            let num_classes = args.num_classes.unwrap_or(num_output_classes.saturating_sub(1));

            let decoder = RFDetrSegment::new(args.conf)
                .with_imgsz(imgsz)
                .with_polygon_simplify(args.poly_pct);
            let results = decoder.decode(&all_outputs[0], &all_outputs[1], &all_outputs[2], &geom);

            let count = mana_decode_common::annotate_and_save_segments(
                &results, &img, img_w, img_h, &class_names, &args.out,
                serde_json::json!({"family": "detr", "imgsz": imgsz, "num_classes": num_classes}),
            )?;
            println!("{} segments above conf={:.2}", count, args.conf);
        }

        "pose" => {
            anyhow::ensure!(all_outputs.len() >= 3, "pose model needs 3 ONNX outputs");

            let (nk, _kpt_dim) = meta.kpt_shape;

            let decoder = RFDetrPose::new(nk, args.conf)
                .with_kpt_threshold(args.kpt_conf)
                .with_imgsz(imgsz);
            let poses = decoder.decode(&all_outputs[0], &all_outputs[1], &all_outputs[2], &geom);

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
                "family": "detr",
                "imgsz": imgsz,
                "nk": nk,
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

        other => anyhow::bail!("unknown --task '{other}'. Use detect, segment, or pose."),
    }

    Ok(())
}

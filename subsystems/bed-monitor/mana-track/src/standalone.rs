// mana-track-standalone — Offline tracker test: image sequence →
// ORT detection → tracker → annotated JPEG + JSON.
// ============================================================================
// Usage:
//   cargo run -p mana-track --bin mana-track-standalone --features standalone -- \
//     --task detect --model models/yolo11n.onnx \
//     --image media/101.jpg --repeat 10 --out /tmp/track-test
//
//   # Or with multiple frames:
//   cargo run -p mana-track --bin mana-track-standalone --features standalone -- \
//     --task detect --model models/yolo11n.onnx \
//     --image media/101.jpg --images media/105.jpg media/frame.jpeg \
//     --repeat 5 --out /tmp/track-test

use clap::Parser;
use image::GenericImageView;
use mana_driver::InferenceDriver;
use mana_ort::OrtSession;
use mana_runtime::RoiGeom;
use mana_yolo::detect::{ClassicYoloDetect, DetectPolicy};
use mana_track::config::TrackerParams;
use mana_track::tracker::Tracker;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "mana-track-standalone", about = "Offline tracker tester")]
struct Args {
    #[arg(long, default_value = "detect")]
    task: String,

    /// Primary image
    #[arg(long)]
    image: PathBuf,

    /// Additional images to include in the sequence
    #[arg(long, num_args = 1..)]
    images: Vec<PathBuf>,

    /// ONNX model path
    #[arg(long)]
    model: PathBuf,

    /// Output directory
    #[arg(long, default_value = "/tmp/mana-track-standalone")]
    out: PathBuf,

    /// Confidence threshold
    #[arg(long, default_value = "0.4")]
    conf: f32,

    /// NMS IoU threshold
    #[arg(long, default_value = "0.5")]
    nms: f32,

    /// Number of classes
    #[arg(long)]
    num_classes: Option<usize>,

    /// Extra columns beyond 4+nc (e.g. nm=32 for seg model used as detect)
    #[arg(long, default_value = "0")]
    extra: usize,

    /// Model input size
    #[arg(long, default_value = "640")]
    imgsz: u32,

    /// Metadata YAML for class names
    #[arg(long)]
    metadata: Option<PathBuf>,

    /// Class IDs to keep (comma-separated)
    #[arg(long, value_delimiter = ',')]
    classes: Vec<u16>,

    /// Inference backend
    #[arg(long, default_value = "onnx")]
    backend: String,

    /// Repeat each image N times (tests track persistence)
    #[arg(long, default_value = "1")]
    repeat: u32,

    /// Use end-to-end YOLO decoder (set automatically from metadata.yaml if provided)
    #[arg(long)]
    end2end: bool,
}

fn build_driver(
    backend: &str,
    model_path: &str,
) -> anyhow::Result<Box<dyn InferenceDriver>> {
    match backend {
        "onnx" | "ort" => {
            mana_ort::init("mana-track-standalone")?;
            Ok(Box::new(
                OrtSession::load(model_path).map_err(|e| anyhow::anyhow!("ort load: {e}"))?,
            ))
        }
        other => anyhow::bail!("unknown backend '{other}' (onnx)"),
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;

    let class_names = if let Some(ref p) = args.metadata {
        mana_yolo::load_class_names(p)
    } else {
        HashMap::new()
    };

    let model_path = args.model.to_string_lossy().to_string();
    let mut driver = build_driver(&args.backend, &model_path)?;

    let params = TrackerParams::default();
    let mut tracker = Tracker::new(params);

    // Collect all frames: --image first, then --images
    let mut all_images = vec![args.image.clone()];
    all_images.extend(args.images.iter().cloned());

    let mut all_tracked: Vec<serde_json::Value> = Vec::new();
    let mut global_frame = 0u32;

    for (img_idx, image_path) in all_images.iter().enumerate() {
        for rep in 0..args.repeat {
            global_frame += 1;
            let img = image::open(image_path)?;
            let (img_w, img_h) = img.dimensions();

            let geom = RoiGeom {
                frame_w: img_w,
                frame_h: img_h,
                ox: 0,
                oy: 0,
                rw: img_w,
                rh: img_h,
                input_w: args.imgsz,
                input_h: args.imgsz,
            };

            let pr = mana_image::preprocess::preprocess_yolo(&img, args.imgsz, args.imgsz);
            let shape = [3usize, args.imgsz as usize, args.imgsz as usize];
            let outputs = driver.infer(&pr.tensor, shape)?;

            match args.task.as_str() {
                "detect" => {
                    let nc = args.num_classes.unwrap_or(80);
                    let mut decoder = ClassicYoloDetect::new(nc);
                    if args.extra > 0 {
                        decoder = decoder.with_extra_columns(args.extra);
                    }
                    let policy = DetectPolicy {
                        classes: args.classes.clone(),
                        conf_threshold: args.conf,
                        nms_threshold: args.nms,
                    };
                    // `decode` already yields full-frame, center-normalized
                    // `DetectionV1` (the tracker's input ABI) — no remap needed.
                    let raw = decoder.decode(&outputs[0], &geom, &policy);

                    let raw_count = raw.len();
                    let tracked = tracker.update(global_frame as i64 * 1_000_000_000, &raw);

                    tracing::info!(
                        frame = global_frame,
                        img = img_idx,
                        rep,
                        raw = raw_count,
                        tracked = tracked.len(),
                        "frame processed"
                    );

                    // Annotate with boxes + track_id label
                    let boxes: Vec<_> = tracked
                        .iter()
                        .map(|t| (t.x, t.y, t.w, t.h, t.confidence, t.class_id))
                        .collect();
                    let annotated =
                        mana_annotate::annotator::annotate_detections(&img, &boxes, &class_names);
                    let out_name = format!("frame_{:04}.jpg", global_frame);
                    annotated.save(args.out.join(&out_name))?;

                    let frame_json = serde_json::json!({
                        "frame": global_frame,
                        "image_idx": img_idx,
                        "repeat": rep,
                        "image": image_path.to_string_lossy(),
                        "raw_detections": raw_count,
                        "tracked": tracked.iter().map(|t| serde_json::json!({
                            "track_id": t.track_id,
                            "x": t.x, "y": t.y, "w": t.w, "h": t.h,
                            "confidence": t.confidence,
                            "class_id": t.class_id,
                        })).collect::<Vec<_>>(),
                    });
                    all_tracked.push(frame_json);
                }
                "pose" => {
                    let nc = args.num_classes.unwrap_or(1);
                    let mut decoder =
                        mana_yolo::pose::ClassicYoloPose::new(nc, 17, 3, args.conf, args.nms);
                    let poses = decoder.decode(&outputs[0], &geom);

                    let mut annotated_img = img.to_rgb8();
                    let pose_color = image::Rgb([255, 68, 79]);
                    for pose in &poses {
                        let kps: Vec<[f32; 3]> = pose
                            .keypoints
                            .iter()
                            .filter(|k| k.confidence > 0.0)
                            .map(|k| [k.x, k.y, k.confidence])
                            .collect();
                        mana_annotate::annotate_poses(
                            &mut annotated_img, &kps, 0.3, pose_color,
                        );
                    }
                    let out_name = format!("frame_{:04}.jpg", global_frame);
                    image::DynamicImage::ImageRgb8(annotated_img)
                        .save(args.out.join(&out_name))?;
                }
                "segment" => {
                    let nc = args.num_classes.unwrap_or(80);
                    let mut decoder =
                        mana_yolo::segment::ClassicYoloSegment::new(nc, 32, args.conf, args.nms);
                    anyhow::ensure!(outputs.len() >= 2, "segment model needs 2 outputs");
                    decoder.infer_proto_shape(outputs[1].len());
                    let policy = DetectPolicy {
                        classes: vec![],
                        conf_threshold: args.conf,
                        nms_threshold: args.nms,
                    };
                    let results =
                        decoder.decode(&outputs[0], &outputs[1], &geom, &policy);
                    mana_yolo::annotate_and_save_segments(
                        &results, &img, img_w, img_h, &class_names, &args.out,
                        serde_json::json!({}),
                    )?;
                }
                other => anyhow::bail!("unknown --task '{other}'. Use detect, pose, or segment."),
            }
        }
    }

    let summary = serde_json::json!({
        "task": args.task,
        "total_frames": all_tracked.len(),
        "tracked_frames": all_tracked,
    });
    std::fs::write(
        args.out.join("tracked_sequence.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;

    println!("→ {} frames → {}/", all_tracked.len(), args.out.display());
    println!("→ tracked_sequence.json → {}/tracked_sequence.json", args.out.display());
    Ok(())
}

// mana-decode-common — Shared standalone utilities for all inference families.
// ==============================================================================
// Extracted from mana-yolo (Sprint 13) to decouple rfdetr and yolo26 from yolo's
// internal types. Functions here are used by standalone CLI binaries across
// all three inference families (YOLO, YOLO26, RF-DETR).
//
// The three hot-path geometry functions (unletterbox, build_compact_payload,
// bilinear_resize_mask) live in mana-geometry. The remaining standalone utilities
// — class name loading, ROI parsing, keypoint shape parsing, oriented bounding
// box computation, and annotated output — are the ones extracted here.

#![forbid(unsafe_code)]

pub use mana_geometry::compact_mask::SegmentResult;

use std::collections::HashMap;
use std::path::Path;

// ── Class names ───────────────────────────────────────────────────────────

/// Load class names from a metadata.yaml file (Ultralytics format).
pub fn load_class_names(path: &Path) -> HashMap<u16, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return HashMap::new(),
    };
    let mut names = HashMap::new();
    let mut in_names = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "names:" {
            in_names = true;
            continue;
        }
        if in_names {
            if let Some((k, v)) = trimmed.split_once(':') {
                if let Ok(id) = k.trim().parse::<u16>() {
                    names.insert(id, v.trim().to_string());
                }
            } else if !trimmed.starts_with("  ") {
                break;
            }
        }
    }
    names
}

// ── ROI parsing ───────────────────────────────────────────────────────────

/// Parse an inference ROI string: "full", "center", or "x,y,w,h" (normalized).
pub fn parse_roi(s: &str) -> Result<mana_runtime::InferenceRoi, String> {
    match s {
        "full" => Ok(mana_runtime::InferenceRoi::Full),
        "center" | "center_square" => Ok(mana_runtime::InferenceRoi::CenterSquare),
        other => {
            let p: Result<Vec<f32>, _> = other.split(',').map(|v| v.trim().parse()).collect();
            match p {
                Ok(v) if v.len() == 4 => Ok(mana_runtime::InferenceRoi::Rect {
                    x: v[0], y: v[1], w: v[2], h: v[3],
                }),
                _ => Err("--roi must be full|center|x,y,w,h".to_string()),
            }
        }
    }
}

// ── Keypoint shape parsing ────────────────────────────────────────────────

/// Parse a kpt_shape string like "[17, 3]" or "17,3" into (nk, kpt_dim).
pub fn parse_kpt_shape(s: &str) -> Option<(usize, usize)> {
    let inner = s.trim().trim_matches(|c| matches!(c, '[' | ']' | '(' | ')'));
    let parts: Vec<usize> = inner.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    if parts.len() >= 2 { Some((parts[0], parts[1])) } else { None }
}

// ── Oriented bounding boxes ───────────────────────────────────────────────

/// Compute oriented bounding boxes from a slice of segment results.
///
/// Decodes each segment's polygon and runs PCA-based OBB computation.
/// Returns one `Option<MaskObb>` per segment — `None` when the mask has
/// too few pixels or is degenerate.
pub fn compute_segment_obbs(
    results: &[SegmentResult],
) -> Vec<Option<mana_annotate::MaskObb>> {
    results
        .iter()
        .map(|r| {
            let best = r.polygons.iter().max_by_key(|p| p.len());
            best.and_then(|poly| mana_annotate::compute_polygon_obb(poly))
        })
        .collect()
}

// ── JSON serialization ────────────────────────────────────────────────────

/// Build a `serde_json::Value` from segment results + OBBs + family metadata.
///
/// Pure computation — no I/O. Used by `annotate_and_save_segments` and
/// callable from services that need the JSON without file output.
pub fn segment_results_to_json(
    results: &[SegmentResult],
    obbs: &[Option<mana_annotate::MaskObb>],
    family_meta: &serde_json::Value,
) -> serde_json::Value {
    let mut json = serde_json::json!({
        "task": "segment",
        "count": results.len(),
        "segments": results.iter().zip(obbs.iter()).map(|(r, obb)| {
            let obb_json = obb.map(|o| serde_json::json!({
                "cx": o.cx, "cy": o.cy, "w": o.w, "h": o.h,
                "rotation_rad": o.rotation,
                "rotation_deg": o.rotation * 180.0 / std::f32::consts::PI,
            }));
            serde_json::json!({
                "class_id": r.class_id,
                "confidence": r.confidence,
                "box_x": r.box_x,
                "box_y": r.box_y,
                "box_w": r.box_w,
                "box_h": r.box_h,
                "polygons": r.polygons,
                "obb": obb_json,
            })
        }).collect::<Vec<_>>(),
    });
    if let (Some(obj), Some(meta)) = (json.as_object_mut(), family_meta.as_object()) {
        for (k, v) in meta {
            obj.insert(k.clone(), v.clone());
        }
    }
    json
}

// ── Annotation + save ─────────────────────────────────────────────────────

/// Annotate segment results and save to output directory.
///
/// Handles mask overlay → OBB draw → bbox draw → JSON serialization.
/// `family_meta` is merged into the JSON root (e.g. `{"family": "detr"}`).
///
/// Returns the number of segments saved.
pub fn annotate_and_save_segments(
    results: &[SegmentResult],
    img: &image::DynamicImage,
    img_w: u32,
    img_h: u32,
    class_names: &std::collections::HashMap<u16, String>,
    out_dir: &std::path::Path,
    family_meta: serde_json::Value,
) -> anyhow::Result<usize> {
    use image::Rgb;
    use mana_annotate::annotator::{SegmentOverlay, annotate_detections, annotate_segments, draw_obb};

    let boxes: Vec<_> = results.iter().map(|r| {
        (r.box_x, r.box_y, r.box_w, r.box_h, r.confidence, r.class_id)
    }).collect();

    let segments: Vec<SegmentOverlay> = results.iter().map(|r| SegmentOverlay {
        class_id: r.class_id,
        mask_w: img_w as u16,
        mask_h: img_h as u16,
        polygons: r.polygons.as_slice(),
    }).collect();

    let obbs = compute_segment_obbs(results);

    let img_with_masks = annotate_segments(img, &boxes, &segments);
    let mut annotated = img_with_masks.to_rgb8();
    let obb_color = Rgb([0, 255, 255]);
    for (_r, obb) in results.iter().zip(obbs.iter()) {
        if let Some(o) = obb {
            draw_obb(&mut annotated, o.cx, o.cy, o.w, o.h, o.rotation, obb_color);
        }
    }
    let annotated = annotate_detections(
        &image::DynamicImage::ImageRgb8(annotated), &boxes, class_names,
    );
    annotated.save(out_dir.join("annotated.jpg"))?;

    let json = segment_results_to_json(results, &obbs, &family_meta);
    std::fs::write(out_dir.join("segments.json"), serde_json::to_string_pretty(&json)?)?;

    println!("annotated → {}/annotated.jpg", out_dir.display());
    println!("segments → {}/segments.json", out_dir.display());

    Ok(results.len())
}

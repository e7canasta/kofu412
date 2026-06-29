//! Capability: transformative, aggregate and temporal annotators.
//!
//! Covers the rest of the supervision-style catalog:
//! - de-identification (`BlurAnnotator`, `PixelateAnnotator`),
//! - aggregation (`PercentageBarAnnotator`, `BackgroundOverlayAnnotator`),
//! - segmentation styling (`PolygonAnnotator`, `HaloAnnotator`),
//! - temporal state (`TraceAnnotator`, `HeatMapAnnotator`) over several frames.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example effects -- [out_dir]
//! ```

use image::{Rgb, RgbImage};
use mana_annotate::{
    Annotator, BackgroundOverlayAnnotator, BlurAnnotator, Detections, HaloAnnotator,
    HeatMapAnnotator, PercentageBarAnnotator, PixelateAnnotator, PolygonAnnotator, SegmentOverlay,
    TemporalAnnotator, TraceAnnotator,
};

mod common;

/// A simple gradient backdrop so blur/pixelate effects are visible.
fn gradient(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([
            (x * 255 / w.max(1)) as u8,
            (y * 255 / h.max(1)) as u8,
            128,
        ])
    })
}

/// Build a filled-disk probability mask.
fn disk_mask(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
    let mut mask = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            if dx * dx + dy * dy <= r * r {
                mask[y * w + x] = 1.0;
            }
        }
    }
    mask
}

fn main() {
    let out_dir = common::out_dir();

    let boxes = [
        (0.30, 0.45, 0.24, 0.45, 0.93, 0u16),
        (0.72, 0.55, 0.26, 0.40, 0.61, 2u16),
    ];
    let det = Detections::new(&boxes);

    // 1. Blur (privacy).
    let mut blur_scene = gradient(320, 240);
    BlurAnnotator::new().with_sigma(9.0).annotate(&mut blur_scene, &det);
    common::save(&image::DynamicImage::ImageRgb8(blur_scene), &out_dir, "effects_blur.png");

    // 2. Pixelate (mosaic).
    let mut pix_scene = gradient(320, 240);
    PixelateAnnotator::new().with_block_size(14).annotate(&mut pix_scene, &det);
    common::save(&image::DynamicImage::ImageRgb8(pix_scene), &out_dir, "effects_pixelate.png");

    // 3. Percentage bars + dimmed background (spotlight).
    let mut bar_scene = gradient(320, 240);
    BackgroundOverlayAnnotator::new()
        .with_opacity(0.6)
        .annotate(&mut bar_scene, &det);
    PercentageBarAnnotator::new().with_height(10).annotate(&mut bar_scene, &det);
    common::save(&image::DynamicImage::ImageRgb8(bar_scene), &out_dir, "effects_bars_spotlight.png");

    // 4. Polygon outline + halo glow from a segmentation mask.
    let (mw, mh) = (160usize, 160usize);
    let mask = disk_mask(mw, mh, 80.0, 80.0, 46.0);
    let polygons = mana_annotate::mask_to_polygons(&mask, mw, mh, 0.5, 0.3, Some(0.0001), None);
    let segments = [SegmentOverlay {
        class_id: 4,
        mask_w: mw as u16,
        mask_h: mh as u16,
        polygons: &polygons,
    }];
    let seg_boxes = [(0.5, 0.5, 0.6, 0.6, 0.9, 4u16)];
    let seg_det = Detections::new(&seg_boxes).with_segments(&segments);
    let mut seg_scene = RgbImage::from_pixel(320, 320, Rgb([20, 20, 24]));
    HaloAnnotator::new().with_sigma(7.0).annotate(&mut seg_scene, &seg_det);
    PolygonAnnotator::new().annotate(&mut seg_scene, &seg_det);
    common::save(&image::DynamicImage::ImageRgb8(seg_scene), &out_dir, "effects_polygon_halo.png");

    // 5. Temporal: a moving, tracked object over 24 frames -> trace + heat map.
    let mut trace_scene = RgbImage::from_pixel(360, 240, Rgb([18, 18, 22]));
    let mut heat_scene = RgbImage::from_pixel(360, 240, Rgb([18, 18, 22]));
    let mut trace = TraceAnnotator::new().with_trace_length(24).with_thickness(3);
    let mut heat = HeatMapAnnotator::new().with_radius(0.10).with_opacity(0.75);
    let ids = [1u32];
    for f in 0..24 {
        let t = f as f32 / 23.0;
        // A sine path across the frame.
        let cx = 0.1 + 0.8 * t;
        let cy = 0.5 + 0.3 * (t * std::f32::consts::TAU).sin();
        let frame_boxes = [(cx, cy, 0.12, 0.18, 0.9, 1u16)];
        let frame_det = Detections::new(&frame_boxes).with_tracker_ids(&ids);
        trace.annotate(&mut trace_scene, &frame_det);
        heat.annotate(&mut heat_scene, &frame_det);
    }
    common::save(&image::DynamicImage::ImageRgb8(trace_scene), &out_dir, "effects_trace.png");
    common::save(&image::DynamicImage::ImageRgb8(heat_scene), &out_dir, "effects_heatmap.png");
}

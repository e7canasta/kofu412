//! Detection box + label overlay (policy).
//!
//! Draws one labeled, class-colored box per detection, choosing text scale
//! and line thickness from the frame resolution.

use image::{DynamicImage, RgbImage};
use std::collections::HashMap;

use crate::data::DetectionTuple;
use crate::palette::{get_class_color, get_text_color};
use crate::primitives::draw_box_outline;
use crate::render::{calculate_optimal_line_thickness, calculate_optimal_text_scale};
use crate::text::draw_text_with_background;

struct BoxStyle {
    thickness: i32,
}

/// Draw a filled rectangle over a bounding box (centre-format, normalised).
#[allow(clippy::too_many_arguments)]
pub fn draw_box_with_label(
    img: &mut RgbImage,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    confidence: f32,
    class_id: u16,
    class_name: &str,
    text_scale: f32,
    thickness: i32,
) {
    let style = BoxStyle { thickness };
    draw_box_with_label_style(
        img, cx, cy, w, h, confidence, class_id, class_name, text_scale, &style,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_box_with_label_style(
    img: &mut RgbImage,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    confidence: f32,
    class_id: u16,
    class_name: &str,
    text_scale: f32,
    style: &BoxStyle,
) {
    let color = get_class_color(class_id as usize);
    let text_color = get_text_color(color);

    let Some((x1, y1, _x2, y2)) = draw_box_outline(img, cx, cy, w, h, color, style.thickness) else {
        return;
    };

    let label = format!("{} {:.0}%", class_name, confidence * 100.0);
    let label_y = if y1 > 20 { y1 - 4 } else { y2 + 16 };
    draw_text_with_background(
        img,
        &label,
        x1,
        label_y,
        text_scale,
        text_color,
        Some(color),
        4,
    );
}

/// Draw detection bounding boxes and labels onto an image.
///
/// Each detection is `(cx, cy, w, h, confidence, class_id)` in normalized
/// coordinates (0..1). Returns a new annotated image.
pub fn annotate_detections(
    image: &DynamicImage,
    detections: &[DetectionTuple],
    class_names: &HashMap<u16, String>,
) -> DynamicImage {
    let mut img = image.to_rgb8();
    let (width, height) = img.dimensions();

    if detections.is_empty() {
        return DynamicImage::ImageRgb8(img);
    }

    let text_scale = calculate_optimal_text_scale((width, height));
    let thickness = calculate_optimal_line_thickness((width, height));

    for &(x, y, w, h, conf, class_id) in detections {
        if conf <= 0.0 || w <= 0.0 || h <= 0.0 {
            continue;
        }

        let class_name = class_names
            .get(&class_id)
            .map(|s| s.as_str())
            .unwrap_or("");

        draw_box_with_label(
            &mut img, x, y, w, h, conf, class_id, class_name, text_scale, thickness,
        );
    }

    DynamicImage::ImageRgb8(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn annotate_detections_draws_box() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, image::Rgb([50u8, 50, 50])));
        let detections = [(0.5, 0.5, 0.5, 0.5, 0.9, 0u16)];
        let class_names: HashMap<u16, String> = HashMap::new();

        let result = annotate_detections(&img, &detections, &class_names);
        let rgb = result.to_rgb8();

        let edge = rgb.get_pixel(16, 32).0;
        assert!(edge != [50, 50, 50], "box border should be drawn at edge pixel");

        let corner = rgb.get_pixel(0, 0).0;
        assert_eq!(corner, [50, 50, 50], "far corner should be unchanged");
    }

    #[test]
    fn annotate_detections_empty_returns_clone() {
        let img =
            DynamicImage::ImageRgb8(RgbImage::from_pixel(10, 10, image::Rgb([100u8, 100, 100])));
        let class_names: HashMap<u16, String> = HashMap::new();
        let result = annotate_detections(&img, &[], &class_names);
        let rgb = result.to_rgb8();
        assert_eq!(rgb.get_pixel(0, 0).0, [100, 100, 100]);
    }

    #[test]
    fn annotate_detections_skips_zero_conf() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, image::Rgb([50u8, 50, 50])));
        let detections = [(0.5, 0.5, 0.5, 0.5, 0.0, 0u16)];
        let class_names: HashMap<u16, String> = HashMap::new();

        let result = annotate_detections(&img, &detections, &class_names);
        let rgb = result.to_rgb8();
        assert_eq!(rgb.get_pixel(16, 32).0, [50, 50, 50]);
    }
}

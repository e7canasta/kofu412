//! Instance-segmentation overlay (policy).
//!
//! Rasterizes per-instance polygons into a class-colored overlay and
//! alpha-blends it over the frame.

use image::DynamicImage;

use crate::geom::polygon::fill_polygons_into_image;
use crate::palette::get_class_color;
use crate::primitives::blend_overlay_masked;

/// A single segment for mask overlay.
///
/// Borrows its polygons (zero-copy): the caller owns the polygon storage.
pub struct SegmentOverlay<'a> {
    /// Class id used to pick the overlay color from the palette.
    pub class_id: u16,
    /// Mask width in pixels (polygon coordinate space denominator).
    pub mask_w: u16,
    /// Mask height in pixels (polygon coordinate space denominator).
    pub mask_h: u16,
    /// Instance polygons, normalized 0..1 relative to `mask_w` / `mask_h`.
    pub polygons: &'a [Vec<[f32; 2]>],
}

/// Overlay instance segmentation masks with per-class colors and alpha blending.
///
/// Two-phase drawing:
/// 1. Draw solid class-color pixels onto an overlay image where mask > 0.5.
/// 2. Alpha-blend overlay at 30% opacity over the original.
pub fn annotate_segments(
    image: &DynamicImage,
    detections: &[(f32, f32, f32, f32, f32, u16)],
    segments: &[SegmentOverlay<'_>],
) -> DynamicImage {
    if segments.is_empty() {
        return image.clone();
    }

    const MASK_ALPHA: f32 = 0.3;
    let original = image.to_rgb8();
    let mut overlay = original.clone();
    let mut mask_present = false;

    for (si, seg) in segments.iter().enumerate() {
        if si >= detections.len() {
            break;
        }
        let color = get_class_color(seg.class_id as usize);
        if fill_polygons_into_image(
            &mut overlay,
            seg.polygons,
            (seg.mask_w as usize, seg.mask_h as usize),
            &color,
        ) {
            mask_present = true;
        }
    }

    if mask_present {
        let mut blended = original;
        blend_overlay_masked(&mut blended, &overlay, MASK_ALPHA);
        DynamicImage::ImageRgb8(blended)
    } else {
        DynamicImage::ImageRgb8(original)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn annotate_segments_alpha_blend() {
        let img = image::DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([100u8, 100, 100])));
        let detections = [(0.5, 0.5, 1.0, 1.0, 1.0, 0u16)];
        let poly: Vec<[f32; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let polygons = vec![poly];
        let segments: [SegmentOverlay<'_>; 1] = [SegmentOverlay {
            class_id: 0,
            mask_w: 2,
            mask_h: 2,
            polygons: &polygons,
        }];

        let result = annotate_segments(&img, &detections, &segments);
        let rgb = result.to_rgb8();
        assert_eq!(rgb.get_pixel(0, 0).0, [71, 82, 146]);
    }
}

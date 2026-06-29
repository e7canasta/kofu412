//! Capability: styling gallery for the composable annotators.
//!
//! Renders one tile per outline / shading / marker style so a contributor can
//! eyeball every visualization the crate ships, plus a custom-palette example.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example styling -- [out_dir]
//! ```

use image::{Rgb, RgbImage};
use mana_annotate::{
    Annotator, BoxAnnotator, BoxCornerAnnotator, CircleAnnotator, ColorAnnotator, ColorLookup,
    ColorPalette, Detections, DotAnnotator, EllipseAnnotator, LabelAnnotator, Position,
    RoundBoxAnnotator, TriangleAnnotator,
};

mod common;

/// One centered detection used by every tile.
const BOXES: [(f32, f32, f32, f32, f32, u16); 1] = [(0.5, 0.52, 0.5, 0.5, 0.92, 0u16)];

fn tile(label: &str, draw: impl Fn(&mut RgbImage, &Detections<'_>)) -> RgbImage {
    let mut scene = RgbImage::from_pixel(200, 200, Rgb([26, 28, 34]));
    let det = Detections::new(&BOXES);
    draw(&mut scene, &det);
    // Caption in the top-left corner.
    LabelAnnotator::new()
        .with_labels(vec![label.to_string()])
        .with_position(Position::TopLeft)
        .with_text_scale(14.0)
        .annotate(&mut scene, &Detections::new(&BOXES));
    scene
}

fn main() {
    let out_dir = common::out_dir();

    let tiles: Vec<(&str, RgbImage)> = vec![
        ("Box", tile("Box", |s, d| BoxAnnotator::new().with_thickness(3).annotate(s, d))),
        (
            "RoundBox",
            tile("RoundBox", |s, d| {
                RoundBoxAnnotator::new()
                    .with_thickness(3)
                    .with_roundness(0.4)
                    .annotate(s, d)
            }),
        ),
        (
            "BoxCorner",
            tile("BoxCorner", |s, d| {
                BoxCornerAnnotator::new().with_thickness(4).annotate(s, d)
            }),
        ),
        (
            "Circle",
            tile("Circle", |s, d| CircleAnnotator::new().with_thickness(3).annotate(s, d)),
        ),
        (
            "Ellipse",
            tile("Ellipse", |s, d| EllipseAnnotator::new().with_thickness(3).annotate(s, d)),
        ),
        (
            "Color",
            tile("Color", |s, d| ColorAnnotator::new().with_opacity(0.5).annotate(s, d)),
        ),
        (
            "Dot",
            tile("Dot", |s, d| {
                DotAnnotator::new()
                    .with_position(Position::TopCenter)
                    .with_radius(7)
                    .annotate(s, d)
            }),
        ),
        (
            "Triangle",
            tile("Triangle", |s, d| {
                TriangleAnnotator::new().with_size(22, 18).annotate(s, d)
            }),
        ),
        (
            "CustomPalette",
            tile("CustomPalette", |s, d| {
                let pal = ColorPalette::custom(vec![Rgb([255, 128, 0])]);
                BoxAnnotator::new()
                    .with_palette(pal)
                    .with_color_lookup(ColorLookup::Index)
                    .with_thickness(3)
                    .annotate(s, d);
            }),
        ),
    ];

    // Compose a 3x3 contact sheet.
    let cols = 3usize;
    let rows = tiles.len().div_ceil(cols);
    let (tw, th) = (200u32, 200u32);
    let mut sheet = RgbImage::from_pixel(tw * cols as u32, th * rows as u32, Rgb([12, 12, 14]));
    for (idx, (_, tile)) in tiles.iter().enumerate() {
        let ox = (idx % cols) as u32 * tw;
        let oy = (idx / cols) as u32 * th;
        for (x, y, p) in tile.enumerate_pixels() {
            sheet.put_pixel(ox + x, oy + y, *p);
        }
    }

    common::save(
        &image::DynamicImage::ImageRgb8(sheet),
        &out_dir,
        "styling_gallery.png",
    );
}

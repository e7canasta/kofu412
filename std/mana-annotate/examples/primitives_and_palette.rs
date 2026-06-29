//! Capability: low-level mechanisms — raster primitives, text, palette and
//! resolution heuristics.
//!
//! These are the building blocks the high-level `annotate_*` policies compose.
//! A contributor adding a new overlay style usually starts here:
//! - `draw_line`, `draw_filled_rect_alpha`, `draw_text_with_background`
//! - `palette::get_class_color` / `palette::get_text_color`
//! - `calculate_optimal_text_scale` / `calculate_optimal_line_thickness`
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example primitives_and_palette -- [out_dir]
//! ```

use image::{DynamicImage, Rgb, RgbImage};
use mana_annotate::palette::{get_class_color, get_text_color};

mod common;

fn main() {
    let out_dir = common::out_dir();
    let (w, h) = (640u32, 360u32);
    let resolution = (w, h);

    // Resolution heuristics drive consistent overlay sizing.
    let text_scale = mana_annotate::calculate_optimal_text_scale(resolution);
    let thickness = mana_annotate::calculate_optimal_line_thickness(resolution);
    println!("resolution {w}x{h}: text_scale={text_scale:.3}, line_thickness={thickness}");

    let mut img = RgbImage::from_pixel(w, h, Rgb([18, 18, 24]));

    // 1. Lines forming a diagonal cross.
    mana_annotate::draw_line(&mut img, 0, 0, w as i32 - 1, h as i32 - 1, Rgb([80, 80, 120]));
    mana_annotate::draw_line(&mut img, 0, h as i32 - 1, w as i32 - 1, 0, Rgb([80, 80, 120]));

    // 2. A row of translucent palette swatches, each labeled with contrast text.
    let swatch_w = 56u32;
    let swatch_h = 56u32;
    let gap = 8u32;
    for class_id in 0..8usize {
        let color = get_class_color(class_id);
        let x = (gap + (swatch_w + gap) * class_id as u32) as i32;
        let y = 40i32;

        // 65% opacity swatch over the background.
        mana_annotate::draw_filled_rect_alpha(&mut img, x, y, swatch_w, swatch_h, color, 0.65);

        // Class id text using the palette's contrast color, centered on the swatch.
        mana_annotate::draw_text_with_background(
            &mut img,
            &class_id.to_string(),
            x + swatch_w as i32 / 2,
            y + swatch_h as i32 / 2,
            text_scale * 12.0,
            get_text_color(color),
            None,
            2,
        );
    }

    // 3. A standalone labeled banner using a filled text background.
    mana_annotate::draw_text_with_background(
        &mut img,
        "mana-annotate primitives",
        (w / 2) as i32,
        (h - 40) as i32,
        text_scale * 16.0,
        Rgb([255, 255, 255]),
        Some(Rgb([200, 30, 60])),
        6,
    );

    common::save(&DynamicImage::ImageRgb8(img), &out_dir, "primitives_and_palette.png");
}

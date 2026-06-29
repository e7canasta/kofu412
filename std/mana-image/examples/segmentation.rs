//! Capability: segmentation-mask post-processing (mask → polygon → metrics).
//!
//! Walks the full mask toolchain end to end:
//! 1. `rasterize_polygon` — polygon → binary mask, then `count_foreground`.
//! 2. `find_contours` / `find_contours_buffered` — boundary tracing (the buffered
//!    variant reuses its `visited` scratch across frames).
//! 3. `approximate_polygon_dp` + `arc_length` — simplify the contour and measure it.
//! 4. `all_connected_components` / `largest_connected_component` — split a mask
//!    with several blobs and pick components by area.
//!
//! A visualization of the rasterized mask with its simplified contour is saved.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-image --example segmentation -- [out_dir]
//! ```

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use mana_image::{
    all_connected_components, approximate_polygon_dp, arc_length, count_foreground, find_contours,
    find_contours_buffered, largest_connected_component, rasterize_polygon,
};

mod common;

fn main() {
    let out_dir = common::out_dir();

    // --- 1. Rasterize a pentagon into a binary mask. ---
    let (w, h) = (200u32, 160u32);
    let polygon = [
        (100.0, 20.0),
        (180.0, 75.0),
        (150.0, 150.0),
        (50.0, 150.0),
        (20.0, 75.0),
    ];
    let mask = rasterize_polygon(w, h, &polygon);
    println!("[rasterize] foreground pixels = {}", count_foreground(&mask));

    // --- 2. Trace contours (plain + buffered reuse). ---
    let contours = find_contours(&mask);
    let mut scratch = Vec::new();
    let buffered = find_contours_buffered(&mask, &mut scratch);
    println!(
        "[contours] found={} (buffered agrees: {})",
        contours.len(),
        contours.len() == buffered.len()
    );

    // --- 3. Simplify the largest contour and measure it. ---
    let contour = contours
        .iter()
        .max_by_key(|c| c.points.len())
        .expect("pentagon yields at least one contour");
    let raw_len = arc_length(&contour.points, true);
    let simplified = approximate_polygon_dp(&contour.points, 3.0, true);
    println!(
        "[simplify] {} pts (perimeter {:.1}px) → {} pts after RDP(eps=3.0)",
        contour.points.len(),
        raw_len,
        simplified.len(),
    );

    // Visualization: mask in gray, simplified contour vertices in red.
    let mut vis = RgbImage::from_fn(w, h, |x, y| {
        if mask.get_pixel(x, y)[0] > 0 {
            Rgb([70, 70, 80])
        } else {
            Rgb([20, 20, 24])
        }
    });
    for &(px, py) in &simplified {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let x = px as i32 + dx;
                let y = py as i32 + dy;
                if x >= 0 && (x as u32) < w && y >= 0 && (y as u32) < h {
                    vis.put_pixel(x as u32, y as u32, Rgb([240, 60, 60]));
                }
            }
        }
    }
    common::save(
        &DynamicImage::ImageRgb8(vis),
        &out_dir,
        "segmentation_contour.png",
    );

    // --- 4. Connected components on a multi-blob mask. ---
    let mut blobs = GrayImage::new(64, 32);
    for y in 2..10 {
        for x in 2..10 {
            blobs.put_pixel(x, y, Luma([255])); // 8x8 blob
        }
    }
    for y in 20..24 {
        for x in 40..60 {
            blobs.put_pixel(x, y, Luma([255])); // 20x4 blob (larger)
        }
    }
    let comps = all_connected_components(&blobs, 4);
    let largest = largest_connected_component(&blobs).expect("non-empty mask");
    println!(
        "[components] all(min_area=4)={} areas={:?} largest_area={}",
        comps.len(),
        comps.iter().map(|c| c.area).collect::<Vec<_>>(),
        largest.area,
    );
}

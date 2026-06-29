//! Capability: mask decoding (`rle_decode`, `decode_compact_mask`).
//!
//! These mechanisms turn wire-format mask payloads into dense bitmaps.
//! This example shows a value/count RLE decode and a full `CompactMask`
//! round-trip through the iceoryx2 payload format (the real on-the-bus
//! representation), then renders the decoded bitmap.
//!
//! Run:
//!
//! ```text
//! cargo run -p mana-annotate --example mask_decoding -- [out_dir]
//! ```

use image::{DynamicImage, Rgb, RgbImage};
use mana_geometry::compact_mask::CompactMask;

mod common;

fn main() {
    let out_dir = common::out_dir();

    // 1. Simple value/count RLE: 3 background, 2 foreground, 1 background.
    let rle = [0u8, 3, 1, 2, 0, 1];
    let decoded = mana_annotate::rle_decode(&rle, 0, 3, 2);
    println!("rle_decode -> {decoded:?}");
    assert_eq!(decoded, vec![0, 0, 0, 1, 1, 0]);

    // 2. CompactMask round-trip: dense -> payload -> dense.
    let (w, h) = (24usize, 24usize);
    let mut dense = vec![0u8; w * h];
    for y in 6..18 {
        for x in 4..20 {
            dense[y * w + x] = 1;
        }
    }
    let cm = CompactMask::from_dense(&dense, h as u32, w as u32, (0, 0), (h as u32, w as u32))
        .expect("encode");
    let payload = cm.encode_iceoryx2_payload(0).expect("payload");
    let (ch, cw) = cm.crop_shape(0).expect("crop shape");

    let restored = mana_annotate::decode_compact_mask(&payload, cw as u16, ch as u16, (h as u32, w as u32))
        .expect("decode");
    assert_eq!(restored, dense, "compact-mask round-trip must be lossless");
    println!(
        "decode_compact_mask -> {} bytes payload restored {}x{} bitmap losslessly",
        payload.len(),
        w,
        h
    );

    // Render the restored bitmap so the result is inspectable.
    let mut img = RgbImage::from_pixel(w as u32, h as u32, Rgb([20, 20, 20]));
    for y in 0..h {
        for x in 0..w {
            if restored[y * w + x] != 0 {
                img.put_pixel(x as u32, y as u32, Rgb([0, 220, 120]));
            }
        }
    }
    common::save(&DynamicImage::ImageRgb8(img), &out_dir, "mask_decoding.png");
}

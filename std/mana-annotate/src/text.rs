//! Text rendering (mechanism, text layer).
//!
//! Draws labels with an optional background box. Bundles the per-call style
//! into an internal `TextStyle` so the rendering path stays readable while
//! the public free function keeps its flat signature.

use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_text_mut, text_size};
use imageproc::rect::Rect;

use crate::font::{load_font, scale};

struct TextStyle {
    scale: f32,
    text_color: Rgb<u8>,
    bg_color: Option<Rgb<u8>>,
    padding: i32,
}

fn draw_text_with_style(
    img: &mut RgbImage,
    text: &str,
    anchor_x: i32,
    anchor_y: i32,
    style: &TextStyle,
) {
    let Some(font) = load_font() else { return };
    let scale_px = scale(style.scale);
    let (tw, th) = text_size(scale_px, font, text);
    let tw = tw as i32;
    let th = th as i32;

    if let Some(bg) = style.bg_color {
        let rect = Rect::at(anchor_x - tw / 2 - style.padding, anchor_y - th / 2 - style.padding)
            .of_size((tw + 2 * style.padding) as u32, (th + 2 * style.padding) as u32);
        draw_filled_rect_mut(img, rect, bg);
    }

    draw_text_mut(
        img,
        style.text_color,
        anchor_x - tw / 2,
        anchor_y - th / 2,
        scale_px,
        font,
        text,
    );
}

/// Draw text with an optional background rectangle.
///
/// The anchor is the centre of the text bounding box.
/// If `bg_color` is `Some`, a filled rectangle is drawn behind the text
/// with `text_padding` pixels of margin.
///
/// Silently returns if no font is available on the system.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_with_background(
    img: &mut RgbImage,
    text: &str,
    anchor_x: i32,
    anchor_y: i32,
    text_scale: f32,
    text_color: Rgb<u8>,
    bg_color: Option<Rgb<u8>>,
    text_padding: i32,
) {
    let style = TextStyle {
        scale: text_scale,
        text_color,
        bg_color,
        padding: text_padding,
    };
    draw_text_with_style(img, text, anchor_x, anchor_y, &style);
}

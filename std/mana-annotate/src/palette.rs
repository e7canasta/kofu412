//! Standard class color palette and contrast helpers.
//!
//! Mechanism layer (color). A fixed 20-color palette keeps class colors
//! stable across the platform (a given `class_id` always maps to the same
//! color), and [`get_text_color`] picks black or white for legibility over a
//! colored background.

use image::Rgb;

/// Fixed 20-color palette (RGB triplets) shared across the platform.
pub const COLORS: [[u8; 3]; 20] = [
    [4, 42, 255],
    [11, 219, 235],
    [243, 243, 243],
    [0, 223, 183],
    [17, 31, 104],
    [255, 111, 221],
    [255, 68, 79],
    [204, 237, 0],
    [0, 243, 68],
    [189, 0, 255],
    [0, 180, 255],
    [221, 0, 186],
    [0, 255, 255],
    [38, 192, 0],
    [1, 255, 179],
    [125, 36, 255],
    [123, 0, 104],
    [255, 27, 108],
    [252, 109, 47],
    [162, 255, 11],
];

/// Return the palette color for a class id, cycling via modulo.
///
/// # Example
///
/// ```
/// use mana_annotate::palette::{get_class_color, COLORS};
///
/// // Wraps around the palette: class `COLORS.len()` reuses class 0's color.
/// assert_eq!(get_class_color(0), get_class_color(COLORS.len()));
/// ```
pub fn get_class_color(class_id: usize) -> Rgb<u8> {
    let c = COLORS[class_id % COLORS.len()];
    Rgb([c[0], c[1], c[2]])
}

/// A color source for annotators: either the built-in palette or a custom one.
///
/// `Default` allocates nothing and reuses the platform's stable [`COLORS`].
/// `Custom` cycles a caller-provided list by index. Pass it to an annotator
/// with its `with_palette` builder to recolor any visualization.
///
/// # Example
///
/// ```
/// use image::Rgb;
/// use mana_annotate::ColorPalette;
///
/// let pal = ColorPalette::custom(vec![Rgb([255, 0, 0]), Rgb([0, 255, 0])]);
/// assert_eq!(pal.color(0), Rgb([255, 0, 0]));
/// assert_eq!(pal.color(3), Rgb([0, 255, 0])); // cycles
/// assert_eq!(ColorPalette::Default.color(0), mana_annotate::palette::get_class_color(0));
/// ```
#[derive(Clone, Debug, Default)]
pub enum ColorPalette {
    /// The built-in 20-color platform palette.
    #[default]
    Default,
    /// A custom, non-empty list of colors, cycled by index.
    Custom(Vec<Rgb<u8>>),
}

impl ColorPalette {
    /// Build a custom palette. Falls back to [`ColorPalette::Default`] if empty.
    pub fn custom(colors: Vec<Rgb<u8>>) -> Self {
        if colors.is_empty() {
            ColorPalette::Default
        } else {
            ColorPalette::Custom(colors)
        }
    }

    /// Resolve the color at `index`, cycling via modulo.
    pub fn color(&self, index: usize) -> Rgb<u8> {
        match self {
            ColorPalette::Default => get_class_color(index),
            ColorPalette::Custom(colors) => colors[index % colors.len()],
        }
    }
}

/// Pick black or white text for legibility over a colored background.
///
/// Uses the Rec. 601 luma `0.299 R + 0.587 G + 0.114 B`: returns black for
/// bright backgrounds and white for dark ones.
///
/// # Example
///
/// ```
/// use image::Rgb;
/// use mana_annotate::palette::get_text_color;
///
/// assert_eq!(get_text_color(Rgb([255, 255, 255])), Rgb([0, 0, 0]));
/// assert_eq!(get_text_color(Rgb([0, 0, 0])), Rgb([255, 255, 255]));
/// ```
pub fn get_text_color(bg: Rgb<u8>) -> Rgb<u8> {
    let lum = 0.299_f32 * bg[0] as f32 + 0.587_f32 * bg[1] as f32 + 0.114_f32 * bg[2] as f32;
    if lum > 150.0 {
        Rgb([0, 0, 0])
    } else {
        Rgb([255, 255, 255])
    }
}

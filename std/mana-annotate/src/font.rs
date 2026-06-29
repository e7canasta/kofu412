//! System font loading and pixel-scale helpers.
//!
//! Mechanism layer (text). The font is loaded once and cached; all rendering
//! degrades gracefully (skips text) when no font is available, so callers
//! never need to handle a missing-font error.

use ab_glyph::{FontRef, PxScale};
use std::sync::OnceLock;

static FONT_DATA: OnceLock<Vec<u8>> = OnceLock::new();
static FONT_REF: OnceLock<Option<FontRef<'static>>> = OnceLock::new();

/// Load the system MesloLGS font.
///
/// Reads `/usr/share/fonts/TTF/MesloLGS-NF-Regular.ttf` on first call.
/// Returns `None` if the font file is missing or invalid — callers should
/// degrade gracefully (skip text labels, not crash).
pub fn load_font() -> Option<&'static FontRef<'static>> {
    FONT_REF
        .get_or_init(|| {
            let data = FONT_DATA.get_or_init(|| {
                std::fs::read("/usr/share/fonts/TTF/MesloLGS-NF-Regular.ttf")
                    .unwrap_or_default()
            });
            FontRef::try_from_slice(data).ok()
        })
        .as_ref()
}

/// Font scale in pixels from a fractional point size.
pub fn scale(px: f32) -> PxScale {
    PxScale { x: px, y: px }
}

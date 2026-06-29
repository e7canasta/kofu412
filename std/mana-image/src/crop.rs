//! mana-image/src/crop.rs — RGB ROI cropping (MECHANISM).
//! ======================================================
//! Copies a rectangular sub-region out of a tightly-packed RGB8 buffer.
//! This is a region-of-interest mechanism, independent of tensorization.
//! Zero-copy friendly: [`crop_rgb_into`] reuses a caller-owned buffer.

/// Copy `rect` rows of an RGB8 buffer into `out` (cleared and resized).
///
/// `rgb` is tightly-packed RGB8 of `src_w * _src_h`. The rect `(rx, ry, rw, rh)`
/// must already be clamped inside the source. After warm-up, zero allocations.
///
/// # Panics
/// Panics if the rect is not fully inside the source (slice copy out of bounds).
#[allow(clippy::too_many_arguments)]
pub fn crop_rgb_into(
    out: &mut Vec<u8>,
    rgb: &[u8],
    src_w: u32,
    _src_h: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
) {
    let sw = src_w as usize;
    let (rx, ry, rw, rh) = (rx as usize, ry as usize, rw as usize, rh as usize);
    let row_bytes = rw * 3;
    let total = row_bytes * rh;
    out.clear();
    out.resize(total, 0);
    for row in 0..rh {
        let src_off = ((ry + row) * sw + rx) * 3;
        let dst_off = row * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&rgb[src_off..src_off + row_bytes]);
    }
}

/// Crop a rectangular RGB sub-region into a freshly allocated buffer.
///
/// Same semantics as [`crop_rgb_into`] but returns a contiguous RGB8 buffer of
/// `rw * rh * 3` bytes.
///
/// # Panics
/// Panics if the rect is not fully inside the source (`rx + rw > src_w` or
/// `ry + rh > _src_h`), because the underlying slice copy goes out of bounds.
///
/// # Examples
/// ```
/// use mana_image::crop::crop_rgb;
/// let rgb: Vec<u8> = (0..(4 * 4 * 3) as u8).collect();
/// let patch = crop_rgb(&rgb, 4, 4, 1, 1, 2, 2);
/// assert_eq!(patch.len(), 2 * 2 * 3);
/// ```
pub fn crop_rgb(
    rgb: &[u8],
    src_w: u32,
    _src_h: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
) -> Vec<u8> {
    let sw = src_w as usize;
    let (rx, ry, rw, rh) = (rx as usize, ry as usize, rw as usize, rh as usize);
    let row_bytes = rw * 3;
    let mut out = vec![0u8; row_bytes * rh];
    for row in 0..rh {
        let src_off = ((ry + row) * sw + rx) * 3;
        let dst_off = row * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&rgb[src_off..src_off + row_bytes]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_extracts_subrect() {
        // 4x3 RGB image, fill each pixel's R with its linear index.
        let mut rgb = vec![0u8; 4 * 3 * 3];
        for i in 0..12 {
            rgb[i * 3] = i as u8;
        }
        let out = crop_rgb(&rgb, 4, 3, 1, 1, 2, 2);
        assert_eq!(out.len(), 2 * 2 * 3);
        // Row 1: indices 5,6 ; Row 2: indices 9,10
        assert_eq!(out[0], 5);
        assert_eq!(out[3], 6);
        assert_eq!(out[6], 9);
        assert_eq!(out[9], 10);
    }

    #[test]
    fn crop_into_matches_crop_rgb() {
        let rgb: Vec<u8> = (0..(5 * 4 * 3) as u8).collect();
        let owned = crop_rgb(&rgb, 5, 4, 1, 0, 3, 3);
        let mut buf = Vec::new();
        crop_rgb_into(&mut buf, &rgb, 5, 4, 1, 0, 3, 3);
        assert_eq!(owned, buf);
    }
}

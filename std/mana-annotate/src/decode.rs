//! Mask decoding (mechanism).
//!
//! Converts wire-format mask payloads into dense row-major bitmaps:
//! a simple value/count RLE ([`rle_decode`]) and the platform's
//! iceoryx2 `CompactMask` payload ([`decode_compact_mask`]).

/// RLE-decode mask bytes into a flat u8 bitmap (0=background, 1=foreground).
///
/// `encoding == 1` means the data is already raw and is returned verbatim;
/// any other value is treated as `(value, count)` run-length pairs that fill
/// a `w * h` buffer.
///
/// # Example
///
/// ```
/// use mana_annotate::rle_decode;
///
/// // (value, count) pairs: 3 background, 2 foreground, 1 background.
/// let decoded = rle_decode(&[0, 3, 1, 2, 0, 1], 0, 3, 2);
/// assert_eq!(decoded, vec![0, 0, 0, 1, 1, 0]);
/// ```
pub fn rle_decode(data: &[u8], encoding: u32, w: usize, h: usize) -> Vec<u8> {
    const RAW: u32 = 1;

    match encoding {
        RAW => data.to_vec(),
        _ => {
            let mut out = vec![0u8; w * h];
            let mut pos = 0usize;
            let mut i = 0usize;
            while i + 1 < data.len() {
                let val = data[i];
                let count = data[i + 1] as usize;
                let end = (pos + count).min(out.len());
                out[pos..end].fill(val);
                pos = end;
                i += 2;
                if pos >= out.len() {
                    break;
                }
            }
            out
        }
    }
}

/// Decode a CompactMask iceoryx2 payload into a full-frame row-major `Vec<u8>`.
///
/// `payload` is the raw bytes from the iceoryx2 chunk following `SegmentV1`.
/// `mask_w` / `mask_h` come from `SegmentV1::mask_width` / `mask_height` (crop dims).
/// `image_shape` is the full frame `(height, width)` from Frame metadata.
///
/// Returns `None` if the payload is malformed or the CompactMask codec refuses it.
/// Pixels are `0` for background, `1` for foreground.
pub fn decode_compact_mask(
    payload: &[u8],
    mask_w: u16,
    mask_h: u16,
    image_shape: (u32, u32),
) -> Option<Vec<u8>> {
    if mask_w == 0 || mask_h == 0 {
        return None;
    }
    let cm = mana_geometry::compact_mask::CompactMask::from_iceoryx2_payload(
        payload,
        mask_h as u32,
        mask_w as u32,
        image_shape,
    )
    .ok()?;
    cm.to_dense(0).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_decode_roundtrip() {
        let rle = [0u8, 3, 1, 2, 0, 1];
        let raw = rle_decode(&rle, 0 /* RLE */, 3, 2);
        assert_eq!(raw, vec![0, 0, 0, 1, 1, 0]);
    }

    #[test]
    fn rle_decode_raw() {
        let data = [0u8, 1, 0, 1];
        let raw = rle_decode(&data, 1 /* RAW */, 2, 2);
        assert_eq!(raw, vec![0, 1, 0, 1]);
    }

    #[test]
    fn decode_compact_mask_roundtrip() {
        let mut full = vec![0u8; 20 * 20];
        for y in 5..8 {
            for x in 3..7 {
                full[y * 20 + x] = 1;
            }
        }
        let cm =
            mana_geometry::compact_mask::CompactMask::from_dense(&full, 20, 20, (0, 0), (20, 20))
                .unwrap();
        let payload = cm.encode_iceoryx2_payload(0).unwrap();
        let (h, w) = cm.crop_shape(0).unwrap();
        let decoded = decode_compact_mask(&payload, w as u16, h as u16, (20, 20)).unwrap();
        assert_eq!(&decoded, &full);
    }

    #[test]
    fn decode_compact_mask_rejects_zero_dims() {
        let buf = [0u8; 12];
        assert!(decode_compact_mask(&buf, 0, 10, (20, 20)).is_none());
        assert!(decode_compact_mask(&buf, 10, 0, (20, 20)).is_none());
    }
}

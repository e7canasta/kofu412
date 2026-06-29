// SegmentationBatchV1 — Segmentation masks published on "Segmentation" service.
//
// Each mask is a run-length-encoded (RLE) byte sequence for compact zero-copy
// transfer. The mask data follows the header inline in the same iceoryx2 chunk.
//
// P1-post: SegmentV1 and SegmentationBatchV1 are now Pod+Zeroable for zero-copy
// SHM transport. mask_encoding is stored as raw u32 (enum→raw pattern, same
// as entity.rs).

use crate::SchemaVersioned;

pub const MAX_SEGMENTS: usize = 16;
pub const MAX_MASK_BYTES: usize = 65536; // 256x256 binary mask

// ── Mask encoding consts (wire values match MaskEncoding enum) ─
// Stored as raw u32 in SegmentV1.mask_encoding. The MaskEncoding enum
// lives beside these consts for API convenience; From conversions bridge
// the two representations.

/// Run-length encoding: [value, count, value, count, ...]
pub const MASK_ENCODING_RLE: u32 = 0;
/// Raw bitmap: each byte is 0 or 1, row-major
pub const MASK_ENCODING_RAW_BITMAP: u32 = 1;
/// Crop-RLE compact mask:
///   [offset_x: u32][offset_y: u32][num_counts: u32][counts: u32; num_counts]
///
/// Each mask is RLE-encoded within its bounding-box crop (not the full image).
/// `offset_{x,y}` is the bbox top-left in full-image pixel coords.
/// `counts` are the vernier-mask column-major run lengths.
/// `mask_width` / `mask_height` in SegmentV1 give the crop dimensions
/// (which equal the RLE `h` / `w`). `image_shape` is inferred from the
/// accompanying Frame metadata.
///
/// Total payload bytes: 12 + 4 * num_counts, stored in `mask_bytes`.
pub const MASK_ENCODING_COMPACT_MASK: u32 = 2;

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(u32)]
pub enum MaskEncoding {
    /// Run-length encoding: [value, count, value, count, ...]
    Rle = 0,
    /// Raw bitmap: each byte is 0 or 1, row-major
    RawBitmap = 1,
    /// Crop-RLE compact mask (see MASK_ENCODING_COMPACT_MASK doc)
    CompactMask = 2,
}

impl From<MaskEncoding> for u32 {
    fn from(e: MaskEncoding) -> u32 { e as u32 }
}

impl From<u32> for MaskEncoding {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::Rle,
            1 => Self::RawBitmap,
            2 => Self::CompactMask,
            _ => Self::Rle, // fallback for unrecognised wire values
        }
    }
}

/// Byte size of a CompactMask payload header: three native-endian `u32`s
/// (`offset_x`, `offset_y`, `num_counts`).
pub const COMPACT_MASK_HEADER_BYTES: usize = 12;

/// Parsed, validated view of a CompactMask payload header.
///
/// The wire layout is
/// `[offset_x: u32][offset_y: u32][num_counts: u32][counts: u32; num_counts]`
/// (native-endian), and the payload arrives as an unaligned `&[u8]` loaned from
/// SHM. Parsing is field-by-field via `from_ne_bytes` rather than a `bytemuck`
/// cast precisely so we never impose 4-byte alignment on the loaned slice.
///
/// This is the single place that knows the CompactMask header layout (uapi
/// discipline): consumers parse through here instead of re-deriving the
/// magic offsets.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CompactMaskHeader {
    /// Bbox top-left X in full-image pixel coords.
    pub offset_x: u32,
    /// Bbox top-left Y in full-image pixel coords.
    pub offset_y: u32,
    /// Number of `u32` run-length counts following the header.
    pub num_counts: u32,
}

impl CompactMaskHeader {
    /// Parse and validate the header against the declared length.
    ///
    /// Returns the header plus `total_payload = 12 + 4 * num_counts` — the exact
    /// number of leading bytes a consumer should copy. Returns `None` when the
    /// payload is shorter than the header, when `num_counts` (attacker-controlled)
    /// overflows the size computation, or when the declared length exceeds the
    /// actual `payload`. Never panics on corrupt input.
    pub fn parse(payload: &[u8]) -> Option<(Self, usize)> {
        if payload.len() < COMPACT_MASK_HEADER_BYTES {
            return None;
        }
        let offset_x = u32::from_ne_bytes(payload[0..4].try_into().ok()?);
        let offset_y = u32::from_ne_bytes(payload[4..8].try_into().ok()?);
        let num_counts = u32::from_ne_bytes(payload[8..12].try_into().ok()?);
        // `num_counts` is attacker-controlled — checked arithmetic so a huge
        // value can't overflow the size computation.
        let total_payload = (num_counts as usize)
            .checked_mul(4)
            .and_then(|n| n.checked_add(COMPACT_MASK_HEADER_BYTES))
            .filter(|t| *t <= payload.len())?;
        Some((Self { offset_x, offset_y, num_counts }, total_payload))
    }
}

// ── SegmentV1 ──────────────────────────────────────────────────
//
// Field order by descending alignment (f32 → u32 → u16 → pad):
//
//   offset  0: confidence: f32        (4, align 4)
//   offset  4: cx: f32                (4)
//   offset  8: cy: f32                (4)
//   offset 12: w: f32                 (4)
//   offset 16: h: f32                 (4)
//   offset 20: mask_bytes: u32        (4)
//   offset 24: mask_encoding: u32     (4)
//   offset 28: class_id: u16          (2, align 2)
//   offset 30: mask_width: u16        (2)
//   offset 32: mask_height: u16       (2)
//   offset 34: _pad: u16              (2)
//
// Total: 36 bytes, align 4.

#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SegmentV1 {
    pub confidence: f32,
    /// Normalised centre X of the bounding box [0, 1].
    pub cx: f32,
    /// Normalised centre Y of the bounding box [0, 1].
    pub cy: f32,
    /// Normalised width of the bounding box [0, 1].
    pub w: f32,
    /// Normalised height of the bounding box [0, 1].
    pub h: f32,
    /// Number of valid bytes in the mask payload (CompactMask or RLE).
    pub mask_bytes: u32,
    /// Mask encoding (raw u32 wire value).  See MASK_ENCODING_* consts.
    pub mask_encoding: u32,
    /// COCO class id.
    pub class_id: u16,
    /// Mask crop width in pixels.
    pub mask_width: u16,
    /// Mask crop height in pixels.
    pub mask_height: u16,
    #[doc(hidden)]
    pub _pad: u16,
}

// ── SegmentationBatchV1 ────────────────────────────────────────
//
// Field order by descending alignment:
//
//   offset  0: frame_id: u64            (8, align 8)
//   offset  8: timestamp_ns: i64        (8)
//   offset 16: frame_w: u32             (4)  ← original image width in pixels
//   offset 20: frame_h: u32             (4)  ← original image height in pixels
//   offset 24: count: u32               (4)
//   offset 28: _pad: u32                (4)  ← explicit gap to align 8
//   offset 32: segments: [SegmentV1; 16] (576)
//
// Total: 608 bytes, align 8.

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SegmentationBatchV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// Wire schema version (currently 1). Bumped on append-only ABI changes.
    pub schema_version: u32,
    /// Original image width in pixels (ROI-relative, before normalisation).
    pub frame_w: u32,
    /// Original image height in pixels.
    pub frame_h: u32,
    pub count: u32,
    #[doc(hidden)]
    pub _pad: u64,
    pub segments: [SegmentV1; MAX_SEGMENTS],
}

impl SegmentationBatchV1 {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;
}

impl crate::SchemaVersioned for SegmentationBatchV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
}

impl Default for SegmentationBatchV1 {
    fn default() -> Self {
        Self {
            frame_id: 0,
            timestamp_ns: 0,
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            _pad: 0,
            segments: [SegmentV1::default(); MAX_SEGMENTS],
        }
    }
}

// ── Iceoryx2 ZeroCopySend ─────────────────────────────────────

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SegmentV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for SegmentationBatchV1 {}

// ── Chunk encoding / decoding ──────────────────────────────────

impl SegmentationBatchV1 {
    pub fn valid(&self) -> &[SegmentV1] {
        let count = self.count.min(MAX_SEGMENTS as u32) as usize;
        &self.segments[..count]
    }

    /// Pack the batch header + per-segment mask payloads into a contiguous
    /// iceoryx2 chunk buffer.
    ///
    /// Layout: `[SegmentationBatchV1 header bytes][payload_0...payload_n-1]`.
    /// `payloads[i]` must match `segments[i].mask_bytes` length for each
    /// valid segment.
    #[must_use]
    pub fn pack_chunk(&self, payloads: &[Vec<u8>]) -> Vec<u8> {
        let header_size = core::mem::size_of::<SegmentationBatchV1>();
        let total_payload: usize = payloads.iter().map(|p| p.len()).sum();
        let mut buf = vec![0u8; header_size + total_payload];
        self.write_packed_chunk(payloads, &mut buf);
        buf
    }

    /// Write the packed chunk directly into an already-allocated slice.
    ///
    /// Zero intermediate allocation — the caller provides the SHM buffer
    /// (e.g. from `publisher.loan_slice()`). `out` must be at least
    /// [`chunk_size`](Self::chunk_size) bytes.
    pub fn write_packed_chunk(&self, payloads: &[Vec<u8>], out: &mut [u8]) {
        let header_size = core::mem::size_of::<SegmentationBatchV1>();

        // SAFETY: SegmentationBatchV1 is #[repr(C)] Pod — reading its bytes is
        // well-defined. All fields are primitives or fixed-size arrays; no
        // pointers, no Drop, no padding.
        #[allow(unsafe_code)]
        unsafe {
            let ptr = self as *const SegmentationBatchV1 as *const u8;
            let header_bytes = core::slice::from_raw_parts(ptr, header_size);
            out[..header_size].copy_from_slice(header_bytes);
        }

        let mut offset = header_size;
        for payload in payloads {
            let len = payload.len();
            out[offset..offset + len].copy_from_slice(payload);
            offset += len;
        }
    }

    /// Total size of a packed chunk (header + all payload bytes).
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        let total_payload: u32 = self.valid()
            .iter()
            .map(|s| s.mask_bytes)
            .sum();
        core::mem::size_of::<SegmentationBatchV1>() + total_payload as usize
    }
}

/// Parse a packed segmentation chunk back into header + per-segment payload slices.
///
/// `data` is the raw chunk payload. Returns `None` if the data is too short
/// to contain the header or is misaligned for `SegmentationBatchV1` (8-byte).
pub fn unpack_chunk(data: &[u8]) -> Option<(&SegmentationBatchV1, Vec<&[u8]>)> {
    let header_size = core::mem::size_of::<SegmentationBatchV1>();
    if data.len() < header_size {
        return None;
    }

    // SAFETY: bytemuck::try_from_bytes validates both size and alignment at
    // runtime. SegmentationBatchV1 is Pod+Zeroable — the cast is safe for any
    // byte pattern.  No raw pointer deref, no unsafe block.
    let header: &SegmentationBatchV1 =
        bytemuck::try_from_bytes(&data[..header_size]).ok()?;

    // Reject chunks from a future schema version — the field layout may have
    // changed in an incompatible way, and the consumer would misinterpret the
    // wire bytes if it proceeded.
    if header.schema_version() != SegmentationBatchV1::CURRENT_SCHEMA_VERSION {
        return None;
    }

    let mut offset = header_size;
    let mut payloads = Vec::with_capacity(header.count.min(MAX_SEGMENTS as u32) as usize);
    for seg in header.valid() {
        let len = seg.mask_bytes as usize;
        if offset + len > data.len() {
            break;
        }
        payloads.push(&data[offset..offset + len]);
        offset += len;
    }

    Some((header, payloads))
}

// ── Const size asserts (ABI guard) ────────────────────────────

#[allow(dead_code)] // Compile-time ABI guard — asserts run during const evaluation, not at call site.
const _: () = {
    assert!(core::mem::size_of::<SegmentV1>() == 36, "SegmentV1 size");
    assert!(core::mem::size_of::<SegmentationBatchV1>() == 616, "SegmentationBatchV1 size");
};

// ── Tests ─────────────────────────────────────────────────────

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    // ── MaskEncoding ↔ u32 roundtrip ──────────────────────

    #[test]
    fn mask_encoding_roundtrip() {
        assert_eq!(u32::from(MaskEncoding::Rle), MASK_ENCODING_RLE);
        assert_eq!(u32::from(MaskEncoding::RawBitmap), MASK_ENCODING_RAW_BITMAP);
        assert_eq!(u32::from(MaskEncoding::CompactMask), MASK_ENCODING_COMPACT_MASK);
        assert_eq!(MaskEncoding::from(0u32), MaskEncoding::Rle);
        assert_eq!(MaskEncoding::from(1u32), MaskEncoding::RawBitmap);
        assert_eq!(MaskEncoding::from(2u32), MaskEncoding::CompactMask);
        // Unknown wire values fall back to Rle
        assert_eq!(MaskEncoding::from(99u32), MaskEncoding::Rle);
    }

    // ── CompactMaskHeader parsing ─────────────────────────

    fn compact_payload(offset_x: u32, offset_y: u32, counts: &[u32]) -> Vec<u8> {
        let mut p = Vec::with_capacity(COMPACT_MASK_HEADER_BYTES + 4 * counts.len());
        p.extend_from_slice(&offset_x.to_ne_bytes());
        p.extend_from_slice(&offset_y.to_ne_bytes());
        p.extend_from_slice(&(counts.len() as u32).to_ne_bytes());
        for c in counts {
            p.extend_from_slice(&c.to_ne_bytes());
        }
        p
    }

    #[test]
    fn compact_mask_header_parses_valid_payload() {
        let payload = compact_payload(100, 50, &[3, 5, 7]);
        let (hdr, total) = CompactMaskHeader::parse(&payload).expect("valid header");
        assert_eq!(hdr.offset_x, 100);
        assert_eq!(hdr.offset_y, 50);
        assert_eq!(hdr.num_counts, 3);
        assert_eq!(total, COMPACT_MASK_HEADER_BYTES + 4 * 3);
        assert_eq!(total, payload.len());
    }

    #[test]
    fn compact_mask_header_rejects_short_payload() {
        assert!(CompactMaskHeader::parse(&[0u8; 8]).is_none(), "shorter than header");
        assert!(CompactMaskHeader::parse(&[]).is_none(), "empty");
    }

    #[test]
    fn compact_mask_header_rejects_declared_len_overrun() {
        // Declares 3 counts but only carries the header + 2 counts.
        let mut payload = compact_payload(0, 0, &[1, 2]);
        payload[8..12].copy_from_slice(&3u32.to_ne_bytes());
        assert!(CompactMaskHeader::parse(&payload).is_none(),
            "declared length exceeding the actual payload must be rejected");
    }

    #[test]
    fn compact_mask_header_rejects_overflowing_num_counts() {
        // Attacker-controlled num_counts that overflows the size computation.
        let mut payload = compact_payload(0, 0, &[]);
        payload[8..12].copy_from_slice(&u32::MAX.to_ne_bytes());
        assert!(CompactMaskHeader::parse(&payload).is_none(),
            "num_counts that overflows the size math must be rejected, never panic");
    }

    #[test]
    fn compact_mask_header_accepts_trailing_bytes() {
        // Payload longer than the declared mask is fine — `total` clamps to the
        // declared length so the consumer copies exactly the mask bytes.
        let mut payload = compact_payload(7, 9, &[2]);
        payload.extend_from_slice(&[0xAA, 0xBB]); // junk tail
        let (hdr, total) = CompactMaskHeader::parse(&payload).expect("valid header");
        assert_eq!(hdr.offset_x, 7);
        assert_eq!(total, COMPACT_MASK_HEADER_BYTES + 4);
        assert!(total < payload.len());
    }

    // ── SegmentV1 layout ──────────────────────────────────

    #[test]
    fn layout_segment_v1() {
        assert_eq!(mem::size_of::<SegmentV1>(), 36, "ABI BREAK: SegmentV1 size");
        assert_eq!(mem::align_of::<SegmentV1>(), 4);
    }

    #[test]
    fn offsets_segment_v1() {
        let s = SegmentV1::default();
        let p = &s as *const SegmentV1;

        assert_eq!(offset_of(p, &s.confidence as *const f32 as *const u8), 0);
        assert_eq!(offset_of(p, &s.cx as *const f32 as *const u8), 4);
        assert_eq!(offset_of(p, &s.cy as *const f32 as *const u8), 8);
        assert_eq!(offset_of(p, &s.w as *const f32 as *const u8), 12);
        assert_eq!(offset_of(p, &s.h as *const f32 as *const u8), 16);
        assert_eq!(offset_of(p, &s.mask_bytes as *const u32 as *const u8), 20);
        assert_eq!(offset_of(p, &s.mask_encoding as *const u32 as *const u8), 24);
        assert_eq!(offset_of(p, &s.class_id as *const u16 as *const u8), 28);
        assert_eq!(offset_of(p, &s.mask_width as *const u16 as *const u8), 30);
        assert_eq!(offset_of(p, &s.mask_height as *const u16 as *const u8), 32);
        assert_eq!(offset_of(p, &s._pad as *const u16 as *const u8), 34);
    }

    #[test]
    fn segment_v1_pod_zeroable() {
        let s = SegmentV1::default();
        let raw: &[u8] = bytemuck::bytes_of(&s);
        assert_eq!(raw.len(), 36);
        let s2: &SegmentV1 = bytemuck::from_bytes(raw);
        assert_eq!(s2.confidence, 0.0);
        assert_eq!(s2.cx, 0.0);
        assert_eq!(s2.cy, 0.0);
        assert_eq!(s2.class_id, 0);
    }

    // ── SegmentationBatchV1 layout ────────────────────────

    #[test]
    fn batch_layout() {
        assert_eq!(mem::size_of::<SegmentationBatchV1>(), 616, "ABI BREAK: SegmentationBatchV1 size");
        assert_eq!(mem::align_of::<SegmentationBatchV1>(), 8);
        let field_sum = 8 + 8 + 4 + 4 + 4 + 4 + 8 + MAX_SEGMENTS * mem::size_of::<SegmentV1>();
        assert_eq!(mem::size_of::<SegmentationBatchV1>(), field_sum,
            "IMPLICIT PADDING: size_of != sum of field sizes");
    }

    #[test]
    fn offsets_segmentation_batch_v1() {
        let b = SegmentationBatchV1::default();
        let p = &b as *const SegmentationBatchV1;

        assert_eq!(offset_of(p, &b.frame_id as *const u64 as *const u8), 0);
        assert_eq!(offset_of(p, &b.timestamp_ns as *const i64 as *const u8), 8);
        assert_eq!(offset_of(p, &b.schema_version as *const u32 as *const u8), 16);
        assert_eq!(offset_of(p, &b.frame_w as *const u32 as *const u8), 20);
        assert_eq!(offset_of(p, &b.frame_h as *const u32 as *const u8), 24);
        assert_eq!(offset_of(p, &b.count as *const u32 as *const u8), 28);
        assert_eq!(offset_of(p, &b._pad as *const u64 as *const u8), 32);
        assert_eq!(offset_of(p, &b.segments as *const [SegmentV1; 16] as *const u8), 40);
    }

    #[test]
    fn segmentation_batch_v1_pod_zeroable() {
        let b = SegmentationBatchV1::default();
        let raw: &[u8] = bytemuck::bytes_of(&b);
        assert_eq!(raw.len(), 616);
        let b2: &SegmentationBatchV1 = bytemuck::from_bytes(raw);
        assert_eq!(b2.frame_id, 0);
        assert_eq!(b2.frame_w, 0);
        assert_eq!(b2.frame_h, 0);
        assert_eq!(b2.count, 0);
    }

    #[test]
    fn segmentation_types_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SegmentV1>();
        assert_send_sync::<SegmentationBatchV1>();
    }

    // ── Chunk roundtrip tests ─────────────────────────────

    #[test]
    fn pack_unpack_roundtrip_no_payloads() {
        let mut batch = SegmentationBatchV1 {
            frame_id: 42,
            timestamp_ns: 1234567890,
            frame_w: 1920,
            frame_h: 1080,
            count: 2,
            segments: [SegmentV1::default(); MAX_SEGMENTS],
            ..Default::default()
        };
        batch.segments[0] = SegmentV1 {
            class_id: 1,
            confidence: 0.95,
            cx: 0.5,
            cy: 0.6,
            w: 0.3,
            h: 0.4,
            mask_width: 200,
            mask_height: 150,
            mask_encoding: MASK_ENCODING_COMPACT_MASK,
            mask_bytes: 16,
            ..Default::default()
        };
        batch.segments[1] = SegmentV1 {
            class_id: 2,
            confidence: 0.80,
            cx: 0.2,
            cy: 0.3,
            w: 0.15,
            h: 0.25,
            mask_width: 100,
            mask_height: 80,
            mask_encoding: MASK_ENCODING_COMPACT_MASK,
            mask_bytes: 20,
            ..Default::default()
        };

        let payload0: Vec<u8> = (0..16).collect();
        let payload1: Vec<u8> = (100..120).collect();
        let payloads = vec![payload0, payload1];

        let chunk = batch.pack_chunk(&payloads);
        let (header, parsed) = unpack_chunk(&chunk).unwrap();

        assert_eq!(header.frame_id, 42);
        assert_eq!(header.timestamp_ns, 1234567890);
        assert_eq!(header.frame_w, 1920);
        assert_eq!(header.frame_h, 1080);
        assert_eq!(header.count, 2);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].len(), 16);
        assert_eq!(parsed[1].len(), 20);
        assert_eq!(parsed[0][0], 0);
        assert_eq!(parsed[0][15], 15);
        assert_eq!(parsed[1][0], 100);
        assert_eq!(parsed[1][19], 119);
        // Verify bbox fields survived roundtrip
        assert_eq!(header.segments[0].cx, 0.5);
        assert_eq!(header.segments[1].cy, 0.3);
    }

    #[test]
    fn pack_unpack_empty_batch() {
        let batch = SegmentationBatchV1::default();
        let chunk = batch.pack_chunk(&[]);
        let (header, parsed) = unpack_chunk(&chunk).unwrap();
        assert_eq!(header.count, 0);
        assert_eq!(parsed.len(), 0);
    }

    #[test]
    fn unpack_truncated_rejected() {
        let too_short = vec![0u8; 8];
        assert!(unpack_chunk(&too_short).is_none());
    }

    #[test]
    fn chunk_size_matches() {
        let mut batch = SegmentationBatchV1 {
            frame_id: 0,
            timestamp_ns: 0,
            count: 1,
            segments: [SegmentV1::default(); MAX_SEGMENTS],
            ..Default::default()
        };
        batch.segments[0].mask_bytes = 32;

        let payload = vec![0u8; 32];
        let chunk = batch.pack_chunk(&[payload]);
        assert_eq!(batch.chunk_size(), chunk.len());
    }
}

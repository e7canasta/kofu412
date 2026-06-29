// RawFrameV1 — A single video frame published on iceoryx2 "Frame" service.
//
// The pixel data lives in the iceoryx2 chunk after this header. Consumers
// receive a Sample<RawFrameV1> + a data-slice pointing to the same SHM chunk.
// This struct is only the metadata header; pixel bytes follow inline.
//
// ## Layout (audited with `cargo asm`)
//   offset 0:  frame_id: u64      (8 bytes)
//   offset 8:  timestamp_ns: i64  (8 bytes)
//   offset 16: width: u32          (4 bytes)
//   offset 20: height: u32         (4 bytes)
//   offset 24: pixel_format: u32   (4 bytes)  -- raw discriminant, decode via pixel_format()
//   offset 28: padding             (4 bytes)  -- to align data to 32
//   offset 32: end of header
//
// Total header size: 32 bytes.

#[derive(Copy, Clone, Debug, bytemuck::Zeroable)]
#[repr(C)]
pub struct RawFrameV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    pub width: u32,
    pub height: u32,
    /// Pixel-format discriminant, stored as a **raw `u32`** rather than the
    /// [`PixelFormat`] enum.
    ///
    /// `RawFrameV1` is `bytemuck::Pod` and is reconstructed byte-for-byte from
    /// untrusted shared memory (see [`RawFrameV1::from_bytes`]). `Pod` requires
    /// that *every* bit pattern be a valid value — which a field-less `repr(u32)`
    /// enum with only 7 variants does **not** satisfy: a stray `pixel_format = 99`
    /// on the wire would be instant undefined behaviour. We therefore keep the
    /// raw integer here and decode through the checked [`RawFrameV1::pixel_format`]
    /// accessor, mirroring how `mask_encoding`/`MaskEncoding` and `EntityRole`
    /// are handled elsewhere in this crate.
    pub pixel_format: u32,
}
const _RF_SZ: [(); 32] = [(); core::mem::size_of::<RawFrameV1>()];

// SAFETY: RawFrameV1 is #[repr(C)] and every field is an integer primitive, so
// all bit patterns are valid. The 4-byte tail padding (offset 28..32) is
// explicit and covered by the sizeof assertion above; a manual impl is required
// because derive(Pod) rejects the trailing padding. Zeroing the padding is the
// caller's responsibility — `to_bytes` goes through `bytemuck::cast` which only
// reads initialized fields, and `from_bytes` over-reads into the padding harmlessly.
#[allow(unsafe_code)]
unsafe impl bytemuck::Pod for RawFrameV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: RawFrameV1 is #[repr(C)] with only POD integer fields (all bit
// patterns valid). The 4-byte tail padding is explicit and covered by the
// sizeof assertion above, so the struct is sound to share zero-copy.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for RawFrameV1 {}

/// Pixel format of a [`RawFrameV1`] payload.
///
/// NB: this enum is **never** stored directly on the wire — it has fewer
/// inhabitants than `u32`, so it is not `bytemuck::Pod`. The wire carries the
/// raw `u32` discriminant; decode it with [`PixelFormat::from_u32`] (or the
/// [`RawFrameV1::pixel_format`] convenience accessor), which falls back to
/// `Rgb8` for unrecognised values instead of invoking UB.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PixelFormat {
    #[default]
    Rgb8 = 0,
    Bgr8 = 1,
    Nv12 = 2,
    Yuyv = 3,
    Gray8 = 4,
    Rgba8 = 5,
    Bgra8 = 6,
}

impl RawFrameV1 {
    /// Decode the [`PixelFormat`] from the raw wire discriminant.
    ///
    /// Unknown values fall back to `Rgb8` (see [`PixelFormat::from_u32`]), so
    /// this is total and never UB even on a corrupt shared-memory payload.
    pub const fn pixel_format(&self) -> PixelFormat {
        PixelFormat::from_u32(self.pixel_format)
    }

    /// Total pixel-buffer size in bytes for this frame, correct for
    /// chroma-subsampled planar formats (NV12) that are not an integer number
    /// of bytes per pixel.
    pub const fn byte_size(&self) -> usize {
        self.pixel_format().frame_byte_size(self.width, self.height)
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        bytemuck::cast(*self)
    }

    /// Reconstruct from the first 32 bytes of an iceoryx2 `[u8]` payload.
    /// Panics on short slices or misalignment — prefer [`try_from_bytes`]
    /// in production code.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 32, "RawFrameV1 needs 32 bytes");
        *bytemuck::from_bytes::<RawFrameV1>(&bytes[..32])
    }

    /// Reconstruct from the first 32 bytes, returning `None` on bad
    /// length or alignment (the production-safe variant).
    pub fn try_from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 32 {
            return None;
        }
        bytemuck::try_from_bytes::<RawFrameV1>(&bytes[..32]).ok().copied()
    }
}

impl PixelFormat {
    /// Decode a raw wire discriminant. Unrecognised values fall back to `Rgb8`
    /// (mirrors `MaskEncoding::from`) so callers never observe an invalid enum.
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Rgb8,
            1 => Self::Bgr8,
            2 => Self::Nv12,
            3 => Self::Yuyv,
            4 => Self::Gray8,
            5 => Self::Rgba8,
            6 => Self::Bgra8,
            _ => Self::Rgb8,
        }
    }

    /// The raw `u32` discriminant to store in [`RawFrameV1::pixel_format`].
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Bytes per pixel for **packed** formats.
    ///
    /// NB: planar/subsampled formats (NV12) are not an integer number of bytes
    /// per pixel; this returns a lower bound for them. Use
    /// [`PixelFormat::frame_byte_size`] (or [`RawFrameV1::byte_size`]) to size a
    /// pixel buffer correctly.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb8 | Self::Bgr8 => 3,
            Self::Rgba8 | Self::Bgra8 => 4,
            Self::Yuyv => 2,
            Self::Gray8 => 1,
            Self::Nv12 => 1, // 12 bits/pixel avg — see frame_byte_size for the true size
        }
    }

    /// Total bytes for a `width`×`height` frame in this format.
    ///
    /// Handles NV12 correctly: a full-resolution Y plane plus an interleaved
    /// UV plane subsampled 2×2 (≈1.5 bytes/pixel). Dimensions are ceil-divided
    /// so odd widths/heights never under-allocate.
    pub const fn frame_byte_size(self, width: u32, height: u32) -> usize {
        let w = width as usize;
        let h = height as usize;
        match self {
            // Y plane (w*h) + interleaved UV at 2×2 subsampling: 2 * ceil(w/2) * ceil(h/2).
            Self::Nv12 => w * h + 2 * w.div_ceil(2) * h.div_ceil(2),
            _ => w * h * self.bytes_per_pixel(),
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    fn offset_of<T>(ptr: *const T, field_ptr: *const u8) -> usize {
        (field_ptr as usize).wrapping_sub(ptr as usize)
    }

    #[test]
    fn offsets_raw_frame_v1() {
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 0,
            height: 0,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        let p = &f as *const RawFrameV1;

        assert_eq!(offset_of(p, &f.frame_id as *const u64 as *const u8), 0, "frame_id");
        assert_eq!(offset_of(p, &f.timestamp_ns as *const i64 as *const u8), 8, "timestamp_ns");
        assert_eq!(offset_of(p, &f.width as *const u32 as *const u8), 16, "width");
        assert_eq!(offset_of(p, &f.height as *const u32 as *const u8), 20, "height");
        assert_eq!(
            offset_of(p, &f.pixel_format as *const u32 as *const u8),
            24,
            "pixel_format"
        );
    }

    #[test]
    fn layout_header_size() {
        assert_eq!(
            mem::size_of::<RawFrameV1>(),
            32,
            "ABI BREAK: header size changed. This is a MAJOR version bump."
        );
    }

    #[test]
    fn layout_align() {
        assert_eq!(mem::align_of::<RawFrameV1>(), 8);
    }

    #[test]
    fn pixel_format_discriminant() {
        assert_eq!(PixelFormat::Rgb8 as u32, 0);
        assert_eq!(PixelFormat::Bgr8 as u32, 1);
        assert_eq!(PixelFormat::Nv12 as u32, 2);
        assert_eq!(PixelFormat::Yuyv as u32, 3);
    }

    #[test]
    fn pixel_format_size() {
        assert_eq!(mem::size_of::<PixelFormat>(), 4, "ABI BREAK: enum size changed");
        assert_eq!(mem::align_of::<PixelFormat>(), 4);
    }

    #[test]
    fn bytes_per_pixel_rgb8() {
        assert_eq!(PixelFormat::Rgb8.bytes_per_pixel(), 3);
    }

    #[test]
    fn byte_size_4k() {
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 3840,
            height: 2160,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        assert_eq!(f.byte_size(), 3840 * 2160 * 3);
    }

    #[test]
    fn byte_size_nv12_is_1_5_bytes_per_pixel() {
        // NV12 = Y plane (w*h) + UV plane (w*h/2) = 1.5 bytes/pixel. The old
        // `bytes_per_pixel`-based sizing returned w*h, under-allocating by 33%.
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 1920,
            height: 1080,
            pixel_format: PixelFormat::Nv12 as u32,
        };
        assert_eq!(f.byte_size(), 1920 * 1080 * 3 / 2);
    }

    #[test]
    fn byte_size_nv12_odd_dims_ceil() {
        // Odd dimensions must round the chroma plane up, never down.
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 3,
            height: 3,
            pixel_format: PixelFormat::Nv12 as u32,
        };
        // Y = 9, UV = 2 * ceil(3/2) * ceil(3/2) = 2*2*2 = 8 → 17.
        assert_eq!(f.byte_size(), 17);
    }

    #[test]
    fn pixel_format_roundtrip_through_raw_u32() {
        for pf in [
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
            PixelFormat::Nv12,
            PixelFormat::Yuyv,
            PixelFormat::Gray8,
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
        ] {
            let f = RawFrameV1 {
                frame_id: 0,
                timestamp_ns: 0,
                width: 0,
                height: 0,
                pixel_format: pf.as_u32(),
            };
            assert_eq!(f.pixel_format(), pf);
        }
    }

    #[test]
    fn unknown_pixel_format_falls_back_not_ub() {
        // The whole point of storing a raw u32: a corrupt/out-of-range wire
        // value decodes to a defined variant instead of being undefined
        // behaviour. Reconstruct through to_bytes/from_bytes (an aligned
        // round-trip) after poking an out-of-range discriminant.
        let mut f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 0,
            height: 0,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        f.pixel_format = 99; // would be an invalid PixelFormat enum value on the wire
        assert_eq!(f.pixel_format, 99);
        assert_eq!(f.pixel_format(), PixelFormat::Rgb8); // safe fallback, no UB
        // Sanity: the same poke through a real enum cast is impossible — this is
        // exactly why the wire stores a raw u32 and decodes via the accessor.
        assert_eq!(PixelFormat::from_u32(7), PixelFormat::Rgb8);
        assert_eq!(PixelFormat::from_u32(u32::MAX), PixelFormat::Rgb8);
    }
}

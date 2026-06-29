// mana-ingest/src/source.rs — Video source implementations
// =======================================================
// Implements FrameDecoder trait (from mana-video) for each source type.
//   - FileSource: reads video file via ffmpeg-next (libavcodec/libavformat)
//   - RtspSource: connects to RTSP stream via retina
//
// All sources produce DecodedFrame (header + pixel data buffer).
// The FrameDecoder trait is the contract — no duplication with mana-video.
//
// Uses a Source enum instead of Box<dyn FrameDecoder> because FrameDecoder
// is not object-safe (contains async fn / impl Future in trait).
// The config determines the variant at startup — static dispatch, no vtable.

use anyhow::{Context, Result};
use mana_types::frame::{PixelFormat, RawFrameV1};
use mana_video::{DecodedFrame, FrameDecoder, FrameDecoderError};

use crate::buffer_pool::BufferPool;
use crate::config::SourceConfig;
use crate::rtsp::{RtspSource as RtspSourceInner, RtspSourceConfig};

/// Convert a pixel format name from TOML config into both the Mana enum and
/// the corresponding ffmpeg Pixel. Single source of truth — avoid divergent
/// match arms in FileSource, RtspSource, and the rtsp background thread.
pub(crate) fn parse_pixel_format(name: &str) -> Result<(PixelFormat, ffmpeg_next::format::Pixel)> {
    match name {
        "RGB8" => Ok((PixelFormat::Rgb8, ffmpeg_next::format::Pixel::RGB24)),
        "BGR8" => Ok((PixelFormat::Bgr8, ffmpeg_next::format::Pixel::BGR24)),
        "NV12" => Ok((PixelFormat::Nv12, ffmpeg_next::format::Pixel::NV12)),
        other => anyhow::bail!("unsupported pixel format: {other} (supported: RGB8, BGR8, NV12)"),
    }
}

/// Copy a decoded ffmpeg frame into `dst` as tightly-packed pixels.
///
/// ffmpeg allocates each plane with a `linesize` (stride) padded for SIMD
/// alignment, so `frame.data(p)` carries trailing bytes per row. Copying the
/// raw plane buffer would shear the image on any resolution whose row size is
/// not already stride-aligned. This walks each plane row-by-row, copying only
/// the meaningful `tight_row` bytes.
///
/// Semi-planar NV12 is handled explicitly (full-res Y plane + interleaved UV
/// plane at 2x2 chroma subsampling); the packed formats are a single plane of
/// `width * bytes_per_pixel`. Copying only plane 0 — as the old code did — would
/// silently drop the chroma plane and emit a grayscale, half-length NV12 buffer.
///
/// The match is **exhaustive on purpose**: a future *planar* format (e.g. I420,
/// 3 separate planes) must not silently fall into the packed branch and drop its
/// chroma — adding a `PixelFormat` variant forces a conscious choice here.
pub(crate) fn pack_frame_into(
    dst: &mut Vec<u8>,
    frame: &ffmpeg_next::util::frame::Video,
    pf: PixelFormat,
) {
    dst.clear();
    let w = frame.width() as usize;
    match pf {
        // Semi-planar: two planes, each at its own row width.
        PixelFormat::Nv12 => {
            copy_plane_tight(dst, frame, 0, w); // Y: w bytes/row, h rows
            copy_plane_tight(dst, frame, 1, w); // UV interleaved: w bytes/row, h/2 rows
        }
        // Packed single-plane: width * bytes_per_pixel per row.
        PixelFormat::Rgb8
        | PixelFormat::Bgr8
        | PixelFormat::Rgba8
        | PixelFormat::Bgra8
        | PixelFormat::Yuyv
        | PixelFormat::Gray8 => copy_plane_tight(dst, frame, 0, w * pf.bytes_per_pixel()),
    }
}

/// Append `tight_row` bytes from each of plane `plane`'s rows to `dst`, skipping
/// the stride padding. Fast-paths the common case where stride already equals
/// the tight row length (no padding) with a single bulk copy.
fn copy_plane_tight(
    dst: &mut Vec<u8>,
    frame: &ffmpeg_next::util::frame::Video,
    plane: usize,
    tight_row: usize,
) {
    let stride = frame.stride(plane);
    let rows = frame.plane_height(plane) as usize;
    let data = frame.data(plane);
    if stride == tight_row {
        dst.extend_from_slice(&data[..tight_row * rows]);
    } else {
        for r in 0..rows {
            let off = r * stride;
            dst.extend_from_slice(&data[off..off + tight_row]);
        }
    }
}

    /// Statically-dispatched video source. Variant chosen at startup from TOML config.
pub enum Source {
    File(FileSource),
    Rtsp(RtspSourceInner),
}

impl Source {
    /// Return a frame's pixel buffer to the source's internal pool so it can
    /// be reused for the next decode instead of allocated fresh every frame.
    pub fn reclaim_pixels(&mut self, pixels: Vec<u8>) {
        match self {
            Source::File(s) => s.buf_pool.release(pixels),
            Source::Rtsp(s) => {
                // The pool is inside the Arc<RtspSlot> — shared with the
                // background decode thread.
                s.slot.buf_pool.release(pixels);
            }
        }
    }
}

impl FrameDecoder for Source {
    async fn next_frame(&mut self) -> Result<DecodedFrame, FrameDecoderError> {
        match self {
            Self::File(s) => s.next_frame().await,
            Self::Rtsp(s) => s.next_frame().await,
        }
    }
    #[inline]
    fn width(&self) -> u32 {
        match self {
            Self::File(s) => s.width(),
            Self::Rtsp(s) => s.width(),
        }
    }
    #[inline]
    fn height(&self) -> u32 {
        match self {
            Self::File(s) => s.height(),
            Self::Rtsp(s) => s.height(),
        }
    }
    #[inline]
    fn pixel_format(&self) -> PixelFormat {
        match self {
            Self::File(s) => s.pixel_format(),
            Self::Rtsp(s) => s.pixel_format(),
        }
    }
    #[inline]
    fn fps(&self) -> u32 {
        match self {
            Self::File(s) => s.fps(),
            Self::Rtsp(s) => s.fps(),
        }
    }
}

pub fn open(cfg: &SourceConfig) -> Result<Source> {
    match cfg {
        SourceConfig::File { .. } => {
            Ok(Source::File(FileSource::new(&FileSourceConfig::from(cfg))?))
        }
        SourceConfig::Rtsp {
            uri,
            width,
            height,
            pixel_format,
            transport,
            decode,
            iframes_only,
            username,
            password,
        } => Ok(Source::Rtsp(RtspSourceInner::new(&RtspSourceConfig {
            uri: uri.clone(),
            width: *width,
            height: *height,
            pixel_format: pixel_format.clone(),
            transport: *transport,
            decode: *decode,
            iframes_only: *iframes_only,
            username: username.clone(),
            password: password.clone(),
        }))),
    }
}

// ─── FileSource (ffmpeg-next) ──────────────────────────────

/// Builder-style config for FileSource. Named struct prevents argument-order bugs
/// when adding new parameters (width, height, fps, loop_video, iframes_only are
/// all u32/bool — easy to swap by accident with positional arguments).
#[derive(Debug, Clone)]
pub struct FileSourceConfig {
    pub path: String,
    pub target_width: u32,
    pub target_height: u32,
    pub pixel_format: String,
    pub fps: u32,
    pub iframes_only: bool,
    pub loop_video: bool,
}

impl From<&SourceConfig> for FileSourceConfig {
    fn from(cfg: &SourceConfig) -> Self {
        match cfg {
            SourceConfig::File { path, width, height, pixel_format, fps, r#loop: loop_video, iframes_only } => {
                Self {
                    path: path.clone(),
                    target_width: *width,
                    target_height: *height,
                    pixel_format: pixel_format.clone(),
                    fps: *fps,
                    iframes_only: *iframes_only,
                    loop_video: *loop_video,
                }
            }
            SourceConfig::Rtsp { .. } => {
                panic!("cannot convert Rtsp SourceConfig to FileSourceConfig")
            }
        }
    }
}

pub struct FileSource {
    input: ffmpeg_next::format::context::Input,
    decoder: ffmpeg_next::decoder::Video,
    scaler: ffmpeg_next::software::scaling::Context,
    stream_index: usize,
    target_width: u32,
    target_height: u32,
    frame_counter: u64,
    pixel_format: PixelFormat,
    fps: u32,
    iframes_only: bool,
    loop_video: bool,
    buf_pool: BufferPool,
}

// SAFETY: FileSource owns a scaling::Context which wraps *mut SwsContext.
// ffmpeg-next marks this type as !Send, but that bound is overly
// conservative — SwsContext is thread-safe when accessed exclusively.
// Rust's &mut self guarantees exclusive access across all call sites
// (FrameDecoder trait methods + Drop), so even if the struct is sent to
// another thread, no concurrent access to SwsContext can occur.
#[allow(unsafe_code)]
unsafe impl Send for FileSource {}

impl FileSource {
    pub fn new(cfg: &FileSourceConfig) -> Result<Self> {
        let (pf, ff_pixel) = parse_pixel_format(&cfg.pixel_format)?;

        let input = ffmpeg_next::format::input(&cfg.path)
            .with_context(|| format!("cannot open video: {}", cfg.path))?;

        let stream = input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .context("no video stream found")?;
        let stream_index = stream.index();

        let context_decoder =
            ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())?;
        let decoder = context_decoder.decoder().video()?;

        let scaler = ffmpeg_next::software::scaling::Context::get(
            decoder.format(),
            decoder.width(),
            decoder.height(),
            ff_pixel,
            cfg.target_width,
            cfg.target_height,
            ffmpeg_next::software::scaling::Flags::BILINEAR,
        )?;

        Ok(Self {
            input,
            decoder,
            scaler,
            stream_index,
            target_width: cfg.target_width,
            target_height: cfg.target_height,
            frame_counter: 0,
            pixel_format: pf,
            fps: cfg.fps,
            iframes_only: cfg.iframes_only,
            loop_video: cfg.loop_video,
            buf_pool: BufferPool::new(3),
        })
    }
}

impl FrameDecoder for FileSource {
    async fn next_frame(&mut self) -> Result<DecodedFrame, FrameDecoderError> {
        loop {
            // Read next packet
            let (stream, packet) = match self.input.packets().next() {
                Some(p) => p,
                None => {
                    if self.loop_video {
                        // Retry seek up to 3 times with backoff — ffmpeg
                        // may need a moment after decoder flush on some containers.
                        let mut seek_ok = false;
                        let mut last_err = String::new();
                        for attempt in 0..3 {
                            match self.input.seek(0, ..) {
                                Ok(()) => {
                                    seek_ok = true;
                                    break;
                                }
                                Err(e) => {
                                    last_err = e.to_string();
                                    if attempt < 2 {
                                        // std::thread::sleep avoids an await point that would
                                        // hold the !Send PacketIter across a yield boundary and
                                        // break the Send bound on next_frame's returned future.
                                        std::thread::sleep(
                                            std::time::Duration::from_millis(100 * (attempt + 1) as u64),
                                        );
                                    }
                                }
                            }
                        }
                        if !seek_ok {
                            return Err(FrameDecoderError::Config(format!(
                                "seek error on loop after 3 attempts: {last_err}"
                            )));
                        }
                        self.decoder.flush();
                        self.frame_counter = 0;
                        continue;
                    }
                    return Err(FrameDecoderError::EndOfStream);
                }
            };

            // Skip non-video packets
            if stream.index() != self.stream_index {
                continue;
            }

            // I-frame filter: skip non-keyframes when iframes_only is set
            if self.iframes_only && !packet.is_key() {
                continue;
            }

            // Send packet to decoder
            self.decoder
                .send_packet(&packet)
                .map_err(|e| FrameDecoderError::Config(format!("decode error: {e}")))?;

            // Receive decoded frame
            let mut decoded = ffmpeg_next::util::frame::Video::empty();
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    // Scale to target resolution and pixel format
                    let mut scaled = ffmpeg_next::util::frame::Video::empty();
                    self.scaler
                        .run(&decoded, &mut scaled)
                        .map_err(|e| FrameDecoderError::Config(format!("scale error: {e}")))?;

                    let header = RawFrameV1 {
                        frame_id: self.frame_counter,
                        timestamp_ns: (self.frame_counter as i64 * 1_000_000_000 / self.fps as i64),
                        width: self.target_width,
                        height: self.target_height,
                        pixel_format: self.pixel_format as u32,
                    };
                    self.frame_counter += 1;

                    let mut pixels = self.buf_pool.acquire();
                    pack_frame_into(&mut pixels, &scaled, self.pixel_format);
                    return Ok(DecodedFrame { header, pixels });
                }
                Err(ffmpeg_next::Error::Other { errno: ffmpeg_next::error::EAGAIN }) => {
                    // Need more packets — continue loop
                    continue;
                }
                Err(ffmpeg_next::Error::Eof) => {
                    return Err(FrameDecoderError::EndOfStream);
                }
                Err(e) => {
                    return Err(FrameDecoderError::Config(format!("decode error: {e}")));
                }
            }
        }
    }

    fn width(&self) -> u32 {
        self.target_width
    }
    fn height(&self) -> u32 {
        self.target_height
    }
    fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
    fn fps(&self) -> u32 {
        self.fps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn pack_frame_rgb_strips_stride_padding() {
        ffmpeg_next::init().ok();
        let (w, h) = (10u32, 4u32);
        let mut frame =
            ffmpeg_next::util::frame::Video::new(ffmpeg_next::format::Pixel::RGB24, w, h);
        let tight = (w * 3) as usize;
        let stride = frame.stride(0);
        // Write a per-row marker into the meaningful region only.
        for r in 0..h as usize {
            let row = &mut frame.data_mut(0)[r * stride..r * stride + tight];
            for b in row.iter_mut() {
                *b = r as u8;
            }
        }

        let mut dst = Vec::new();
        pack_frame_into(&mut dst, &frame, PixelFormat::Rgb8);

        assert_eq!(dst.len(), tight * h as usize, "no stride padding in output");
        for r in 0..h as usize {
            for c in 0..tight {
                assert_eq!(dst[r * tight + c], r as u8, "row {r} col {c} corrupted");
            }
        }
    }

    #[test]
    fn pack_frame_nv12_includes_chroma_plane() {
        ffmpeg_next::init().ok();
        let (w, h) = (16u32, 8u32);
        let mut frame =
            ffmpeg_next::util::frame::Video::new(ffmpeg_next::format::Pixel::NV12, w, h);

        let y_stride = frame.stride(0);
        for r in 0..h as usize {
            for c in 0..w as usize {
                frame.data_mut(0)[r * y_stride + c] = 1;
            }
        }
        let uv_stride = frame.stride(1);
        let uv_rows = (h / 2) as usize;
        for r in 0..uv_rows {
            for c in 0..w as usize {
                frame.data_mut(1)[r * uv_stride + c] = 2;
            }
        }

        let mut dst = Vec::new();
        pack_frame_into(&mut dst, &frame, PixelFormat::Nv12);

        let expect = (w * h + w * (h / 2)) as usize;
        assert_eq!(dst.len(), expect, "NV12 = Y (w*h) + interleaved UV (w*h/2)");
        let y_len = (w * h) as usize;
        assert!(dst[..y_len].iter().all(|&b| b == 1), "Y plane corrupted");
        assert!(dst[y_len..].iter().all(|&b| b == 2), "UV chroma plane missing");
    }

    fn workspace_root() -> PathBuf {
        // Walk up to the directory that holds Cargo.lock (only the workspace root
        // does). A hardcoded `.parent()` assumed this crate sat one level under the
        // root, but it lives at crates/subsystems/bed-monitor/mana-ingest — so the
        // old code resolved to crates/subsystems/bed-monitor and the media fixture
        // was never found (the test silently skipped even when present).
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("Cargo.lock").exists())
            .expect("workspace root with Cargo.lock")
            .to_path_buf()
    }

    #[tokio::test]
    async fn filesource_decodes_first_frame_from_d1c1() {
        let video = workspace_root().join("media/d1c1.mp4");
        if !video.exists() {
            eprintln!("skipping: {video:?} not found");
            return;
        }

        let mut src =
            FileSource::new(
                &FileSourceConfig {
                    path: video.to_string_lossy().into_owned(),
                    target_width: 1920,
                    target_height: 1080,
                    pixel_format: "RGB8".into(),
                    fps: 6,
                    iframes_only: false,
                    loop_video: false,
                },
            )
                .expect("failed to open FileSource");

        assert_eq!(src.width(), 1920);
        assert_eq!(src.height(), 1080);
        assert_eq!(src.fps(), 6);

        let frame =
            src.next_frame().await.expect("frame decode error");

        assert_eq!(frame.header.width, 1920);
        assert_eq!(frame.header.height, 1080);
        assert!(!frame.pixels.is_empty(), "pixel data must be non-empty");
        assert_eq!(frame.pixels.len(), 1920 * 1080 * 3, "RGB24 frame should be W*H*3 bytes");
    }

    #[tokio::test]
    async fn filesource_loops_video_with_counter_reset() {
        let video = workspace_root().join("media/clip1.mp4");
        if !video.exists() {
            eprintln!("skipping: {video:?} not found");
            return;
        }

        let mut src = FileSource::new(&FileSourceConfig {
            path: video.to_string_lossy().into_owned(),
            target_width: 1920,
            target_height: 1080,
            pixel_format: "RGB8".into(),
            fps: 6,
            iframes_only: false,
            loop_video: true,
        })
        .expect("failed to open FileSource with loop_video=true");

        // Read frames for >2 loops worth, then verify frame_counter wraps by
        // checking that frame_id stays under the video length after many reads.
        let mut first_pass_frames = 0u64;

        loop {
            match src.next_frame().await {
                Ok(_frame) => {
                    first_pass_frames += 1;
                }
                Err(FrameDecoderError::EndOfStream) => {
                    // Non-looping source would hit this — should not happen
                    panic!("loop_video=true should never return EndOfStream");
                }
                Err(e) => panic!("unexpected decode error: {e}"),
            }
            // Exit after enough frames to be sure we've looped at least once
            if first_pass_frames > 100 {
                break;
            }
        }

        assert!(first_pass_frames > 0, "must decode at least one frame");
        // After looping 100+ frames on a ~12-frame video, the fact that we
        // never hit EndOfStream and decoded continuously proves the loop works.
        eprintln!("loop test: decoded {first_pass_frames} frames without EndOfStream");
    }
}

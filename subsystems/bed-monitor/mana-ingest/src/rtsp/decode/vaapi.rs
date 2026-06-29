// mana-ingest/src/rtsp/decode/vaapi.rs — VA-API hardware H.264 decoder
// =======================================================================
// Offloads H.264 decode to an Intel iGPU via libavcodec's VA-API backend.
// Decoded frames land in GPU memory and are transferred to CPU memory with
// `av_hwframe_transfer_data` before scaling. Requires the `vaapi` feature plus
// libva + intel-media-driver at runtime.
use anyhow::Context;
use ffmpeg_next::util::frame::Video;

use super::H264Decoder;

pub(crate) struct VaapiDecoder {
    decoder: ffmpeg_next::decoder::Video,
    #[allow(dead_code)] // Kept alive for Drop — cleans up VA-API AVBufferRef.
    device: VaapiDevice,
}

impl VaapiDecoder {
    #[allow(unsafe_code)]
    pub(crate) fn new() -> anyhow::Result<Self> {
        let device = VaapiDevice::create()?;
        let codec = ffmpeg_next::codec::decoder::find(ffmpeg_next::codec::Id::H264)
            .context("H.264 codec not found")?;
        let mut ctx = ffmpeg_next::codec::context::Context::new();
        // SAFETY: `ctx.as_mut_ptr()` returns a valid, non-null, properly aligned
        // pointer to an AVCodecContext. `device.as_ptr()` returns a valid AVBufferRef*
        // owned by `device` which outlives the decoder session. The `hw_device_ctx`
        // field is designed to hold this pointer — libavcodec uses it to offload
        // decoding to VA-API hardware.
        unsafe {
            (*ctx.as_mut_ptr()).hw_device_ctx = device.as_ptr();
        }
        let decoder = ctx
            .decoder()
            .open_as(codec)
            .context("open VA-API H.264 decoder")?
            .video()
            .context("not a video decoder")?;
        Ok(Self { decoder, device })
    }
}

impl H264Decoder for VaapiDecoder {
    #[allow(unsafe_code)]
    fn decode(
        &mut self,
        data: &[u8],
        on_frame: &mut dyn FnMut(&Video) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let pkt = ffmpeg_next::codec::packet::Packet::copy(data);
        self.decoder.send_packet(&pkt).context("send_packet")?;
        let mut gpu_frame = Video::empty();
        let mut sw_frame = Video::empty();
        loop {
            match self.decoder.receive_frame(&mut gpu_frame) {
                Ok(()) => {
                    // SAFETY: both `sw_frame` and `gpu_frame` are valid AVFrame
                    // objects. `sw_frame` is empty (newly allocated destination).
                    // `gpu_frame` was populated by `decoder.receive_frame()` and
                    // holds GPU-decoded pixel data. `av_hwframe_transfer_data`
                    // copies from GPU to CPU memory — it does not mutate either
                    // frame's ownership. The return code is checked immediately
                    // below; a negative value indicates the GPU→CPU transfer
                    // failed (e.g. unsupported pixel format).
                    let ret = unsafe {
                        ffmpeg_next::ffi::av_hwframe_transfer_data(
                            sw_frame.as_mut_ptr(),
                            gpu_frame.as_ptr(),
                            0,
                        )
                    };
                    if ret < 0 {
                        return Err(anyhow::anyhow!("av_hwframe_transfer_data failed: {ret}"));
                    }
                    on_frame(&sw_frame)?;
                    gpu_frame = Video::empty();
                }
                Err(ffmpeg_next::Error::Other { errno }) if errno == ffmpeg_next::error::EAGAIN => {
                    break;
                }
                Err(e) => return Err(anyhow::anyhow!("decode: {e}")),
            }
        }
        Ok(())
    }
}

// ── VA-API device ────────────────────────────────────────────

struct VaapiDevice {
    ptr: *mut ffmpeg_next::ffi::AVBufferRef,
}

impl VaapiDevice {
    #[allow(unsafe_code)]
    fn create() -> anyhow::Result<Self> {
        let mut ptr: *mut ffmpeg_next::ffi::AVBufferRef = std::ptr::null_mut();
        // SAFETY: `ptr` is initialized to `null_mut()` and written by FFmpeg on
        // success. The device type is VA-API (AV_HWDEVICE_TYPE_VAAPI); the null
        // device string means "use the default device" (typically /dev/dri/renderD128).
        // Null opts means default initialization. Return code < 0 means no VA-API
        // hardware — we bail with a clear error message.
        let ret = unsafe {
            ffmpeg_next::ffi::av_hwdevice_ctx_create(
                &mut ptr,
                ffmpeg_next::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };
        if ret < 0 {
            anyhow::bail!(
                "VA-API hardware device not available (ret={ret}); \
                 is libva + intel-media-driver installed?"
            );
        }
        Ok(Self { ptr })
    }

    fn as_ptr(&self) -> *mut ffmpeg_next::ffi::AVBufferRef {
        self.ptr
    }
}

#[allow(unsafe_code)]
impl Drop for VaapiDevice {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `av_hwdevice_ctx_create` and has not
        // been freed. `av_buffer_unref` decrements the reference count and frees
        // the underlying buffer if it reaches zero. This function is safe to call
        // on NULL pointers (no-op). Drop is called at most once per instance.
        unsafe { ffmpeg_next::ffi::av_buffer_unref(&mut self.ptr) };
    }
}

#[allow(unsafe_code)]
// SAFETY: `VaapiDevice` wraps `*mut AVBufferRef`, which is a reference-counted
// FFmpeg hardware device context. The pointer is owned exclusively by this struct
// — it is created in `create()` and destroyed in `Drop`. All operations on the
// device are guarded by `&mut self` (single-writer, no concurrent access).
// `AVBufferRef` is internally thread-safe per FFmpeg documentation: the reference
// count is atomic, and hardware contexts are designed to be passed between
// threads. Sending the device to a decode thread is the intended use pattern.
unsafe impl Send for VaapiDevice {}

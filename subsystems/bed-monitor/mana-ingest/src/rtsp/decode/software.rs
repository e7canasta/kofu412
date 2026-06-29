// mana-ingest/src/rtsp/decode/software.rs — Software H.264 decoder
// =======================================================================
use anyhow::Context;
use ffmpeg_next::util::frame::Video;

use super::H264Decoder;

pub(crate) struct SoftwareDecoder {
    decoder: ffmpeg_next::decoder::Video,
}

impl SoftwareDecoder {
    pub(crate) fn new() -> anyhow::Result<Self> {
        let codec = ffmpeg_next::codec::decoder::find(ffmpeg_next::codec::Id::H264)
            .context("H.264 codec not found")?;
        let ctx = ffmpeg_next::codec::context::Context::new();
        let decoder = ctx
            .decoder()
            .open_as(codec)
            .context("open H.264 decoder")?
            .video()
            .context("not a video decoder")?;
        Ok(Self { decoder })
    }
}

impl H264Decoder for SoftwareDecoder {
    fn decode(
        &mut self,
        data: &[u8],
        on_frame: &mut dyn FnMut(&Video) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let pkt = ffmpeg_next::codec::packet::Packet::copy(data);
        self.decoder.send_packet(&pkt).context("send_packet")?;
        let mut decoded = Video::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    on_frame(&decoded)?;
                    decoded = Video::empty();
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

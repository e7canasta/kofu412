use crate::config::BusConfig;
use anyhow::Result;
use mana_bus::{QosProfile, SlicePublisher, Topic};
use mana_types::frame::RawFrameV1;
use mana_video::DecodedFrame;

/// Worst-case frame payload byte size for a given resolution and pixel format.
/// Used to set the iceoryx2 max-slice-len at startup so the publisher never hits
/// `LoanError::ExceedsMaxSliceLen` when the TOML changes resolution.
fn frame_byte_size(width: u32, height: u32, pixel_format: &str) -> usize {
    let area = (width as usize) * (height as usize);
    match pixel_format {
        "NV12" => area + area / 2,     // Y plane + UV chroma subsampling (4:2:0)
        "YUYV" | "YVYU" => area * 2,   // 2 bytes per pixel macro-pixel
        _ => area * 3,                 // RGB8, BGR8, RGBA8, BGRA8, Gray8 — pad to 3 BPP
    }
}

pub struct FramePublisher {
    publisher: SlicePublisher,
    service_name: String,
}

impl FramePublisher {
    pub fn new(
        cfg: &BusConfig,
        qos: QosProfile,
        width: u32,
        height: u32,
        pixel_format: &str,
    ) -> Result<Self> {
        let pixel_bytes = frame_byte_size(width, height, pixel_format);
        let service_name = Topic::<RawFrameV1>::service(&cfg.service_prefix).name().to_string();
        let node = mana_bus::current_node();
        let publisher = SlicePublisher::for_type_with_qos::<RawFrameV1>(
            node,
            &service_name,
            pixel_bytes + 32, // pixels + slack beyond 32-byte header
            qos,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;

        tracing::info!(service = %service_name, pixel_bytes, "Frame publisher ready");
        Ok(Self {
            publisher,
            service_name,
        })
    }

    pub fn publish(&self, frame: &DecodedFrame) -> Result<()> {
        let header_bytes: &[u8] = bytemuck::bytes_of(&frame.header);
        let total = header_bytes.len() + frame.pixels.len();

        let mut sample = self.publisher.loan_slice(total).map_err(|e| {
            anyhow::anyhow!("frame loan: {e}")
        })?;
        let buf = sample.payload_mut();
        buf[..header_bytes.len()].copy_from_slice(header_bytes);
        buf[header_bytes.len()..].copy_from_slice(&frame.pixels);
        sample.send().map_err(|e| anyhow::anyhow!("frame send: {e}"))?;

        tracing::trace!(
            frame_id = frame.header.frame_id,
            bytes = total,
            "frame published to {}",
            self.service_name
        );

        Ok(())
    }
}

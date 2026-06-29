// RoiConfigV1 — Static region-of-interest configuration.
//
// Published once by mana-boot on "RoiConfig" service, consumed by mana-scene.
// Defines named rectangular regions of interest in normalized coordinates (0..1).
//
// This is intentionally kept simple: rects in normalized space.
// Future versions may add polygon ROIs, 3D ROIs, or dynamic zones.

pub const MAX_ROIS: usize = 16;
pub const MAX_ROI_NAME_LEN: usize = 32;

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct RoiV1 {
    /// Null-terminated name (e.g. "bed\0", "door_bathroom\0")
    pub name: [u8; MAX_ROI_NAME_LEN],
    /// Top-left x (normalized 0..1)
    pub x: f32,
    /// Top-left y (normalized 0..1)
    pub y: f32,
    /// Width (normalized 0..1)
    pub w: f32,
    /// Height (normalized 0..1)
    pub h: f32,
    #[doc(hidden)]
    pub _reserved: [u8; 4],
}
const _ROI_SZ: [(); 52] = [(); core::mem::size_of::<RoiV1>()];

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct RoiConfigV1 {
    pub sequence: u64,
    pub frame_width: u32,
    pub frame_height: u32,
    pub count: u32,
    #[doc(hidden)]
    pub _pad: u32,
    pub rois: [RoiV1; MAX_ROIS],
}
const _ROIC_SZ: [(); 856] = [(); core::mem::size_of::<RoiConfigV1>()];


impl RoiConfigV1 {
    pub fn valid(&self) -> &[RoiV1] {
        let count = self.count.min(MAX_ROIS as u32) as usize;
        &self.rois[..count]
    }
}

impl RoiV1 {
    pub fn name_str(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(MAX_ROI_NAME_LEN);
        core::str::from_utf8(&self.name[..end]).unwrap_or("")
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    #[test]
    fn layout_roi_v1() {
        assert_eq!(
            mem::size_of::<RoiV1>(),
            MAX_ROI_NAME_LEN + 16 + 4,
            "ABI BREAK: RoiV1 size changed"
        );
    }

    #[test]
    fn name_str_works() {
        let mut roi = RoiV1 {
            name: [0u8; MAX_ROI_NAME_LEN],
            x: 0.1,
            y: 0.2,
            w: 0.5,
            h: 0.6,
            _reserved: [0; 4],
        };
        roi.name[..3].copy_from_slice(b"bed");
        assert_eq!(roi.name_str(), "bed");
    }
}

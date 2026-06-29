// mana-yolo26/src/segment.rs — End-to-End YOLO segmentation decode.
// ===================================================================
// Output 0: [1, max_det, 6 + nm]  (nm = 32 mask coefficients)
// Output 1: [1, nm, mh, mw]       (prototype masks, raw logits)
// NMS already baked in. Same proto processing as classic segment.

use mana_runtime::RoiGeom;
use mana_types::frame::RawFrameV1;
use mana_types::segmentation::{SegmentV1, SegmentationBatchV1, MASK_ENCODING_COMPACT_MASK,
    MASK_ENCODING_RLE, MAX_SEGMENTS};
use ndarray::Array2;

// Re-export SegmentResult from mana-decode-common (single canonical type for all families).
pub use mana_decode_common::SegmentResult;

#[derive(Debug, Clone)]
pub struct End2EndYoloSegment {
    nm: usize,
    conf_threshold: f32,
    mask_threshold: f32,
    polygon_simplify: f64,
    proto_h: u32,
    proto_w: u32,
    payloads: Vec<Vec<u8>>,
}

impl End2EndYoloSegment {
    pub fn new(nm: usize, conf_threshold: f32) -> Self {
        Self {
            nm,
            conf_threshold,
            mask_threshold: 0.5,
            polygon_simplify: 0.75,
            proto_h: 160,
            proto_w: 160,
            payloads: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_mask_threshold(mut self, t: f32) -> Self {
        self.mask_threshold = t;
        self
    }

    #[must_use]
    pub fn with_polygon_simplify(mut self, pct: f64) -> Self {
        self.polygon_simplify = pct;
        self
    }

    /// Compute proto spatial dimensions from `output1` length.
    pub fn infer_proto_shape(&mut self, output1_len: usize) {
        let pixels = output1_len / self.nm;
        let side = (pixels as f64).sqrt() as u32;
        self.proto_h = side;
        self.proto_w = side;
    }

    pub fn proto_shape(&self) -> (u32, u32) {
        (self.proto_h, self.proto_w)
    }

    /// Full decode: boxes + masks → RLE.
    ///
    /// `output0` = detection head, flat `[1, max_det, 6 + nm]`.
    /// `output1` = proto masks, flat `[1, nm, mh, mw]`.
    /// `geom`    = ROI geometry for letterbox undo.
    pub fn decode(
        &self,
        output0: &[f32],
        output1: &[f32],
        geom: &RoiGeom,
    ) -> Vec<SegmentResult> {
        let feats = 6 + self.nm;
        let max_det = output0.len() / feats;
        if max_det == 0 {
            return Vec::new();
        }

        let (scale, pad_left, pad_top) = geom.letterbox_params();
        let fw = geom.frame_w;
        let fh = geom.frame_h;
        let fw_f = fw as f32;
        let fh_f = fh as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;

        // ── Pass 1: extract boxes + coefficients ────────────────────
        struct BoxAndCoeffs {
            x1: f32, y1: f32, x2: f32, y2: f32,
            confidence: f32,
            class_id: u16,
            coeffs: Vec<f32>,
        }

        let mut kept: Vec<BoxAndCoeffs> = Vec::with_capacity(max_det);

        for i in 0..max_det {
            let off = i * feats;
            let conf = output0[off + 4];
            if conf < self.conf_threshold {
                // Sorted by confidence; rest are lower.
                break;
            }

            let raw_x1 = mana_geometry::transform::unletterbox(output0[off], pad_left, scale) + ox;
            let raw_y1 = mana_geometry::transform::unletterbox(output0[off + 1], pad_top, scale) + oy;
            let raw_x2 = mana_geometry::transform::unletterbox(output0[off + 2], pad_left, scale) + ox;
            let raw_y2 = mana_geometry::transform::unletterbox(output0[off + 3], pad_top, scale) + oy;

            let x1 = raw_x1.max(0.0);
            let y1 = raw_y1.max(0.0);
            let x2 = raw_x2.min(fw_f);
            let y2 = raw_y2.min(fh_f);

            // Mask coefficients (columns 6..6+nm, raw logits)
            let coeffs: Vec<f32> = output0[off + 6..off + feats].to_vec();

            kept.push(BoxAndCoeffs {
                x1, y1, x2, y2,
                confidence: conf,
                class_id: output0[off + 5] as u16,
                coeffs,
            });

            if kept.len() >= MAX_SEGMENTS {
                break;
            }
        }

        if kept.is_empty() {
            return Vec::new();
        }

        // ── Pass 2: proto processing ────────────────────────────────
        let n = kept.len();
        let proto_pixels = (self.proto_h * self.proto_w) as usize;

        // Build coeffs matrix [n, nm]
        let coeffs_flat: Vec<f32> = kept.iter().flat_map(|k| k.coeffs.iter().copied()).collect();
        let coeffs_len = coeffs_flat.len();
        let coeffs = match Array2::from_shape_vec((n, self.nm), coeffs_flat) {
            Ok(c) => c,
            Err(e) => {
                tracing::error!(n, nm = self.nm, flat = coeffs_len, error = %e, "coeffs shape mismatch — model output unexpected");
                return Vec::new();
            }
        };

        // Build protos matrix [nm, P]
        let proto_vec = output1.to_vec();
        let proto_len = proto_vec.len();
        let protos = match Array2::from_shape_vec((self.nm, proto_pixels), proto_vec) {
            Ok(p) => p,
            Err(e) => {
                tracing::error!(nm = self.nm, proto_pixels, flat = proto_len, error = %e, "protos shape mismatch — model output unexpected");
                return Vec::new();
            }
        };

        // Matrix multiply: coeffs [n, nm] × protos [nm, P] → [n, P]
        let dot_result = coeffs.dot(&protos);

        // Sigmoid activation
        let masks_flat: Vec<f32> = dot_result
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect();

        // Proto crop region (remove letterbox padding)
        let (crop_x, crop_y, crop_w, crop_h) =
            mana_geometry::transform::proto_crop_region(geom.input_w, geom.input_h, geom.rw, geom.rh, self.proto_w, self.proto_h);

        // ── Pass 3: per-detection mask resize + RLE ─────────────────
        let mut results = Vec::with_capacity(n);
        let fw_usize = fw as usize;
        let fh_usize = fh as usize;

        for i in 0..n {
            let mask_slice = &masks_flat[i * proto_pixels..(i + 1) * proto_pixels];

            // Crop proto to remove letterbox padding
            let mut cropped = vec![0.0_f32; crop_w * crop_h];
            for cy in 0..crop_h {
                let src_y = crop_y + cy;
                if src_y < self.proto_h as usize {
                    let src_off = src_y * self.proto_w as usize + crop_x;
                    let dst_off = cy * crop_w;
                    let len = crop_w.min(self.proto_w as usize - crop_x);
                    cropped[dst_off..dst_off + len]
                        .copy_from_slice(&mask_slice[src_off..src_off + len]);
                }
            }

            // Bilinear resize to frame size
            let resized = mana_geometry::compact_mask::bilinear_resize_mask(
                &cropped, crop_w, crop_h, fw_usize, fh_usize,
            );

            // Bbox masking
            let k = &kept[i];
            let ox_p = (k.x1).clamp(0.0, fw_f) as usize;
            let oy_p = (k.y1).clamp(0.0, fh_f) as usize;
            let x2_p = (k.x2).ceil().clamp(0.0, fw_f) as usize;
            let y2_p = (k.y2).ceil().clamp(0.0, fh_f) as usize;

            let mut mask_final = resized;
            for y in 0..fh_usize {
                for x in 0..fw_usize {
                    if x < ox_p || x >= x2_p || y < oy_p || y >= y2_p {
                        mask_final[y * fw_usize + x] = 0.0;
                    }
                }
            }

            let (compact_payload, crop_w, crop_h) = mana_geometry::compact_mask::build_compact_payload(
                &mask_final, ox_p, oy_p, x2_p, y2_p, fw_usize, fh_usize, self.mask_threshold,
            )
            .map_or((None, 0, 0), |(p, w, h)| (Some(p), w, h));

            let polygons = mana_annotate::mask_to_polygons(
                &mask_final, fw_usize, fh_usize, self.mask_threshold,
                self.polygon_simplify, Some(0.0001), None,
            );

            let box_x = ((k.x1 + k.x2) / 2.0) / fw_f;
            let box_y = ((k.y1 + k.y2) / 2.0) / fh_f;
            let box_w = ((k.x2 - k.x1) / fw_f).max(0.0);
            let box_h = ((k.y2 - k.y1) / fh_f).max(0.0);

            results.push(SegmentResult {
                class_id: k.class_id,
                confidence: k.confidence,
                box_x,
                box_y,
                box_w,
                box_h,
                polygons,
                compact_mask_payload: compact_payload,
                crop_w,
                crop_h,
            });
        }

        results
    }

    pub fn decode_batch(
        &mut self,
        output0: &[f32],
        output1: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> SegmentationBatchV1 {
        let results = self.decode(output0, output1, geom);
        let count = results.len().min(MAX_SEGMENTS) as u32;
        let mut batch = SegmentationBatchV1 {
            frame_id: header.frame_id,
            timestamp_ns: header.timestamp_ns,
            schema_version: SegmentationBatchV1::CURRENT_SCHEMA_VERSION,
            frame_w: geom.frame_w,
            frame_h: geom.frame_h,
            count,
            ..Default::default()
        };
        self.payloads.clear();
        for (i, res) in results.into_iter().take(MAX_SEGMENTS).enumerate() {
            let class_id = res.class_id;
            let confidence = res.confidence;
            let cx = res.box_x;
            let cy = res.box_y;
            let w = res.box_w;
            let h = res.box_h;
            let mask_width = res.crop_w;
            let mask_height = res.crop_h;
            if let Some(payload) = res.compact_mask_payload {
                let n_bytes = payload.len() as u32;
                self.payloads.push(payload);
                batch.segments[i] = SegmentV1 {
                    class_id,
                    confidence,
                    cx,
                    cy,
                    w,
                    h,
                    mask_width,
                    mask_height,
                    mask_encoding: MASK_ENCODING_COMPACT_MASK,
                    mask_bytes: n_bytes,
                    ..Default::default()
                };
            } else {
                batch.segments[i] = SegmentV1 {
                    class_id,
                    confidence,
                    cx,
                    cy,
                    w,
                    h,
                    mask_width,
                    mask_height,
                    mask_encoding: MASK_ENCODING_RLE,
                    mask_bytes: 0,
                    ..Default::default()
                };
            }
        }
        batch
    }

    #[must_use]
    pub fn take_payloads(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.payloads)
    }
}

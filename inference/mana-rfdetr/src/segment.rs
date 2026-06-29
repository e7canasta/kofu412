// mana-rfdetr/src/segment.rs — RF-DETR instance segmentation decode.
// ===================================================================
// Inputs: boxes [1,Q,4], logits [1,Q,C], masks [1,Q,Hm,Wm].
// Global top-k → gather mask by query_idx → bilinear resize raw logits
// from model-native (mh×mw) to original frame resolution → threshold
// at 0.0 → RLE encode full-frame binary mask.
//
// Produces full-frame masks (mask_width=frame_w, mask_height=frame_h)
// matching the YOLO convention. The annotation code uses mask coords
// directly as image coords, so full-frame masks are required.

use mana_runtime::RoiGeom;
use mana_types::frame::RawFrameV1;
use mana_types::segmentation::{SegmentV1, SegmentationBatchV1, MASK_ENCODING_COMPACT_MASK,
    MASK_ENCODING_RLE, MAX_SEGMENTS};
use mana_geometry::compact_mask::SegmentResult;

use crate::common::{select_global_topk, sigmoid};

#[derive(Debug, Clone)]
pub struct RFDetrSegment {
    conf_threshold: f32,
    polygon_simplify: f64,
    mask_threshold: f32,
    imgsz: u32,
    payloads: Vec<Vec<u8>>,
}

impl RFDetrSegment {
    pub fn new(conf_threshold: f32) -> Self {
        Self { conf_threshold, polygon_simplify: 0.75, mask_threshold: 0.0, imgsz: 384, payloads: Vec::new() }
    }

    #[must_use]
    pub fn with_imgsz(mut self, imgsz: u32) -> Self {
        self.imgsz = imgsz;
        self
    }

    #[must_use]
    pub fn with_polygon_simplify(mut self, pct: f64) -> Self {
        self.polygon_simplify = pct;
        self
    }

    #[must_use]
    pub fn with_mask_threshold(mut self, t: f32) -> Self {
        self.mask_threshold = t;
        self
    }

    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    /// Decode three ONNX outputs into `SegmentResult` values.
    /// Produces full-frame binary masks (mask_width=frame_w, mask_height=frame_h).
    pub fn decode(
        &self,
        boxes: &[f32],
        logits: &[f32],
        masks: &[f32],
        geom: &RoiGeom,
    ) -> Vec<SegmentResult> {
        let per_box = 4;
        if boxes.len() < per_box || logits.len() < 2 || masks.is_empty() {
            return Vec::new();
        }
        let num_queries = boxes.len() / per_box;
        let num_output_classes = logits.len() / num_queries;
        if num_output_classes < 2 || num_queries == 0 {
            return Vec::new();
        }

        let mask_stride = masks.len() / num_queries;
        let mh = (mask_stride as f32).sqrt() as usize;
        if mh == 0 || mh * mh != mask_stride {
            return Vec::new();
        }
        let mw = mh;

        let scores = sigmoid(logits);
        let topk = select_global_topk(&scores, num_queries, num_output_classes, num_queries);
        if topk.is_empty() {
            return Vec::new();
        }

        let (scale, pad_left, pad_top) = geom.letterbox_params();
        let fw = geom.frame_w as f32;
        let fh = geom.frame_h as f32;
        let ox = geom.ox as f32;
        let oy = geom.oy as f32;
        let imgsz_f = self.imgsz as f32;

        let mut results: Vec<SegmentResult> = Vec::new();

        for (score, class_id, query_idx) in topk {
            if results.len() >= MAX_SEGMENTS {
                break;
            }
            if class_id >= num_output_classes - 1 {
                continue;
            }
            if score <= self.conf_threshold {
                continue;
            }

            let b_off = query_idx * per_box;
            let cx_n = boxes[b_off];
            let cy_n = boxes[b_off + 1];
            let w_n = boxes[b_off + 2];
            let h_n = boxes[b_off + 3];

            let cx_px = mana_geometry::transform::unletterbox(cx_n * imgsz_f, pad_left, scale) + ox;
            let cy_px = mana_geometry::transform::unletterbox(cy_n * imgsz_f, pad_top, scale) + oy;
            let bw_px = (w_n * imgsz_f) / scale;
            let bh_px = (h_n * imgsz_f) / scale;

            let box_x = (cx_px / fw).clamp(0.0, 1.0);
            let box_y = (cy_px / fh).clamp(0.0, 1.0);
            let box_w = (bw_px / fw).clamp(0.0, 1.0);
            let box_h = (bh_px / fh).clamp(0.0, 1.0);

            let mask_off = query_idx * mask_stride;
            let mask_logits = &masks[mask_off..mask_off + mask_stride];

            // 1) Bilinear resize raw logits from model-native → inference image.
            // 2) Crop content area (letterbox padding removed).
            // 3) Bilinear resize content → original ROI frame dimensions.
            let mask_full = resize_mask_to_original(
                mask_logits, mw, mh, self.imgsz, geom,
            );

            let frame_w = geom.frame_w as usize;
            let frame_h = geom.frame_h as usize;

            let x1_px = (cx_px - bw_px * 0.5).max(0.0) as usize;
            let y1_px = (cy_px - bh_px * 0.5).max(0.0) as usize;
            let x2_px = ((cx_px + bw_px * 0.5).ceil() as usize).min(frame_w);
            let y2_px = ((cy_px + bh_px * 0.5).ceil() as usize).min(frame_h);

            let (compact_payload, crop_w, crop_h) = mana_geometry::compact_mask::build_compact_payload(
                &mask_full, x1_px, y1_px, x2_px, y2_px, frame_w, frame_h, self.mask_threshold,
            )
            .map_or((None, 0, 0), |(p, w, h)| (Some(p), w, h));

            let polygons = mana_annotate::mask_to_polygons(
                &mask_full, frame_w, frame_h, self.mask_threshold,
                self.polygon_simplify, Some(0.0001), None,
            );

            results.push(SegmentResult {
                class_id: class_id as u16,
                confidence: score,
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
        boxes: &[f32],
        logits: &[f32],
        masks: &[f32],
        header: &RawFrameV1,
        geom: &RoiGeom,
    ) -> SegmentationBatchV1 {
        let segments = self.decode(boxes, logits, masks, geom);
        let count = segments.len().min(MAX_SEGMENTS) as u32;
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
        for (i, s) in segments.into_iter().enumerate() {
            if i >= MAX_SEGMENTS {
                break;
            }
            let class_id = s.class_id;
            let confidence = s.confidence;
            let cx = s.box_x;
            let cy = s.box_y;
            let w = s.box_w;
            let h = s.box_h;
            let mask_width = s.crop_w;
            let mask_height = s.crop_h;
            if let Some(payload) = s.compact_mask_payload {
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

// ── Mask resize to original frame resolution ──────────────────────

/// Resize raw logits from model-native (mw×mh) to a full-frame binary mask.
///
/// 1. Bilinear resize raw logits → binary mask at inference resolution.
/// 2. Crop content area (exclude letterbox padding).
/// 3. Bilinear resize content → ROI dimensions.
/// 4. Place on full-frame black canvas at (ox, oy).
fn resize_mask_to_original(
    logits: &[f32],
    mw: usize,
    mh: usize,
    imgsz: u32,
    geom: &RoiGeom,
) -> Vec<f32> {
    let (scale, pad_left, pad_top) = geom.letterbox_params();
    let imgsz_u = imgsz as usize;
    let content_w = ((geom.rw as f32) * scale) as usize;
    let content_h = ((geom.rh as f32) * scale) as usize;
    let pad_l = pad_left as usize;
    let pad_t = pad_top as usize;
    let rw = geom.rw as usize;
    let rh = geom.rh as usize;
    let ox = geom.ox as f32;
    let oy = geom.oy as f32;
    let frame_w = geom.frame_w as usize;
    let frame_h = geom.frame_h as usize;

    // Step 1: resize raw logits to inference resolution, threshold at 0.
    let infer_mask = resize_mask_logits(logits, mw, mh, imgsz_u, imgsz_u);

    // Step 2: crop content area (remove letterbox padding).
    let mut content = Vec::with_capacity(content_w * content_h);
    for y in pad_t..(pad_t + content_h).min(imgsz_u) {
        for x in pad_l..(pad_l + content_w).min(imgsz_u) {
            let v = if y < imgsz_u && x < imgsz_u { infer_mask[y * imgsz_u + x] } else { 0.0f32 };
            content.push(v);
        }
    }

    // Step 3: bilinear resize content to ROI dimensions.
    let roi_mask = mana_geometry::compact_mask::bilinear_resize_mask(&content, content_w, content_h, rw, rh);

    // Step 4: place ROI mask on full-frame black canvas at (ox, oy).
    let mut full = vec![0.0f32; frame_w * frame_h];
    let ox_u = ox as usize;
    let oy_u = oy as usize;
    for y in 0..rh.min(frame_h.saturating_sub(oy_u)) {
        for x in 0..rw.min(frame_w.saturating_sub(ox_u)) {
            full[(oy_u + y) * frame_w + (ox_u + x)] = roi_mask[y * rw + x];
        }
    }
    full
}

/// Bilinear resize raw logits → binary f32 mask (1.0=fg, 0.0=bg).
/// Threshold at 0.0 during interpolation (matching mana-202).
fn resize_mask_logits(
    logits: &[f32],
    mw: usize,
    mh: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<f32> {
    if out_h == mh && out_w == mw {
        return logits.iter().map(|&v| if v > 0.0 { 1.0f32 } else { 0.0f32 }).collect();
    }

    let scale_x = mw as f64 / out_w as f64;
    let scale_y = mh as f64 / out_h as f64;
    let mut buf = Vec::with_capacity(out_w * out_h);

    for oy in 0..out_h {
        let sy = oy as f64 * scale_y;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(mh - 1);
        let wy = sy - y0 as f64;

        for ox in 0..out_w {
            let sx = ox as f64 * scale_x;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let wx = sx - x0 as f64;

            let v00 = logits[y0 * mw + x0] as f64;
            let v01 = logits[y0 * mw + x1] as f64;
            let v10 = logits[y1 * mw + x0] as f64;
            let v11 = logits[y1 * mw + x1] as f64;

            let v0 = v00 + (v01 - v00) * wx;
            let v1 = v10 + (v11 - v10) * wx;
            let v = v0 + (v1 - v0) * wy;

            buf.push(if v > 0.0 { 1.0f32 } else { 0.0f32 });
        }
    }

    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_runtime::RoiGeom;

    fn test_geom() -> RoiGeom {
        RoiGeom {
            frame_w: 384, frame_h: 384,
            ox: 0, oy: 0,
            rw: 384, rh: 384,
            input_w: 384, input_h: 384,
        }
    }

    #[test]
    fn resize_mask_square_no_padding() {
        // 4×4 logits → 384×384 full frame (no letterbox, ROI=full)
        let logits: Vec<f32> = (0..16).map(|i| if i == 5 { 2.0 } else { -1.0 }).collect();
        let result = resize_mask_to_original(&logits, 4, 4, 384, &test_geom());
        assert_eq!(result.len(), 384 * 384);
        // The mask should have the center region activated near where pixel 5 maps.
        let active: usize = result.iter().filter(|&&v| v > 0.0).count();
        assert!(active > 0, "mask should have active pixels");
        assert!(active < 384 * 384, "mask should not be fully active");
    }

    #[test]
    fn resize_mask_minimal() {
        // Smallest valid mask: 2×2 logits → 384×384 frame
        let logits = vec![1.0f32; 4];
        let result = resize_mask_to_original(&logits, 2, 2, 384, &test_geom());
        assert_eq!(result.len(), 384 * 384);
        let active: usize = result.iter().filter(|&&v| v > 0.0).count();
        assert!(active > 0, "small mask should have active pixels");
    }

    #[test]
    fn resize_mask_offset_roi() {
        // ROI at offset (64, 64) with size (256, 256) in a 384×384 frame
        let geom = RoiGeom {
            frame_w: 384, frame_h: 384,
            ox: 64, oy: 64,
            rw: 256, rh: 256,
            input_w: 384, input_h: 384,
        };
        let logits = vec![1.0f32; 4 * 4];
        let result = resize_mask_to_original(&logits, 4, 4, 384, &geom);
        assert_eq!(result.len(), 384 * 384);
        // Active pixels should be confined to ROI region (offset 64..320)
        let in_roi = |x: usize, y: usize| (64..320).contains(&x) && (64..320).contains(&y);
        for y in 0..384 {
            for x in 0..384 {
                let v = result[y * 384 + x];
                if !in_roi(x, y) {
                    assert_eq!(v, 0.0, "pixel ({x},{y}) outside ROI should be 0");
                }
            }
        }
    }
}

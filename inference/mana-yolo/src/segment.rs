// mana-yolo/src/segment.rs — Classic YOLO segmentation decode.
// ==============================================================
// Output: [1, 4 + num_classes + nm, num_proposals]  + proto masks (2nd output)
//   nm = number of mask coefficients (e.g. 32)
// Steps: box decode → NMS → extract mask coefficients → matrix multiply with
//   sigmoid-activated proto masks → bilinear resize to original frame → RLE/bitmap.

use mana_types::frame::RawFrameV1;
use mana_types::segmentation::{SegmentV1, SegmentationBatchV1, MASK_ENCODING_COMPACT_MASK,
    MASK_ENCODING_RLE, MAX_SEGMENTS};

use crate::detect::{ClassicYoloDetect, DetectPolicy};
use mana_runtime::RoiGeom;
use ndarray::Array2;

pub struct ClassicYoloSegment {
    detect: ClassicYoloDetect,
    nm: usize,
    proto_h: u32,
    proto_w: u32,
    polygon_simplify: f64,
    mask_threshold: f32,
    payloads: Vec<Vec<u8>>,
}

impl ClassicYoloSegment {
    pub fn new(
        num_classes: usize,
        nm: usize,
        _conf_threshold: f32,
        _nms_threshold: f32,
    ) -> Self {
        Self {
            detect: ClassicYoloDetect::new(num_classes).with_extra_columns(nm),
            nm,
            proto_h: 160,
            proto_w: 160,
            polygon_simplify: 0.75,
            mask_threshold: 0.5,
            payloads: Vec::new(),
        }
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

    #[must_use]
    pub fn with_proto_shape(mut self, h: u32, w: u32) -> Self {
        self.proto_h = h;
        self.proto_w = w;
        self
    }

    /// Compute proto spatial dimensions from `output1` length and number of mask channels.
    ///
    /// Most YOLO models use square protos (mh == mw), so we take `sqrt(len / nm)`.
    pub fn infer_proto_shape(&mut self, output1_len: usize) {
        let pixels = output1_len / self.nm;
        let side = (pixels as f64).sqrt() as u32;
        self.proto_h = side;
        self.proto_w = side;
    }

    /// Decode boxes from the detection head and generate masks from protos.
    ///
    /// `output0` = detection head (flat [1, 4+nc+nm, N] channel-major).
    /// `output1` = prototype masks (flat [1, nm, mh, mw] NCHW, raw logits).
    /// `geom`    = ROI geometry for mapping boxes back to full frame.
    /// `policy`  = detection policy (thresholds, class allowlist).
    pub fn decode(
        &mut self,
        output0: &[f32],
        output1: &[f32],
        geom: &RoiGeom,
        policy: &DetectPolicy,
    ) -> Vec<SegmentResult> {
        // 1. Box decode with index tracking
        let (detections, orig_indices) = self.detect.decode_indexed(output0, geom, policy);
        if detections.is_empty() {
            return Vec::new();
        }

        // 2. Extract mask coefficients from the ORIGINAL proposal positions.
        //    output0 is in channel-major layout: [C, N]. Coefficient for
        //    proposal `p` and mask channel `m` is at (4 + nc + m) * N + p.
        let nc = self.detect.num_classes;
        let num_proposals = output0.len() / (4 + nc + self.nm);

        let mask_coeffs: Vec<Vec<f32>> = orig_indices
            .iter()
            .map(|&p| {
                (0..self.nm)
                    .map(|m| output0[(4 + nc + m) * num_proposals + p])
                    .collect()
            })
            .collect();

        if mask_coeffs.is_empty() {
            return Vec::new();
        }

        // 3. Matrix multiply: coeffs [N, nm] × protos [nm, P] → [N, P]
        //    Uses ndarray BLAS gemm (same path as reference).
        let proto_pixels = (self.proto_h * self.proto_w) as usize;
        let n = mask_coeffs.len();

        let coeffs_flat: Vec<f32> = mask_coeffs.iter().flatten().copied().collect();
        let coeffs_len = coeffs_flat.len();
        let coeffs = match Array2::from_shape_vec((n, self.nm), coeffs_flat) {
            Ok(c) => c,
            Err(e) => {
                tracing::error!(n, nm = self.nm, flat = coeffs_len, error = %e, "coeffs shape mismatch — model output unexpected");
                return Vec::new();
            }
        };
        let proto_vec = output1.to_vec();
        let proto_len = proto_vec.len();
        let protos = match Array2::from_shape_vec((self.nm, proto_pixels), proto_vec) {
            Ok(p) => p,
            Err(e) => {
                tracing::error!(nm = self.nm, proto_pixels, flat = proto_len, error = %e, "protos shape mismatch — model output unexpected");
                return Vec::new();
            }
        };

        let dot_result = coeffs.dot(&protos); // [N, P]

        // Sigmoid activation (reference apply_mask_proto)
        let masks_flat: Vec<f32> = dot_result
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect();

        // 5. Build results: for each detection, bilinear-resize mask to original frame
        let mut results = Vec::with_capacity(n);
        let fw = geom.frame_w as usize;
        let fh = geom.frame_h as usize;

        // Crop region in proto space (remove letterbox padding)
        let (crop_x, crop_y, crop_w, crop_h) =
            crate::proto_crop_region(geom, self.proto_w, self.proto_h);

        for i in 0..n {
            let mask_slice = &masks_flat[i * proto_pixels..(i + 1) * proto_pixels];

            // Extract content region from proto (remove letterbox padding area)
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

            // Bilinear resize from cropped proto to original frame size
            let resized = crate::bilinear_resize_mask(
                &cropped,
                crop_w,
                crop_h,
                fw,
                fh,
            );

            // Bbox masking: zero out pixels outside the detection box
            let det = &detections[i];
            let x1_f = (det.cx - det.w / 2.0).max(0.0);
            let y1_f = (det.cy - det.h / 2.0).max(0.0);
            let x2_f = (det.cx + det.w / 2.0).min(1.0);
            let y2_f = (det.cy + det.h / 2.0).min(1.0);
            let ox = (x1_f * fw as f32) as usize;
            let oy = (y1_f * fh as f32) as usize;
            let x2p = (x2_f * fw as f32).ceil() as usize;
            let y2p = (y2_f * fh as f32).ceil() as usize;

            let mut mask_final = resized;
            for y in 0..fh {
                for x in 0..fw {
                    if x < ox || x >= x2p || y < oy || y >= y2p {
                        mask_final[y * fw + x] = 0.0;
                    }
                }
            }

            let (compact_payload, crop_w, crop_h) = build_compact_payload(
                &mask_final, ox, oy, x2p, y2p, fw, fh, self.mask_threshold,
            )
            .map_or((None, 0, 0), |(p, w, h)| (Some(p), w, h));

            // Extract polygons from mask
            let polygons = mana_annotate::mask_to_polygons(
                &mask_final, fw, fh, self.mask_threshold,
                self.polygon_simplify, Some(0.0001), None,
            );

            results.push(SegmentResult {
                class_id: det.class_id,
                confidence: det.confidence,
                box_x: det.cx,
                box_y: det.cy,
                box_w: det.w,
                box_h: det.h,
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
        policy: &DetectPolicy,
    ) -> SegmentationBatchV1 {
        let results = self.decode(output0, output1, geom, policy);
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

// ── public result type (mask data goes into RLE, not in the ABI struct) ──────
pub use mana_geometry::compact_mask::SegmentResult;

/// Build a CompactMask payload from a full-frame f32 mask and bbox pixel coords.
///
/// Re-exported from [`mana_geometry::compact_mask::build_compact_payload`].
pub use mana_geometry::compact_mask::build_compact_payload;

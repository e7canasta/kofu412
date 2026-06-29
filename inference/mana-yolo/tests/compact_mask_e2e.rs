// End-to-end integration test: CompactMask full iceoryx2 transport pipeline.
// ==========================================================================
// Exercises the complete cycle a mask travels in production:
//   f32 mask → build_compact_payload → pack_chunk → unpack_chunk →
//   decode_compact_mask → pixel-level assert_eq! against original dense.
//
// Catches serialisation, endianness, alignment, and offset bugs in CI
// before they reach a hospital bed with iceoryx2 running.

#[cfg(test)]
mod e2e {
    use mana_annotate::decode_compact_mask;
    use mana_types::segmentation::{
        unpack_chunk, SegmentV1, SegmentationBatchV1, MASK_ENCODING_COMPACT_MASK,
    };
    use mana_yolo::segment::build_compact_payload;

    /// Single-mask roundtrip with a realistic offset and non-trivial shape
    /// that would catch endianness swaps, crop-dimension swaps, and
    /// bbox-vs-image_shape transposition bugs.
    #[test]
    fn single_mask_pack_unpack_pixel_perfect() {
        let fw = 100usize;
        let fh = 80usize;

        let mut mask = vec![0.0f32; fw * fh];
        for y in 15..25 {
            for x in 30..40 {
                mask[y * fw + x] = 0.8;
            }
        }

        let threshold = 0.5;
        let (payload, crop_w, crop_h) =
            build_compact_payload(&mask, 30, 15, 40, 25, fw, fh, threshold)
                .expect("build_compact_payload should return Some for a valid mask");

        assert!(crop_w > 0);
        assert!(crop_h > 0);

        let mut batch = SegmentationBatchV1 {
            frame_id: 1,
            timestamp_ns: 1000,
            count: 1,
            ..Default::default()
        };
        batch.segments[0] = SegmentV1 {
            class_id: 7,
            confidence: 0.92,
            mask_width: crop_w,
            mask_height: crop_h,
            mask_encoding: MASK_ENCODING_COMPACT_MASK,
            mask_bytes: payload.len() as u32,
            ..Default::default()
        };

        let chunk = batch.pack_chunk(std::slice::from_ref(&payload));
        assert!(!chunk.is_empty());

        let (header, parsed_payloads) = unpack_chunk(&chunk).expect("unpack_chunk should succeed");
        assert_eq!(header.frame_id, 1);
        assert_eq!(header.count, 1);
        assert_eq!(header.segments[0].mask_width, crop_w);
        assert_eq!(header.segments[0].mask_height, crop_h);
        assert_eq!(header.segments[0].mask_encoding, MASK_ENCODING_COMPACT_MASK);
        assert_eq!(parsed_payloads.len(), 1);
        assert_eq!(parsed_payloads[0].len(), payload.len());
        assert_eq!(parsed_payloads[0], payload.as_slice());

        let decoded =
            decode_compact_mask(parsed_payloads[0], crop_w, crop_h, (fh as u32, fw as u32))
                .expect("decode_compact_mask should succeed");

        assert_eq!(decoded.len(), fw * fh);

        let expected = &mask;
        for y in 0..fh {
            for x in 0..fw {
                let idx = y * fw + x;
                let expected_fg = expected[idx] >= threshold;
                let actual_fg = decoded[idx] == 1;
                assert_eq!(
                    actual_fg, expected_fg,
                    "pixel ({x},{y}): expected {expected_fg}, got {actual_fg}"
                );
            }
        }
    }

    /// Multi-mask batch roundtrip with disjoint bboxes — verifies that
    /// pack_chunk correctly concatenates payloads and unpack_chunk slices
    /// them back to the right segments.
    #[test]
    fn multi_mask_batch_pack_unpack() {
        let fw = 120usize;
        let fh = 90usize;

        let mut mask0 = vec![0.0f32; fw * fh];
        for y in 5..15 {
            for x in 10..20 {
                mask0[y * fw + x] = 0.9;
            }
        }

        let mut mask1 = vec![0.0f32; fw * fh];
        for y in 60..75 {
            for x in 80..100 {
                mask1[y * fw + x] = 0.7;
            }
        }

        let threshold = 0.5;
        let (p0, w0, h0) =
            build_compact_payload(&mask0, 10, 5, 20, 15, fw, fh, threshold).unwrap();
        let (p1, w1, h1) =
            build_compact_payload(&mask1, 80, 60, 100, 75, fw, fh, threshold).unwrap();

        let mut batch = SegmentationBatchV1 {
            frame_id: 2,
            timestamp_ns: 2000,
            count: 2,
            ..Default::default()
        };
        batch.segments[0] = SegmentV1 {
            class_id: 3,
            confidence: 0.88,
            mask_width: w0,
            mask_height: h0,
            mask_encoding: MASK_ENCODING_COMPACT_MASK,
            mask_bytes: p0.len() as u32,
            ..Default::default()
        };
        batch.segments[1] = SegmentV1 {
            class_id: 5,
            confidence: 0.76,
            mask_width: w1,
            mask_height: h1,
            mask_encoding: MASK_ENCODING_COMPACT_MASK,
            mask_bytes: p1.len() as u32,
            ..Default::default()
        };

        let chunk = batch.pack_chunk(&[p0.clone(), p1.clone()]);
        let (header, parsed) = unpack_chunk(&chunk).unwrap();
        assert_eq!(header.count, 2);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], p0.as_slice());
        assert_eq!(parsed[1], p1.as_slice());

        let d0 = decode_compact_mask(parsed[0], w0, h0, (fh as u32, fw as u32)).unwrap();
        let d1 = decode_compact_mask(parsed[1], w1, h1, (fh as u32, fw as u32)).unwrap();

        let expected_fg0: usize = mask0.iter().filter(|&&v| v >= threshold).count();
        let actual_fg0: usize = d0.iter().filter(|&&b| b == 1).count();
        assert_eq!(actual_fg0, expected_fg0, "mask 0 pixel count mismatch");

        let expected_fg1: usize = mask1.iter().filter(|&&v| v >= threshold).count();
        let actual_fg1: usize = d1.iter().filter(|&&b| b == 1).count();
        assert_eq!(actual_fg1, expected_fg1, "mask 1 pixel count mismatch");
    }

    /// Degenerate mask (empty bbox) should produce no payload, and
    /// pack_chunk/unpack_chunk should handle zero-count batches correctly.
    #[test]
    fn degenerate_bbox_produces_no_payload() {
        let mask = vec![0.0f32; 50 * 50];
        let result = build_compact_payload(&mask, 10, 10, 10, 10, 50, 50, 0.5);
        assert!(result.is_none(), "zero-area bbox should return None");

        // Simulate a batch with count=0 (no valid segments produced).
        let batch = SegmentationBatchV1::default();
        let chunk = batch.pack_chunk(&[]);
        let (header, parsed) = unpack_chunk(&chunk).unwrap();
        assert_eq!(header.count, 0);
        assert_eq!(parsed.len(), 0);
    }
}

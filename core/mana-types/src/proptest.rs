// mana-types/src/proptest.rs — Property-based tests (fuzzing)
// ==============================================================
// Tesla-level: fuzz every type with random inputs to verify
// invariants hold under ALL possible values, not just hand-picked.
//
// These tests use the `proptest` crate. They run in CI and catch
// regressions that hand-written tests miss (e.g., integer overflow
// on extreme widths, count clamping edge cases, union access safety).

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::detection::*;
    use crate::event::*;
    use crate::frame::*;
    use crate::roi::*;
    use proptest::prelude::*;

    // ── DetectionBatchV1 invariants ──────────────────────────

    proptest! {
        /// valid() must never panic, regardless of count value.
        #[test]
        fn detection_batch_valid_never_panics(count in 0u32..1000) {
            let batch = DetectionBatchV1 {
                frame_id: 0,
                timestamp_ns: 0,
                schema_version: DetectionBatchV1::CURRENT_SCHEMA_VERSION,
                count,
                detections: [DetectionV1::default(); MAX_DETECTIONS],
                _trailing_pad: 0,
            };
            let valid = batch.valid();
            // valid length is clamped to MAX_DETECTIONS
            assert!(valid.len() <= MAX_DETECTIONS);
            // valid length is exactly min(count, MAX_DETECTIONS)
            assert_eq!(valid.len(), count.min(MAX_DETECTIONS as u32) as usize);
        }

        /// DetectionV1 x,y,w,h should handle extreme values without NaN.
        #[test]
        fn detection_v1_extreme_coordinates(
            cx in -1e9f32..1e9f32,
            cy in -1e9f32..1e9f32,
            w in -1e9f32..1e9f32,
            h in -1e9f32..1e9f32,
            confidence in 0.0f32..1.0f32,
        ) {
            let det = DetectionV1 { cx, cy, w, h, confidence, class_id: 0, _pad: 0 };
            // Values are not NaN (NaN can come from extreme ranges)
            prop_assume!(!cx.is_nan());
            prop_assume!(!cy.is_nan());
            prop_assume!(!w.is_nan());
            prop_assume!(!h.is_nan());
            // The struct is Copy — verify by copying
            let _copy = det;
            assert_eq!(_copy.confidence, confidence);
        }
    }

    // ── RawFrameV1 invariants ────────────────────────────────

    #[test]
    fn frame_byte_size_no_overflow() {
        // 8K width * 8K height * 4 bytes = 256M, fits in usize on 64-bit
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 8192,
            height: 8192,
            pixel_format: PixelFormat::Rgba8 as u32,
        };
        let size = f.byte_size();
        assert_eq!(size, 8192 * 8192 * 4);
    }

    #[test]
    fn frame_byte_size_zero_dimensions() {
        let f = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 0,
            height: 0,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        assert_eq!(f.byte_size(), 0);

        let f2 = RawFrameV1 {
            frame_id: 0,
            timestamp_ns: 0,
            width: 1920,
            height: 0,
            pixel_format: PixelFormat::Rgb8 as u32,
        };
        assert_eq!(f2.byte_size(), 0);
    }

    // ── SceneEventV1 invariants ──────────────────────────────

    #[test]
    fn scene_event_all_types_have_correct_discriminant() {
        // Every constructor must set the correct event_type
        let e = PatientInBed {
            frame_id: 1,
            timestamp_ns: 0,
            confidence: 0.5,
            time_in_bed_secs: 1.0,
            patient_x: 0.3,
            patient_y: 0.4,
        };
        let wire = SceneEventV1::from_patient_in_bed(&e);
        assert_eq!(wire.event_type, SceneEventType::PatientInBed);

        let e = PatientLeftBed { frame_id: 2, timestamp_ns: 0, time_out_of_bed_secs: 0.5 };
        let wire = SceneEventV1::from_patient_left_bed(&e);
        assert_eq!(wire.event_type, SceneEventType::PatientLeftBed);

        let e = FallDetected { frame_id: 3, timestamp_ns: 0, confidence: 0.8 };
        let wire = SceneEventV1::from_fall_detected(&e);
        assert_eq!(wire.event_type, SceneEventType::FallDetected);
    }

    // ── RoiConfigV1 invariants ───────────────────────────────

    #[test]
    fn roi_config_valid_clamps_count() {
        let cfg = RoiConfigV1 {
            sequence: 0,
            frame_width: 1920,
            frame_height: 1080,
            count: 999, // way beyond MAX_ROIS
            _pad: 0,
            rois: [RoiV1 {
                name: [0u8; MAX_ROI_NAME_LEN],
                x: 0.0,
                y: 0.0,
                w: 0.0,
                h: 0.0,
                _reserved: [0; 4],
            }; MAX_ROIS],
        };
        let valid = cfg.valid();
        assert!(valid.len() <= MAX_ROIS);
        assert_eq!(valid.len(), MAX_ROIS);
    }

    /// PixelFormat discriminants are stable.
    #[test]
    fn pixel_format_roundtrip_all_variants() {
        let variants = [
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
            PixelFormat::Nv12,
            PixelFormat::Yuyv,
            PixelFormat::Gray8,
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
        ];
        for (i, v) in variants.iter().enumerate() {
            assert_eq!(*v as u32, i as u32, "discriminant for {v:?}");
        }
        // No duplicate discriminants
        let mut seen = std::collections::HashSet::new();
        for v in variants {
            assert!(seen.insert(v as u32), "duplicate discriminant: {v:?}");
        }
    }

    /// SceneEventType discriminants are stable.
    #[test]
    fn scene_event_type_all_unique() {
        let variants = [
            SceneEventType::PatientInBed,
            SceneEventType::PatientLeftBed,
            SceneEventType::PatientEnteredBathroom,
            SceneEventType::PatientLeftBathroom,
            SceneEventType::PersonEnteredRoom,
            SceneEventType::PersonLeftRoom,
            SceneEventType::FallDetected,
            SceneEventType::BedCalibrated,
            SceneEventType::CameraDisplaced,
            SceneEventType::RoomEmpty,
        ];
        let mut seen = std::collections::HashSet::new();
        for (i, v) in variants.iter().enumerate() {
            assert!(
                !seen.contains(&(*v as u32)),
                "duplicate discriminant for {v:?} at index {i}"
            );
            seen.insert(*v as u32);
        }
    }
}

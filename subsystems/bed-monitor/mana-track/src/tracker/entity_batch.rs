// mana-track/src/tracker/entity_batch.rs — /Entity wire serialization.
//
// Projects confirmed tracks onto the `EntityBatchV1` header + variable
// CompactMask tail (HeaderTail contract). The zero-copy
// `fill_entity_batch_with_tail` is the production path; `build_output` feeds
// the legacy `TrackedDetectionV1` stream.

use mana_types::entity::{EntityBatchV1, MASK_ENCODING_COMPACT_MASK, MASK_ENCODING_NONE,
    MAX_ENTITIES};
use mana_types::tracked_detection::TrackedDetectionV1;
use crate::kalman::KalmanFilter;
use super::Tracker;

/// Wire size of the EntityBatchV1 header (Pod, 4824 bytes). Used to split
/// the `&mut [u8]` slot into header + variable tail.
pub const ENTITY_BATCH_HEADER_SIZE: usize = core::mem::size_of::<EntityBatchV1>();

/// CompactMask bytes budgeted per entity for the `/Entity` SHM loan. A
/// conservative over-estimate — typical instance masks are single-digit KB —
/// that bounds worst-case allocation (Tesla/kernel: provable worst case).
const ENTITY_MASK_BUDGET_BYTES: usize = 64 * 1024;

/// Max `/Entity` payload size: header + the per-entity mask budget for the full
/// entity cap (~1 MiB). The SHM publisher loans up to this per sample.
pub const ENTITY_BATCH_MAX_PAYLOAD: usize =
    ENTITY_BATCH_HEADER_SIZE + MAX_ENTITIES * ENTITY_MASK_BUDGET_BYTES;

impl<K: KalmanFilter> Tracker<K> {
    /// Build the output batch from confirmed tracks.
    pub(super) fn build_output(&self) -> Vec<TrackedDetectionV1> {
        self.tracks
            .iter()
            .filter(|t| t.confirmer.is_confirmed())
            .map(|t| {
                let (cx, cy, w, h) = t.bbox_cxcywh();
                TrackedDetectionV1 {
                    track_id: t.id,
                    x: cx.clamp(0.0, 1.0),
                    y: cy.clamp(0.0, 1.0),
                    w: w.clamp(0.0, 1.0),
                    h: h.clamp(0.0, 1.0),
                    confidence: t.smoothed_confidence.clamp(0.0, 1.0),
                    class_id: t.class_id,
                    _pad: 0,
                }
            })
            .collect()
    }

    /// Zero-copy PerceptionBridge (DEPRECATED in production — superseded by
    /// [`fill_entity_batch_with_tail`]). Retained for test convenience.
    #[cfg(test)]
    pub fn fill_entity_batch(&self, dst: &mut EntityBatchV1, frame_id: u64, timestamp_ns: i64) {
        dst.frame_id = frame_id;
        dst.timestamp_ns = timestamp_ns;
        dst.schema_version = EntityBatchV1::CURRENT_SCHEMA_VERSION;

        let mut slot = 0usize;
        let mut confirmed = 0u32;
        for track in self.tracks.iter().filter(|t| t.confirmer.is_confirmed()) {
            confirmed += 1;
            if slot >= MAX_ENTITIES {
                continue; // slots full — keep counting for the `dropped` metric
            }
            dst.entities[slot] = track.to_entity();
            slot += 1;
        }

        dst.entity_count = slot as u32;
        dst.dropped = u16::try_from(confirmed - slot as u32).unwrap_or(u16::MAX);
    }

    /// Zero-copy fill: writes the `EntityBatchV1` header at the front of `dst`
    /// and appends each entity's CompactMask payload immediately after.
    ///
    /// `dst` must be at least `ENTITY_BATCH_HEADER_SIZE + total_payload`
    /// bytes.  The caller (main loop) loans the SHM slot to the exact size
    /// returned by [`entity_tail_bytes`](Self::entity_tail_bytes).
    ///
    /// # Correctness contract (TOCTOU)
    ///
    /// The caller MUST call `entity_tail_bytes()` and then this function
    /// **without** any intervening mutation to the tracker's tracks (i.e.
    /// without calling `update`, `associate_poses`, or `associate_segments`
    /// in between). The main loop satisfies this naturally because both
    /// calls happen in the same iteration's publish phase. If this contract
    /// is violated, the computed `dst` size may be too small and masks for
    /// entities near the tail will be silently dropped (with a warning log
    /// and `mask_encoding = NONE` on the affected entity).
    ///
    /// Each entity's `mask_offset` is set to its byte offset within the tail
    /// so consumers can slice `dst[entity.mask_offset..]` without parsing.
    pub fn fill_entity_batch_with_tail(
        &self,
        dst: &mut [u8],
        frame_id: u64,
        timestamp_ns: i64,
    ) {
        let header_size = ENTITY_BATCH_HEADER_SIZE;
        // Programming error guard — never panics in release.
        if dst.len() < header_size {
            tracing::warn!(
                dst_len = dst.len(),
                needed = header_size,
                "fill_entity_batch_with_tail: dst too short for header"
            );
            return;
        }

        // Split into the fixed header region and the variable tail. `split_at_mut`
        // gives two disjoint `&mut [u8]`, so the header cast and the tail writes
        // don't fight the borrow checker — no `unsafe` needed. `try_from_bytes_mut`
        // is the safe zero-copy cast: it validates size (head is exactly
        // `header_size`) AND alignment (head shares `dst`'s base, aligned by the
        // service's `payload_alignment`).
        let (head, tail) = dst.split_at_mut(header_size);
        // `try_from_bytes_mut` validates alignment (size is exact after the split).
        // Graceful, not panicking — honors this fn's "never panics in release"
        // contract. In production the slot is guaranteed aligned (payload_alignment);
        // this only trips if a caller passes a misaligned buffer.
        let hdr: &mut EntityBatchV1 = match bytemuck::try_from_bytes_mut(head) {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!("entity header cast failed (misaligned slot): {e:?}; skipping");
                return;
            }
        };
        *hdr = EntityBatchV1::default();
        hdr.frame_id = frame_id;
        hdr.timestamp_ns = timestamp_ns;
        hdr.schema_version = EntityBatchV1::CURRENT_SCHEMA_VERSION;
        hdr.frame_w = self.last_frame_w;
        hdr.frame_h = self.last_frame_h;

        let mut slot = 0usize;
        let mut confirmed = 0u32;
        let mut tail_offset = 0usize; // offset within the tail (what mask_offset means)

        for track in self.tracks.iter().filter(|t| t.confirmer.is_confirmed()) {
            confirmed += 1;
            if slot >= MAX_ENTITIES {
                continue;
            }
            let mut entity = track.to_entity();

            // Append CompactMask payload to the tail if present.
            if !track.compact_mask_bytes.is_empty()
                && track.mask_encoding == MASK_ENCODING_COMPACT_MASK
            {
                let end = tail_offset + track.compact_mask_bytes.len();
                if end <= tail.len() {
                    tail[tail_offset..end].copy_from_slice(&track.compact_mask_bytes);
                    entity.mask_offset = tail_offset as u32; // tail-relative (HeaderTail contract)
                    tail_offset = end;
                } else {
                    // Tail overflow — caller's `entity_tail_bytes()` didn't match
                    // the actual payload. Reset mask so the consumer doesn't
                    // dereference ghost mask data at offset 0.
                    tracing::warn!(
                        track_id = entity.track_id,
                        end,
                        tail_len = tail.len(),
                        "mask tail overflow; dropping mask for entity"
                    );
                    entity.mask_encoding = MASK_ENCODING_NONE;
                    entity.mask_num_counts = 0;
                }
            }

            hdr.entities[slot] = entity;
            slot += 1;
        }

        hdr.entity_count = slot as u32;
        hdr.dropped = u16::try_from(confirmed - slot as u32).unwrap_or(u16::MAX);
    }

    /// Total tail bytes needed for all entities with CompactMask payloads.
    /// The caller uses this to size the SHM slot.
    pub fn entity_tail_bytes(&self) -> usize {
        self.tracks
            .iter()
            .filter(|t| {
                t.confirmer.is_confirmed()
                    && !t.compact_mask_bytes.is_empty()
                    && t.mask_encoding == MASK_ENCODING_COMPACT_MASK
            })
            .map(|t| t.compact_mask_bytes.len())
            .sum()
    }

    /// Owned convenience wrapper for tests.
    #[cfg(test)]
    pub fn build_entity_batch(&self, frame_id: u64, timestamp_ns: i64) -> EntityBatchV1 {
        let mut batch = EntityBatchV1::default();
        // Use legacy fill for tests (no tail — tests don't exercise masks)
        self.fill_entity_batch(&mut batch, frame_id, timestamp_ns);
        batch
    }
}

#[cfg(test)]
mod tests {
    use crate::tracker::fixtures::*;
    use crate::tracker::{Tracker, ENTITY_BATCH_HEADER_SIZE};
    use mana_types::detection::DetectionV1;
    use mana_types::entity::{EntityBatchV1, MAX_ENTITIES, MASK_ENCODING_NONE,
        TRACK_STATUS_CONFIRMED, TRACK_STATUS_COASTING};

    #[test]
    fn entity_batch_contains_confirmed_tracks() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 1);
        assert_eq!(batch.schema_version, EntityBatchV1::CURRENT_SCHEMA_VERSION);
        let e = &batch.entities[0];
        assert_eq!(e.track_id, 1);
        assert_eq!(e.status, TRACK_STATUS_CONFIRMED);
        assert!((e.cx - 0.5).abs() < 0.1);
        assert!(e.confidence > 0.0);
        assert_eq!(e.mask_encoding, MASK_ENCODING_NONE);
        assert_eq!(e.keypoint_count, 0);
    }

    #[test]
    fn coasting_track_status() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        tracker.update_with_dt(&[], 1.0);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 1);
        assert_eq!(batch.entities[0].status, TRACK_STATUS_COASTING);
        assert_eq!(batch.entities[0].missed_frames, 1);
    }

    #[test]
    fn unconfirmed_tracks_not_in_batch() {
        let mut tracker = Tracker::new(default_params());
        tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 0);
    }

    #[test]
    fn entity_batch_velocity_present() {
        let mut tracker = Tracker::new(default_params());
        for i in 0..10 {
            let cx_val = 0.3 + i as f32 * 0.02;
            tracker.update_with_dt(&[det(cx_val, 0.5, 0.9)], 0.5);
        }
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 1);
        let e = &batch.entities[0];
        assert!(e.vx > 0.0, "moving target should have positive velocity");
        assert!(e.vy.abs() < 0.1, "no vertical motion expected");
    }

    #[test]
    fn entity_batch_multiple_tracks() {
        let mut tracker = Tracker::new(default_params());
        let dets = [det(0.3, 0.4, 0.9), det(0.7, 0.4, 0.9)];
        for _ in 0..5 {
            tracker.update_with_dt(&dets, 1.0);
        }
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, 2);
        let ids: Vec<u64> = batch.valid().iter().map(|e| e.track_id).collect();
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1]);
    }

    #[test]
    fn entity_batch_schema_version_explicit() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.schema_version, EntityBatchV1::CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn entity_batch_carries_frame_metadata() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let batch = tracker.build_entity_batch(42, 1_000_000_000);
        assert_eq!(batch.frame_id, 42);
        assert_eq!(batch.timestamp_ns, 1_000_000_000);
    }

    #[test]
    fn entity_batch_roundtrips_through_headertail() {
        // Proves the published /Entity wire actually DECODES end to end:
        // tracker → EntityBatchV1 → bytes → mana_bus::EntityBatch (HeaderTail)
        // → header + entities back. The missing P1 proof (no broker needed).
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.4, 0.6, 0.9)], 1.0);
        }
        let batch = tracker.build_entity_batch(42, 1_000);
        let bytes = bytemuck::bytes_of(&batch);

        let ht = mana_bus::EntityBatch::new(bytes).expect("HeaderTail decode");
        ht.verify_schema_version().expect("schema version accepted");
        let hdr = ht.header();
        assert_eq!(hdr.frame_id, 42);
        assert_eq!(hdr.timestamp_ns, 1_000);
        assert_eq!(hdr.entity_count, batch.entity_count);
        assert!(hdr.entity_count >= 1, "a confirmed track should be present");
        assert_eq!(hdr.valid()[0].track_id, batch.entities[0].track_id);
    }

    #[test]
    fn entity_batch_dropped_counts_truncation() {
        // 17 confirmed tracks > MAX_ENTITIES(16): the batch fills 16 and the
        // overflow must be COUNTED in `dropped`, never silently lost (ADR-006).
        let mut tracker = Tracker::new(default_params());
        let dets: Vec<DetectionV1> = (0..17)
            .map(|i| DetectionV1 {
                cx: 0.05 + i as f32 * 0.05, // 0.05..0.85, non-overlapping small boxes
                cy: 0.5,
                w: 0.02,
                h: 0.02,
                confidence: 0.9,
                class_id: 0,
                _pad: 0,
            })
            .collect();
        for _ in 0..5 {
            tracker.update_with_dt(&dets, 1.0);
        }
        let batch = tracker.build_entity_batch(0, 0);
        assert_eq!(batch.entity_count, MAX_ENTITIES as u32, "filled to max");
        assert_eq!(batch.dropped, 1, "one confirmed track beyond MAX_ENTITIES must be counted");
    }

    #[test]
    fn keypoints_ship_with_timestamp_not_expired_by_tracker() {
        // Mechanism-purity (vs the earlier mis-placed expiry): the tracker ships
        // keypoints + pose_timestamp_ns UNCONDITIONALLY. Staleness is consumer
        // policy — the Entity carries the timestamp, the consumer decides. Even
        // 10s later the keypoints + timestamp are still shipped intact.
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let t0 = 1_000_000_000i64;
        tracker.associate_poses(t0, &[pose(&[(0.45, 0.45, 0.9), (0.55, 0.55, 0.9)], None)]);

        let later = tracker.build_entity_batch(2, t0 + 10_000_000_000);
        assert!(later.entities[0].keypoint_count > 0, "keypoints still shipped (mechanism-pure)");
        assert_eq!(
            later.entities[0].pose_timestamp_ns, t0,
            "timestamp preserved so the consumer can apply its own staleness policy"
        );
    }

    #[test]
    fn entity_tail_bytes_zero_for_empty_tracker() {
        let tracker = Tracker::new(default_params());
        assert_eq!(tracker.entity_tail_bytes(), 0);
    }

    #[test]
    fn entity_tail_bytes_zero_for_tracks_without_masks() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        assert_eq!(tracker.entity_tail_bytes(), 0);
    }

    #[test]
    fn fill_entity_batch_with_tail_too_short_buf_is_noop() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[1, 2, 3]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;
        tracker.associate_segments(1000, 1920, 1080, &[seg], &[payload]);

        // Pass a buffer that's too short for the header — should be a no-op
        let mut buf = vec![0u8; 8];
        tracker.fill_entity_batch_with_tail(&mut buf, 0, 0);
        // Buffer should be untouched (all zeros from vec initialization)
        assert_eq!(buf.iter().sum::<u8>(), 0);
    }

    #[test]
    fn fill_entity_batch_with_tail_handles_tail_overflow() {
        let mut tracker = Tracker::new(default_params());
        for _ in 0..5 {
            tracker.update_with_dt(&[det(0.5, 0.5, 0.9)], 1.0);
        }
        let mask_bytes = compact_mask_payload(100, 50, &[1, 2, 3]);
        let seg = segment(0.5, 0.5, 0.1, 0.2, 0);
        let payload: &[u8] = &mask_bytes;
        tracker.associate_segments(1000, 1920, 1080, &[seg], &[payload]);

        // Allocate exactly the header size (no room for tail)
        let mut buf = vec![0u8; ENTITY_BATCH_HEADER_SIZE];
        tracker.fill_entity_batch_with_tail(&mut buf, 42, 1000);
        let hdr: &EntityBatchV1 = bytemuck::from_bytes(&buf);
        assert_eq!(hdr.entity_count, 1);
        // Tail overflow → mask should be downgraded to NONE
        assert_eq!(hdr.entities[0].mask_encoding, MASK_ENCODING_NONE,
            "overflowed mask must be downgraded to NONE so consumer doesn't read ghost data");
    }
}

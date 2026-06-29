// mana-track/src/bridge.rs — PerceptionBridge: stateless EntityV1 translator.
//
// This module documents the PerceptionBridge pattern used in `tracker.rs`.
// The actual implementation lives as `Track::to_entity()` (per-track) and
// `Tracker::build_entity_batch()` (batch-level) — both inline in the tracker
// because they need access to internal `Track<K>` fields.
//
// # Contract (ADR-005)
//
// - **Role-free** — EntityV1 carries no `entity_role`. Role is assigned later
//   by scene₀ in `SceneEntityV1`.
// - **Stateless** — The bridge is a pure function: `&Track<K> → EntityV1`.
//   No buffers, no accumulators, no mutable state of its own.
// - **Mechanism-pure** — Only perception data (bbox, velocity, confidence,
//   timestamps) is mapped. No clinical or spatial enrichment.
//
// # Future (multi-modal P1.1)
//
// When the tracker fuses `/Pose` and `/Segmentation` in addition to
// `/Detection`, the bridge will map the richer `SmoothedEntity` state
// (keypoints, mask offsets, per-modality timestamps) into EntityV1.
// The function signature stays the same; only the field mapping expands.
//
// # Usage
//
// ```ignore
// use mana_track::tracker::Tracker;
//
// let mut tracker = Tracker::new(params);
// tracker.update(&detections);
// let batch: EntityBatchV1 = tracker.build_entity_batch();
// // publish batch via SlicePublisher → /Entity
// ```

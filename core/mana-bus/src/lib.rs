// mana-bus — Typed pub/sub message bus for mana processes.
//!
//! Built on [iceoryx2] — pure-Rust, daemon-less, zero-copy shared memory.
//! Adds the `HeaderTail<H>` netlink pattern (ADR-006) for variable-length
//! payloads: a fixed `#[repr(C)]` header cast from the front + a variable
//! tail of per-entity CompactMask bytes.
//!
//! # Topic naming
//!
//! ```text
//! mana/<kind>/<node_id>
//!   entity      — consolidated EntityBatchV1 (tracker → scene₀)
//!   scene       — SceneMsgV1 with spatial enrichment (scene₀ → scene₁)
//!   scene_event — SceneEventV1 domain events (scene₁ → consumers)
//! ```
//!
//! # HeaderTail — bounds-validated netlink pattern
//!
//! `EntityBatchV1` travels as a `Slice<u8>` — NOT a typed `Pod` topic.
//! The `HeaderTail<EntityBatchV1>` wrapper validates:
//!   1. The slice is at least `size_of::<EntityBatchV1>()` bytes long
//!   2. Per-entity mask access (`mask_offset + mask_num_counts * 4 <= tail_len`)
//!
//! Only the HeaderTail constructor touches raw bytes — consumers receive
//! safe references. This is the only `unsafe` path, and it's centralized.

#![forbid(unsafe_code)]

mod error;
mod node;
mod publisher;
mod qos;
mod subscriber;
mod topic;

pub use error::ManaBusError;
pub use node::{cleanup_dead_nodes, current_node, current_node_with, CleanupReport};
pub use publisher::{SlicePublisher, TypedPublisher};
pub use qos::QosProfile;
#[cfg(feature = "serde")]
pub use qos::{QosConfig, QosFields};
pub use subscriber::{validate_wire, SliceSubscriber, TypedSubscriber, ValidatedSample};
pub use topic::{ServiceKind, Topic};

pub use mana_types::SchemaVersioned;

use mana_types::entity::{self, EntityV1, MASK_ENCODING_NONE};
use mana_types::frame::RawFrameV1;

/// Convenience alias for the most common HeaderTail usage.
pub type EntityBatch<'a> = HeaderTail<'a, entity::EntityBatchV1>;

/// Zero-copy frame transport: `repr(C)` RawFrameV1 header + RGB/NV12 pixel tail.
/// Published by mana-ingest on `{prefix}/Frame`, consumed by mana-inference.
pub type FrameBatch<'a> = HeaderTail<'a, RawFrameV1>;

// ── HeaderTail<H> — netlink pattern (ADR-006) ────────────────

/// Bounds-validated wrapper around a `Slice<u8>`: fixed `repr(C)` header
/// at the front, variable-length tail containing per-entity mask data.
///
/// For the common case, use the alias [`EntityBatch`] instead of
/// `HeaderTail<entity::EntityBatchV1>`.
///
/// # Example
///
/// ```ignore
/// use mana_bus::EntityBatch;
///
/// let ht = EntityBatch::new(&slice)?;
/// let batch = ht.header();
/// for entity in batch.valid() {
///     if let Some(mask) = ht.entity_mask(entity)? {
///         // mask is &[u8] — validated CompactMask RLE counts
///     }
/// }
/// ```
pub struct HeaderTail<'a, H: bytemuck::Pod> {
    header: &'a H,
    tail: &'a [u8],
}

impl<'a, H: bytemuck::Pod> HeaderTail<'a, H> {
    /// Construct from a raw `&[u8]` slice. Validates minimum length for the header.
    ///
    /// Returns `ManaBusError::SliceTooShort` if the slice is smaller than
    /// `size_of::<H>()`.
    ///
    /// # Safety
    ///
    /// The `bytemuck::try_from_bytes::<H>(data)` cast is sound because:
    /// 1. `H: Pod` guarantees no padding and no invalid bit patterns, so any
    ///    byte sequence of the right length is a valid `H` value.
    /// 2. The bounds check `data.len() >= size_of::<H>()` guarantees we never
    ///    read beyond the allocation.
    /// 3. **Alignment is checked, not assumed.** A `&H` reference must be
    ///    aligned to `align_of::<H>()` (a misaligned reference is UB regardless
    ///    of `Pod`). `try_from_bytes` validates this and returns
    ///    `PayloadMisaligned` instead of panicking — important because an
    ///    iceoryx2 `Slice<u8>` payload is only `u8`-aligned, so the SHM chunk
    ///    is not guaranteed to satisfy `align_of::<H>()`. The publisher should
    ///    over-align the slice to keep this path on the happy case; until then
    ///    a misaligned buffer fails gracefully rather than crashing the
    ///    subscriber. The shared-memory pool guarantees the buffer lives at
    ///    least as long as the subscriber holds the sample.
    ///
    /// This is the **only** point in mana-bus where raw bytes are cast to
    /// a struct. All downstream consumers receive `&H` and `&[u8]` tail slices.
    pub fn new(data: &'a [u8]) -> Result<Self, ManaBusError> {
        let header_size = core::mem::size_of::<H>();
        if data.len() < header_size {
            return Err(ManaBusError::SliceTooShort {
                needed: header_size,
                got: data.len(),
            });
        }

        // Length is exactly `size_of::<H>()`, so the only possible cast failure
        // is alignment — map it to a structured, actionable error.
        let header: &'a H = bytemuck::try_from_bytes(&data[..header_size])
            .map_err(|_| ManaBusError::PayloadMisaligned { needed: core::mem::align_of::<H>() })?;
        let tail: &'a [u8] = &data[header_size..];

        Ok(Self { header, tail })
    }

    /// The fixed-size header cast from the front of the slice.
    pub fn header(&self) -> &'a H {
        self.header
    }

    /// The variable-length tail (all bytes after the header).
    pub fn tail(&self) -> &'a [u8] {
        self.tail
    }
}

impl<'a> HeaderTail<'a, entity::EntityBatchV1> {
    /// Parse a raw `/Entity` slice AND validate its schema in one call — the
    /// canonical consumer entry point. Centralizes the bounds + alignment +
    /// schema checks so each consumer does a single `match` and skips a bad
    /// frame, rather than re-implementing (and mis-implementing) the chain.
    pub fn parse(data: &'a [u8]) -> Result<Self, ManaBusError> {
        let ht = Self::new(data)?;
        ht.verify_schema_version()?;
        Ok(ht)
    }

    /// Validate the batch's `schema_version`. Returns `Ok(())` for known
    /// versions, `Err(UnknownSchemaVersion)` otherwise.
    ///
    /// Call once per batch before accessing entities.
    pub fn verify_schema_version(&self) -> Result<(), ManaBusError> {
        match self.header.schema_version {
            entity::EntityBatchV1::CURRENT_SCHEMA_VERSION => Ok(()),
            v => Err(ManaBusError::UnknownSchemaVersion(v)),
        }
    }

    /// Access the CompactMask bytes for a single entity.
    ///
    /// Returns `Ok(None)` if the entity has no mask (`mask_encoding ==
    /// `[`MASK_ENCODING_NONE`]` or `mask_num_counts == 0`).
    ///
    /// The returned bytes are raw vernier-mask RLE counts (`[u32; N]` in
    /// native endianness).  Decode with [`CompactMask::from_iceoryx2_payload`]
    /// or pass directly to `vernier_mask::Rle::from_counts`.
    ///
    /// Validates (ADR-006):
    ///   - `mask_num_counts * 4` does not overflow u32
    ///   - `mask_offset + mask_num_counts * 4 <= tail.len()`
    ///
    /// Returns `ManaBusError::MaskAccessInvalid` if validation fails.
    pub fn entity_mask(
        &self,
        entity: &EntityV1,
    ) -> Result<Option<&'a [u8]>, ManaBusError> {
        if entity.mask_encoding == MASK_ENCODING_NONE || entity.mask_num_counts == 0 {
            return Ok(None);
        }

        let mask_bytes = entity
            .mask_num_counts
            .checked_mul(4)
            .ok_or(ManaBusError::MaskAccessInvalid {
                offset: entity.mask_offset,
                num_counts: entity.mask_num_counts,
                tail_len: self.tail.len(),
            })?;

        let start = entity.mask_offset as usize;
        let end = start
            .checked_add(mask_bytes as usize)
            .ok_or(ManaBusError::MaskAccessInvalid {
                offset: entity.mask_offset,
                num_counts: entity.mask_num_counts,
                tail_len: self.tail.len(),
            })?;

        if end > self.tail.len() {
            return Err(ManaBusError::MaskAccessInvalid {
                offset: entity.mask_offset,
                num_counts: entity.mask_num_counts,
                tail_len: self.tail.len(),
            });
        }

        Ok(Some(&self.tail[start..end]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::bytes_of;
    use mana_types::entity::MASK_ENCODING_COMPACT_MASK;

    #[test]
    fn header_tail_valid_roundtrip() {
        let batch = entity::EntityBatchV1 {
            frame_id: 1,
            entity_count: 1,
            entities: {
                let mut ents = [entity::EntityV1::default(); entity::MAX_ENTITIES];
                ents[0] = entity::EntityV1 {
                    track_id: 42,
                    mask_encoding: MASK_ENCODING_COMPACT_MASK,
                    mask_offset: 0,
                    mask_num_counts: 3,
                    ..entity::EntityV1::default()
                };
                ents
            },
            ..entity::EntityBatchV1::default()
        };

        let header_bytes = bytes_of(&batch);
        let mask_bytes: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut combined = Vec::with_capacity(header_bytes.len() + mask_bytes.len());
        combined.extend_from_slice(header_bytes);
        combined.extend_from_slice(&mask_bytes);

        let ht = HeaderTail::<entity::EntityBatchV1>::new(&combined).unwrap();
        let batch2 = ht.header();
        assert_eq!(batch2.frame_id, 1);
        assert_eq!(batch2.entity_count, 1);
        assert_eq!(batch2.entities[0].track_id, 42);

        let mask = ht.entity_mask(&batch2.entities[0]).unwrap().unwrap();
        assert_eq!(mask.len(), 12);
        assert_eq!(mask[0], 1);
        assert_eq!(mask[11], 12);
    }

    #[test]
    fn header_tail_rejects_misaligned_slice() {
        // An iceoryx2 Slice<u8> payload is only u8-aligned, so the buffer may
        // not satisfy align_of::<EntityBatchV1>() (= 8). A misaligned &H
        // reference is UB; the cast must return an error, never panic.
        let batch = entity::EntityBatchV1 { frame_id: 7, ..entity::EntityBatchV1::default() };
        let header_bytes = bytes_of(&batch);

        // Force a guaranteed-odd start address: a Vec base is >= 8-aligned, so
        // &buf[1..] is offset by one byte and cannot be 8-aligned.
        let mut buf = Vec::with_capacity(header_bytes.len() + 1);
        buf.push(0u8);
        buf.extend_from_slice(header_bytes);

        let result = HeaderTail::<entity::EntityBatchV1>::new(&buf[1..]);
        assert!(
            matches!(result, Err(ManaBusError::PayloadMisaligned { needed: 8 })),
            "misaligned slice must fail gracefully with PayloadMisaligned, not panic"
        );
    }

    #[test]
    fn header_tail_rejects_short_slice() {
        let short = [0u8; 4]; // smaller than EntityBatchV1 header
        let result = HeaderTail::<entity::EntityBatchV1>::new(&short);
        assert!(result.is_err());
        match result {
            Err(ManaBusError::SliceTooShort { needed, got: _ }) => {
                assert!(needed > 4);
            }
            _ => panic!("expected SliceTooShort"),
        }
    }

    #[test]
    fn header_tail_rejects_empty_slice() {
        let result = HeaderTail::<entity::EntityBatchV1>::new(&[]);
        assert!(matches!(result, Err(ManaBusError::SliceTooShort { .. })));
    }

    #[test]
    fn entity_mask_returns_none_when_no_mask() {
        let batch = entity::EntityBatchV1 {
            entities: {
                let mut ents = [entity::EntityV1::default(); entity::MAX_ENTITIES];
                ents[0] = entity::EntityV1 {
                    track_id: 1,
                    mask_encoding: MASK_ENCODING_NONE, // no mask
                    mask_num_counts: 0,
                    ..entity::EntityV1::default()
                };
                ents
            },
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let combined = header_bytes.to_vec();

        let ht = HeaderTail::<entity::EntityBatchV1>::new(&combined).unwrap();
        let mask = ht.entity_mask(&ht.header().entities[0]).unwrap();
        assert!(mask.is_none());
    }

    #[test]
    fn entity_mask_oob_offset_returns_error() {
        let batch = entity::EntityBatchV1 {
            entity_count: 1,
            entities: {
                let mut ents = [entity::EntityV1::default(); entity::MAX_ENTITIES];
                ents[0] = entity::EntityV1 {
                    mask_encoding: 2,
                    mask_offset: 1_000_000, // way past tail
                    mask_num_counts: 10,
                    ..entity::EntityV1::default()
                };
                ents
            },
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let tail = [0u8; 8]; // short tail
        let mut combined = Vec::with_capacity(header_bytes.len() + tail.len());
        combined.extend_from_slice(header_bytes);
        combined.extend_from_slice(&tail);

        let ht = HeaderTail::<entity::EntityBatchV1>::new(&combined).unwrap();
        let result = ht.entity_mask(&ht.header().entities[0]);
        assert!(matches!(result, Err(ManaBusError::MaskAccessInvalid { .. })));
    }

    #[test]
    fn entity_mask_overflow_multiplication_returns_error() {
        let batch = entity::EntityBatchV1 {
            entity_count: 1,
            entities: {
                let mut ents = [entity::EntityV1::default(); entity::MAX_ENTITIES];
                ents[0] = entity::EntityV1 {
                    mask_encoding: MASK_ENCODING_COMPACT_MASK,
                    mask_offset: 0,
                    mask_num_counts: u32::MAX, // overflows when multiplied by 4
                    ..entity::EntityV1::default()
                };
                ents
            },
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let combined = header_bytes.to_vec();

        let ht = HeaderTail::<entity::EntityBatchV1>::new(&combined).unwrap();
        let result = ht.entity_mask(&ht.header().entities[0]);
        assert!(matches!(result, Err(ManaBusError::MaskAccessInvalid { .. })));
    }

    #[test]
    fn header_tail_default_batch_has_no_mask() {
        let batch = entity::EntityBatchV1::default();
        let header_bytes = bytes_of(&batch);
        let ht = HeaderTail::<entity::EntityBatchV1>::new(header_bytes).unwrap();
        assert_eq!(ht.header().frame_id, 0);
        assert_eq!(ht.tail().len(), 0);
    }

    #[test]
    fn entity_mask_partial_tail_is_error() {
        let batch = entity::EntityBatchV1 {
            entity_count: 1,
            entities: {
                let mut ents = [entity::EntityV1::default(); entity::MAX_ENTITIES];
                ents[0] = entity::EntityV1 {
                    mask_encoding: MASK_ENCODING_COMPACT_MASK,
                    mask_offset: 0,
                    mask_num_counts: 4, // needs 16 bytes
                    ..entity::EntityV1::default()
                };
                ents
            },
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let tail = [0u8; 8]; // only 8 bytes — needs 16
        let mut combined = Vec::with_capacity(header_bytes.len() + tail.len());
        combined.extend_from_slice(header_bytes);
        combined.extend_from_slice(&tail);

        let ht = HeaderTail::<entity::EntityBatchV1>::new(&combined).unwrap();
        let result = ht.entity_mask(&ht.header().entities[0]);
        assert!(matches!(result, Err(ManaBusError::MaskAccessInvalid { .. })));
    }

    #[test]
    fn schema_version_current_is_accepted() {
        let batch = entity::EntityBatchV1 {
            schema_version: 1,
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let ht = HeaderTail::<entity::EntityBatchV1>::new(header_bytes).unwrap();
        assert!(ht.verify_schema_version().is_ok());
    }

    #[test]
    fn schema_version_unknown_is_rejected() {
        let batch = entity::EntityBatchV1 {
            schema_version: 42,
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let ht = HeaderTail::<entity::EntityBatchV1>::new(header_bytes).unwrap();
        let result = ht.verify_schema_version();
        assert!(matches!(result, Err(ManaBusError::UnknownSchemaVersion(42))));
    }

    #[test]
    fn schema_version_zero_is_rejected() {
        let batch = entity::EntityBatchV1 {
            schema_version: 0,
            ..entity::EntityBatchV1::default()
        };
        let header_bytes = bytes_of(&batch);
        let ht = HeaderTail::<entity::EntityBatchV1>::new(header_bytes).unwrap();
        let result = ht.verify_schema_version();
        assert!(matches!(result, Err(ManaBusError::UnknownSchemaVersion(0))));
    }
}

// mana-bus/src/topic.rs — Typed topic handles.
//
// The `Topic<T>` type plus the `ServiceKind` trait replace the
// scattered `format!("{prefix}/Frame")` calls across the codebase.

use std::marker::PhantomData;

use mana_types::ctl::{CtlCommandV1, CtlReplyV1};
use mana_types::detection::DetectionBatchV1;
use mana_types::entity::EntityBatchV1;
use mana_types::event::SceneEventV1;
use mana_types::pulse::PulseSnapshotV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;

/// Associates a wire type with its service kind (the suffix in `{prefix}/{Kind}`).
///
/// Every `#[repr(C)]` type published on the bus implements this trait so
/// `Topic::<T>::service(prefix)` produces the canonical service name without
/// hardcoded `format!` strings.
pub trait ServiceKind {
    /// PascalCase service suffix, e.g. `"Frame"`, `"Detection"`, `"Pulse"`.
    const KIND: &'static str;
}

impl ServiceKind for RawFrameV1 {
    const KIND: &'static str = "Frame";
}
impl ServiceKind for DetectionBatchV1 {
    const KIND: &'static str = "Detection";
}
impl ServiceKind for PoseBatchV1 {
    const KIND: &'static str = "Pose";
}
impl ServiceKind for SegmentationBatchV1 {
    const KIND: &'static str = "Segmentation";
}
impl ServiceKind for EntityBatchV1 {
    const KIND: &'static str = "Entity";
}
impl ServiceKind for SceneEventV1 {
    const KIND: &'static str = "SceneEvent";
}
impl ServiceKind for PulseSnapshotV1 {
    const KIND: &'static str = "Pulse";
}
// HeartbeatV1 intentionally does NOT implement ServiceKind.
// Health services use `{prefix}/Health/{task}` — a namespace with
// per-task heartbeats, not a single `{prefix}/Health` topic.
// Use `Topic::<HeartbeatV1>::from_name(format!("{prefix}/Health/{task}"))`.
impl ServiceKind for CtlCommandV1 {
    const KIND: &'static str = "CtlCommand";
}
impl ServiceKind for CtlReplyV1 {
    const KIND: &'static str = "CtlReply";
}

#[derive(Debug, Clone)]
pub struct Topic<T> {
    name: String,
    _payload: PhantomData<fn() -> T>,
}

impl<T: ServiceKind> Topic<T> {
    /// Build the canonical service name `{prefix}/{T::KIND}`.
    ///
    /// ```ignore
    /// let topic = Topic::<RawFrameV1>::service("mana");
    /// assert_eq!(topic.name(), "mana/Frame");
    /// ```
    pub fn service(prefix: &str) -> Self {
        Self {
            name: format!("{}/{}", prefix, T::KIND),
            _payload: PhantomData,
        }
    }
}

impl<T> Topic<T> {
    /// Construct a topic from an arbitrary name (used for dynamically-variant
    /// services like `{prefix}/Health/{task}`).
    pub fn from_name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            _payload: PhantomData,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

// ═══════════════════════════════════════════════════════════
// All production code MUST use `Topic::<T>::service(prefix)`.
// The deprecated `Kind` enum was removed in this changeset.
// ═══════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! assert_service_kind {
        ($ty:ty, $kind:literal) => {
            let topic = Topic::<$ty>::service("mana");
            assert_eq!(topic.name(), concat!("mana/", $kind),
                "ServiceKind::KIND mismatch for {}: expected '{}', got '{}'",
                stringify!($ty), $kind, topic.name().trim_start_matches("mana/"));
        };
    }

    #[test]
    fn all_service_kinds_match_expected() {
        assert_service_kind!(RawFrameV1, "Frame");
        assert_service_kind!(DetectionBatchV1, "Detection");
        assert_service_kind!(PoseBatchV1, "Pose");
        assert_service_kind!(SegmentationBatchV1, "Segmentation");
        assert_service_kind!(EntityBatchV1, "Entity");
        assert_service_kind!(SceneEventV1, "SceneEvent");
        assert_service_kind!(PulseSnapshotV1, "Pulse");
        assert_service_kind!(CtlCommandV1, "CtlCommand");
        assert_service_kind!(CtlReplyV1, "CtlReply");
    }

    #[test]
    fn from_name_preserves_exact_string() {
        let topic: Topic<()> = Topic::from_name("custom/path/to/service");
        assert_eq!(topic.name(), "custom/path/to/service");
    }
}

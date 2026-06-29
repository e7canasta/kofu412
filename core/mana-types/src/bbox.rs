// mana-types/src/bbox.rs — Spatial trait for zone/ROI logic.
//
// Decouples zone containment and crossing code from concrete wire types.
// EntityV1 is the production type; DetectionV1 can be used in tests.
//
// ADR-005: EntityV1 is role-free. The HasBbox trait exposes only the
// geometric interface (cx/cy/w/h), not role or scene semantics.
//
// Single source of truth for the trait — used by mana-scene (monolith,
// to be deprecated) and mana-scene-spatial (scene₀).

use crate::entity::EntityV1;

/// A tracked object with a centre-format bounding box.
///
/// All coordinates in normalized 0..1 space.
pub trait HasBbox {
    fn cx(&self) -> f32;
    fn cy(&self) -> f32;
    fn w(&self) -> f32;
    fn h(&self) -> f32;
    fn confidence(&self) -> f32;
    fn class_id(&self) -> u16;
}

impl HasBbox for EntityV1 {
    fn cx(&self) -> f32 { self.cx }
    fn cy(&self) -> f32 { self.cy }
    fn w(&self) -> f32 { self.w }
    fn h(&self) -> f32 { self.h }
    fn confidence(&self) -> f32 { self.confidence }
    fn class_id(&self) -> u16 { self.class_id }
}

impl<T: HasBbox> HasBbox for &T {
    fn cx(&self) -> f32 { (*self).cx() }
    fn cy(&self) -> f32 { (*self).cy() }
    fn w(&self) -> f32 { (*self).w() }
    fn h(&self) -> f32 { (*self).h() }
    fn confidence(&self) -> f32 { (*self).confidence() }
    fn class_id(&self) -> u16 { (*self).class_id() }
}

// DetectionV1 impl retained until P2.4 (mana-scene monolith deprecated).
// P1.5 deprecation: production code uses EntityV1 via HasBbox, not DetectionV1.
impl HasBbox for crate::detection::DetectionV1 {
    fn cx(&self) -> f32 { self.cx }
    fn cy(&self) -> f32 { self.cy }
    fn w(&self) -> f32 { self.w }
    fn h(&self) -> f32 { self.h }
    fn confidence(&self) -> f32 { self.confidence }
    fn class_id(&self) -> u16 { self.class_id }
}

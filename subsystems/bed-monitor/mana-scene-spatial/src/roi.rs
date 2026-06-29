// mana-scene-spatial/src/roi.rs — Region of Interest zones
// =========================================================
// Defines named zones (bed, doors, POI) with configurable geometry.
// Everything stays normalized: bbox coordinates are centre-format
// (cx, cy, w, h in 0..1).
//
// Zones are stored in insertion order (TOML config order). This guarantees
// stable zone indices on the wire regardless of config additions — a new zone
// appended to the end of the TOML does not shift existing indices.
//
// Spatial math (IoU, bbox ops) is delegated to mana_geometry.

use crate::bbox::HasBbox;
use crate::config::{RoiDef, SpatialConfig};
use anyhow::{bail, Result};
use mana_types::scene_msg::MAX_ZONES;

#[cfg(test)]
use mana_geometry::iou;

/// Which anchors of the bbox to use when deciding if inside a zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggeringAnchor {
    Center,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// A named spatial zone with configurable geometry.
///
/// Supports rect (axis-aligned bounding box), polygon (ray-cast containment),
/// and line (side-of-line check for crossing detectors).
#[derive(Debug, Clone)]
pub struct Zone {
    pub name: String,
    kind: ZoneKind,
}

#[derive(Debug, Clone)]
enum ZoneKind {
    Rect { x1: f32, y1: f32, x2: f32, y2: f32 },
    Polygon { vertices: Vec<[f32; 2]>, bbox_x1: f32, bbox_y1: f32, bbox_x2: f32, bbox_y2: f32 },
}

impl Zone {
    /// Create a rect zone from normalised coords.
    pub(crate) fn rect(name: String, x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { name, kind: ZoneKind::Rect { x1: x, y1: y, x2: x + w, y2: y + h } }
    }

    /// Create a polygon zone from normalised vertices.
    fn polygon(name: String, vertices: Vec<[f32; 2]>) -> Result<Self> {
        if vertices.len() < 3 {
            bail!("polygon zone '{name}' needs at least 3 vertices, got {}", vertices.len());
        }
        let (bbox_x1, bbox_y1, bbox_x2, bbox_y2) = bounding_box(&vertices);
        Ok(Self { name, kind: ZoneKind::Polygon { vertices, bbox_x1, bbox_y1, bbox_x2, bbox_y2 } })
    }

    /// Bounding box for wire-format serialization (ZoneV1 is always a rect).
    pub fn cx(&self) -> f32 { (self.x1() + self.x2()) / 2.0 }
    pub fn cy(&self) -> f32 { (self.y1() + self.y2()) / 2.0 }
    pub fn w(&self) -> f32 { self.x2() - self.x1() }
    pub fn h(&self) -> f32 { self.y2() - self.y1() }
    pub fn x1(&self) -> f32 {
        match &self.kind {
            ZoneKind::Rect { x1, .. } => *x1,
            ZoneKind::Polygon { bbox_x1, .. } => *bbox_x1,
        }
    }
    pub fn y1(&self) -> f32 {
        match &self.kind {
            ZoneKind::Rect { y1, .. } => *y1,
            ZoneKind::Polygon { bbox_y1, .. } => *bbox_y1,
        }
    }
    pub fn x2(&self) -> f32 {
        match &self.kind {
            ZoneKind::Rect { x2, .. } => *x2,
            ZoneKind::Polygon { bbox_x2, .. } => *bbox_x2,
        }
    }
    pub fn y2(&self) -> f32 {
        match &self.kind {
            ZoneKind::Rect { y2, .. } => *y2,
            ZoneKind::Polygon { bbox_y2, .. } => *bbox_y2,
        }
    }

    /// Check if any triggering anchor of the bbox falls within this zone.
    pub fn anchor_contains(
        &self,
        det: &impl HasBbox,
        anchors: &[TriggeringAnchor],
    ) -> bool {
        let half_w = det.w() / 2.0;
        let half_h = det.h() / 2.0;
        let bx1 = det.cx() - half_w;
        let by1 = det.cy() - half_h;
        let bx2 = det.cx() + half_w;
        let by2 = det.cy() + half_h;

        // Inline anchor expansion — no Vec allocation in the hot path
        // (called per-entity, per-zone, per-frame).
        match &self.kind {
            ZoneKind::Rect { x1, y1, x2, y2 } => {
                anchors.iter().any(|anchor| {
                    let (ax, ay) = expand_anchor(anchor, det.cx(), det.cy(), bx1, by1, bx2, by2);
                    ax >= *x1 && ax <= *x2 && ay >= *y1 && ay <= *y2
                })
            }
            ZoneKind::Polygon { vertices, bbox_x1, bbox_y1, bbox_x2, bbox_y2 } => {
                anchors.iter().any(|anchor| {
                    let (ax, ay) = expand_anchor(anchor, det.cx(), det.cy(), bx1, by1, bx2, by2);
                    // Fast bbox reject before ray-cast
                    ax >= *bbox_x1 && ax <= *bbox_x2 && ay >= *bbox_y1 && ay <= *bbox_y2
                        && super::polygon_zone::point_in_polygon(ax, ay, vertices)
                })
            }
        }
    }
}

/// Expand a triggering anchor to (x, y) coordinates. Inlined at every call site —
/// no function call overhead in the hot path.
#[inline(always)]
fn expand_anchor(anchor: &TriggeringAnchor, cx: f32, cy: f32, bx1: f32, by1: f32, bx2: f32, by2: f32) -> (f32, f32) {
    match anchor {
        TriggeringAnchor::Center => (cx, cy),
        TriggeringAnchor::TopLeft => (bx1, by1),
        TriggeringAnchor::TopRight => (bx2, by1),
        TriggeringAnchor::BottomLeft => (bx1, by2),
        TriggeringAnchor::BottomRight => (bx2, by2),
    }
}

fn bounding_box(vertices: &[[f32; 2]]) -> (f32, f32, f32, f32) {
    let mut x1 = f32::MAX;
    let mut y1 = f32::MAX;
    let mut x2 = f32::MIN;
    let mut y2 = f32::MIN;
    for v in vertices {
        x1 = x1.min(v[0]);
        y1 = y1.min(v[1]);
        x2 = x2.max(v[0]);
        y2 = y2.max(v[1]);
    }
    (x1, y1, x2, y2)
}

#[cfg(test)]
impl Zone {
    /// Check if a bbox center point is inside this zone.
    pub fn contains(&self, det: &impl HasBbox) -> bool {
        self.anchor_contains(det, &[TriggeringAnchor::Center])
    }

    /// Check if bbox overlaps this zone (IoU-based).
    pub fn overlaps(&self, det: &impl HasBbox, iou_threshold: f32) -> bool {
        let (x1, y1, x2, y2) = match &self.kind {
            ZoneKind::Rect { x1, y1, x2, y2 } => (*x1, *y1, *x2, *y2),
            ZoneKind::Polygon { bbox_x1, bbox_y1, bbox_x2, bbox_y2, .. } =>
                (*bbox_x1, *bbox_y1, *bbox_x2, *bbox_y2),
        };
        iou::with_zone(det.cx(), det.cy(), det.w(), det.h(), x1, y1, x2, y2) >= iou_threshold
    }
}

/// Collection of all monitored zones for a stream.
///
/// Zones are stored in insertion order (TOML config order). This guarantees
/// stable zone indices on the wire regardless of config additions — a new zone
/// appended to the end of the TOML does not shift existing indices.
///
/// Line zones are separate from containment zones — they track crossing events
/// rather than spatial membership, and expose a per-frame `trigger()` method.
#[derive(Debug, Clone)]
pub struct RoiZones {
    zones: Vec<Zone>,
    line_zones: Vec<(String, crate::line_zone::LineZone)>,
}

impl RoiZones {
    /// Build zones from TOML config in insertion order (deterministic indices).
    /// Config uses normalized 0..1 coords — no conversion needed.
    pub fn from_config(cfg: &SpatialConfig) -> Result<Self> {
        let mut zones = Vec::with_capacity(cfg.rois().len());
        let mut line_zones = Vec::new();

        for (name, def) in cfg.rois() {
            match def {
                RoiDef::Rect { x, y, w, h } => zones.push(Zone::rect(name.clone(), *x, *y, *w, *h)),
                RoiDef::Polygon { vertices } =>
                    zones.push(Zone::polygon(name.clone(), vertices.clone())?),
                RoiDef::Line { line, line_threshold } => {
                    line_zones.push((
                        name.clone(),
                        crate::line_zone::LineZone::new(
                            line.start[0], line.start[1],
                            line.end[0], line.end[1],
                            None,
                            *line_threshold,
                        ),
                    ));
                }
            };
        }

        if zones.len() > MAX_ZONES {
            tracing::warn!(
                count = zones.len(),
                max = MAX_ZONES,
                "too many zones configured — only the first {MAX_ZONES} will be published"
            );
            zones.truncate(MAX_ZONES);
        }

        Ok(Self { zones, line_zones })
    }

    /// Zones in deterministic insertion order — stable across config changes.
    /// Returns a borrowed slice; no allocation.
    pub fn ordered_zones(&self) -> &[Zone] {
        &self.zones
    }

    /// Mutable access for per-frame trigger evaluation.
    pub fn line_zones_mut(&mut self) -> &mut [(String, crate::line_zone::LineZone)] {
        &mut self.line_zones
    }
}

#[cfg(test)]
impl RoiZones {
    /// Find a zone by name (linear scan, ≤8 zones).
    fn find(&self, name: &str) -> Option<&Zone> {
        let found = self.zones.iter().find(|z| z.name == name);
        if found.is_none() {
            tracing::warn!(
                zone_name = name,
                configured_zones = ?self.zones.iter().map(|z| &z.name).collect::<Vec<_>>(),
                "clinical zone not configured — returning zero-sized default"
            );
        }
        found
    }

    /// Clinical zone: the patient bed.
    pub fn bed(&self) -> &Zone {
        self.find("bed").unwrap_or(&DEFAULT_ZONE)
    }
}

#[cfg(test)]
static DEFAULT_ZONE: Zone = Zone {
    name: String::new(),
    kind: ZoneKind::Rect { x1: 0.0, y1: 0.0, x2: 0.0, y2: 0.0 },
};

#[cfg(test)]
mod tests {
    use super::*;
    use mana_types::entity::EntityV1;

    fn make_entity(cx: f32, cy: f32) -> EntityV1 {
        EntityV1 { cx, cy, w: 0.1, h: 0.1, confidence: 0.9, class_id: 0, ..Default::default() }
    }

    #[test]
    fn zone_contains_center() {
        let z = Zone::rect("test".into(), 0.1, 0.1, 0.4, 0.4);
        let e = make_entity(0.3, 0.3);
        assert!(z.contains(&e));

        let e_out = make_entity(0.9, 0.9);
        assert!(!z.contains(&e_out));
    }

    #[test]
    fn zone_overlaps_with_iou() {
        let z = Zone::rect("test".into(), 0.0, 0.0, 0.5, 0.5);
        let e = EntityV1 { cx: 0.25, cy: 0.25, w: 0.5, h: 0.5, confidence: 0.9, class_id: 0, ..Default::default() };
        assert!(z.overlaps(&e, 0.3));
    }

    #[test]
    fn zone_does_not_overlap_distant() {
        let z = Zone::rect("test".into(), 0.0, 0.0, 0.1, 0.1);
        let e = make_entity(0.9, 0.9);
        assert!(!z.overlaps(&e, 0.01));
    }

    #[test]
    fn missing_zone_returns_default_zero_sized() {
        let zones = RoiZones { zones: vec![], line_zones: vec![] };
        let e = make_entity(0.5, 0.5);
        assert!(!zones.bed().contains(&e));
    }

    #[test]
    fn anchor_contains_detects_corner_in_zone() {
        let z = Zone::rect("test".into(), 0.2, 0.2, 0.6, 0.6);
        let e = EntityV1 { cx: 0.85, cy: 0.75, w: 0.2, h: 0.2, confidence: 0.9, class_id: 0, ..Default::default() };
        let anchors = [TriggeringAnchor::TopLeft, TriggeringAnchor::Center];
        assert!(z.anchor_contains(&e, &anchors));
        assert!(!z.contains(&e));
    }

    #[test]
    fn anchor_contains_false_when_all_outside() {
        let z = Zone::rect("test".into(), 0.2, 0.2, 0.2, 0.2);
        let e = EntityV1 { cx: 0.9, cy: 0.9, w: 0.05, h: 0.05, confidence: 0.9, class_id: 0, ..Default::default() };
        let anchors = [TriggeringAnchor::Center, TriggeringAnchor::BottomLeft];
        assert!(!z.anchor_contains(&e, &anchors));
    }

    #[test]
    fn polygon_zone_anchor_contains() {
        let z = Zone::polygon("tri".into(), vec![[0.4, 0.1], [0.9, 0.9], [0.1, 0.9]]).unwrap();
        let e = make_entity(0.5, 0.7);
        assert!(z.contains(&e));
        assert!(!z.contains(&make_entity(0.5, 0.05)));
    }

    #[test]
    fn polygon_zone_with_fewer_than_3_vertices_fails() {
        assert!(Zone::polygon("bad".into(), vec![[0.0, 0.0], [1.0, 1.0]]).is_err());
    }
}

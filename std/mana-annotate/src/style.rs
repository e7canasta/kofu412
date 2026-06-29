//! Styling enums for the composable annotator API.

/// How an annotator chooses a color per detection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ColorLookup {
    /// Color by position in the batch.
    Index,
    /// Color by class id (default).
    #[default]
    Class,
    /// Color by tracker id (falls back to batch index when unavailable).
    Track,
}

/// An anchor point on (or around) a detection box.
///
/// A 3x3 grid over the box corners, edge midpoints and center. Used to place
/// labels ([`crate::LabelAnnotator`]) and markers ([`crate::DotAnnotator`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Position {
    /// Top-left corner (default).
    #[default]
    TopLeft,
    /// Top edge midpoint.
    TopCenter,
    /// Top-right corner.
    TopRight,
    /// Left edge midpoint.
    CenterLeft,
    /// Box center.
    Center,
    /// Right edge midpoint.
    CenterRight,
    /// Bottom-left corner.
    BottomLeft,
    /// Bottom edge midpoint.
    BottomCenter,
    /// Bottom-right corner.
    BottomRight,
}

impl Position {
    /// Resolve this anchor to a pixel point within the box `(x1, y1, x2, y2)`.
    pub fn anchor(self, x1: i32, y1: i32, x2: i32, y2: i32) -> (i32, i32) {
        let cx = (x1 + x2) / 2;
        let cy = (y1 + y2) / 2;
        match self {
            Position::TopLeft => (x1, y1),
            Position::TopCenter => (cx, y1),
            Position::TopRight => (x2, y1),
            Position::CenterLeft => (x1, cy),
            Position::Center => (cx, cy),
            Position::CenterRight => (x2, cy),
            Position::BottomLeft => (x1, y2),
            Position::BottomCenter => (cx, y2),
            Position::BottomRight => (x2, y2),
        }
    }

    /// Whether this anchor sits on the bottom row of the grid.
    pub fn is_bottom(self) -> bool {
        matches!(
            self,
            Position::BottomLeft | Position::BottomCenter | Position::BottomRight
        )
    }
}

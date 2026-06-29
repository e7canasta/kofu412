//! Resolution-aware rendering heuristics (mechanism).
//!
//! Maps an image resolution to sensible text scale and line thickness so
//! overlays look consistent across 480p..4K frames.

/// Calculate optimal font scale based on image resolution.
///
/// Scales proportionally to the smallest dimension at 1e-3 per pixel,
/// matching the supervision convention.
///
/// # Example
///
/// ```
/// use mana_annotate::calculate_optimal_text_scale;
///
/// assert!((calculate_optimal_text_scale((1920, 1080)) - 1.08).abs() < 1e-6);
/// ```
pub fn calculate_optimal_text_scale(resolution_wh: (u32, u32)) -> f32 {
    resolution_wh.0.min(resolution_wh.1) as f32 * 1e-3
}

/// Calculate optimal line thickness based on image resolution.
///
/// Returns 2 for <1080p, 4 for >=1080p.
///
/// # Example
///
/// ```
/// use mana_annotate::calculate_optimal_line_thickness;
///
/// assert_eq!(calculate_optimal_line_thickness((1280, 720)), 2);
/// assert_eq!(calculate_optimal_line_thickness((1920, 1080)), 4);
/// ```
pub fn calculate_optimal_line_thickness(resolution_wh: (u32, u32)) -> i32 {
    if resolution_wh.0.min(resolution_wh.1) < 1080 {
        2
    } else {
        4
    }
}

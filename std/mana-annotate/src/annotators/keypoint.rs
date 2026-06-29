//! Composable keypoint annotators (supervision-style API).
//!
//! [`VertexAnnotator`] draws a dot per keypoint; [`EdgeAnnotator`] connects
//! keypoints along a skeleton. Both write onto the scene in place and consume
//! the shared [`KeyPoints`] view.
//!
//! ```
//! use image::{Rgb, RgbImage};
//! use mana_annotate::{EdgeAnnotator, KeyPointAnnotator, VertexAnnotator, KeyPoints};
//!
//! let mut scene = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
//! let kps = [[0.25, 0.25, 0.9], [0.75, 0.75, 0.9]];
//! let kp = KeyPoints::new(&kps).with_min_conf(0.3);
//!
//! EdgeAnnotator::new(Rgb([0, 255, 0])).with_skeleton(&[[0, 1]]).annotate(&mut scene, &kp);
//! VertexAnnotator::new(Rgb([255, 0, 0]), 3).annotate(&mut scene, &kp);
//! ```

use image::{Rgb, RgbImage};
use imageproc::drawing::draw_filled_circle_mut;

use crate::annotate::pose::COCO_SKELETON;
use crate::data::KeyPoints;
use crate::primitives::draw_line;

/// Uniform, chainable contract for keypoint annotators.
pub trait KeyPointAnnotator {
    /// Draw onto `scene` in place from the given keypoints.
    fn annotate(&self, scene: &mut RgbImage, key_points: &KeyPoints<'_>);
}

/// Draws a filled circle at each confident keypoint.
pub struct VertexAnnotator {
    color: Rgb<u8>,
    radius: i32,
}

impl VertexAnnotator {
    /// Create with the given color and radius (in pixels).
    pub fn new(color: Rgb<u8>, radius: i32) -> Self {
        Self { color, radius }
    }
}

impl KeyPointAnnotator for VertexAnnotator {
    fn annotate(&self, scene: &mut RgbImage, kp: &KeyPoints<'_>) {
        let (w, h) = scene.dimensions();
        let wf = w as f32;
        let hf = h as f32;
        for k in kp.keypoints() {
            if k[2] < kp.min_conf() {
                continue;
            }
            let x = (k[0] * wf).round() as i32;
            let y = (k[1] * hf).round() as i32;
            draw_filled_circle_mut(scene, (x, y), self.radius, self.color);
        }
    }
}

/// Draws skeleton edges between confident keypoints.
///
/// Defaults to the 17-point COCO skeleton; override with
/// [`EdgeAnnotator::with_skeleton`].
pub struct EdgeAnnotator {
    color: Rgb<u8>,
    skeleton: &'static [[usize; 2]],
}

impl EdgeAnnotator {
    /// Create with the given color, using the COCO skeleton.
    pub fn new(color: Rgb<u8>) -> Self {
        Self {
            color,
            skeleton: &COCO_SKELETON,
        }
    }

    /// Override the skeleton edge list (pairs of keypoint indices).
    pub fn with_skeleton(mut self, skeleton: &'static [[usize; 2]]) -> Self {
        self.skeleton = skeleton;
        self
    }
}

impl KeyPointAnnotator for EdgeAnnotator {
    fn annotate(&self, scene: &mut RgbImage, kp: &KeyPoints<'_>) {
        let (w, h) = scene.dimensions();
        let wf = w as f32;
        let hf = h as f32;
        let kps = kp.keypoints();
        for &[a, b] in self.skeleton {
            if a >= kps.len() || b >= kps.len() {
                continue;
            }
            if kps[a][2] < kp.min_conf() || kps[b][2] < kp.min_conf() {
                continue;
            }
            draw_line(
                scene,
                (kps[a][0] * wf).round() as i32,
                (kps[a][1] * hf).round() as i32,
                (kps[b][0] * wf).round() as i32,
                (kps[b][1] * hf).round() as i32,
                self.color,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_annotator_draws_dot() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let kps = [[0.5, 0.5, 0.9]];
        let kp = KeyPoints::new(&kps);
        VertexAnnotator::new(Rgb([255, 0, 0]), 3).annotate(&mut scene, &kp);
        assert_eq!(scene.get_pixel(32, 32).0, [255, 0, 0]);
    }

    #[test]
    fn vertex_annotator_respects_min_conf() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let kps = [[0.5, 0.5, 0.1]];
        let kp = KeyPoints::new(&kps).with_min_conf(0.5);
        VertexAnnotator::new(Rgb([255, 0, 0]), 3).annotate(&mut scene, &kp);
        assert_eq!(scene.get_pixel(32, 32).0, [0, 0, 0]);
    }

    #[test]
    fn edge_annotator_draws_line() {
        let mut scene = RgbImage::from_pixel(64, 64, Rgb([0u8, 0, 0]));
        let kps = [[0.1, 0.5, 0.9], [0.9, 0.5, 0.9]];
        let kp = KeyPoints::new(&kps);
        EdgeAnnotator::new(Rgb([0, 255, 0]))
            .with_skeleton(&[[0, 1]])
            .annotate(&mut scene, &kp);
        assert_eq!(scene.get_pixel(32, 32).0, [0, 255, 0]);
    }
}

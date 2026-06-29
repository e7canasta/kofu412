# mana-annotate

Drawing and geometric processing for computer-vision overlays: detection
boxes, instance-segmentation masks and human poses, plus the geometry that
feeds them (oriented bounding boxes, mask polygonization, mask decoding).

It depends only on [`image`](https://crates.io/crates/image) and
[`imageproc`](https://crates.io/crates/imageproc) (plus the workspace's
`mana-geometry`) and contains no I/O, IPC or model code.

## Design: mechanism vs policy

The crate is split into two layers:

- **Mechanism** (low level, no styling decisions): geometry
  (`compute_mask_obb`, `compute_polygon_obb`, `mask_to_polygons`), mask
  decoding (`rle_decode`, `decode_compact_mask`), raster primitives
  (`draw_line`, `draw_obb`, `draw_filled_rect_alpha`), text
  (`draw_text_with_background`), resolution heuristics
  (`calculate_optimal_text_scale`, `calculate_optimal_line_thickness`) and
  the color palette.
- **Policy** (high level): the `annotate_*` entry points that decide colors,
  thresholds and label layout, then drive the mechanisms.

Inputs are borrowed slices and tuples that map directly onto the platform's
ABI structs (detections as `(cx, cy, w, h, confidence, class_id)` in
normalized `0..1`, keypoints as `[x, y, confidence]`), and functions write in
place into `&mut RgbImage` wherever possible (zero-copy).

## Quick start

```rust
use std::collections::HashMap;
use image::{DynamicImage, RgbImage};

let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(128, 128, image::Rgb([30, 30, 30])));
let detections = [(0.5, 0.5, 0.4, 0.4, 0.9, 0u16)];
let class_names = HashMap::from([(0u16, "person".to_string())]);

let annotated = mana_annotate::annotate_detections(&frame, &detections, &class_names);
```

## Examples (capability gallery)

Each example targets one capability, so a contributor improving a feature can
open and run the relevant one. Each takes an optional output directory.

```text
cargo run -p mana-annotate --example detections             -- out/
cargo run -p mana-annotate --example poses                  -- out/
cargo run -p mana-annotate --example segmentation           -- out/
cargo run -p mana-annotate --example oriented_boxes         -- out/
cargo run -p mana-annotate --example mask_decoding          -- out/
cargo run -p mana-annotate --example primitives_and_palette -- out/
```

| Example | Capabilities exercised |
|---|---|
| `detections` | `annotate_detections` (boxes + labels, resolution-aware) |
| `poses` | `annotate_poses`, `annotate_poses_with_skeleton`, `annotate_vertex_labels`, `draw_posture_triangles`, `COCO_SKELETON` |
| `segmentation` | `mask_to_polygons`, `annotate_segments`, `SegmentOverlay` (+ boxes on top) |
| `oriented_boxes` | `compute_mask_obb`, `compute_polygon_obb`, `draw_obb` |
| `mask_decoding` | `rle_decode`, `decode_compact_mask` |
| `primitives_and_palette` | `draw_line`, `draw_filled_rect_alpha`, `draw_text_with_background`, `palette::*`, `calculate_optimal_*` |

## Notes

- Text rendering loads a system font once and **degrades gracefully**: if no
  font is found, labels are skipped rather than panicking.
- License: Apache-2.0.

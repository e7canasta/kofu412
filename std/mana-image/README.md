# mana-image

Dependency-light CPU image utilities for object-detection pipelines: turn frames
into NCHW tensors, and turn model masks back into polygons. Only depends on the
[`image`](https://crates.io/crates/image) crate — no IPC, no ORT, no `mana-types`.

## Design

The crate is split into **mechanisms** (explicit, positional, zero-copy free
functions) and an **ergonomic policy facade** on top of them. Both are public and
stable; the facade simply makes the mechanisms memorable and hard to misuse.

- **Mechanisms**: `preprocess::*`, `crop::*`, `contour::*`, `mask::*`, `geometry::*`.
- **Facade**: [`Preprocessor`], [`Size`], [`Rect`], [`Normalization`], `crop_roi*`.

Normalization is an *injected policy*, not a hard-coded function: the same
letterbox + bilinear mechanism serves YOLO (`[0,1]`) and RF-DETR (ImageNet).

## Quickstart (ergonomic API)

```rust
use mana_image::prelude::*;

// Configure once, reuse the internal scratch buffer across frames.
let mut pp = Preprocessor::yolo(Size::new(640, 640));
let frame = vec![0u8; 320 * 240 * 3]; // tightly-packed RGB8
let tensor = pp.run_rgb_reuse(&frame, Size::new(320, 240)); // zero-copy
assert_eq!(tensor.len(), 3 * 640 * 640);

// RF-DETR is the same call with a different policy.
let rfdetr = Preprocessor::rfdetr(Size::new(576, 576));
let _t = rfdetr.run_rgb(&frame, Size::new(320, 240));
```

The classic free functions remain available for fine-grained control:

```rust
use mana_image::{preprocess_rgb, crop::crop_rgb};

let frame = vec![0u8; 320 * 240 * 3];
let tensor = preprocess_rgb(&frame, 320, 240, 640, 640);
let patch = crop_rgb(&frame, 320, 240, 10, 10, 64, 64);
```

## Capabilities

| Area          | Functions / types                                                            |
|---------------|------------------------------------------------------------------------------|
| Preprocessing | `Preprocessor`, `preprocess_yolo`, `preprocess_rfdetr`, `preprocess_rgb(_into)`, `preprocess_rfdetr_rgb(_into)` |
| ROI cropping  | `crop_roi(_into)`, `crop::crop_rgb(_into)`                                    |
| Contours      | `find_contours`, `find_contours_buffered`                                     |
| Masks         | `rasterize_polygon`, `all_connected_components`, `largest_connected_component`, `count_foreground` |
| Geometry      | `approximate_polygon_dp`, `arc_length`                                        |

## Examples

Runnable gallery (writes PNGs to `[out_dir]`, default current directory):

```bash
cargo run -p mana-image --example preprocess   -- out/
cargo run -p mana-image --example segmentation -- out/
cargo run -p mana-image --example crop_roi     -- out/
```

## Tests

```bash
cargo test -p mana-image        # unit + golden parity + doctests
cargo clippy -p mana-image --all-targets
```

The test suite includes **golden parity tests**: the ergonomic facade is asserted
byte-for-byte identical to the legacy free functions, and the allocating and
zero-copy (`*_into`) paths must agree.

## License

See the workspace license.

[`Preprocessor`]: https://docs.rs/mana-image/latest/mana_image/api/struct.Preprocessor.html
[`Size`]: https://docs.rs/mana-image/latest/mana_image/api/struct.Size.html
[`Rect`]: https://docs.rs/mana-image/latest/mana_image/api/struct.Rect.html
[`Normalization`]: https://docs.rs/mana-image/latest/mana_image/api/enum.Normalization.html

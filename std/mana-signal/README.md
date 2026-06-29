# mana-signal — Signal-conditioning primitives

Shared contract between `mana-brain` and `mana-vision`. This crate owns:

- **Temporal hysteresis** — `Ton`, `Tof`, `Debounce` (PLC timers, wall-clock)
- **Amplitude hysteresis** — `ConfidenceHysteresis` (enter/exit latch)
- **Smoothing** — `Ema`, `alpha_for_rate()`, `ConfidenceAdaptiveEma`
- **Tracking** — `Kalman1D`, `BboxKalman` (constant-velocity motion model)
- **Matching** — `bbox_iou()` (intersection over union), `keypoint_oks()` (COCO)
- **Frame counters** — `FrameCounter` (consecutive), `ConfirmCounter` (M-de-N window)
- **Contour geometry** — `simplify_polyline()` (Douglas-Peucker), `polygon_area()`
- **Posture geometry** — `aspect_ratio()`, `torso_angle_deg()` (fall detection)
- **Motion energy** — `MotionEnergy` (normalized displacement)
- **Zone geometry** — `point_in_polygon()`, `bbox_zone_overlap()`, `centroid_distance()`
- **Outlier rejection** — `median3()`, `rolling_median_5()`, `hampel_filter()`
- **Adaptation** — `ConfidenceGate`, `ConfidenceAdaptiveEma`, `MotionGauge`

## Invariant

Dependencies: `{core, libm}`. Zero domain types (no `PerceptionResult`, no `SceneState`).
Zero bus types (no `PerceptionKey`, no `SceneEvent`). Zero clinical defaults. This crate
stays a pure leaf — bumping it for the brain must never force re-validation of vision.

## Quick start

Add to `Cargo.toml`:

```toml
[dependencies]
mana-signal = { path = "../mana-signal" }
```

Then pick the primitives you need:

```rust
use mana_signal::{Ema, Kalman1D, bbox_iou, Ton};
```

See `examples/` for end-to-end usage patterns.

## For mana-vision (tracker developers)

The tracking pipeline is:

```
raw_detections
  → ConfidenceGate.filter()           // drop low-confidence before anything else
  → bbox_iou(predicted, detected)     // associate with existing tracks
  → BboxKalman.predict_and_update()   // smooth spatial coordinates
  → MotionGauge.classify_2d()         // classify motion state
  → ConfirmCounter.observe()          // M-de-N persistence (tolerates dropouts at 1–2 fps)
```

For contours:

```
raw_mask
  → findContours
  → simplify_polyline(contour, ε)     // reduce 500→20 vertices
  → ConfidenceAdaptiveEma per-vertex  // smooth per-vertex with confidence gating
```

## For mana-brain (FSM developers)

The decision pipeline:

```
ingest: ConfidenceGate.filter()     // stateless floor — drop noise
feed:   Ton.check(condition, dt)    // temporal hysteresis — wall-clock debounce
feed:   ConfidenceHysteresis.update(conf) // amplitude hysteresis — enter/exit latch
feed:   point_in_polygon(centroid, bed_zone) // zone dwell check
```

## Modules

| Module | Key types/functions | Signal axis |
|--------|--------------------|-------------|
| `timer` | `Ton`, `Tof`, `Debounce`, `Timer` | Time |
| `confidence` | `ConfidenceHysteresis` | Amplitude |
| `ema` | `Ema`, `alpha_for_rate()` | Amplitude |
| `kalman` | `Kalman1D` | Position+velocity |
| `bbox_kalman` | `BboxKalman` | 4-axis bbox |
| `frame` | `FrameCounter`, `ConfirmCounter` | Count |
| `iou` | `bbox_iou()` | Matching |
| `oks` | `keypoint_oks()`, `COCO_SIGMAS` | Keypoint matching |
| `polygon` | `simplify_polyline()`, `polygon_area()` | Contour geometry |
| `posture` | `aspect_ratio()`, `torso_angle_deg()` | Body geometry |
| `motion_energy` | `MotionEnergy` | Displacement energy |
| `zone` | `point_in_polygon()`, `bbox_zone_overlap()` | Zone geometry |
| `spike` | `median3()`, `hampel_filter()` | Outlier rejection |
| `adaptive` | `ConfidenceGate`, `ConfidenceAdaptiveEma`, `MotionGauge` | Self-tuning |

## Design notes

- **Frame-persistence lives in vision, not the brain.** The brain samples a slot (portadora),
  not raw frames. `FrameCounter` and `ConfirmCounter` are vision-side. The brain uses
  `Ton` with wall-clock for the equivalent: "confirmed for N milliseconds" instead of
  "confirmed for N frames."

- **Ema in both loops — discipline required.** Vision smooths geometry (coords, confidence).
  Brain smooths decisions (occupancy). Never smooth the same signal axis in both — that
  stacks low-pass filters and creates latency.

- **Velocity-adaptive smoothing is deferred.** At 1–2 fps, Kalman velocity is too noisy
  to gate another filter. Use `ConfidenceAdaptiveEma` (driven by observed detector confidence)
  instead. See `adaptive` module docs.

- **M-de-N, not consecutive, for low frame rates.** `ConfirmCounter` tolerates occasional
  dropouts (occlusion, blanket) that would reset a strict `FrameCounter`.

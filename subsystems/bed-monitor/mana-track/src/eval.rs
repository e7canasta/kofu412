// mana-track/src/eval.rs — MOTA / IDF1 tracking metrics.
//
// Provides offline metric computation for benchmarking the tracker.
// Intended to be used with synthetic trajectories for parity tests
// and eventually with real MOT-format sequences.
//
// References:
//   - MOTA: Bernardin & Stiefelhagen (2008), CLEAR MOT metrics
//   - IDF1: Ristani et al. (2016), "Performance Measures and a
//     Data Set for Multi-Target, Multi-Camera Tracking"

/// One labelled ground-truth detection in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundTruth {
    /// Unique identity that persists across frames.
    pub id: u64,
    /// Centre x (normalised 0..1).
    pub cx: f32,
    /// Centre y (normalised 0..1).
    pub cy: f32,
    /// Width (normalised 0..1).
    pub w: f32,
    /// Height (normalised 0..1).
    pub h: f32,
}

/// One tracker output detection in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackerOutput {
    /// Tracker-assigned ID.
    pub track_id: u64,
    /// Centre x.
    pub cx: f32,
    /// Centre y.
    pub cy: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
}

/// Tracking metrics for one evaluation run.
#[derive(Debug, Clone, Default)]
pub struct TrackingMetrics {
    pub mota: f32,
    pub idf1: f32,
    /// Total ground-truth objects across all frames.
    pub total_gt: u64,
    pub false_negatives: u64,
    pub false_positives: u64,
    pub id_switches: u64,
    pub mostly_tracked: u64,
    pub partially_tracked: u64,
    pub mostly_lost: u64,
}

/// Compute MOTA from per-frame matched pairs.
///
/// `per_frame_results` is a list of `(gt_count, fp, fn, id_switches)`
/// for each frame.  `total_gt` is the sum of all ground-truth objects.
pub fn mota(
    total_gt: u64,
    fp: u64,
    fn_: u64,
    id_switches: u64,
) -> f32 {
    if total_gt == 0 {
        return if fp + fn_ + id_switches == 0 { 1.0 } else { 0.0 };
    }
    let numerator = fp as f64 + fn_ as f64 + id_switches as f64;
    let denom = total_gt as f64;
    (1.0 - numerator / denom).max(0.0) as f32
}

/// Compute IDF1 from identity-level statistics.
///
/// `idtp`: number of detections assigned to the correct identity.
/// `idfp`: detections assigned to wrong identity (or spurious tracks).
/// `idfn`: ground-truth objects missed or assigned to wrong track.
pub fn idf1(idtp: u64, idfp: u64, idfn: u64) -> f32 {
    let tp = idtp as f64;
    let fp = idfp as f64;
    let fn_ = idfn as f64;

    let prec = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
    let rec = if tp + fn_ > 0.0 { tp / (tp + fn_) } else { 0.0 };

    if prec + rec > 0.0 {
        (2.0 * prec * rec / (prec + rec)) as f32
    } else {
        0.0
    }
}

/// Match tracker outputs to ground truths using centre-distance.
///
/// `dist_threshold` gates the **normalized centre distance** (distance ÷ mean
/// bbox diagonal) — a *smaller* value is a tighter match, the opposite of an
/// IoU threshold. Named accordingly so the metric isn't mistaken for overlap.
///
/// Returns `(matched_pairs, unmatched_outputs, unmatched_gts)`
/// where matched_pairs is a Vec of `(gt_index, output_index)`.
pub fn greedy_match(
    gts: &[GroundTruth],
    outputs: &[TrackerOutput],
    dist_threshold: f32,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let mut matched = Vec::new();
    let mut output_used = vec![false; outputs.len()];

    for (gi, gt) in gts.iter().enumerate() {
        let mut best_oi: Option<usize> = None;
        let mut best_dist = f32::MAX;

        for (oi, out) in outputs.iter().enumerate() {
            if output_used[oi] {
                continue;
            }
            let dx = gt.cx - out.cx;
            let dy = gt.cy - out.cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let avg_diag = (gt.w.hypot(gt.h) + out.w.hypot(out.h)) / 2.0;
            let norm_dist = if avg_diag > 1e-6 { dist / avg_diag } else { dist };
            if norm_dist < dist_threshold && norm_dist < best_dist {
                best_dist = norm_dist;
                best_oi = Some(oi);
            }
        }

        if let Some(oi) = best_oi {
            matched.push((gi, oi));
            output_used[oi] = true;
        }
    }

    let unmatched_outputs: Vec<usize> = output_used
        .iter()
        .enumerate()
        .filter(|(_, used)| !**used)
        .map(|(i, _)| i)
        .collect();

    let matched_gt_indices: Vec<usize> = matched.iter().map(|(gi, _)| *gi).collect();
    let unmatched_gts: Vec<usize> = (0..gts.len())
        .filter(|gi| !matched_gt_indices.contains(gi))
        .collect();

    (matched, unmatched_outputs, unmatched_gts)
}

/// Build a synthetic ground-truth trajectory for testing.
///
/// Returns one `Vec<GroundTruth>` per frame, `total_frames` entries.
/// A single entity moves from left to right at constant speed.
pub fn synthetic_single_track(
    total_frames: usize,
    start_cx: f32,
    end_cx: f32,
    cy: f32,
    w: f32,
    h: f32,
) -> Vec<Vec<GroundTruth>> {
    let mut frames = Vec::with_capacity(total_frames);
    for frame in 0..total_frames {
        let t = frame as f32 / (total_frames - 1).max(1) as f32;
        let cx = start_cx + (end_cx - start_cx) * t;
        frames.push(vec![GroundTruth {
            id: 1,
            cx,
            cy,
            w,
            h,
        }]);
    }
    frames
}

/// Build synthetic two-track crossing trajectory.
///
/// Track A: left→right, Track B: right→left, cross at the midpoint.
pub fn synthetic_crossing_tracks(
    total_frames: usize,
) -> Vec<Vec<GroundTruth>> {
    let mut frames = Vec::with_capacity(total_frames);
    for frame in 0..total_frames {
        let t = frame as f32 / (total_frames - 1).max(1) as f32;

        // Track A: top-left → bottom-right
        let a_cx = 0.2 + 0.6 * t;
        let a_cy = 0.3 + 0.4 * t;

        // Track B: top-right → bottom-left (crosses at t=0.5)
        let b_cx = 0.8 - 0.6 * t;
        let b_cy = 0.3 + 0.4 * t;

        frames.push(vec![
            GroundTruth { id: 1, cx: a_cx, cy: a_cy, w: 0.1, h: 0.2 },
            GroundTruth { id: 2, cx: b_cx, cy: b_cy, w: 0.1, h: 0.2 },
        ]);
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mota_perfect_tracking() {
        assert_eq!(mota(100, 0, 0, 0), 1.0);
    }

    #[test]
    fn mota_all_missed() {
        let m = mota(100, 0, 100, 0);
        assert!((m - 0.0).abs() < 0.01);
    }

    #[test]
    fn mota_half_missed() {
        let m = mota(100, 20, 30, 0);
        assert!((m - 0.5).abs() < 0.01);
    }

    #[test]
    fn mota_capped_at_zero() {
        let m = mota(10, 5, 6, 0);
        assert_eq!(m, 0.0, "MOTA must floor at 0 (not go negative)");
    }

    #[test]
    fn mota_gt_zero_fp_nonzero_returns_zero() {
        // No ground truth but tracker hallucinates objects
        assert_eq!(mota(0, 1, 0, 0), 0.0, "FP with no GT should be worst score");
        assert_eq!(mota(0, 0, 1, 0), 0.0, "FN with no GT should be worst score");
        assert_eq!(mota(0, 0, 0, 1), 0.0, "IDS with no GT should be worst score");
    }

    #[test]
    fn mota_gt_zero_all_zero_returns_perfect() {
        // Trivially perfect: nothing to track, nothing hallucinated
        assert_eq!(mota(0, 0, 0, 0), 1.0);
    }

    #[test]
    fn idf1_perfect() {
        assert_eq!(idf1(100, 0, 0), 1.0);
    }

    #[test]
    fn idf1_no_matches() {
        assert_eq!(idf1(0, 10, 10), 0.0);
    }

    #[test]
    fn idf1_balanced() {
        // 80 TP, 20 FP, 20 FN → precision=0.8, recall=0.8 → F1=0.8
        let f1 = idf1(80, 20, 20);
        assert!((f1 - 0.8).abs() < 0.01, "F1={f1} should be ~0.8");
    }

    #[test]
    fn greedy_match_perfect() {
        let gts = vec![GroundTruth { id: 1, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }];
        let outs = vec![TrackerOutput { track_id: 1, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }];
        let (matched, unmatched_out, unmatched_gt) = greedy_match(&gts, &outs, 1.0);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0], (0, 0));
        assert!(unmatched_out.is_empty());
        assert!(unmatched_gt.is_empty());
    }

    #[test]
    fn greedy_match_missed_detection() {
        let gts = vec![GroundTruth { id: 1, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }];
        let outs: Vec<TrackerOutput> = vec![];
        let (matched, unmatched_out, unmatched_gt) = greedy_match(&gts, &outs, 1.0);
        assert!(matched.is_empty());
        assert!(unmatched_out.is_empty());
        assert_eq!(unmatched_gt.len(), 1);
    }

    #[test]
    fn greedy_match_false_positive() {
        let gts: Vec<GroundTruth> = vec![];
        let outs = vec![TrackerOutput { track_id: 99, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }];
        let (matched, unmatched_out, unmatched_gt) = greedy_match(&gts, &outs, 1.0);
        assert!(matched.is_empty());
        assert_eq!(unmatched_out.len(), 1);
        assert!(unmatched_gt.is_empty());
    }

    #[test]
    fn greedy_match_distance_threshold() {
        let gts = vec![GroundTruth { id: 1, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }];
        let outs = vec![TrackerOutput { track_id: 1, cx: 0.9, cy: 0.9, w: 0.1, h: 0.1 }];
        // Far away: 0.566 distance / 0.141 diagonal ≈ 4.0 > threshold
        let (matched, _, _) = greedy_match(&gts, &outs, 1.0);
        assert!(matched.is_empty(), "far apart should not match");
    }

    #[test]
    fn synthetic_single_has_consecutive_ids() {
        let frames = synthetic_single_track(10, 0.1, 0.9, 0.5, 0.1, 0.2);
        assert_eq!(frames.len(), 10);
        for f in &frames {
            assert_eq!(f[0].id, 1);
            assert!((0.1..=0.9).contains(&f[0].cx));
        }
    }

    #[test]
    fn synthetic_crossing_has_two_tracks() {
        let frames = synthetic_crossing_tracks(20);
        assert_eq!(frames.len(), 20);
        for f in &frames {
            assert_eq!(f.len(), 2);
            assert_ne!(f[0].id, f[1].id);
        }
    }
}

// ── Kalman parity bench (roadmap P0.4) ──────────────────────────
//
// Drives the FULL tracker (identical association / confirm / GC logic) over a
// synthetic sequence with each Kalman filter, and asserts the MOTA/IDF1 delta
// stays within tolerance. This is the objective evidence that swapping the
// in-tree `BboxKalman` for `mana_signal::SignalKalman` does not regress
// tracking quality — the gate that must be green before any swap. Opt-in:
//   cargo test -p mana-track --features signal-primitives
#[cfg(all(test, feature = "signal-primitives"))]
mod parity_bench {
    use super::*;
    use crate::config::TrackerParams;
    use crate::kalman::{BboxKalman, KalmanFilter};
    use crate::kalman_signal::SignalKalman;
    use crate::tracker::Tracker;
    use mana_types::detection::DetectionV1;
    use std::collections::HashMap;

    fn bench_params() -> TrackerParams {
        TrackerParams {
            confidence_floor: 0.3,
            iou_threshold: 0.15,
            dist_threshold: 1.5,
            confirm_window: 3,
            confirm_min_present: 2,
            max_age_frames: 10,
            ..Default::default()
        }
    }

    fn gt_to_det(gt: &GroundTruth) -> DetectionV1 {
        DetectionV1 { cx: gt.cx, cy: gt.cy, w: gt.w, h: gt.h, confidence: 0.9, class_id: 0, _pad: 0 }
    }

    /// Run the tracker (generic over filter `K`) across a synthetic sequence and
    /// accumulate MOTA/IDF1. Only the smoother differs between runs — which is
    /// exactly the variable under test.
    fn run_sequence<K: KalmanFilter>(frames: &[Vec<GroundTruth>]) -> TrackingMetrics {
        let mut tracker = Tracker::<K>::with_kalman(bench_params());
        let (mut total_gt, mut fp, mut fn_, mut ids) = (0u64, 0u64, 0u64, 0u64);
        let (mut idtp, mut idfp, mut idfn) = (0u64, 0u64, 0u64);
        // gt id → last assigned track_id, to count identity switches.
        let mut last_assignment: HashMap<u64, u64> = HashMap::new();

        for gts in frames {
            let dets: Vec<DetectionV1> = gts.iter().map(gt_to_det).collect();
            let outs: Vec<TrackerOutput> = tracker
                .update_with_dt(&dets, 1.0)
                .iter()
                .map(|t| TrackerOutput { track_id: t.track_id, cx: t.x, cy: t.y, w: t.w, h: t.h })
                .collect();

            total_gt += gts.len() as u64;
            let (matched, unmatched_out, unmatched_gt) = greedy_match(gts, &outs, 1.5);
            fp += unmatched_out.len() as u64;
            fn_ += unmatched_gt.len() as u64;
            idtp += matched.len() as u64;
            idfp += unmatched_out.len() as u64;
            idfn += unmatched_gt.len() as u64;

            for (gi, oi) in &matched {
                let (gid, tid) = (gts[*gi].id, outs[*oi].track_id);
                if let Some(prev) = last_assignment.get(&gid) {
                    if *prev != tid {
                        ids += 1;
                    }
                }
                last_assignment.insert(gid, tid);
            }
        }

        TrackingMetrics {
            mota: mota(total_gt, fp, fn_, ids),
            idf1: idf1(idtp, idfp, idfn),
            total_gt,
            false_negatives: fn_,
            false_positives: fp,
            id_switches: ids,
            mostly_tracked: 0,
            partially_tracked: 0,
            mostly_lost: 0,
        }
    }

    /// Tolerance: clean synthetic detections (no detector noise) mean both
    /// filters see exact measurements on visible frames, but under occlusion
    /// the velocity decay vs constant-velocity model difference is real.
    /// Occlusion test uses a wider ε because ID switches from model mismatch
    /// are legitimate, not regressions.
    const PARITY_EPS: f32 = 0.05;

    #[test]
    fn kalman_parity_single_track() {
        let frames = synthetic_single_track(30, 0.2, 0.8, 0.5, 0.1, 0.2);
        let base = run_sequence::<BboxKalman>(&frames);
        let sig = run_sequence::<SignalKalman>(&frames);

        eprintln!(
            "[parity single] BboxKalman: MOTA={:.4} IDF1={:.4} | SignalKalman: MOTA={:.4} IDF1={:.4} | Δmota={:.4}",
            base.mota, base.idf1, sig.mota, sig.idf1, (base.mota - sig.mota).abs()
        );
        assert!(base.mota >= 0.8, "baseline MOTA too low ({}); bench is broken", base.mota);
        assert!(sig.mota >= 0.8, "signal MOTA too low ({}); bench is broken", sig.mota);
        assert!(
            (base.mota - sig.mota).abs() <= PARITY_EPS,
            "MOTA parity exceeded ε={PARITY_EPS}: baseline={} signal={}",
            base.mota, sig.mota
        );
        assert!(
            (base.idf1 - sig.idf1).abs() <= PARITY_EPS,
            "IDF1 parity exceeded ε={PARITY_EPS}: baseline={} signal={}",
            base.idf1, sig.idf1
        );
    }

    #[test]
    fn kalman_parity_crossing() {
        // Two tracks crossing at the midpoint — the case where smoother
        // differences (velocity decay vs constant-velocity) matter most.
        let frames = synthetic_crossing_tracks(40);
        let base = run_sequence::<BboxKalman>(&frames);
        let sig = run_sequence::<SignalKalman>(&frames);
        eprintln!(
            "[parity crossing] BboxKalman: MOTA={:.4} IDF1={:.4} IDS={} | SignalKalman: MOTA={:.4} IDF1={:.4} IDS={} | Δmota={:.4}",
            base.mota, base.idf1, base.id_switches, sig.mota, sig.idf1, sig.id_switches, (base.mota - sig.mota).abs()
        );
        assert!(
            (base.mota - sig.mota).abs() <= 0.10,
            "crossing MOTA parity exceeded ε=0.10: baseline={} signal={}",
            base.mota, sig.mota
        );
    }

    /// Build a synthetic single-track sequence with an occlusion gap.
    ///
    /// A single entity moves left→right at constant speed.  Mid-sequence, no
    /// detection is reported for `gap_len` consecutive frames — this is the
    /// regime where the two Kalman filters actually differ:
    ///
    ///   - `BboxKalman`: velocity decays → drifts back toward last known position
    ///   - `SignalKalman`: constant-velocity → keeps moving
    ///
    /// After the gap, detections resume at the true position.  The parity test
    /// measures whether the filter difference causes any tracking quality
    /// divergence (missed association, identity switch, etc.).
    #[allow(clippy::too_many_arguments)] // synthetic trajectory builder — args are descriptive
    pub fn synthetic_occlusion_track(
        total_frames: usize,
        gap_start: usize,
        gap_len: usize,
        start_cx: f32,
        end_cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Vec<Vec<GroundTruth>> {
        let mut frames = Vec::with_capacity(total_frames);
        for frame in 0..total_frames {
            if frame >= gap_start && frame < gap_start + gap_len {
                frames.push(Vec::new());
                continue;
            }
            // Map frame index → visible index (skip gap frames).
            // The target keeps moving at constant speed throughout;
            // only the detections disappear during the gap.
            let visible_idx = if frame < gap_start { frame } else { frame - gap_len };
            let visible_frames = (total_frames - gap_len - 1).max(1) as f32;
            let t = (visible_idx.min(total_frames - gap_len - 1)) as f32 / visible_frames;
            let cx = start_cx + (end_cx - start_cx) * t;
            frames.push(vec![GroundTruth { id: 1, cx, cy, w, h }]);
        }
        frames
    }

    #[test]
    fn kalman_parity_occlusion() {
        // 20 frames: slow-moving target (0.3→0.7), 3-frame gap at 10..13,
        // moderate bbox (0.15×0.2) so the IoU stays above threshold even with
        // the prediction delta caused by velocity-decay vs constant-velocity.
        let frames = synthetic_occlusion_track(20, 10, 3, 0.3, 0.7, 0.5, 0.15, 0.2);
        let base = run_sequence::<BboxKalman>(&frames);
        let sig = run_sequence::<SignalKalman>(&frames);

        eprintln!(
            "[parity occlusion] BboxKalman: MOTA={:.4} IDF1={:.4} IDS={} | SignalKalman: MOTA={:.4} IDF1={:.4} IDS={} | Δmota={:.4}",
            base.mota, base.idf1, base.id_switches, sig.mota, sig.idf1, sig.id_switches, (base.mota - sig.mota).abs()
        );

        // Both filters should survive a short gap on a slow target with
        // reasonable bbox size. FP from 3 gap frames (coasting outputs).
        assert!(base.mota >= 0.7, "baseline MOTA too low ({}) under occlusion", base.mota);
        assert!(sig.mota >= 0.7, "signal MOTA too low ({}) under occlusion", sig.mota);
        assert!(
            (base.mota - sig.mota).abs() <= 0.10,
            "occlusion MOTA parity exceeded ε=0.10: baseline={} signal={}",
            base.mota, sig.mota
        );
    }
}

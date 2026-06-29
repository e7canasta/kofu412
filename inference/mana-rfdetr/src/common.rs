// mana-rfdetr/src/common.rs — Shared functions for all DETR decoders.
// =====================================================================

/// Numerically stable sigmoid.
pub(crate) fn sigmoid_one(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

pub(crate) fn sigmoid(data: &[f32]) -> Vec<f32> {
    data.iter().map(|&x| sigmoid_one(x)).collect()
}

/// Select top-k candidates across all (query, class) pairs.
pub(crate) fn select_global_topk(
    scores: &[f32],
    num_queries: usize,
    num_classes: usize,
    max_det: usize,
) -> Vec<(f32, usize, usize)> {
    let total = num_queries * num_classes;
    if scores.len() < total || max_det == 0 {
        return Vec::new();
    }

    let mut pairs: Vec<(u64, f32, usize, usize)> = Vec::with_capacity(total);
    for q in 0..num_queries {
        let row_off = q * num_classes;
        for c in 0..num_classes {
            let s = scores[row_off + c];
            if s > 0.0 {
                pairs.push((s.to_bits() as u64, s, q, c));
            }
        }
    }

    pairs.sort_unstable_by_key(|p| core::cmp::Reverse(p.0));
    pairs.into_iter().take(max_det).map(|(_, s, q, c)| (s, c, q)).collect()
}

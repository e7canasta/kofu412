//! Spike/outlier rejection filters.
//!
//! At 1–2 fps, one bad detection is 50–100% of a second of data.
//! Rejecting it before it feeds the EMA / Kalman chain is critical.

/// Median-of-3 filter — rejects single-frame spikes.
///
/// On each call, the caller provides the current sample and the two
/// previous raw values. The filter returns the median of the three.
/// A spike (one value far from the other two) is dropped silently.
///
/// This is the simplest robust filter that survives at 1–2 fps.
/// For longer windows, a rolling-median or Hampel filter is preferred.
///
/// # Example
///
/// ```ignore
/// let filtered = median3(new_value, prev1, prev2);
/// ```
#[must_use]
pub fn median3(a: f32, b: f32, c: f32) -> f32 {
    if a > b { if b > c { b } else if a > c { c } else { a } }
    else if a > c { a } else if b > c { c } else { b }
}

/// Rolling-median filter with a configurable window stored as a
/// caller-managed ring buffer.
///
/// At 1–2 fps, a window of 5 is typical — enough to reject 1–2
/// consecutive bad frames without introducing excessive lag.
///
/// The caller is responsible for storing the ring buffer and
/// providing it on each call.
#[must_use]
pub fn rolling_median_5(values: &[f32; 5]) -> f32 {
    // Sort a small fixed-size array — insertion-like selection.
    let mut copy = *values;
    copy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    copy[2] // median of 5
}

/// Hampel identifier: returns `Some(value)` if `sample` is within
/// `k` median-absolute-deviations of the sliding median, `None`
/// otherwise. `k = 3.0` is the standard outlier threshold.
///
/// This is more robust than simple median because it adapts to the
/// local scale of the signal. Use when the signal variance changes
/// (e.g. slow vs. fast motion).
#[must_use]
pub fn hampel_filter(sample: f32, values: &[f32; 5], k: f32) -> Option<f32> {
    let median = rolling_median_5(values);
    let mut abs_devs = [0.0f32; 5];
    for (i, &v) in values.iter().enumerate() {
        abs_devs[i] = (v - median).abs();
    }
    abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mad = abs_devs[2]; // median absolute deviation
    let threshold = k * (mad.max(0.001)); // floor to avoid div-by-zero

    if (sample - median).abs() <= threshold { Some(sample) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median3_middle() {
        assert_eq!(median3(1.0, 2.0, 3.0), 2.0);
    }

    #[test]
    fn median3_out_of_order() {
        assert_eq!(median3(3.0, 1.0, 2.0), 2.0);
    }

    #[test]
    fn median3_rejects_spike() {
        // Spike: 999, but the other two are ~10
        assert_eq!(median3(999.0, 10.0, 11.0), 11.0);
    }

    #[test]
    fn rolling_median_5_sorted() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(rolling_median_5(&v), 3.0);
    }

    #[test]
    fn rolling_median_5_unsorted() {
        let v = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(rolling_median_5(&v), 3.0);
    }

    #[test]
    fn hampel_passes_normal() {
        let v = [9.0, 10.0, 11.0, 10.0, 9.0];
        assert!(hampel_filter(10.0, &v, 3.0).is_some());
    }

    #[test]
    fn hampel_rejects_spike() {
        let v = [10.0; 5];
        assert!(hampel_filter(500.0, &v, 3.0).is_none());
    }
}

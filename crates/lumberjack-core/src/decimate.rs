//! Reducing long traces to a drawable number of points without hiding spikes.

/// Split `y` into `buckets` contiguous runs and keep each run's minimum and
/// maximum (in sample order). The resulting line looks identical to the full
/// trace at screen resolution, including isolated excursions.
///
/// Returns `[x, y]` pairs where x comes from `x`.
pub fn min_max(x: &[f64], y: &[f64], buckets: usize) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    if buckets == 0 || n <= buckets * 2 {
        return (0..n).map(|i| [x[i], y[i]]).collect();
    }
    let mut out = Vec::with_capacity(buckets * 2);
    for b in 0..buckets {
        let start = b * n / buckets;
        let end = (b + 1) * n / buckets;
        if start == end {
            continue;
        }
        let (mut lo, mut hi) = (start, start);
        for i in start..end {
            if y[i] < y[lo] {
                lo = i;
            }
            if y[i] > y[hi] {
                hi = i;
            }
        }
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        out.push([x[a], y[a]]);
        if a != b {
            out.push([x[b], y[b]]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_spikes() {
        let x: Vec<f64> = (0..10_000).map(f64::from).collect();
        let mut y = vec![0.0; 10_000];
        y[4321] = 100.0;
        let pts = min_max(&x, &y, 100);
        assert!(pts.len() <= 200);
        assert!(pts.contains(&[4321.0, 100.0]));
    }

    #[test]
    fn short_input_passes_through() {
        let pts = min_max(&[0.0, 1.0], &[5.0, 6.0], 100);
        assert_eq!(pts, vec![[0.0, 5.0], [1.0, 6.0]]);
    }
}

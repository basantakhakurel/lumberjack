//! Basic descriptive statistics.

pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Sample variance with `n - 1` denominator.
pub fn variance(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean(x);
    x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64
}

pub fn sd(x: &[f64]) -> f64 {
    variance(x).sqrt()
}

pub fn sorted(x: &[f64]) -> Vec<f64> {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

/// Quantile of already-sorted data using linear interpolation (R type 7,
/// NumPy default).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * q.clamp(0.0, 1.0);
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Nearest-rank quantile: the sorted value at `ceil(q · n) − 1`, with
/// no interpolation. Used for the median so summaries match Tracer's output.
pub fn quantile_nearest_rank(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let i = ((q.clamp(0.0, 1.0) * n as f64).ceil() as usize).clamp(1, n) - 1;
    sorted[i]
}

/// Shortest interval containing `round(prob * n)` sorted samples. This is the
/// same definition Tracer uses, so intervals match its output exactly.
pub fn hpd_sorted(sorted: &[f64], prob: f64) -> (f64, f64) {
    let n = sorted.len();
    let k = ((prob * n as f64).round() as usize).clamp(1, n.max(1));
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let start = (0..=n - k)
        .min_by(|&a, &b| {
            (sorted[a + k - 1] - sorted[a]).total_cmp(&(sorted[b + k - 1] - sorted[b]))
        })
        .unwrap_or(0);
    (sorted[start], sorted[start + k - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_r_type7() {
        let s = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile_sorted(&s, 0.5), 2.5);
        assert_eq!(quantile_sorted(&s, 0.0), 1.0);
        assert_eq!(quantile_sorted(&s, 1.0), 4.0);
        assert!((quantile_sorted(&s, 0.25) - 1.75).abs() < 1e-12);
    }

    #[test]
    fn hpd_picks_shortest_window() {
        let s = [0.0, 10.0, 10.5, 11.0, 11.2, 30.0];
        assert_eq!(hpd_sorted(&s, 0.66), (10.0, 11.2));
    }
}

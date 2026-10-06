//! Gaussian kernel density estimation on a regular grid.

use crate::stats;

#[derive(Debug, Clone)]
pub struct Density {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub bandwidth: f64,
}

/// Silverman's rule of thumb: 0.9 · min(sd, IQR/1.34) · n^(-1/5).
pub fn silverman_bandwidth(sorted: &[f64]) -> f64 {
    let n = sorted.len() as f64;
    let sd = stats::sd(sorted);
    let iqr = stats::quantile_sorted(sorted, 0.75) - stats::quantile_sorted(sorted, 0.25);
    let spread = if iqr > 0.0 { sd.min(iqr / 1.34) } else { sd };
    0.9 * spread * n.powf(-0.2)
}

/// Gaussian KDE evaluated at `points` grid points spanning the data ±3
/// bandwidths. Samples are linearly binned onto the grid first, so the cost is
/// O(n + points · kernel width) regardless of sample count.
pub fn gaussian_kde(x: &[f64], points: usize) -> Option<Density> {
    let finite: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 || points < 2 {
        return None;
    }
    let sorted = stats::sorted(&finite);
    let h = silverman_bandwidth(&sorted);
    if h.is_nan() || h <= 0.0 {
        return None;
    }
    let lo = sorted[0] - 3.0 * h;
    let hi = sorted[sorted.len() - 1] + 3.0 * h;
    let dx = (hi - lo) / (points - 1) as f64;

    let mut bins = vec![0.0; points];
    for v in &finite {
        let pos = (v - lo) / dx;
        let i = (pos.floor() as usize).min(points - 2);
        let frac = pos - i as f64;
        bins[i] += 1.0 - frac;
        bins[i + 1] += frac;
    }

    let reach = ((4.0 * h / dx).ceil() as usize).min(points - 1);
    let kernel: Vec<f64> = (0..=reach)
        .map(|k| (-0.5 * (k as f64 * dx / h).powi(2)).exp())
        .collect();
    let norm = 1.0 / (finite.len() as f64 * h * (2.0 * std::f64::consts::PI).sqrt());

    let y = (0..points)
        .map(|i| {
            let from = i.saturating_sub(reach);
            let to = (i + reach).min(points - 1);
            (from..=to)
                .map(|j| bins[j] * kernel[i.abs_diff(j)])
                .sum::<f64>()
                * norm
        })
        .collect();
    let x = (0..points).map(|i| lo + i as f64 * dx).collect();
    Some(Density { x, y, bandwidth: h })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tiny deterministic RNG for tests (no `rand` dependency).
    pub struct Lcg(pub u64);

    impl Lcg {
        pub fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        pub fn normal(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn density_integrates_to_one_and_peaks_at_zero() {
        let mut rng = Lcg(3);
        let x: Vec<f64> = (0..5000).map(|_| rng.normal()).collect();
        let d = gaussian_kde(&x, 512).unwrap();
        let dx = d.x[1] - d.x[0];
        let area: f64 = d.y.iter().sum::<f64>() * dx;
        assert!((area - 1.0).abs() < 0.01, "area {area}");
        let peak = d.x[d
            .y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0];
        assert!(peak.abs() < 0.2, "peak at {peak}");
    }
}

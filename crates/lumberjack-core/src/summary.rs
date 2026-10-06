//! Per-trace summary statistics.

use crate::ess::chain_ess;
use crate::stats;

#[derive(Debug, Clone, PartialEq)]
pub struct NumericSummary {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub stderr_mean: f64,
    /// Median, using the nearest-rank (non-interpolated) definition.
    pub median: f64,
    pub min: f64,
    pub max: f64,
    /// 95% highest posterior density interval.
    pub hpd95: (f64, f64),
    /// 95% equal-tailed credible interval (2.5% and 97.5% quantiles).
    pub cpd95: (f64, f64),
    /// Autocorrelation time in samples.
    pub act: f64,
    /// Single-chain ESS, see [`crate::ess::chain_ess`].
    pub ess: f64,
}

impl NumericSummary {
    pub fn new(x: &[f64]) -> Self {
        let sorted = stats::sorted(x);
        let e = chain_ess(x);
        NumericSummary {
            n: x.len(),
            mean: stats::mean(x),
            sd: stats::sd(x),
            stderr_mean: e.stderr_mean,
            median: stats::quantile_nearest_rank(&sorted, 0.5),
            min: sorted.first().copied().unwrap_or(f64::NAN),
            max: sorted.last().copied().unwrap_or(f64::NAN),
            hpd95: stats::hpd_sorted(&sorted, 0.95),
            cpd95: (
                stats::quantile_sorted(&sorted, 0.025),
                stats::quantile_sorted(&sorted, 0.975),
            ),
            act: e.act,
            ess: e.ess,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CategoricalSummary {
    pub n: usize,
    /// (level, count), most frequent first.
    pub counts: Vec<(String, usize)>,
}

impl CategoricalSummary {
    pub fn new(levels: &[String], codes: &[u32]) -> Self {
        let mut counts = vec![0usize; levels.len()];
        for &c in codes {
            counts[c as usize] += 1;
        }
        let mut counts: Vec<(String, usize)> = levels.iter().cloned().zip(counts).collect();
        counts.retain(|(_, c)| *c > 0);
        counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        CategoricalSummary {
            n: codes.len(),
            counts,
        }
    }

    pub fn mode(&self) -> Option<&str> {
        self.counts.first().map(|(l, _)| l.as_str())
    }
}

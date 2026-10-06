//! Rank-normalized convergence diagnostics from
//! Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021),
//! "Rank-normalization, folding, and localization: An improved R̂ for
//! assessing convergence of MCMC", Bayesian Analysis 16(2).
//!
//! Results match the R `posterior` package (`rhat`, `ess_bulk`, `ess_tail`).

use crate::ess::ess_multichain;
use crate::stats;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Convergence {
    /// Rank-normalized split R̂ (max of bulk and folded/tail versions).
    pub rhat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
}

/// Compute R̂, bulk-ESS and tail-ESS for one parameter across chains.
///
/// Chains of unequal length are truncated to the shortest one (from the
/// start, so the most recent samples are discarded), as is conventional.
pub fn convergence(chains: &[&[f64]]) -> Convergence {
    let n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let chains: Vec<&[f64]> = chains.iter().map(|c| &c[..n]).collect();
    Convergence {
        rhat: rhat(&chains),
        ess_bulk: ess_bulk(&chains),
        ess_tail: ess_tail(&chains),
    }
}

pub fn rhat(chains: &[&[f64]]) -> f64 {
    let split = split_chains(chains);
    let bulk = rhat_basic(&as_slices(&z_scale(&split)));
    let all: Vec<f64> = chains.iter().flat_map(|c| c.iter().copied()).collect();
    let med = stats::quantile_sorted(&stats::sorted(&all), 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|c| c.iter().map(|v| (v - med).abs()).collect())
        .collect();
    let tail = rhat_basic(&as_slices(&z_scale(&folded)));
    if bulk.is_nan() || tail.is_nan() {
        f64::NAN
    } else {
        bulk.max(tail)
    }
}

pub fn ess_bulk(chains: &[&[f64]]) -> f64 {
    let split = split_chains(chains);
    ess_multichain(&as_slices(&z_scale(&split)))
}

pub fn ess_tail(chains: &[&[f64]]) -> f64 {
    let lo = ess_quantile(chains, 0.05);
    let hi = ess_quantile(chains, 0.95);
    // Undefined if either tail is (e.g. a binary trace); f64::min would hide that.
    if lo.is_nan() || hi.is_nan() {
        f64::NAN
    } else {
        lo.min(hi)
    }
}

/// ESS for estimating the `prob` quantile.
pub fn ess_quantile(chains: &[&[f64]], prob: f64) -> f64 {
    let split = split_chains(chains);
    let all: Vec<f64> = split.iter().flatten().copied().collect();
    let q = stats::quantile_sorted(&stats::sorted(&all), prob);
    let ind: Vec<Vec<f64>> = split
        .iter()
        .map(|c| c.iter().map(|&v| f64::from(u8::from(v <= q))).collect())
        .collect();
    ess_multichain(&as_slices(&ind))
}

/// Classic potential scale reduction factor on given chains.
pub fn rhat_basic(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    let n = chains.first().map_or(0, |c| c.len());
    if m < 2 || n < 2 || chains.iter().flat_map(|c| c.iter()).any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let means: Vec<f64> = chains.iter().map(|c| stats::mean(c)).collect();
    let within = chains.iter().map(|c| stats::variance(c)).sum::<f64>() / m as f64;
    let between = n as f64 * stats::variance(&means);
    if within <= 0.0 {
        return f64::NAN;
    }
    ((between / within + n as f64 - 1.0) / n as f64).sqrt()
}

/// Split each chain in half; a middle sample of an odd-length chain is dropped.
pub fn split_chains(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    chains
        .iter()
        .flat_map(|c| {
            let n = c.len();
            if n < 2 {
                return vec![c.to_vec()];
            }
            let half = n / 2;
            vec![c[..half].to_vec(), c[n - half..].to_vec()]
        })
        .collect()
}

/// How tied values are ranked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ties {
    /// Tied draws share their average rank (R's `rank()` default; used by
    /// `posterior`, ArviZ and bayesplot).
    Average,
    /// Ties are broken in a random (seeded) order. If the chains agree, the
    /// ranks are then an exactly uniform permutation, which keeps rank
    /// plots meaningful for discrete traces.
    Random(u64),
}

/// Ranks (1-based) of every draw among all chains pooled, returned per chain.
pub fn pooled_ranks_with(chains: &[&[f64]], ties: Ties) -> Vec<Vec<f64>> {
    let Ties::Random(seed) = ties else {
        return pooled_ranks(chains);
    };
    let all: Vec<f64> = chains.iter().flat_map(|c| c.iter().copied()).collect();
    let mut rng = crate::ecdf::SplitMix64(seed);
    let keys: Vec<u64> = (0..all.len()).map(|_| rng.next_u64()).collect();
    let mut idx: Vec<usize> = (0..all.len()).collect();
    idx.sort_by(|&a, &b| all[a].total_cmp(&all[b]).then(keys[a].cmp(&keys[b])));
    let mut ranks = vec![0.0; all.len()];
    for (r, &i) in idx.iter().enumerate() {
        ranks[i] = (r + 1) as f64;
    }
    split_like(&ranks, chains)
}

fn split_like(pooled: &[f64], chains: &[&[f64]]) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(chains.len());
    let mut offset = 0;
    for c in chains {
        out.push(pooled[offset..offset + c.len()].to_vec());
        offset += c.len();
    }
    out
}

/// Ranks (1-based, ties averaged) of every draw among all chains pooled,
/// returned per chain.
pub fn pooled_ranks(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    let all: Vec<f64> = chains.iter().flat_map(|c| c.iter().copied()).collect();
    let s = all.len();
    let mut idx: Vec<usize> = (0..s).collect();
    idx.sort_by(|&a, &b| all[a].total_cmp(&all[b]));
    let mut ranks = vec![0.0; s];
    let mut i = 0;
    while i < s {
        let mut j = i;
        while j + 1 < s && all[idx[j + 1]] == all[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            ranks[k] = avg;
        }
        i = j + 1;
    }
    split_like(&ranks, chains)
}

/// Rank-normalize all draws jointly: Φ⁻¹((r − 3/8) / (S + 1/4)), with
/// average ranks for ties.
pub fn z_scale(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let s = chains.iter().map(Vec::len).sum::<usize>() as f64;
    pooled_ranks(&as_slices(chains))
        .into_iter()
        .map(|c| {
            c.iter()
                .map(|r| inv_norm_cdf((r - 0.375) / (s + 0.25)))
                .collect()
        })
        .collect()
}

/// Per-chain histograms of pooled ranks (Vehtari et al. 2021, §4.1). If the
/// chains have mixed, every chain's ranks are uniform, so each bin should hold
/// about `expected` draws.
#[derive(Debug, Clone, PartialEq)]
pub struct RankHistogram {
    pub bins: usize,
    /// `counts[chain][bin]`.
    pub counts: Vec<Vec<f64>>,
    /// Draws per bin expected under uniform ranks.
    pub expected: f64,
    /// Approximate 99% interval for one bin's count under uniform ranks
    /// (normal approximation to Binomial(n, 1/bins)).
    pub band: (f64, f64),
}

/// Chains of unequal length are truncated to the shortest, as in [`convergence`].
pub fn rank_histograms(chains: &[&[f64]], bins: usize, ties: Ties) -> RankHistogram {
    let n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let bins = bins.max(1);
    let chains: Vec<&[f64]> = chains.iter().map(|c| &c[..n]).collect();
    let total = (n * chains.len()) as f64;
    // Bin edges i·S/bins over (0, S], as numpy.histogram(range=(0, S)) does.
    let counts = pooled_ranks_with(&chains, ties)
        .iter()
        .map(|ranks| {
            let mut h = vec![0.0; bins];
            for r in ranks {
                let b = ((r * bins as f64 / total) as usize).min(bins - 1);
                h[b] += 1.0;
            }
            h
        })
        .collect();
    let p = 1.0 / bins as f64;
    let expected = n as f64 * p;
    let half = 2.575_829_303_548_901 * (n as f64 * p * (1.0 - p)).sqrt();
    RankHistogram {
        bins,
        counts,
        expected,
        band: ((expected - half).max(0.0), expected + half),
    }
}

fn as_slices(v: &[Vec<f64>]) -> Vec<&[f64]> {
    v.iter().map(Vec::as_slice).collect()
}

/// Inverse standard normal CDF (Acklam's algorithm, relative error < 1.2e-9,
/// far below what rank normalization needs).
pub fn inv_norm_cdf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_normal_known_values() {
        assert!(inv_norm_cdf(0.5).abs() < 1e-9);
        assert!((inv_norm_cdf(0.975) - 1.959963984540054).abs() < 1e-6);
        assert!((inv_norm_cdf(0.001) + 3.090232306167813).abs() < 1e-6);
    }

    #[test]
    fn split_drops_middle_of_odd_chain() {
        let c = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(split_chains(&[&c]), vec![vec![1.0, 2.0], vec![4.0, 5.0]]);
    }

    #[test]
    fn pooled_ranks_average_ties() {
        let a = [3.0, 1.0];
        let b = [1.0, 2.0];
        assert_eq!(
            pooled_ranks(&[&a, &b]),
            vec![vec![4.0, 1.5], vec![1.5, 3.0]]
        );
    }

    #[test]
    fn rank_histograms_are_flat_for_mixed_chains_and_skewed_otherwise() {
        let mut rng = crate::kde::tests::Lcg(11);
        let a: Vec<f64> = (0..4000).map(|_| rng.normal()).collect();
        let b: Vec<f64> = (0..4000).map(|_| rng.normal()).collect();
        let h = rank_histograms(&[&a, &b], 20, Ties::Average);
        assert_eq!(h.expected, 200.0);
        for c in &h.counts {
            assert_eq!(c.iter().sum::<f64>(), 4000.0);
            assert!(
                c.iter()
                    .all(|&v| v >= h.band.0 - 15.0 && v <= h.band.1 + 15.0)
            );
        }
        // A chain shifted upwards takes all the high ranks.
        let shifted: Vec<f64> = b.iter().map(|v| v + 5.0).collect();
        let h = rank_histograms(&[&a, &shifted], 20, Ties::Average);
        assert_eq!(h.counts[0][19], 0.0);
        assert_eq!(h.counts[1][0], 0.0);
    }

    #[test]
    fn random_ties_give_a_permutation() {
        let a = [1.0, 1.0, 2.0];
        let b = [1.0, 2.0, 2.0];
        let r = pooled_ranks_with(&[&a, &b], Ties::Random(3));
        let mut all: Vec<f64> = r.concat();
        all.sort_by(f64::total_cmp);
        assert_eq!(all, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Ties are only reordered among themselves.
        assert!(r[0][2] > 3.0 && r[1][0] <= 3.0);
    }

    #[test]
    fn rhat_flags_disagreeing_chains() {
        let a: Vec<f64> = (0..500).map(|i| (i as f64 * 0.37).sin()).collect();
        let b: Vec<f64> = a.iter().map(|v| v + 3.0).collect();
        assert!(rhat(&[&a, &a]) < 1.05);
        assert!(rhat(&[&a, &b]) > 1.5);
    }
}

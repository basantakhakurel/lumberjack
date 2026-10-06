//! ECDF-difference plots of pooled ranks with simultaneous confidence bands,
//! following Säilynoja, Bürkner & Vehtari (2022), "Graphical test for discrete
//! uniformity and its applications in goodness-of-fit evaluation and multiple
//! sample comparison", Statistics and Computing 32:32. This is what
//! `bayesplot::mcmc_rank_ecdf(plot_diff = TRUE)` draws.
//!
//! All draws from `L` chains of length `N` are ranked together. If the
//! chains sample the same distribution, each chain's ranks are a uniformly
//! random `N`-subset of `1..=L·N`, so the number of them at or below rank `k`
//! is hypergeometric. The band at each evaluation point is a central
//! interval of that distribution at level `1 − γ`, where `γ` is reduced
//! (by simulation) until all `K` points and all chains are covered
//! *simultaneously* with probability `prob`.

use rayon::prelude::*;

use crate::diagnostics::Ties;
use crate::stats;

/// Number of null simulations used to calibrate γ (as in bayesplot).
pub const DEFAULT_SIMULATIONS: usize = 1000;

/// Fixed seed so that bands and random tie-breaking are reproducible.
pub const SEED: u64 = 0x5EED_EC0F;

#[derive(Debug, Clone, PartialEq)]
pub struct EcdfDifference {
    /// Evaluation points `i / K`, `i = 0..=K`.
    pub z: Vec<f64>,
    /// `diff[chain][i] = ECDF_chain(z_i) − z_i`.
    pub diff: Vec<Vec<f64>>,
    /// Simultaneous band, on the same difference scale.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// Pointwise level used for the band (after the simultaneous adjustment).
    pub gamma: f64,
    /// Whether each chain's curve leaves the band anywhere.
    pub outside: Vec<bool>,
}

/// SplitMix64: tiny, fast, good enough for permutations.
pub(crate) struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n` (Lemire's multiply-shift; bias < 2⁻³²·n).
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }
}

/// Hypergeometric distribution of the number of white balls when drawing `k`
/// balls from an urn with `white` white and `black` black balls (R's
/// `phyper(x, m = white, n = black, k)`), tabulated over its support.
pub struct Hypergeometric {
    lo: usize,
    /// `cdf[j] = P(X <= lo + j)`.
    cdf: Vec<f64>,
    /// `sf[j] = P(X >= lo + j)`, computed separately for upper-tail accuracy.
    sf: Vec<f64>,
}

impl Hypergeometric {
    pub fn new(white: usize, black: usize, k: usize) -> Self {
        let lo = k.saturating_sub(black);
        let hi = k.min(white);
        // Unnormalized pmf by the ratio recursion
        // p(x+1)/p(x) = (W − x)(k − x) / ((x + 1)(B − k + x + 1)),
        // started at the mode so nothing overflows; tails underflow to 0.
        let (w, b, kf) = (white as f64, black as f64, k as f64);
        let mode = (((kf + 1.0) * (w + 1.0) / (w + b + 2.0)).floor() as usize).clamp(lo, hi);
        let mut pmf = vec![0.0; hi - lo + 1];
        pmf[mode - lo] = 1.0;
        for x in mode..hi {
            let xf = x as f64;
            pmf[x + 1 - lo] =
                pmf[x - lo] * (w - xf) * (kf - xf) / ((xf + 1.0) * (b - kf + xf + 1.0));
        }
        for x in (lo..mode).rev() {
            let xf = x as f64;
            pmf[x - lo] =
                pmf[x + 1 - lo] * (xf + 1.0) * (b - kf + xf + 1.0) / ((w - xf) * (kf - xf));
        }
        let total: f64 = pmf.iter().sum();
        pmf.iter_mut().for_each(|p| *p /= total);

        let mut acc = 0.0;
        let cdf = pmf
            .iter()
            .map(|p| {
                acc += p;
                acc.min(1.0)
            })
            .collect();
        let mut acc = 0.0;
        let mut sf: Vec<f64> = pmf
            .iter()
            .rev()
            .map(|p| {
                acc += p;
                acc.min(1.0)
            })
            .collect();
        sf.reverse();
        Hypergeometric { lo, cdf, sf }
    }

    /// P(X <= x).
    pub fn cdf(&self, x: usize) -> f64 {
        if x < self.lo {
            0.0
        } else {
            self.cdf.get(x - self.lo).copied().unwrap_or(1.0)
        }
    }

    /// P(X >= x).
    pub fn sf(&self, x: usize) -> f64 {
        if x < self.lo {
            1.0
        } else {
            self.sf.get(x - self.lo).copied().unwrap_or(0.0)
        }
    }

    /// Smallest x with P(X <= x) >= p, with the same fuzz as R's `qhyper`.
    pub fn quantile(&self, p: f64) -> usize {
        let p = p * (1.0 - 1000.0 * f64::EPSILON);
        self.lo + self.cdf.partition_point(|&c| c < p).min(self.cdf.len() - 1)
    }
}

/// Rank thresholds `floor(z_i · L · N)` for `z_i = i / K`, `i = 0..=K`.
fn thresholds(n: usize, chains: usize, k: usize) -> Vec<usize> {
    (0..=k)
        .map(|i| ((i as f64 / k as f64) * (chains * n) as f64).floor() as usize)
        .collect()
}

/// Pointwise level γ giving simultaneous coverage `prob` for `chains` chains
/// of `n` draws evaluated at `k` points (bayesplot's `adjust_gamma_simulate`).
pub fn simultaneous_gamma(
    n: usize,
    chains: usize,
    k: usize,
    prob: f64,
    simulations: usize,
    seed: u64,
) -> f64 {
    assert!(
        chains >= 2 && n >= 1 && k >= 2,
        "need ≥ 2 chains, ≥ 1 draw and K ≥ 2"
    );
    let total = n * chains;
    // Interior points only; z = 0 and z = 1 are exact.
    let ks: Vec<usize> = thresholds(n, chains, k)[1..k].to_vec();
    let dists: Vec<Hypergeometric> = ks
        .iter()
        .map(|&kk| Hypergeometric::new(n, total - n, kk))
        .collect();

    let mut gammas: Vec<f64> = (0..simulations)
        .into_par_iter()
        .map(|m| {
            let mut rng = SplitMix64(seed ^ (m as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            // A uniformly random assignment of the pooled ranks to chains.
            let mut labels: Vec<u32> = (0..total).map(|i| (i / n) as u32).collect();
            for i in (1..total).rev() {
                labels.swap(i, rng.below(i + 1));
            }
            let mut counts = vec![0usize; chains];
            let mut next = 0;
            let mut worst = f64::INFINITY;
            for (pos, &label) in labels.iter().enumerate() {
                counts[label as usize] += 1;
                // After `pos + 1` ranks; evaluate every threshold equal to that.
                while next < ks.len() && ks[next] == pos + 1 {
                    for &c in &counts {
                        worst = worst.min(dists[next].cdf(c)).min(dists[next].sf(c));
                    }
                    next += 1;
                }
            }
            // Thresholds of 0 (possible for tiny n·L/K) see empty counts.
            while next < ks.len() {
                worst = worst.min(dists[next].cdf(0));
                next += 1;
            }
            2.0 * worst
        })
        .collect();
    gammas.sort_by(f64::total_cmp);
    alpha_quantile(&gammas, 1.0 - prob)
}

/// bayesplot's `alpha_quantile`: the `alpha` quantile, nudged down to the
/// next distinct value when the distribution of γ is discrete there.
fn alpha_quantile(sorted: &[f64], alpha: f64) -> f64 {
    let a = stats::quantile_sorted(sorted, alpha);
    let a_tol = stats::quantile_sorted(sorted, alpha + 0.001);
    if a == a_tol && sorted[0] < a {
        sorted
            .iter()
            .copied()
            .filter(|&g| g < a)
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        a
    }
}

/// Band in counts (bayesplot's `ecdf_intervals` for `L > 1`): lower and upper
/// limits for the number of a chain's draws at or below `z_i`, `i = 0..=K`.
pub fn band_counts(n: usize, chains: usize, k: usize, gamma: f64) -> (Vec<usize>, Vec<usize>) {
    let total = n * chains;
    thresholds(n, chains, k)
        .into_iter()
        .map(|kk| {
            let h = Hypergeometric::new(n, total - n, kk);
            (h.quantile(gamma / 2.0), h.quantile(1.0 - gamma / 2.0))
        })
        .unzip()
}

/// ECDF-difference curves and band for chains of equal length (longer chains
/// are truncated to the shortest), using a precomputed γ.
pub fn ecdf_difference_with_gamma(
    chains: &[&[f64]],
    k: usize,
    gamma: f64,
    ties: Ties,
) -> EcdfDifference {
    let n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let chains: Vec<&[f64]> = chains.iter().map(|c| &c[..n]).collect();
    let total = (n * chains.len()) as f64;
    let z: Vec<f64> = (0..=k).map(|i| i as f64 / k as f64).collect();
    let (lo, hi) = band_counts(n, chains.len(), k, gamma);

    let ranks = crate::diagnostics::pooled_ranks_with(&chains, ties);
    let mut outside = vec![false; chains.len()];
    let diff = ranks
        .iter()
        .enumerate()
        .map(|(c, r)| {
            let mut scaled: Vec<f64> = r.iter().map(|v| v / total).collect();
            scaled.sort_by(f64::total_cmp);
            z.iter()
                .enumerate()
                .map(|(i, &zi)| {
                    // Same comparison as R's ecdf(rank / (N·L))(z).
                    let count = scaled.partition_point(|&u| u <= zi);
                    if count < lo[i] || count > hi[i] {
                        outside[c] = true;
                    }
                    count as f64 / n as f64 - zi
                })
                .collect()
        })
        .collect();

    EcdfDifference {
        lower: lo
            .iter()
            .zip(&z)
            .map(|(&l, zi)| l as f64 / n as f64 - zi)
            .collect(),
        upper: hi
            .iter()
            .zip(&z)
            .map(|(&u, zi)| u as f64 / n as f64 - zi)
            .collect(),
        z,
        diff,
        gamma,
        outside,
    }
}

/// Convenience wrapper that also calibrates γ.
pub fn ecdf_difference(chains: &[&[f64]], k: usize, prob: f64, ties: Ties) -> EcdfDifference {
    let n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let gamma = simultaneous_gamma(n, chains.len(), k, prob, DEFAULT_SIMULATIONS, SEED);
    ecdf_difference_with_gamma(chains, k, gamma, ties)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypergeometric_matches_r() {
        // R: phyper(3, 10, 30, 12) = 0.6625643420; phyper(2, 10, 30, 12, lower.tail = FALSE) = 0.6447388665
        let h = Hypergeometric::new(10, 30, 12);
        assert!((h.cdf(3) - 0.662_564_342_0).abs() < 1e-9, "{}", h.cdf(3));
        assert!((h.sf(3) - 0.644_738_866_5).abs() < 1e-9, "{}", h.sf(3));
        // R: qhyper(c(0.005, 0.995), 10, 30, 12) = 0 6
        assert_eq!(h.quantile(0.005), 0);
        assert_eq!(h.quantile(0.995), 6);
    }

    #[test]
    fn bands_contain_null_chains_at_the_nominal_rate() {
        // Under the null, the whole curve of every chain should stay inside
        // the band in about `prob` of datasets.
        let (n, l, k, prob) = (200, 3, 40, 0.9);
        let gamma = simultaneous_gamma(n, l, k, prob, 2000, 1);
        let mut rng = SplitMix64(99);
        let trials = 400;
        let misses = (0..trials)
            .filter(|_| {
                let chains: Vec<Vec<f64>> = (0..l)
                    .map(|_| (0..n).map(|_| rng.next_u64() as f64).collect())
                    .collect();
                let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
                ecdf_difference_with_gamma(&refs, k, gamma, Ties::Average)
                    .outside
                    .iter()
                    .any(|&o| o)
            })
            .count();
        let rate = misses as f64 / trials as f64;
        assert!((0.04..0.17).contains(&rate), "miss rate {rate}");
    }

    #[test]
    fn shifted_chain_leaves_the_band() {
        let mut rng = SplitMix64(5);
        let a: Vec<f64> = (0..1000).map(|_| (rng.next_u64() >> 11) as f64).collect();
        let b: Vec<f64> = (0..1000)
            .map(|_| (rng.next_u64() >> 11) as f64 + 2f64.powi(50))
            .collect();
        let d = ecdf_difference(&[&a, &b], 50, 0.99, Ties::Average);
        assert_eq!(d.outside, vec![true, true]);
        assert_eq!(d.diff[0][0], 0.0);
        assert_eq!(*d.diff[0].last().unwrap(), 0.0);
    }

    #[test]
    fn random_ties_keep_discrete_null_chains_inside() {
        // Two chains drawing from the same discrete distribution: with average
        // ranks the tie blocks push both curves out together; with random
        // tie-breaking they stay inside.
        let mut rng = SplitMix64(17);
        let draw = |rng: &mut SplitMix64| {
            (0..2000)
                .map(|_| (rng.below(4)) as f64)
                .collect::<Vec<f64>>()
        };
        let (a, b) = (draw(&mut rng), draw(&mut rng));
        let avg = ecdf_difference(&[&a, &b], 100, 0.99, Ties::Average);
        let rnd = ecdf_difference(&[&a, &b], 100, 0.99, Ties::Random(SEED));
        assert!(avg.outside.iter().any(|&o| o));
        assert!(rnd.outside.iter().all(|&o| !o));
    }
}

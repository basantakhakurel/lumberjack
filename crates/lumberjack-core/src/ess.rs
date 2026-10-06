//! Autocorrelation and effective sample size.

use realfft::RealFftPlanner;

/// Autocorrelation-based estimates for a single chain, computed exactly as
/// Tracer/BEAST do (`dr.inference.trace.TraceCorrelation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainEss {
    /// Effective sample size.
    pub ess: f64,
    /// Autocorrelation time, in samples (multiply by the log interval for states).
    pub act: f64,
    /// Standard error of the mean, corrected for autocorrelation.
    pub stderr_mean: f64,
}

/// Maximum lag considered.
const MAX_LAG: usize = 2000;

/// Single-chain ESS: sums autocovariances in adjacent pairs (Geyer's
/// initial positive sequence) up to lag 2000, without the monotone correction.
pub fn chain_ess(x: &[f64]) -> ChainEss {
    let n = x.len();
    let nan = ChainEss {
        ess: f64::NAN,
        act: f64::NAN,
        stderr_mean: f64::NAN,
    };
    if n < 2 {
        return nan;
    }
    let m = crate::stats::mean(x);
    let centred: Vec<f64> = x.iter().map(|v| v - m).collect();
    let gamma = |lag: usize| -> f64 {
        let s: f64 = centred[..n - lag]
            .iter()
            .zip(&centred[lag..])
            .map(|(a, b)| a * b)
            .sum();
        s / (n - lag) as f64
    };

    let max_lag = (n - 1).min(MAX_LAG);
    let gamma0 = gamma(0);
    if gamma0 <= 0.0 {
        return nan;
    }
    let mut var_stat = gamma0;
    let mut prev = 0.0;
    for lag in 1..max_lag {
        let g = gamma(lag);
        if lag % 2 == 0 {
            if prev + g > 0.0 {
                var_stat += 2.0 * (prev + g);
            } else {
                break;
            }
        }
        prev = g;
    }

    let act = var_stat / gamma0;
    ChainEss {
        ess: n as f64 / act,
        act,
        stderr_mean: (var_stat / n as f64).sqrt(),
    }
}

/// Biased (divide-by-n) autocovariance at every lag, via FFT.
pub fn autocovariance(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let m = crate::stats::mean(x);
    let len = (2 * n).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(len);
    let inv = planner.plan_fft_inverse(len);

    let mut buf = vec![0.0; len];
    for (b, v) in buf.iter_mut().zip(x) {
        *b = v - m;
    }
    let mut spec = fwd.make_output_vec();
    fwd.process(&mut buf, &mut spec)
        .expect("fft length is consistent");
    for c in spec.iter_mut() {
        *c = realfft::num_complex::Complex::new(c.norm_sqr(), 0.0);
    }
    inv.process(&mut spec, &mut buf)
        .expect("fft length is consistent");

    let scale = 1.0 / (len as f64 * n as f64);
    buf.truncate(n);
    buf.iter_mut().for_each(|v| *v *= scale);
    buf
}

/// Autocorrelation function up to `max_lag` (inclusive).
pub fn autocorrelation(x: &[f64], max_lag: usize) -> Vec<f64> {
    let acov = autocovariance(x);
    let g0 = acov.first().copied().unwrap_or(f64::NAN);
    acov.iter().take(max_lag + 1).map(|g| g / g0).collect()
}

/// Multi-chain ESS from Vehtari et al. (2021), equivalent to `ess_basic()` in
/// the R `posterior` package when given already split chains. Uses Geyer's
/// initial monotone sequence on the combined autocorrelation estimate.
///
/// All chains must have the same length.
pub fn ess_multichain(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    let n = chains.first().map_or(0, |c| c.len());
    if m == 0 || n < 4 || chains.iter().any(|c| c.len() != n) {
        return f64::NAN;
    }
    if chains.iter().flat_map(|c| c.iter()).any(|v| !v.is_finite()) {
        return f64::NAN;
    }

    let acovs: Vec<Vec<f64>> = chains.iter().map(|c| autocovariance(c)).collect();
    let chain_means: Vec<f64> = chains.iter().map(|c| crate::stats::mean(c)).collect();
    let nf = n as f64;
    let mean_var = acovs.iter().map(|a| a[0] * nf / (nf - 1.0)).sum::<f64>() / m as f64;
    let mut var_plus = mean_var * (nf - 1.0) / nf;
    if m > 1 {
        var_plus += crate::stats::variance(&chain_means);
    }
    if var_plus <= 0.0 || !var_plus.is_finite() {
        return f64::NAN;
    }
    let mean_acov = |lag: usize| acovs.iter().map(|a| a[lag]).sum::<f64>() / m as f64;
    let rho_at = |lag: usize| 1.0 - (mean_var - mean_acov(lag)) / var_plus;

    let mut rho = vec![0.0; n];
    rho[0] = 1.0;
    let mut even = 1.0;
    let mut odd = rho_at(1);
    rho[1] = odd;
    let mut t = 0;
    while t + 5 < n && (even + odd).is_finite() && even + odd > 0.0 {
        t += 2;
        even = rho_at(t);
        odd = rho_at(t + 1);
        if even + odd >= 0.0 {
            rho[t] = even;
            rho[t + 1] = odd;
        }
    }
    let max_t = t;
    if even > 0.0 {
        rho[max_t] = even;
    }

    // Geyer's initial monotone sequence.
    let mut t = 0;
    while t + 4 <= max_t {
        t += 2;
        let pair = rho[t] + rho[t + 1];
        let prev_pair = rho[t - 2] + rho[t - 1];
        if pair > prev_pair {
            rho[t] = prev_pair / 2.0;
            rho[t + 1] = rho[t];
        }
    }

    let total = (m * n) as f64;
    let tau = (-1.0 + 2.0 * rho[..max_t].iter().sum::<f64>() + rho[max_t]).max(1.0 / total.log10());
    total / tau
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
        let mut rng = crate::kde::tests::Lcg(seed);
        let mut x = 0.0;
        (0..n)
            .map(|_| {
                x = phi * x + rng.normal();
                x
            })
            .collect()
    }

    #[test]
    fn fft_autocovariance_matches_direct() {
        let x = ar1(257, 0.5, 1);
        let m = crate::stats::mean(&x);
        let acov = autocovariance(&x);
        for lag in [0, 1, 5, 100, 256] {
            let direct: f64 = (0..x.len() - lag)
                .map(|i| (x[i] - m) * (x[i + lag] - m))
                .sum::<f64>()
                / x.len() as f64;
            assert!((acov[lag] - direct).abs() < 1e-9, "lag {lag}");
        }
    }

    #[test]
    fn ess_of_ar1_is_near_theory() {
        // Theoretical ESS/n for AR(1) is (1 - phi) / (1 + phi).
        let n = 20_000;
        let x = ar1(n, 0.8, 7);
        let expected = n as f64 * 0.2 / 1.8;
        let single = chain_ess(&x).ess;
        let multi = ess_multichain(&[&x]);
        assert!(
            (single / expected - 1.0).abs() < 0.2,
            "single {single} vs {expected}"
        );
        assert!(
            (multi / expected - 1.0).abs() < 0.2,
            "multi {multi} vs {expected}"
        );
    }
}

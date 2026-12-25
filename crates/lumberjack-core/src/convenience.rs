//! Convergence assessment for continuous parameters following
//! Fabreti & Höhna (2022), "Convergence assessment for Bayesian phylogenetic
//! analysis using MCMC simulation", Methods in Ecology and Evolution 13(1),
//! as implemented in the R package `convenience`.
//!
//! A set of runs is judged converged when, for every parameter:
//! * each run's ESS ([`chain_ess`]) is at least [`min_ess`] of the chosen
//!   precision (625 for the default 1%), and
//! * every pair of runs passes a two-sample Kolmogorov–Smirnov test whose
//!   critical value is computed for that ESS rather than the raw sample size.
//!
//! Burn-in is either fixed or chosen automatically: starting at 0 and
//! increasing in steps of 10% (up to 50%) until, within every run, the first
//! and last 20% of samples pass the KS test at ESS = min_ess / 5.
//!
//! With tree samples, splits (bipartitions) are checked in the same way:
//! * each split's presence/absence over a run's trees is a 0/1 trace whose
//!   ESS must reach the minimum. Only splits with frequency in
//!   [0.025, 0.975] in that run are checked; others are reported as excluded;
//! * for every pair of runs, the difference in a split's frequency must stay
//!   below the 95% quantile of the difference expected between two
//!   independent samples of size `min_ess` ([`expected_diff_thresholds`]);
//! * automatic burn-in also requires the first and last 20% of each run's
//!   trees to agree on split frequencies (thresholds for ESS = min_ess / 5).
//!
//! Two deliberate differences from `convenience` 1.0.0:
//! * Its within-run split-window check never takes effect, because the
//!   results matrix is relabelled before being read. Burn-in there depends on
//!   the KS test only. Here, a window comparison fails when a split's
//!   frequency difference reaches its threshold, the rule `convenience`
//!   applies between runs.
//! * `convenience` compares only splits seen in both runs (or windows). By
//!   default all splits are compared here, counting a missing split as
//!   frequency 0; [`Settings::splits_in_both_only`] restores the original behaviour.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::ess::chain_ess;
use crate::log::{TraceLog, TraceValues};
use crate::trees::{Bits, TreeSample};

/// Names (case-insensitive) excluded by default because they are not model
/// parameters. `convenience` uses a broader substring regex; we match whole
/// names to avoid accidentally excluding parameters such as `kappa`.
pub const DEFAULT_EXCLUDED: &[&str] = &[
    "state",
    "gen",
    "generation",
    "iteration",
    "iter",
    "sample",
    "replicate_id",
    "posterior",
    "prior",
    "likelihood",
    "joint",
    "lnl",
    "lnpr",
    "loglik",
    "time",
];

/// Minimum ESS such that the standard error of a probability estimate is at
/// most `precision` (1 / (4·precision))². 0.01 → 625.
pub fn min_ess(precision: f64) -> f64 {
    (1.0 / (precision * 4.0)).powi(2)
}

/// KS critical value when both samples have effective size `ess`:
/// c(α) · √(2/ess), with c(α) = √(−ln(α/2) / 2).
pub fn ks_threshold(alpha: f64, ess: f64) -> f64 {
    let c = (-(alpha / 2.0).ln() * 0.5).sqrt();
    c * (2.0 * ess / (ess * ess)).sqrt()
}

/// Two-sample Kolmogorov–Smirnov statistic D = sup |F₁ − F₂|; NaN if either
/// sample contains NaN.
pub fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    if a.iter().chain(b).any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let a = crate::stats::sorted(a);
    let b = crate::stats::sorted(b);
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (mut i, mut j, mut d) = (0, 0, 0.0f64);
    while i < a.len() && j < b.len() {
        // Advance past all ties at the current value in both samples.
        let v = a[i].min(b[j]);
        while i < a.len() && a[i] <= v {
            i += 1;
        }
        while j < b.len() && b[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / na - j as f64 / nb).abs());
    }
    d
}

#[derive(Debug, Clone)]
pub struct Settings {
    /// Desired precision for probability estimates (default 0.01).
    pub precision: f64,
    /// Fraction of samples to discard; `None` chooses it automatically.
    pub burnin: Option<f64>,
    pub excluded: Vec<String>,
    /// Compare only splits present in both runs (or both windows), as
    /// `convenience` does. Default: compare all, absent = frequency 0.
    pub splits_in_both_only: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            precision: 0.01,
            burnin: None,
            excluded: DEFAULT_EXCLUDED.iter().map(|s| s.to_string()).collect(),
            splits_in_both_only: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParameterResult {
    pub name: String,
    /// ESS per run.
    pub ess: Vec<f64>,
    /// KS statistic for every pair of runs, in order (0,1), (0,2), …, (1,2), …
    pub ks: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub burnin: f64,
    /// True when automatic burn-in could not find a passing value ≤ 50%.
    pub burnin_failed: bool,
    pub min_ess: f64,
    pub ks_threshold: f64,
    pub run_names: Vec<String>,
    pub parameters: Vec<ParameterResult>,
    /// Parameters with zero variance in at least one run, skipped from the assessment.
    pub constant: Vec<String>,
    /// Split checks, when tree samples were given.
    pub trees: Option<TreeReport>,
}

/// Lower and upper frequency bounds for checking a split's ESS.
pub const SPLIT_FREQ_RANGE: (f64, f64) = (0.025, 0.975);

#[derive(Debug, Clone)]
pub struct SplitComparison {
    /// Index into [`TreeReport::splits`].
    pub split: usize,
    /// Mean frequency of the two runs.
    pub mean: f64,
    /// Absolute difference in frequency.
    pub diff: f64,
    /// Threshold for this mean frequency (rounded to 0.01); `None` when the
    /// rounded mean is 0 or 1, which is not tested.
    pub threshold: Option<f64>,
}

impl SplitComparison {
    pub fn failed(&self) -> bool {
        self.threshold.is_some_and(|t| self.diff >= t)
    }
}

#[derive(Debug, Clone)]
pub struct TreeReport {
    pub taxa: Vec<String>,
    /// Every split seen in any run, oriented to exclude `taxa[0]`.
    pub splits: Vec<Bits>,
    /// `frequencies[run][split]`, after burn-in.
    pub frequencies: Vec<Vec<f64>>,
    /// `ess[run][split]`, for splits whose frequency in that run lies in
    /// [`SPLIT_FREQ_RANGE`].
    pub ess: Vec<Vec<Option<f64>>>,
    /// One list per pair of runs, in [`Report::pairs`] order.
    pub comparisons: Vec<Vec<SplitComparison>>,
    /// Number of trees per run after burn-in.
    pub trees_used: Vec<usize>,
}

impl TreeReport {
    /// Taxa on the side of split `i` without `taxa[0]`, space-separated (as
    /// `convenience` names clades).
    pub fn split_name(&self, i: usize) -> String {
        let s = &self.splits[i];
        (0..self.taxa.len())
            .filter(|&t| crate::trees::bits_contains(s, t))
            .map(|t| self.taxa[t].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// (split, run) pairs whose ESS is below `min_ess`.
    pub fn ess_failures(&self, min_ess: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (run, ess) in self.ess.iter().enumerate() {
            for (split, e) in ess.iter().enumerate() {
                if let Some(e) = e
                    && (e.is_nan() || *e < min_ess)
                {
                    out.push((split, run));
                }
            }
        }
        out
    }

    /// (pair index, comparison) for failed between-run comparisons.
    pub fn comparison_failures(&self) -> Vec<(usize, &SplitComparison)> {
        self.comparisons
            .iter()
            .enumerate()
            .flat_map(|(p, cs)| cs.iter().filter(|c| c.failed()).map(move |c| (p, c)))
            .collect()
    }

    /// Splits with frequency above / below [`SPLIT_FREQ_RANGE`] in `run`.
    pub fn excluded(&self, run: usize) -> (Vec<usize>, Vec<usize>) {
        let f = &self.frequencies[run];
        let high = (0..f.len())
            .filter(|&i| f[i] > SPLIT_FREQ_RANGE.1)
            .collect();
        let low = (0..f.len())
            .filter(|&i| f[i] < SPLIT_FREQ_RANGE.0 && f[i] > 0.0)
            .collect();
        (high, low)
    }
}

impl Report {
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        run_pairs(self.run_names.len())
    }

    pub fn ess_failures(&self) -> impl Iterator<Item = (&ParameterResult, usize)> {
        self.parameters.iter().flat_map(move |p| {
            p.ess
                .iter()
                .enumerate()
                .filter(move |(_, e)| e.is_nan() || **e < self.min_ess)
                .map(move |(r, _)| (p, r))
        })
    }

    pub fn ks_failures(&self) -> impl Iterator<Item = (&ParameterResult, (usize, usize))> {
        let pairs = self.pairs();
        self.parameters.iter().flat_map(move |p| {
            p.ks.iter()
                .zip(pairs.clone())
                .filter(move |(d, _)| d.is_nan() || **d > self.ks_threshold)
                .map(move |(_, pair)| (p, pair))
        })
    }

    pub fn converged(&self) -> bool {
        !self.burnin_failed
            && self.ess_failures().next().is_none()
            && self.ks_failures().next().is_none()
            && self.trees.as_ref().is_none_or(|t| {
                t.ess_failures(self.min_ess).is_empty() && t.comparison_failures().is_empty()
            })
    }
}

fn run_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .collect()
}

/// Samples discarded for a burn-in fraction, as `convenience` computes it.
fn discard(n: usize, burnin: f64) -> usize {
    ((burnin * n as f64).ceil() as usize).min(n)
}

/// Continuous parameters shared by all runs and not excluded.
fn parameter_names(runs: &[&TraceLog], settings: &Settings) -> Vec<String> {
    let Some(first) = runs.first() else {
        return Vec::new();
    };
    first
        .traces
        .iter()
        .filter(|t| matches!(t.values, TraceValues::Numeric { .. }))
        .map(|t| t.name.clone())
        .filter(|name| {
            !settings
                .excluded
                .iter()
                .any(|e| e.eq_ignore_ascii_case(name))
        })
        .filter(|name| {
            runs.iter()
                .all(|r| r.trace(name).and_then(|t| t.numeric()).is_some())
        })
        .collect()
}

fn post_burnin<'a>(run: &'a TraceLog, name: &str, burnin: f64) -> &'a [f64] {
    let x = run.trace(name).and_then(|t| t.numeric()).unwrap_or(&[]);
    &x[discard(x.len(), burnin)..]
}

/// First and last 20% of a run, using the same (1-based, truncating) index
/// arithmetic as `convenience`.
fn windows<T>(x: &[T]) -> (&[T], &[T]) {
    let n = x.len() as f64;
    let first = (0.2 * n) as usize;
    let fifth = 0.8 * n;
    let start = (fifth as usize).saturating_sub(1);
    let count = (n - fifth).floor() as usize + 1;
    (&x[..first], &x[start..(start + count).min(x.len())])
}

fn windows_pass(runs: &[&TraceLog], names: &[String], burnin: f64, threshold: f64) -> bool {
    runs.iter().all(|run| {
        names.iter().all(|name| {
            let x = post_burnin(run, name, burnin);
            let (a, b) = windows(x);
            a.is_empty() || b.is_empty() || ks_statistic(a, b) <= threshold
        })
    })
}

fn is_constant(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[0] == w[1])
}

/// One run: a parameter log, a tree sample, or both (paired by file stem).
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    pub log: Option<&'a TraceLog>,
    pub trees: Option<&'a TreeSample>,
}

impl Run<'_> {
    pub fn name(&self) -> String {
        match (self.log, self.trees) {
            (Some(l), _) => l.name.clone(),
            (None, Some(t)) => t.name.clone(),
            (None, None) => String::new(),
        }
    }

    fn path(&self) -> &Path {
        match (self.log, self.trees) {
            (Some(l), _) => &l.path,
            (None, Some(t)) => &t.path,
            (None, None) => Path::new(""),
        }
    }
}

/// Name of each run, with its folder (or, if need be, its full path) where
/// several runs have the same file name.
fn run_names(runs: &[Run]) -> Vec<String> {
    let mut names: Vec<String> = runs.iter().map(Run::name).collect();
    let with_folder = |p: &Path| {
        let folder = p.parent().and_then(Path::file_name);
        let file = p.file_name().unwrap_or_default();
        folder.map_or(PathBuf::from(file), |f| Path::new(f).join(file))
    };
    let full = |p: &Path| p.to_path_buf();
    for label in [&with_folder as &dyn Fn(&Path) -> PathBuf, &full] {
        let before = names.clone();
        for (i, run) in runs.iter().enumerate() {
            let path = run.path();
            if before.iter().filter(|n| **n == before[i]).count() > 1 && path != Path::new("") {
                names[i] = label(path).display().to_string();
            }
        }
    }
    names
}

/// File name without its last extension: `run_1.log` and `run_1.trees`
/// both give `run_1`, MrBayes `x.run1.p` and `x.run1.t` both give `x.run1`.
pub fn run_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Indices of a run's parameter log and tree file in the lists given to
/// [`pair_by_stem`].
pub type RunFiles = (Option<usize>, Option<usize>);

/// The tree file belonging to each log, by [`run_stem`]: the one in the log's
/// own folder or, failing that, one elsewhere if no other log or tree file has
/// that name. `None` if there is no such file or the choice is ambiguous; a
/// tree file is never given to two logs.
pub fn match_trees(logs: &[&Path], trees: &[&Path]) -> Vec<Option<usize>> {
    let folder = |p: &Path| {
        let p = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        p.parent().map(Path::to_path_buf)
    };
    let stem_and_folder = |p: &&Path| (run_stem(p), folder(p));
    let logs: Vec<_> = logs.iter().map(stem_and_folder).collect();
    let trees: Vec<_> = trees.iter().map(stem_and_folder).collect();
    logs.iter()
        .map(|log| {
            for same_folder in [true, false] {
                let matches = |other: &(String, Option<PathBuf>)| {
                    other.0 == log.0 && (!same_folder || other.1 == log.1)
                };
                let found: Vec<usize> = (0..trees.len()).filter(|&j| matches(&trees[j])).collect();
                if let Some(&first) = found.first() {
                    let rivals = logs.iter().filter(|l| matches(l)).count();
                    return (found.len() == 1 && rivals == 1).then_some(first);
                }
            }
            None
        })
        .collect()
}

/// Pair parameter logs with tree files by [`match_trees`]. With only one kind of
/// file, each file is its own run. Returns `(log index, tree index)` per run,
/// in the order the logs (or, without logs, the trees) were given.
pub fn pair_by_stem(logs: &[&Path], trees: &[&Path]) -> Result<Vec<RunFiles>, String> {
    if trees.is_empty() {
        return Ok((0..logs.len()).map(|i| (Some(i), None)).collect());
    }
    if logs.is_empty() {
        return Ok((0..trees.len()).map(|i| (None, Some(i))).collect());
    }
    let mut used = vec![false; trees.len()];
    let mut pairs = Vec::with_capacity(logs.len());
    let mut unmatched = Vec::new();
    for (i, tree) in match_trees(logs, trees).into_iter().enumerate() {
        if let Some(j) = tree {
            used[j] = true;
            pairs.push((Some(i), Some(j)));
        } else {
            unmatched.push(logs[i].display().to_string());
        }
    }
    unmatched.extend(
        trees
            .iter()
            .zip(&used)
            .filter(|(_, u)| !**u)
            .map(|(t, _)| t.display().to_string()),
    );
    if unmatched.is_empty() {
        Ok(pairs)
    } else {
        Err(format!(
            "could not pair logs with tree files: each log needs one tree file with the same name, \
             in the same folder if several share it (e.g. run_1.log with run_1.trees): {}",
            unmatched.join(", ")
        ))
    }
}

/// Assess parameter logs only.
pub fn assess(logs: &[&TraceLog], settings: &Settings) -> Report {
    let runs: Vec<Run> = logs
        .iter()
        .map(|&l| Run {
            log: Some(l),
            trees: None,
        })
        .collect();
    assess_runs(&runs, settings).expect("log-only runs are always consistent")
}

/// Assess runs with logs and/or trees. Every run must have the same kinds of
/// input, and tree samples must share one taxon set.
pub fn assess_runs(runs: &[Run], settings: &Settings) -> Result<Report, String> {
    let has_logs = runs.iter().all(|r| r.log.is_some());
    let has_trees = runs.iter().all(|r| r.trees.is_some());
    if runs.is_empty() {
        return Err("no runs given".into());
    }
    if !has_logs && runs.iter().any(|r| r.log.is_some()) {
        return Err("some runs have a parameter log and some do not".into());
    }
    if !has_trees && runs.iter().any(|r| r.trees.is_some()) {
        return Err("some runs have a tree file and some do not".into());
    }
    let trees: Vec<&TreeSample> = runs.iter().filter_map(|r| r.trees).collect();
    if let Some(first) = trees.first()
        && let Some(other) = trees.iter().find(|t| t.taxa != first.taxa)
    {
        return Err(format!(
            "{} and {} have different taxa",
            first.name, other.name
        ));
    }

    let logs: Vec<&TraceLog> = runs.iter().filter_map(|r| r.log).collect();
    let target = min_ess(settings.precision);
    let names = parameter_names(&logs, settings);

    let (burnin, burnin_failed) = match settings.burnin {
        Some(b) => (b, false),
        None => {
            let ess_windows = (target / 5.0).round();
            let ks_window = ks_threshold(0.01, ess_windows);
            let split_window = expected_diff_thresholds(ess_windows as usize);
            let passes = |b: f64| {
                windows_pass(&logs, &names, b, ks_window)
                    && trees.iter().all(|t| {
                        split_windows_pass(t, b, &split_window, settings.splits_in_both_only)
                    })
            };
            let mut b = 0.0;
            loop {
                if passes(b) {
                    break (b, false);
                }
                // Accumulate exactly as convenience does so burn-in values agree.
                let next = b + 0.1;
                if next > 0.5 {
                    // Report the last value tried; the caller sees `burnin_failed`.
                    break (b, true);
                }
                b = next;
            }
        }
    };

    let (constant, names): (Vec<String>, Vec<String>) = names
        .into_iter()
        .partition(|n| logs.iter().any(|r| is_constant(post_burnin(r, n, burnin))));

    let pairs = run_pairs(runs.len());
    let parameters = names
        .into_iter()
        .map(|name| {
            let samples: Vec<&[f64]> = logs.iter().map(|r| post_burnin(r, &name, burnin)).collect();
            ParameterResult {
                ess: samples.iter().map(|x| chain_ess(x).ess).collect(),
                ks: pairs
                    .iter()
                    .map(|&(i, j)| ks_statistic(samples[i], samples[j]))
                    .collect(),
                name,
            }
        })
        .collect();

    let tree_report =
        has_trees.then(|| tree_report(&trees, burnin, target, settings.splits_in_both_only));

    Ok(Report {
        burnin,
        burnin_failed,
        min_ess: target,
        ks_threshold: ks_threshold(0.01, target),
        run_names: run_names(runs),
        parameters,
        constant,
        trees: tree_report,
    })
}

/// For each p = 0.01, 0.02, …, 0.99: the 95% quantile of |F₁ − F₂| / ess
/// for F₁, F₂ ~ Binomial(ess, p) independent (convenience's
/// `expectedDiffSplits`). Cached per `ess`.
pub fn expected_diff_thresholds(ess: usize) -> Vec<f64> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Vec<f64>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(t) = cache.lock().unwrap().get(&ess) {
        return t.clone();
    }
    let ess_n = ess.max(1);
    let table: Vec<f64> = (1..=99)
        .map(|k| {
            let pmf = binomial_pmf(ess_n, k as f64 / 100.0);
            // P(|F1 − F2| = d) = Σ_f pmf(f)·pmf(f + d), doubled for d > 0.
            let mut cdf = 0.0;
            for d in 0..=ess_n {
                let mut p: f64 = (0..=ess_n - d).map(|f| pmf[f] * pmf[f + d]).sum();
                if d > 0 {
                    p *= 2.0;
                }
                cdf += p;
                if cdf >= 0.95 {
                    return d as f64 / ess_n as f64;
                }
            }
            1.0
        })
        .collect();
    cache.lock().unwrap().insert(ess, table.clone());
    table
}

/// Binomial(n, p) probabilities, by the ratio recursion from the mode.
fn binomial_pmf(n: usize, p: f64) -> Vec<f64> {
    let mode = ((n as f64 + 1.0) * p).floor().min(n as f64) as usize;
    let mut pmf = vec![0.0; n + 1];
    pmf[mode] = 1.0;
    for x in mode..n {
        pmf[x + 1] = pmf[x] * (n - x) as f64 / (x + 1) as f64 * p / (1.0 - p);
    }
    for x in (0..mode).rev() {
        pmf[x] = pmf[x + 1] * (x + 1) as f64 / (n - x) as f64 * (1.0 - p) / p;
    }
    let total: f64 = pmf.iter().sum();
    pmf.iter_mut().for_each(|v| *v /= total);
    pmf
}

/// Index (1..=99) of the threshold for mean frequency `f`, rounding to two
/// decimals like R's `round(f, 2)` (halves to even).
fn threshold_index(f: f64) -> Option<usize> {
    let x = f * 100.0;
    let r = if (x - x.trunc()).abs() == 0.5 {
        let t = x.trunc();
        if t % 2.0 == 0.0 { t } else { t + x.signum() }
    } else {
        x.round()
    };
    let k = r as i64;
    (1..=99).contains(&k).then_some(k as usize)
}

/// Split counts over a slice of trees, keyed by local split id.
fn split_counts(trees: &[Vec<u32>], n_splits: usize) -> Vec<usize> {
    let mut c = vec![0; n_splits];
    for t in trees {
        for &s in t {
            c[s as usize] += 1;
        }
    }
    c
}

/// Compare two frequency tables over the same split ids.
fn compare(
    a: &[usize],
    na: usize,
    b: &[usize],
    nb: usize,
    thresholds: &[f64],
    in_both_only: bool,
) -> Vec<(usize, f64, f64, Option<f64>)> {
    (0..a.len())
        .filter(|&i| {
            if in_both_only {
                a[i] > 0 && b[i] > 0
            } else {
                a[i] > 0 || b[i] > 0
            }
        })
        .map(|i| {
            let (fa, fb) = (a[i] as f64 / na as f64, b[i] as f64 / nb as f64);
            let mean = (fa + fb) / 2.0;
            let threshold = threshold_index(mean).map(|k| thresholds[k - 1]);
            (i, mean, (fa - fb).abs(), threshold)
        })
        .collect()
}

fn split_windows_pass(t: &TreeSample, burnin: f64, thresholds: &[f64], in_both_only: bool) -> bool {
    let kept = &t.trees[discard(t.trees.len(), burnin)..];
    let (w1, w2) = windows(kept);
    if w1.is_empty() || w2.is_empty() {
        return true;
    }
    let (c1, c2) = (
        split_counts(w1, t.splits.len()),
        split_counts(w2, t.splits.len()),
    );
    compare(&c1, w1.len(), &c2, w2.len(), thresholds, in_both_only)
        .iter()
        .all(|&(_, _, diff, thr)| thr.is_none_or(|t| diff < t))
}

fn tree_report(trees: &[&TreeSample], burnin: f64, min_ess: f64, in_both_only: bool) -> TreeReport {
    let (splits, local_to_global) = crate::trees::shared_split_table(trees);
    let n_splits = splits.len();

    let kept: Vec<&[Vec<u32>]> = trees
        .iter()
        .map(|t| &t.trees[discard(t.trees.len(), burnin)..])
        .collect();
    let counts: Vec<Vec<usize>> = trees
        .iter()
        .zip(&kept)
        .zip(&local_to_global)
        .map(|((t, k), map)| {
            let local = split_counts(k, t.splits.len());
            let mut g = vec![0; n_splits];
            for (l, &c) in local.iter().enumerate() {
                g[map[l]] = c;
            }
            g
        })
        .collect();
    let frequencies: Vec<Vec<f64>> = counts
        .iter()
        .zip(&kept)
        .map(|(c, k)| {
            c.iter()
                .map(|&n| n as f64 / k.len().max(1) as f64)
                .collect()
        })
        .collect();

    let ess = trees
        .iter()
        .zip(&kept)
        .zip(&frequencies)
        .zip(&local_to_global)
        .map(|(((t, k), freq), map)| {
            let mut e = vec![None; n_splits];
            for (local, &g) in map.iter().enumerate().take(t.splits.len()) {
                if (SPLIT_FREQ_RANGE.0..=SPLIT_FREQ_RANGE.1).contains(&freq[g]) {
                    let ind: Vec<f64> = k
                        .iter()
                        .map(|tree| {
                            f64::from(u8::from(tree.binary_search(&(local as u32)).is_ok()))
                        })
                        .collect();
                    e[g] = Some(chain_ess(&ind).ess);
                }
            }
            e
        })
        .collect();

    let thresholds = expected_diff_thresholds(min_ess.round() as usize);
    let comparisons = run_pairs(trees.len())
        .into_iter()
        .map(|(a, b)| {
            compare(
                &counts[a],
                kept[a].len(),
                &counts[b],
                kept[b].len(),
                &thresholds,
                in_both_only,
            )
            .into_iter()
            .map(|(split, mean, diff, threshold)| SplitComparison {
                split,
                mean,
                diff,
                threshold,
            })
            .collect()
        })
        .collect();

    TreeReport {
        taxa: trees.first().map(|t| t.taxa.clone()).unwrap_or_default(),
        splits,
        frequencies,
        ess,
        comparisons,
        trees_used: kept.iter().map(|k| k.len()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trees::TreeSample;

    #[test]
    fn thresholds_match_convenience_defaults() {
        assert_eq!(min_ess(0.01), 625.0);
        // R: ksThreshold(0.01, 625)
        assert!((ks_threshold(0.01, 625.0) - 0.09207229652).abs() < 1e-10);
    }

    #[test]
    fn ks_statistic_basic() {
        assert_eq!(ks_statistic(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 0.0);
        assert_eq!(ks_statistic(&[1.0, 2.0], &[3.0, 4.0]), 1.0);
        // R: ks.test(c(1,2,3,4), c(3,4,5))$statistic == 0.5
        assert_eq!(ks_statistic(&[1.0, 2.0, 3.0, 4.0], &[3.0, 4.0, 5.0]), 0.5);
    }

    #[test]
    fn ks_statistic_is_nan_when_a_sample_has_nan() {
        let (clean, bad) = ([1.0, 2.0, 3.0], [1.0, f64::NAN, 3.0]);
        assert!(ks_statistic(&bad, &bad).is_nan());
        assert!(ks_statistic(&bad, &clean).is_nan());
        assert!(ks_statistic(&clean, &bad).is_nan());
        assert!(ks_statistic(&[-f64::NAN, 1.0], &clean).is_nan());
        let inf = [f64::NEG_INFINITY, 1.0, f64::INFINITY];
        assert_eq!(ks_statistic(&inf, &inf), 0.0);
    }

    /// 4,000 independent normal draws for `x`, with NaN at the given rows.
    fn log_with_nan(seed: u64, rows: &[usize]) -> TraceLog {
        let mut rng = crate::kde::tests::Lcg(seed);
        let mut text = String::from("state\tx\n");
        for i in 0..4000 {
            let v = rng.normal();
            let v = if rows.contains(&i) { f64::NAN } else { v };
            text += &format!("{i}\t{v}\n");
        }
        TraceLog::parse(&text).unwrap()
    }

    #[test]
    fn nan_after_burnin_fails_the_check() {
        let clean = log_with_nan(1, &[]);
        assert!(assess(&[&clean, &log_with_nan(2, &[])], &Settings::default()).converged());
        // In the middle, where the burn-in windows do not look, and at the end.
        for row in [2000, 3999] {
            let bad = log_with_nan(2, &[row]);
            for logs in [[&clean, &bad], [&bad, &bad]] {
                let r = assess(&logs, &Settings::default());
                assert!(!r.converged());
                assert!(r.ess_failures().any(|(p, run)| p.name == "x" && run == 1));
                assert_eq!(r.ks_failures().count(), 1);
            }
        }
    }

    #[test]
    fn automatic_burnin_skips_nan_at_the_start() {
        let (a, b) = (log_with_nan(1, &[0]), log_with_nan(2, &[0, 5]));
        let r = assess(&[&a, &b], &Settings::default());
        assert_eq!(r.burnin, 0.1);
        assert!(r.converged());
    }

    #[test]
    fn trees_are_matched_by_folder_and_never_shared() {
        let matched = |logs: &[&str], trees: &[&str]| {
            let logs: Vec<&Path> = logs.iter().map(Path::new).collect();
            let trees: Vec<&Path> = trees.iter().map(Path::new).collect();
            match_trees(&logs, &trees)
        };
        let two = ["run1/beast.log", "run2/beast.log"];
        // Same names in sibling folders, in any order.
        assert_eq!(
            matched(&two, &["run2/beast.trees", "run1/beast.trees"]),
            [Some(1), Some(0)]
        );
        // The other run's file is no substitute for a missing one.
        assert_eq!(matched(&two, &["run1/beast.trees"]), [Some(0), None]);
        assert_eq!(
            matched(&two, &["run1/beast.trees", "run3/beast.trees"]),
            [Some(0), None]
        );
        assert_eq!(matched(&two, &["trees/beast.trees"]), [None, None]);
        // Different names pair up wherever the files are.
        assert_eq!(
            matched(
                &["logs/a.log", "logs/b.log"],
                &["trees/b.trees", "trees/a.trees"]
            ),
            [Some(1), Some(0)]
        );
        assert_eq!(
            matched(&["x.run1.p", "x.run2.p"], &["./x.run1.t", "x.run2.t"]),
            [Some(0), Some(1)]
        );
        // Ambiguous: two candidates in one folder, or one log given twice.
        assert_eq!(matched(&["a.log"], &["a.trees", "a.tre"]), [None]);
        assert_eq!(matched(&["a.log", "a.log"], &["a.trees"]), [None, None]);
    }

    #[test]
    fn same_named_runs_pair_and_are_told_apart() {
        let paths = ["r1/b.log", "r2/b.log", "r1/b.trees", "r2/b.trees"].map(Path::new);
        let pairs = pair_by_stem(&paths[..2], &paths[2..]).unwrap();
        assert_eq!(pairs, [(Some(0), Some(0)), (Some(1), Some(1))]);
        let e = pair_by_stem(&paths[..2], &paths[2..3]).unwrap_err();
        assert!(e.ends_with("r2/b.log"), "{e}");

        let logs = ["x/r1/b.log", "x/r2/b.log", "y/r2/b.log", "c.log"].map(|p| {
            let mut log = log_with_nan(1, &[]);
            log.path = p.into();
            log.name = p.rsplit('/').next().unwrap().into();
            log
        });
        let names = |n: usize| {
            let refs: Vec<&TraceLog> = logs[..n].iter().chain(&logs[3..]).collect();
            assess(&refs, &Settings::default()).run_names
        };
        assert_eq!(names(1), ["b.log", "c.log"]);
        assert_eq!(names(2)[0].replace('\\', "/"), "r1/b.log");
        let three: Vec<String> = names(3).iter().map(|n| n.replace('\\', "/")).collect();
        assert_eq!(three, ["r1/b.log", "x/r2/b.log", "y/r2/b.log", "c.log"]);
    }

    #[test]
    fn threshold_rounding_matches_r() {
        assert_eq!(threshold_index(0.125), Some(12)); // R: round(0.125, 2) = 0.12
        assert_eq!(threshold_index(0.375), Some(38));
        assert_eq!(threshold_index(0.004), None);
        assert_eq!(threshold_index(0.996), None);
        assert_eq!(threshold_index(0.5), Some(50));
    }

    #[test]
    fn split_checks_flag_disagreeing_runs() {
        // Run a: split AB in every tree; run b: AB in none (AC instead).
        let ab = "((A,B),(C,D));\n".repeat(50);
        let ac = "((A,C),(B,D));\n".repeat(50);
        let a = TreeSample::parse(&ab).unwrap();
        let b = TreeSample::parse(&ac).unwrap();
        let runs = [
            Run {
                log: None,
                trees: Some(&a),
            },
            Run {
                log: None,
                trees: Some(&b),
            },
        ];
        let settings = Settings {
            burnin: Some(0.0),
            ..Settings::default()
        };
        let r = assess_runs(&runs, &settings).unwrap();
        let t = r.trees.as_ref().unwrap();
        // Mean frequency 0.5, difference 1: fails when absent splits count as 0…
        assert_eq!(t.comparison_failures().len(), 2);
        assert!(!r.converged());
        // …and is invisible when only splits seen in both runs are compared.
        let r = assess_runs(
            &runs,
            &Settings {
                splits_in_both_only: true,
                ..settings
            },
        )
        .unwrap();
        assert!(r.trees.unwrap().comparisons[0].is_empty());
    }

    #[test]
    fn windows_follow_r_indexing() {
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let (a, b) = windows(&x);
        assert_eq!(a, &[1.0, 2.0]);
        assert_eq!(b, &[8.0, 9.0, 10.0]);
    }
}

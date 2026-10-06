//! Split frequencies over the course of a run: the average standard
//! deviation of split frequencies (ASDSF) between runs, and per-split
//! frequency traces.
//!
//! ASDSF follows MrBayes: at each evaluation point the trees sampled so far
//! are used, minus a relative burn-in of `floor(fraction · n)` trees. A split
//! is included if its frequency reaches `min_freq` in at least one run. The
//! standard deviation across runs uses `n − 1`. The result reproduces
//! MrBayes' `AvgStdDev(s)` column in its `.mcmc` file.
//!
//! Frequency traces follow RWTY: frequencies in consecutive non-overlapping
//! windows of `window` trees after burn-in (an incomplete last window is
//! dropped), and the cumulative frequency up to the end of each window.

use crate::trees::{Bits, TreeSample, shared_split_table};

#[derive(Debug, Clone, Copy)]
pub struct AsdsfSettings {
    /// Fraction of the trees sampled so far discarded at each point (MrBayes `burninfrac`).
    pub relative_burnin: f64,
    /// Splits below this frequency in every run are ignored (MrBayes `minpartfreq`).
    pub min_freq: f64,
}

impl Default for AsdsfSettings {
    fn default() -> Self {
        AsdsfSettings {
            relative_burnin: 0.25,
            min_freq: 0.1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AsdsfPoint {
    /// Trees sampled so far in each run (including those discarded as burn-in).
    pub trees: usize,
    /// State (generation) of the last of those trees in the first run.
    pub state: u64,
    pub asdsf: f64,
    /// Largest standard deviation among the included splits.
    pub max_sd: f64,
    /// Number of splits included.
    pub splits: usize,
}

/// `count` evaluation points (tree counts) spread evenly over `1..=n`,
/// always ending at `n`.
pub fn even_points(n: usize, count: usize) -> Vec<usize> {
    let count = count.clamp(1, n.max(1));
    let mut pts: Vec<usize> = (1..=count).map(|i| (i * n).div_ceil(count)).collect();
    pts.dedup();
    pts
}

/// Evaluation points at every multiple of `every` states, as MrBayes'
/// `diagnfreq`: the number of trees sampled at or before each multiple.
pub fn points_at_state_multiples(states: &[u64], every: u64) -> Vec<usize> {
    if every == 0 {
        return Vec::new();
    }
    states
        .iter()
        .enumerate()
        .filter(|(_, s)| **s > 0 && **s % every == 0)
        .map(|(i, _)| i + 1)
        .collect()
}

/// ASDSF between runs at each evaluation point in `at` (tree counts,
/// increasing; points beyond the shortest run are dropped). Runs must share
/// taxa.
pub fn asdsf_trace(
    samples: &[&TreeSample],
    at: &[usize],
    settings: AsdsfSettings,
) -> Vec<AsdsfPoint> {
    let runs = samples.len();
    if runs < 2 {
        return Vec::new();
    }
    let (table, maps) = shared_split_table(samples);
    let n_max = samples.iter().map(|s| s.len()).min().unwrap_or(0);

    // Counts over the current window [start, end) of each run, updated
    // incrementally because both ends only move forward.
    let mut counts = vec![vec![0u32; table.len()]; runs];
    let (mut start, mut end) = (0usize, 0usize);
    let move_end = |counts: &mut Vec<Vec<u32>>, i: usize, add: bool| {
        for (r, s) in samples.iter().enumerate() {
            for &l in &s.trees[i] {
                let c = &mut counts[r][maps[r][l as usize]];
                if add {
                    *c += 1;
                } else {
                    *c -= 1;
                }
            }
        }
    };

    let mut out = Vec::new();
    for &n in at.iter().filter(|&&n| n >= 1 && n <= n_max) {
        let new_start = ((settings.relative_burnin * n as f64).floor() as usize).min(n - 1);
        while end < n {
            move_end(&mut counts, end, true);
            end += 1;
        }
        while start < new_start {
            move_end(&mut counts, start, false);
            start += 1;
        }
        let kept = (end - start) as f64;
        let (mut sum, mut max_sd, mut included) = (0.0, 0.0f64, 0usize);
        let mut freqs = vec![0.0; runs];
        for split in 0..table.len() {
            let mut any = false;
            for (f, c) in freqs.iter_mut().zip(&counts) {
                *f = c[split] as f64 / kept;
                any |= *f >= settings.min_freq;
            }
            if !any {
                continue;
            }
            let sd = crate::stats::sd(&freqs);
            sum += sd;
            max_sd = max_sd.max(sd);
            included += 1;
        }
        out.push(AsdsfPoint {
            trees: n,
            state: samples[0].states.get(n - 1).copied().unwrap_or(n as u64),
            asdsf: if included > 0 {
                sum / included as f64
            } else {
                f64::NAN
            },
            max_sd,
            splits: included,
        });
    }
    out
}

/// Split frequencies through time for one or more runs.
#[derive(Debug, Clone)]
pub struct SplitTraces {
    /// All splits seen in any run (shared ids across runs).
    pub splits: Vec<Bits>,
    pub window: usize,
    /// Per run: state of the last tree in each window.
    pub states: Vec<Vec<u64>>,
    /// `sliding[run][split][window]`: frequency within each window.
    pub sliding: Vec<Vec<Vec<f64>>>,
    /// `cumulative[run][split][window]`: frequency from the first kept tree
    /// to the end of each window.
    pub cumulative: Vec<Vec<Vec<f64>>>,
}

impl SplitTraces {
    /// Standard deviation of a split's sliding-window frequency, the largest
    /// over runs (RWTY orders splits this way: most variable first).
    pub fn variability(&self, split: usize) -> f64 {
        self.sliding
            .iter()
            .map(|run| crate::stats::sd(&run[split]))
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max)
    }

    /// Split indices ordered from most to least variable.
    pub fn by_variability(&self) -> Vec<usize> {
        let v: Vec<f64> = (0..self.splits.len())
            .map(|i| self.variability(i))
            .collect();
        let mut order: Vec<usize> = (0..self.splits.len()).collect();
        order.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
        order
    }
}

/// Sliding-window and cumulative split frequencies after discarding the
/// first `burnin` fraction of each run's trees (`ceil`, as in convenience).
pub fn split_traces(samples: &[&TreeSample], burnin: f64, window: usize) -> SplitTraces {
    let window = window.max(1);
    let (splits, maps) = shared_split_table(samples);
    let mut out = SplitTraces {
        splits,
        window,
        states: Vec::new(),
        sliding: Vec::new(),
        cumulative: Vec::new(),
    };
    for (s, map) in samples.iter().zip(&maps) {
        let skip = ((burnin * s.len() as f64).ceil() as usize).min(s.len());
        let kept = &s.trees[skip..];
        let n_windows = kept.len() / window;
        let mut sliding = vec![vec![0.0; n_windows]; out.splits.len()];
        let mut cumulative = vec![vec![0.0; n_windows]; out.splits.len()];
        let mut running = vec![0u32; out.splits.len()];
        let mut states = Vec::with_capacity(n_windows);
        for w in 0..n_windows {
            let mut in_window = vec![0u32; out.splits.len()];
            for tree in &kept[w * window..(w + 1) * window] {
                for &l in tree {
                    in_window[map[l as usize]] += 1;
                }
            }
            for g in 0..out.splits.len() {
                running[g] += in_window[g];
                sliding[g][w] = in_window[g] as f64 / window as f64;
                cumulative[g][w] = running[g] as f64 / ((w + 1) * window) as f64;
            }
            states.push(s.states[skip + (w + 1) * window - 1]);
        }
        out.states.push(states);
        out.sliding.push(sliding);
        out.cumulative.push(cumulative);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(trees: &[&str]) -> TreeSample {
        TreeSample::parse(&trees.iter().map(|t| format!("{t}\n")).collect::<String>()).unwrap()
    }

    #[test]
    fn asdsf_is_zero_for_identical_runs_and_large_for_disjoint_ones() {
        let ab = "((A,B),(C,D));";
        let ac = "((A,C),(B,D));";
        let a = sample(&[ab, ac, ab, ac]);
        let b = sample(&[ab, ac, ab, ac]);
        let pts = asdsf_trace(
            &[&a, &b],
            &[4],
            AsdsfSettings {
                relative_burnin: 0.0,
                min_freq: 0.1,
            },
        );
        assert_eq!(pts[0].asdsf, 0.0);
        assert_eq!(pts[0].splits, 2);

        let c = sample(&[ab, ab, ab, ab]);
        let d = sample(&[ac, ac, ac, ac]);
        let pts = asdsf_trace(
            &[&c, &d],
            &[4],
            AsdsfSettings {
                relative_burnin: 0.0,
                min_freq: 0.1,
            },
        );
        // Each split: frequencies 1 and 0, sd = sqrt(0.5).
        assert!((pts[0].asdsf - 0.5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn relative_burnin_moves_with_each_point() {
        let ab = "((A,B),(C,D));";
        let ac = "((A,C),(B,D));";
        // Run 1 starts with AC, then AB; run 2 is all AB.
        let a = sample(&[ac, ac, ab, ab, ab, ab, ab, ab]);
        let b = sample(&[ab; 8]);
        let s = AsdsfSettings {
            relative_burnin: 0.25,
            min_freq: 0.1,
        };
        let pts = asdsf_trace(&[&a, &b], &[4, 8], s);
        // n = 4: discard 1, keep [ac, ab, ab] → AC freq 1/3 vs 0.
        // n = 8: discard 2, keep only AB → identical runs.
        assert!(pts[0].asdsf > 0.0);
        assert_eq!(pts[1].asdsf, 0.0);
        assert_eq!(pts[1].splits, 1);
    }

    #[test]
    fn evaluation_points() {
        assert_eq!(even_points(10, 4), vec![3, 5, 8, 10]);
        assert_eq!(even_points(3, 10), vec![1, 2, 3]);
        assert_eq!(
            points_at_state_multiples(&[0, 100, 200, 300, 400], 200),
            vec![3, 5]
        );
    }

    #[test]
    fn sliding_and_cumulative_frequencies() {
        let ab = "((A,B),(C,D));";
        let ac = "((A,C),(B,D));";
        let a = sample(&[ab, ab, ac, ac, ab]);
        let t = split_traces(&[&a], 0.0, 2);
        let ab_id = t.splits.iter().position(|b| {
            crate::trees::bits_count(b) == 2 && {
                let names = a.split_taxa(b);
                names == vec!["C", "D"]
            }
        });
        let i = ab_id.unwrap();
        assert_eq!(t.sliding[0][i], vec![1.0, 0.0]); // last (incomplete) window dropped
        assert_eq!(t.cumulative[0][i], vec![1.0, 0.5]);
        assert_eq!(t.states[0], vec![1, 3]);
        assert_eq!(t.by_variability()[0..2].len(), 2);
    }
}

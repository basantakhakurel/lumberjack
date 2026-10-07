//! Loaded runs, cached per-trace statistics, and background jobs.
//!
//! Anything that scales with the number of samples (parsing, ESS, KDE,
//! convergence checks) runs on a worker thread so the UI never stalls; results
//! come back over a channel and are picked up in `App::poll_jobs`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use lumberjack_core::convenience::{self, Report, Settings};
use lumberjack_core::diagnostics::{Convergence, convergence};
use lumberjack_core::kde::{Density, gaussian_kde};
use lumberjack_core::{
    Burnin, CategoricalSummary, NumericSummary, TraceLog, TraceValues, TreeSample,
};
use rayon::prelude::*;

/// Integer traces with at most this many distinct values are drawn as bars.
const MAX_DISCRETE_LEVELS: usize = 50;

pub enum TraceStats {
    Numeric {
        summary: NumericSummary,
        density: Option<Density>,
        /// (value, proportion) for integer traces with few distinct values.
        frequencies: Option<Vec<(f64, f64)>>,
    },
    Categorical(CategoricalSummary),
}

impl TraceStats {
    pub fn ess(&self) -> Option<f64> {
        match self {
            TraceStats::Numeric { summary, .. } => Some(summary.ess),
            TraceStats::Categorical(_) => None,
        }
    }
}

pub struct Run {
    pub id: u64,
    pub log: Arc<TraceLog>,
    /// Burn-in in states; samples with state <= this are discarded.
    pub burnin: u64,
    /// Burn-in currently being edited in the UI (applied when editing stops).
    pub burnin_edit: u64,
    pub start: usize,
    pub stats: Vec<TraceStats>,
    pub recomputing: bool,
}

impl Run {
    pub fn kept(&self, trace: usize) -> Option<&[f64]> {
        self.log.traces[trace].numeric().map(|x| &x[self.start..])
    }

    pub fn trace_index(&self, name: &str) -> Option<usize> {
        self.log.traces.iter().position(|t| t.name == name)
    }
}

fn compute_stats(log: &TraceLog, start: usize) -> Vec<TraceStats> {
    log.traces
        .par_iter()
        .map(|t| match &t.values {
            TraceValues::Numeric { data, integer } => {
                let x = &data[start..];
                TraceStats::Numeric {
                    summary: NumericSummary::new(x),
                    density: gaussian_kde(x, 256),
                    frequencies: integer.then(|| frequencies(x)).flatten(),
                }
            }
            TraceValues::Categorical { levels, codes } => {
                TraceStats::Categorical(CategoricalSummary::new(levels, &codes[start..]))
            }
        })
        .collect()
}

fn frequencies(x: &[f64]) -> Option<Vec<(f64, f64)>> {
    let mut counts: Vec<(f64, usize)> = Vec::new();
    for &v in x {
        match counts.iter().position(|(k, _)| *k == v) {
            Some(i) => counts[i].1 += 1,
            None if counts.len() < MAX_DISCRETE_LEVELS => counts.push((v, 1)),
            None => return None,
        }
    }
    counts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = x.len() as f64;
    Some(counts.into_iter().map(|(v, c)| (v, c as f64 / n)).collect())
}

/// A tree file being read, with progress shared with the reading job.
pub struct Loading {
    pub id: u64,
    pub name: String,
    pub progress: Arc<crate::progress::TaskProgress>,
}

/// A posterior tree sample, used by the convergence check.
pub struct TreeFile {
    pub id: u64,
    pub sample: Arc<TreeSample>,
}

pub enum JobResult {
    Loaded {
        path: PathBuf,
        result: Result<Box<Run>, String>,
    },
    Restat {
        run_id: u64,
        burnin: u64,
        start: usize,
        stats: Vec<TraceStats>,
    },
    LoadedTrees {
        id: u64,
        path: PathBuf,
        /// `Err(None)` when the user cancelled.
        result: Result<Box<TreeFile>, Option<String>>,
    },
    Check(Result<Report, String>),
    /// A combined file was written (or failed).
    Exported(Result<String, String>),
    Rhat(Vec<(String, Convergence)>),
    /// A summary tree; `Err(None)` when cancelled.
    SummaryTree(Result<Box<lumberjack_core::sumtree::SummaryTree>, Option<String>>),
}

/// A run's inputs for the convergence check.
pub type CheckRun = (Option<Arc<TraceLog>>, Option<Arc<TreeSample>>);

pub struct Jobs {
    tx: Sender<JobResult>,
    pub rx: Receiver<JobResult>,
    pub running: usize,
    /// Tree files being read (large files can take a while).
    pub loading: Vec<Loading>,
    next_id: u64,
}

impl Default for Jobs {
    fn default() -> Self {
        let (tx, rx) = channel();
        Jobs {
            tx,
            rx,
            running: 0,
            loading: Vec::new(),
            next_id: 0,
        }
    }
}

impl Jobs {
    fn spawn(&mut self, ctx: &egui::Context, job: impl FnOnce() -> JobResult + Send + 'static) {
        self.running += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(job());
            ctx.request_repaint();
        });
    }

    /// Load a parameter log or, if the file looks like one, a tree file.
    pub fn load(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.next_id += 1;
        let id = self.next_id;
        if lumberjack_core::trees::is_tree_file(&path) {
            let task = Arc::new(crate::progress::TaskProgress::new(ctx));
            self.loading.push(Loading {
                id,
                name: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                progress: task.clone(),
            });
            self.spawn(ctx, move || {
                let progress =
                    |read: u64, total: u64| task.report(0, read as f64 / total.max(1) as f64);
                let opts = lumberjack_core::trees::ReadOptions {
                    thin: 1,
                    progress: Some(&progress),
                };
                let result = match TreeSample::from_path_with(&path, &opts) {
                    Ok(t) => Ok(Box::new(TreeFile {
                        id,
                        sample: Arc::new(t),
                    })),
                    Err(lumberjack_core::trees::TreeError::Cancelled) => Err(None),
                    Err(e) => Err(Some(e.to_string())),
                };
                JobResult::LoadedTrees { id, path, result }
            });
            return;
        }
        self.spawn(ctx, move || {
            let result = TraceLog::from_path(&path)
                .map_err(|e| e.to_string())
                .map(|log| {
                    // Default: discard the first 10% of states.
                    let burnin = (log.max_state() as f64 * 0.1).round() as u64;
                    let start = log.burnin_index(Burnin::States(burnin));
                    let stats = compute_stats(&log, start);
                    Box::new(Run {
                        id,
                        log: Arc::new(log),
                        burnin,
                        burnin_edit: burnin,
                        start,
                        stats,
                        recomputing: false,
                    })
                });
            JobResult::Loaded { path, result }
        });
    }

    /// Add an in-memory log (e.g. a combined trace) as a run, with no
    /// burn-in (any burn-in was applied when it was made). Returns its id.
    pub fn add_log(&mut self, ctx: &egui::Context, log: TraceLog) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.spawn(ctx, move || {
            let stats = compute_stats(&log, 0);
            let path = PathBuf::from(&log.name);
            JobResult::Loaded {
                path,
                result: Ok(Box::new(Run {
                    id,
                    log: Arc::new(log),
                    burnin: 0,
                    burnin_edit: 0,
                    start: 0,
                    stats,
                    recomputing: false,
                })),
            }
        });
        id
    }

    /// Write a combined log or tree file in the background.
    pub fn export(
        &mut self,
        ctx: &egui::Context,
        job: crate::combine_ui::ExportJob,
        path: PathBuf,
    ) {
        self.spawn(ctx, move || JobResult::Exported(job.run(&path)));
    }

    /// Summary tree (MCC, MAP or CCD) of tree files, read again from disk.
    pub fn summary_tree(&mut self, ctx: &egui::Context, job: crate::sumtree_ui::Job) {
        self.spawn(ctx, move || JobResult::SummaryTree(job.run().map(Box::new)));
    }

    pub fn restat(&mut self, ctx: &egui::Context, run: &mut Run) {
        run.recomputing = true;
        let (log, run_id, burnin) = (run.log.clone(), run.id, run.burnin_edit);
        self.spawn(ctx, move || {
            let start = log.burnin_index(Burnin::States(burnin));
            JobResult::Restat {
                run_id,
                burnin,
                start,
                stats: compute_stats(&log, start),
            }
        });
    }

    /// Convergence check over runs, each a log and/or a tree sample.
    pub fn check(&mut self, ctx: &egui::Context, runs: Vec<CheckRun>, settings: Settings) {
        self.spawn(ctx, move || {
            let refs: Vec<convenience::Run> = runs
                .iter()
                .map(|(l, t)| convenience::Run {
                    log: l.as_deref(),
                    trees: t.as_deref(),
                })
                .collect();
            JobResult::Check(convenience::assess_runs(&refs, &settings))
        });
    }

    /// R̂ / bulk-ESS / tail-ESS for every numeric trace shared by all runs.
    pub fn rhat(&mut self, ctx: &egui::Context, runs: Vec<(Arc<TraceLog>, usize)>) {
        self.spawn(ctx, move || {
            let Some((first, _)) = runs.first() else {
                return JobResult::Rhat(Vec::new());
            };
            let mut rows: Vec<(String, Convergence)> = first
                .traces
                .par_iter()
                .filter_map(|t| {
                    let chains: Option<Vec<&[f64]>> = runs
                        .iter()
                        .map(|(l, s)| l.trace(&t.name).and_then(|t| t.numeric()).map(|x| &x[*s..]))
                        .collect();
                    chains.map(|c| (t.name.clone(), convergence(&c)))
                })
                .collect();
            // Worst first; NaN (constant traces) last.
            rows.sort_by(|a, b| {
                let key = |c: &Convergence| {
                    if c.rhat.is_nan() {
                        f64::NEG_INFINITY
                    } else {
                        c.rhat
                    }
                };
                key(&b.1).total_cmp(&key(&a.1))
            });
            JobResult::Rhat(rows)
        });
    }
}

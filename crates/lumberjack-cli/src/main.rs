use std::io::IsTerminal as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use lumberjack_core::convenience::{self, Settings};
use lumberjack_core::diagnostics::convergence;
use lumberjack_core::{Burnin, NumericSummary, TraceLog, TreeSample};
use lumberjack_core::{combine, splitfreq, sumtree, trees};
use rayon::prelude::*;

/// `writeln!` into the output buffer; writing to a `String` cannot fail.
macro_rules! out {
    ($o:expr $(, $($arg:tt)*)?) => {{
        use std::fmt::Write as _;
        let _ = writeln!($o $(, $($arg)*)?);
    }};
}

#[derive(Parser)]
#[command(
    name = "lumberjack-cli",
    version,
    about = "MCMC trace summaries and convergence diagnostics"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum ModeArg {
    Sequential,
    Mixed,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum NumberingArg {
    Sample,
    Continuing,
    Original,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum TopologyArg {
    /// MAP tree of the CCD0 (Berling, Bouckaert & Gavryushkin 2025)
    Ccd0,
    /// MAP tree of the CCD1 (Larget 2013)
    Ccd1,
    /// Maximum clade credibility tree
    Mcc,
    /// Most frequent sampled topology
    Map,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum HeightsArg {
    /// Common-ancestor heights (TreeAnnotator default)
    Ca,
    Mean,
    Median,
    /// Heights of the chosen sampled tree (mcc/map only)
    Keep,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum RootingArg {
    Auto,
    Rooted,
    Unrooted,
}

#[derive(Subcommand)]
enum Command {
    /// Summary statistics per trace (mean, HPD, ESS, …), plus R̂ and
    /// bulk/tail ESS across files when more than one is given.
    Summary {
        files: Vec<PathBuf>,
        /// Burn-in as a percentage of the final state ("10%") or a state number ("5000000").
        #[arg(short, long, default_value = "10%", value_parser = parse_burnin)]
        burnin: Burnin,
        /// Tab-separated output for scripting.
        #[arg(long)]
        tsv: bool,
    },
    /// Convergence assessment following Fabreti & Höhna (2022) / `convenience`.
    ///
    /// Accepts parameter logs, tree files, or both; a log and a tree file
    /// with the same name apart from the extension (run_1.log, run_1.trees)
    /// form one run. If runs share a name, each needs its own folder.
    Check {
        files: Vec<PathBuf>,
        /// Burn-in as a fraction of samples ("0.25" or "25%"); omitted = automatic.
        #[arg(short, long, value_parser = parse_fraction)]
        burnin: Option<f64>,
        /// Target precision for probability estimates; sets the minimum ESS.
        #[arg(short, long, default_value_t = 0.01)]
        precision: f64,
        /// List every parameter and split, not only failures.
        #[arg(short, long)]
        verbose: bool,
        /// Compare only splits seen in both runs, as `convenience` does
        /// (default: a split missing from a run counts as frequency 0).
        #[arg(long)]
        splits_in_both_only: bool,
        /// Tab-separated tables of every statistic, for scripting.
        #[arg(long)]
        tsv: bool,
        /// Keep every Nth tree of each tree file (thins very large files).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
    },
    /// Average standard deviation of split frequencies (ASDSF) between tree
    /// files, over the course of the runs (as MrBayes reports it).
    Asdsf {
        files: Vec<PathBuf>,
        /// Fraction of the trees sampled so far discarded at each point.
        #[arg(long, default_value_t = 0.25)]
        relative_burnin: f64,
        /// Ignore splits below this frequency in every run.
        #[arg(long, default_value_t = 0.1)]
        min_freq: f64,
        /// Evaluate at every multiple of this many generations, like MrBayes'
        /// diagnfreq (default: 20 evenly spaced points).
        #[arg(long)]
        diagnfreq: Option<u64>,
        /// Evaluate after every this many trees (instead of --diagnfreq).
        #[arg(long, conflicts_with = "diagnfreq")]
        every: Option<usize>,
        /// Number of evenly spaced points when neither --diagnfreq nor --every is given.
        #[arg(long, default_value_t = 20)]
        points: usize,
        #[arg(long)]
        tsv: bool,
        /// Keep every Nth tree of each tree file (thins very large files).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
    },
    /// Combine runs into one log (and tree file), as RevBayes's `combine`
    /// option and LogCombiner do. Rows and trees are copied verbatim;
    /// only the state is rewritten and a Replicate_ID column added.
    Combine {
        /// Parameter logs and/or tree files; a log and a tree file with the
        /// same name apart from the extension form one run. If runs share a
        /// name, each needs its own folder.
        files: Vec<PathBuf>,
        /// sequential: run 1, then run 2, …; mixed: one sample from each run in turn.
        #[arg(short, long, value_enum, default_value_t = ModeArg::Sequential)]
        mode: ModeArg,
        /// Burn-in per run, as a percentage of the last state ("10%") or a state number.
        #[arg(short, long, default_value = "0", value_parser = parse_burnin)]
        burnin: Burnin,
        /// Keep every Nth sample of each run after burn-in.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
        /// sample: 0, 1, 2, … (RevBayes); continuing: one long run's states
        /// (LogCombiner); original: each sample keeps its state.
        #[arg(long, value_enum, default_value_t = NumberingArg::Sample)]
        numbering: NumberingArg,
        /// Leave out the Replicate_ID column.
        #[arg(long)]
        no_replicate: bool,
        /// Combined log (or combined trees, when only tree files are given).
        #[arg(short, long)]
        output: PathBuf,
        /// Combined trees, when both logs and tree files are given.
        #[arg(long)]
        trees_output: Option<PathBuf>,
    },
    /// Summary tree (CCD0/CCD1 MAP, MCC or MAP topology) with node heights
    /// and BEAST-style annotations, as TreeAnnotator writes it.
    SummaryTree {
        /// Tree files (runs) to summarise together.
        files: Vec<PathBuf>,
        #[arg(short, long, value_enum, default_value_t = TopologyArg::Ccd0)]
        topology: TopologyArg,
        #[arg(long, value_enum, default_value_t = HeightsArg::Ca)]
        heights: HeightsArg,
        /// Burn-in as a percentage of each file's trees (rounded down, as TreeAnnotator does).
        #[arg(short, long, default_value_t = 10)]
        burnin: u32,
        #[arg(long, value_enum, default_value_t = RootingArg::Auto)]
        rooting: RootingArg,
        /// Keep every Nth tree.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
        /// Output NEXUS file.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Split frequencies over time: in consecutive windows of trees and
    /// cumulatively, most variable splits first.
    Splits {
        files: Vec<PathBuf>,
        /// Fraction of each run's trees discarded first ("0.1" or "10%").
        #[arg(short, long, default_value = "0", value_parser = parse_fraction)]
        burnin: f64,
        /// Trees per window.
        #[arg(short, long, default_value_t = 20)]
        window: usize,
        /// Number of splits listed (most variable first); 0 lists all.
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Every split and window as tab-separated rows.
        #[arg(long)]
        tsv: bool,
        /// Keep every Nth tree of each tree file (thins very large files).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
    },
}

fn parse_burnin(s: &str) -> Result<Burnin, String> {
    if let Some(p) = s.strip_suffix('%') {
        let p: f64 = p.trim().parse().map_err(|e| format!("{e}"))?;
        return Ok(Burnin::Fraction(p / 100.0));
    }
    s.parse::<u64>()
        .map(Burnin::States)
        .map_err(|_| "expected a percentage like 10% or a state number".into())
}

fn parse_fraction(s: &str) -> Result<f64, String> {
    let v = match s.strip_suffix('%') {
        Some(p) => p.trim().parse::<f64>().map_err(|e| format!("{e}"))? / 100.0,
        None => s.parse::<f64>().map_err(|e| format!("{e}"))?,
    };
    if (0.0..1.0).contains(&v) {
        Ok(v)
    } else {
        Err("burn-in must be in [0, 1)".into())
    }
}

fn load(files: &[PathBuf]) -> Result<Vec<TraceLog>> {
    if files.is_empty() {
        bail!("no input files given");
    }
    files
        .par_iter()
        .map(|f| TraceLog::from_path(f).with_context(|| format!("reading {}", f.display())))
        .collect()
}

/// Read tree files in parallel, keeping every `thin`-th tree, with combined
/// progress on stderr for large inputs when stderr is a terminal.
fn read_trees(files: &[&Path], thin: u64) -> Result<Vec<TreeSample>> {
    let total: u64 = files
        .iter()
        .map(|f| f.metadata().map(|m| m.len()).unwrap_or(0))
        .sum();
    let read: Vec<AtomicU64> = files.iter().map(|_| AtomicU64::new(0)).collect();
    let show = std::io::stderr().is_terminal() && total > 64 << 20;
    let last = AtomicU64::new(u64::MAX);
    let report = |i: usize, bytes: u64| {
        read[i].store(bytes, Ordering::Relaxed);
        if show {
            let sum: u64 = read.iter().map(|r| r.load(Ordering::Relaxed)).sum();
            let pct = sum * 100 / total.max(1);
            if last.swap(pct, Ordering::Relaxed) != pct {
                eprint!("\rReading {} tree file(s): {pct}%", files.len());
            }
        }
        true
    };
    let samples = files
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            let progress = |bytes: u64, _: u64| report(i, bytes);
            let opts = trees::ReadOptions {
                thin: thin as usize,
                progress: Some(&progress),
            };
            TreeSample::from_path_with(f, &opts).with_context(|| format!("reading {}", f.display()))
        })
        .collect::<Result<Vec<_>>>();
    if show {
        eprint!("\r{:50}\r", "");
    }
    samples
}

fn load_trees(files: &[PathBuf], thin: u64) -> Result<Vec<TreeSample>> {
    if files.is_empty() {
        bail!("no input files given");
    }
    let paths: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    let samples = read_trees(&paths, thin)?;
    if let Some(other) = samples.iter().find(|s| s.taxa != samples[0].taxa) {
        bail!("{} and {} have different taxa", samples[0].name, other.name);
    }
    Ok(samples)
}

/// Burn-in cutoff in states for a run whose last state is `max_state`.
fn cutoff(burnin: Burnin, max_state: u64) -> u64 {
    match burnin {
        Burnin::States(s) => s,
        Burnin::Fraction(f) => (f.clamp(0.0, 1.0) * max_state as f64).round() as u64,
    }
}

fn run_combine(
    files: &[PathBuf],
    burnin: Burnin,
    opts: &combine::Options,
    output: &Path,
    trees_output: Option<&Path>,
) -> Result<()> {
    let (tree_paths, log_paths): (Vec<&Path>, Vec<&Path>) = files
        .iter()
        .map(PathBuf::as_path)
        .partition(|f| trees::is_tree_file(f));
    let runs = convenience::pair_by_stem(&log_paths, &tree_paths).map_err(anyhow::Error::msg)?;
    if runs.len() < 2 {
        bail!("combining needs at least two runs");
    }
    let logs: Vec<&Path> = runs
        .iter()
        .filter_map(|&(l, _)| l.map(|i| log_paths[i]))
        .collect();
    let trees: Vec<&Path> = runs
        .iter()
        .filter_map(|&(_, t)| t.map(|i| tree_paths[i]))
        .collect();
    let create = |p: &Path| -> Result<std::io::BufWriter<std::fs::File>> {
        Ok(std::io::BufWriter::new(
            std::fs::File::create(p).with_context(|| format!("creating {}", p.display()))?,
        ))
    };
    let report = |what: &str, plan: &combine::Plan, path: &Path| {
        eprint!(
            "{what}: {} samples from {} runs → {}",
            plan.entries.len(),
            runs.len(),
            path.display()
        );
        if plan.truncated > 0 {
            eprint!(
                " ({} samples left out so every run contributes equally)",
                plan.truncated
            );
        }
        eprintln!();
    };

    if !logs.is_empty() {
        let parsed: Vec<TraceLog> = logs
            .par_iter()
            .map(|p| TraceLog::from_path(p).with_context(|| format!("reading {}", p.display())))
            .collect::<Result<_>>()?;
        let states: Vec<&[u64]> = parsed.iter().map(|l| l.states.as_slice()).collect();
        let starts: Vec<usize> = parsed.iter().map(|l| l.burnin_index(burnin)).collect();
        let plan = combine::plan(&states, &starts, opts);
        combine::write_logs(&logs, &plan, opts, &mut create(output)?)?;
        report("log", &plan, output);
    }
    if !trees.is_empty() {
        let out = match (logs.is_empty(), trees_output) {
            (true, _) => output,
            (false, Some(p)) => p,
            (false, None) => bail!("give --trees-output for the combined trees"),
        };
        let samples = read_trees(&trees, 1)?;
        let states: Vec<&[u64]> = samples.iter().map(|s| s.states.as_slice()).collect();
        let starts: Vec<usize> = samples
            .iter()
            .map(|s| {
                combine::start_index(
                    &s.states,
                    cutoff(burnin, s.states.last().copied().unwrap_or(0)),
                )
            })
            .collect();
        let plan = combine::plan(&states, &starts, opts);
        combine::write_trees(&trees, &plan, opts, &mut create(out)?)?;
        report("trees", &plan, out);
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut o = String::new();
    match Cli::parse().command {
        Command::Summary { files, burnin, tsv } => summary(&mut o, &load(&files)?, burnin, tsv),
        Command::Check {
            files,
            burnin,
            precision,
            verbose,
            splits_in_both_only,
            tsv,
            thin,
        } => {
            if files.is_empty() {
                bail!("no input files given");
            }
            let (tree_paths, log_paths): (Vec<&PathBuf>, Vec<&PathBuf>) =
                files.iter().partition(|f| trees::is_tree_file(f));
            let logs: Vec<TraceLog> = log_paths
                .par_iter()
                .map(|f| TraceLog::from_path(f).with_context(|| format!("reading {}", f.display())))
                .collect::<Result<_>>()?;
            let tree_samples = read_trees(
                &tree_paths.iter().map(|p| p.as_path()).collect::<Vec<_>>(),
                thin,
            )?;
            let pairs = convenience::pair_by_stem(
                &log_paths.iter().map(|p| p.as_path()).collect::<Vec<_>>(),
                &tree_paths.iter().map(|p| p.as_path()).collect::<Vec<_>>(),
            )
            .map_err(anyhow::Error::msg)?;
            let runs: Vec<convenience::Run> = pairs
                .iter()
                .map(|&(l, t)| convenience::Run {
                    log: l.map(|i| &logs[i]),
                    trees: t.map(|i| &tree_samples[i]),
                })
                .collect();
            let settings = Settings {
                precision,
                burnin,
                splits_in_both_only,
                ..Settings::default()
            };
            let report = convenience::assess_runs(&runs, &settings).map_err(anyhow::Error::msg)?;
            if tsv {
                print_check_tsv(&mut o, &report);
            } else {
                print_check(&mut o, &report, verbose);
            }
        }
        Command::Asdsf {
            files,
            relative_burnin,
            min_freq,
            diagnfreq,
            every,
            points,
            tsv,
            thin,
        } => {
            let samples = load_trees(&files, thin)?;
            if samples.len() < 2 {
                bail!("ASDSF compares runs: give two or more tree files");
            }
            let refs: Vec<&TreeSample> = samples.iter().collect();
            let n = refs.iter().map(|s| s.len()).min().unwrap_or(0);
            let at = match (diagnfreq, every) {
                (Some(d), _) => splitfreq::points_at_state_multiples(&refs[0].states, d),
                (None, Some(e)) => (1..=n / e.max(1)).map(|k| k * e.max(1)).collect(),
                (None, None) => splitfreq::even_points(n, points),
            };
            let settings = splitfreq::AsdsfSettings {
                relative_burnin,
                min_freq,
            };
            let rows: Vec<Vec<String>> = splitfreq::asdsf_trace(&refs, &at, settings)
                .iter()
                .map(|p| {
                    let f = |v: f64| {
                        if tsv {
                            v.to_string()
                        } else {
                            format!("{v:.6}")
                        }
                    };
                    vec![
                        p.state.to_string(),
                        p.trees.to_string(),
                        f(p.asdsf),
                        f(p.max_sd),
                        p.splits.to_string(),
                    ]
                })
                .collect();
            if !tsv {
                out!(
                    o,
                    "ASDSF across {} runs ({}% relative burn-in at each point; splits with frequency >= {} in any run)",
                    refs.len(),
                    relative_burnin * 100.0,
                    min_freq
                );
            }
            print_table(
                &mut o,
                &["state", "trees", "ASDSF", "max_SD", "splits"],
                &rows,
                tsv,
            );
        }
        Command::Combine {
            files,
            mode,
            burnin,
            thin,
            numbering,
            no_replicate,
            output,
            trees_output,
        } => {
            let opts = combine::Options {
                mode: match mode {
                    ModeArg::Sequential => combine::Mode::Sequential,
                    ModeArg::Mixed => combine::Mode::Mixed,
                },
                thin: thin as usize,
                numbering: match numbering {
                    NumberingArg::Sample => combine::Numbering::SampleIndex,
                    NumberingArg::Continuing => combine::Numbering::Continuing,
                    NumberingArg::Original => combine::Numbering::Original,
                },
                replicate_column: !no_replicate,
            };
            run_combine(&files, burnin, &opts, &output, trees_output.as_deref())?;
        }
        Command::SummaryTree {
            files,
            topology,
            heights,
            burnin,
            rooting,
            thin,
            output,
        } => {
            if files.is_empty() {
                bail!("no input files given");
            }
            let opts = sumtree::Options {
                topology: match topology {
                    TopologyArg::Ccd0 => sumtree::TopologyMethod::Ccd0,
                    TopologyArg::Ccd1 => sumtree::TopologyMethod::Ccd1,
                    TopologyArg::Mcc => sumtree::TopologyMethod::Mcc,
                    TopologyArg::Map => sumtree::TopologyMethod::Map,
                },
                heights: match heights {
                    HeightsArg::Ca => sumtree::HeightMethod::CommonAncestor,
                    HeightsArg::Mean => sumtree::HeightMethod::Mean,
                    HeightsArg::Median => sumtree::HeightMethod::Median,
                    HeightsArg::Keep => sumtree::HeightMethod::Keep,
                },
                rooting: match rooting {
                    RootingArg::Auto => sumtree::Rooting::Auto,
                    RootingArg::Rooted => sumtree::Rooting::Rooted,
                    RootingArg::Unrooted => sumtree::Rooting::Unrooted,
                },
                burnin: f64::from(burnin) / 100.0,
                thin: thin as usize,
                ..Default::default()
            };
            let paths: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
            // Burn-in in trees per file: floor(percent · trees / 100), like TreeAnnotator.
            let skips: Vec<usize> = paths
                .par_iter()
                .map(|p| {
                    sumtree::count_trees(p)
                        .map(|n| burnin as usize * n / 100)
                        .with_context(|| format!("reading {}", p.display()))
                })
                .collect::<Result<_>>()?;
            let tree = sumtree::summarize(&paths, &skips, &opts).map_err(anyhow::Error::msg)?;
            let mut w = std::io::BufWriter::new(
                std::fs::File::create(&output)
                    .with_context(|| format!("creating {}", output.display()))?,
            );
            tree.write_nexus(&mut w)?;
            for note in &tree.notes {
                eprintln!("{note}");
            }
            eprintln!("written to {}", output.display());
        }
        Command::Splits {
            files,
            burnin,
            window,
            top,
            tsv,
            thin,
        } => {
            let samples = load_trees(&files, thin)?;
            let refs: Vec<&TreeSample> = samples.iter().collect();
            let t = splitfreq::split_traces(&refs, burnin, window);
            let order = t.by_variability();
            let shown = if top == 0 {
                order.len()
            } else {
                top.min(order.len())
            };
            let taxa = &refs[0].taxa;
            let name = |i: usize| {
                (0..taxa.len())
                    .filter(|&k| trees::bits_contains(&t.splits[i], k))
                    .map(|k| taxa[k].as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            if tsv {
                out!(o, "split\trun\tstate\tsliding\tcumulative");
                for &i in &order[..shown] {
                    for (r, s) in refs.iter().enumerate() {
                        for (w, state) in t.states[r].iter().enumerate() {
                            out!(
                                o,
                                "{}\t{}\t{}\t{}\t{}",
                                name(i),
                                s.name,
                                state,
                                t.sliding[r][i][w],
                                t.cumulative[r][i][w]
                            );
                        }
                    }
                }
            } else {
                out!(
                    o,
                    "{} splits; windows of {} trees; most variable first (SD of window frequencies)",
                    t.splits.len(),
                    window
                );
                let mut header = vec!["SD".to_string()];
                header.extend(refs.iter().map(|s| format!("final {}", s.name)));
                header.push("split".into());
                let rows: Vec<Vec<String>> = order[..shown]
                    .iter()
                    .map(|&i| {
                        let mut row = vec![format!("{:.4}", t.variability(i))];
                        row.extend(
                            t.cumulative
                                .iter()
                                .map(|c| c[i].last().map_or("—".into(), |v| format!("{v:.3}"))),
                        );
                        row.push(format!("{{{}}}", name(i)));
                        row
                    })
                    .collect();
                let header: Vec<&str> = header.iter().map(String::as_str).collect();
                print_table(&mut o, &header, &rows, false);
            }
        }
    }
    // Write in one go and treat a closed pipe (e.g. `| head`) as success.
    match std::io::stdout().write_all(o.as_bytes()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(e.into()),
        _ => Ok(()),
    }
}

fn fmt(v: f64) -> String {
    if !v.is_finite() {
        return "NaN".into();
    }
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e5).contains(&a) {
        format!("{v:.4e}")
    } else {
        format!("{v:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Full precision for machine-readable output, compact otherwise.
fn num(v: f64, tsv: bool) -> String {
    if tsv { v.to_string() } else { fmt(v) }
}

fn print_table(o: &mut String, header: &[&str], rows: &[Vec<String>], tsv: bool) {
    if tsv {
        out!(o, "{}", header.join("\t"));
        for r in rows {
            out!(o, "{}", r.join("\t"));
        }
        return;
    }
    let widths: Vec<usize> = (0..header.len())
        .map(|c| {
            rows.iter()
                .map(|r| r[c].chars().count())
                .chain([header[c].chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |cells: &[&str]| {
        cells
            .iter()
            .zip(&widths)
            .enumerate()
            .map(|(i, (c, w))| {
                if i == 0 {
                    format!("{c:<w$}")
                } else {
                    format!("{c:>w$}")
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
    };
    out!(o, "{}", line(header));
    for r in rows {
        let cells: Vec<&str> = r.iter().map(String::as_str).collect();
        out!(o, "{}", line(&cells));
    }
}

fn summary(o: &mut String, logs: &[TraceLog], burnin: Burnin, tsv: bool) {
    let mut header = vec![
        "statistic",
        "mean",
        "sd",
        "stderr",
        "median",
        "hpd95.lo",
        "hpd95.hi",
        "ESS",
    ];
    if tsv {
        header.insert(0, "file");
    }
    for log in logs {
        let start = log.burnin_index(burnin);
        if !tsv {
            let skipped = if log.skipped_rows > 0 {
                format!(", {} malformed rows skipped", log.skipped_rows)
            } else {
                String::new()
            };
            out!(
                o,
                "\n{}  ({} samples, {} after burn-in{skipped})",
                log.name,
                log.sample_count(),
                log.sample_count() - start,
            );
        }
        let rows: Vec<Vec<String>> = log
            .traces
            .par_iter()
            .filter_map(|t| t.numeric().map(|x| (t, &x[start..])))
            .map(|(t, x)| {
                let s = NumericSummary::new(x);
                let fmt = |v| num(v, tsv);
                let flag = if tsv {
                    ""
                } else if s.ess < 100.0 {
                    "*"
                } else if s.ess < 200.0 {
                    "+"
                } else {
                    ""
                };
                let mut row = vec![
                    t.name.clone(),
                    fmt(s.mean),
                    fmt(s.sd),
                    fmt(s.stderr_mean),
                    fmt(s.median),
                    fmt(s.hpd95.0),
                    fmt(s.hpd95.1),
                    format!("{}{flag}", fmt(s.ess)),
                ];
                if tsv {
                    row.insert(0, log.name.clone());
                }
                row
            })
            .collect();
        print_table(o, &header, &rows, tsv);
    }

    if logs.len() > 1 {
        print_multichain(o, logs, burnin, tsv);
    }
}

fn print_multichain(o: &mut String, logs: &[TraceLog], burnin: Burnin, tsv: bool) {
    let starts: Vec<usize> = logs.iter().map(|l| l.burnin_index(burnin)).collect();
    let chains_for = |name: &str| -> Option<Vec<&[f64]>> {
        logs.iter()
            .zip(&starts)
            .map(|(l, &s)| l.trace(name).and_then(|t| t.numeric()).map(|x| &x[s..]))
            .collect()
    };
    let rows: Vec<Vec<String>> = logs[0]
        .traces
        .par_iter()
        .filter_map(|t| chains_for(&t.name).map(|c| (t, c)))
        .map(|(t, chains)| {
            let c = convergence(&chains);
            let fmt = |v| num(v, tsv);
            let flag = if !tsv && c.rhat > 1.01 { " *" } else { "" };
            vec![
                t.name.clone(),
                format!("{}{flag}", fmt(c.rhat)),
                fmt(c.ess_bulk),
                fmt(c.ess_tail),
            ]
        })
        .collect();
    out!(o);
    if !tsv {
        out!(
            o,
            "Across {} chains (rank-normalized; * marks R̂ > 1.01)",
            logs.len()
        );
    }
    print_table(
        o,
        &["statistic", "Rhat", "ESS_bulk", "ESS_tail"],
        &rows,
        tsv,
    );
}

fn print_check(o: &mut String, r: &convenience::Report, verbose: bool) {
    out!(
        o,
        "{}",
        if r.converged() {
            "ACHIEVED CONVERGENCE"
        } else {
            "FAILED CONVERGENCE"
        }
    );
    if r.burnin_failed {
        out!(
            o,
            "  no burn-in up to 50% made the first and last 20% of each run agree"
        );
    }
    out!(o, "burn-in: {:.0}% of samples", r.burnin * 100.0);
    out!(
        o,
        "minimum ESS: {}   KS threshold: {:.4}",
        r.min_ess,
        r.ks_threshold
    );
    out!(o);

    let ess_fail: Vec<_> = r.ess_failures().collect();
    if !ess_fail.is_empty() {
        out!(o, "ESS below {}:", r.min_ess);
        for (p, run) in &ess_fail {
            out!(
                o,
                "  {:<30} {:<20} {}",
                p.name,
                r.run_names[*run],
                fmt(p.ess[*run])
            );
        }
        out!(o);
    }
    let pairs = r.pairs();
    let ks_fail: Vec<_> = r.ks_failures().collect();
    if !ks_fail.is_empty() {
        out!(o, "KS test failures between runs:");
        for (p, pair) in &ks_fail {
            let k = pairs.iter().position(|q| q == pair).unwrap();
            out!(
                o,
                "  {:<30} {} vs {}  D = {:.4}",
                p.name,
                r.run_names[pair.0],
                r.run_names[pair.1],
                p.ks[k]
            );
        }
        out!(o);
    }
    if !r.constant.is_empty() {
        out!(o, "Excluded (no variation): {}", r.constant.join(", "));
        out!(o);
    }
    if let Some(t) = &r.trees {
        print_tree_check(o, r, t, verbose);
    }
    for (i, run) in r.run_names.iter().enumerate() {
        if let Some(p) = r
            .parameters
            .iter()
            .min_by(|a, b| a.ess[i].total_cmp(&b.ess[i]))
        {
            out!(o, "lowest ESS in {run}: {} = {}", p.name, fmt(p.ess[i]));
        }
    }
    if verbose {
        out!(o);
        let mut header: Vec<String> = vec!["parameter".into()];
        header.extend(r.run_names.iter().map(|n| format!("ESS {n}")));
        header.extend(pairs.iter().map(|(a, b)| format!("KS {}-{}", a + 1, b + 1)));
        let rows: Vec<Vec<String>> = r
            .parameters
            .iter()
            .map(|p| {
                std::iter::once(p.name.clone())
                    .chain(p.ess.iter().map(|&e| fmt(e)))
                    .chain(p.ks.iter().map(|&d| format!("{d:.4}")))
                    .collect()
            })
            .collect();
        let header: Vec<&str> = header.iter().map(String::as_str).collect();
        print_table(o, &header, &rows, false);
    }
}

fn print_tree_check(
    o: &mut String,
    r: &convenience::Report,
    t: &convenience::TreeReport,
    verbose: bool,
) {
    let pairs = r.pairs();
    let ess_fail = t.ess_failures(r.min_ess);
    if !ess_fail.is_empty() {
        out!(o, "Split ESS below {}:", r.min_ess);
        for &(split, run) in &ess_fail {
            out!(
                o,
                "  {:<20} ESS {:>8}  freq {:.3}  {{{}}}",
                r.run_names[run],
                fmt(t.ess[run][split].unwrap_or(f64::NAN)),
                t.frequencies[run][split],
                t.split_name(split)
            );
        }
        out!(o);
    }
    let diff_fail = t.comparison_failures();
    if !diff_fail.is_empty() {
        out!(o, "Split frequency differences above threshold:");
        for (p, c) in &diff_fail {
            let (a, b) = pairs[*p];
            out!(
                o,
                "  {} vs {}  mean {:.3}  diff {:.3} >= {:.3}  {{{}}}",
                r.run_names[a],
                r.run_names[b],
                c.mean,
                c.diff,
                c.threshold.unwrap_or(f64::NAN),
                t.split_name(c.split)
            );
        }
        out!(o);
    }
    for (run, name) in r.run_names.iter().enumerate() {
        let (high, low) = t.excluded(run);
        out!(
            o,
            "{name}: {} trees after burn-in, {} splits checked for ESS, {} with frequency > 0.975, {} < 0.025",
            t.trees_used[run],
            t.ess[run].iter().filter(|e| e.is_some()).count(),
            high.len(),
            low.len()
        );
        if let Some((split, e)) = t.ess[run]
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.map(|e| (i, e)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
        {
            out!(
                o,
                "  lowest split ESS: {} {{{}}}",
                fmt(e),
                t.split_name(split)
            );
        }
    }
    out!(o);
    if verbose {
        let mut header: Vec<String> = vec!["split".into()];
        header.extend(r.run_names.iter().map(|n| format!("freq {n}")));
        header.extend(r.run_names.iter().map(|n| format!("ESS {n}")));
        let rows: Vec<Vec<String>> = (0..t.splits.len())
            .map(|i| {
                std::iter::once(format!("{{{}}}", t.split_name(i)))
                    .chain(t.frequencies.iter().map(|f| format!("{:.3}", f[i])))
                    .chain(t.ess.iter().map(|e| e[i].map_or("—".into(), fmt)))
                    .collect()
            })
            .collect();
        let header: Vec<&str> = header.iter().map(String::as_str).collect();
        print_table(o, &header, &rows, false);
        out!(o);
    }
}

/// Every statistic of a convergence check as tab-separated tables, each
/// preceded by a `# name` line.
fn print_check_tsv(o: &mut String, r: &convenience::Report) {
    let pairs = r.pairs();
    let pair_name = |(a, b): (usize, usize)| format!("{}|{}", r.run_names[a], r.run_names[b]);
    out!(o, "# summary");
    out!(o, "converged\tburnin\tburnin_failed\tmin_ess\tks_threshold");
    out!(
        o,
        "{}\t{}\t{}\t{}\t{}",
        r.converged(),
        r.burnin,
        r.burnin_failed,
        r.min_ess,
        r.ks_threshold
    );
    if !r.parameters.is_empty() {
        out!(o, "# parameters");
        out!(o, "parameter\trun\tess");
        for p in &r.parameters {
            for (i, e) in p.ess.iter().enumerate() {
                out!(o, "{}\t{}\t{}", p.name, r.run_names[i], e);
            }
        }
        out!(o, "# ks");
        out!(o, "parameter\tpair\tD");
        for p in &r.parameters {
            for (k, d) in p.ks.iter().enumerate() {
                out!(o, "{}\t{}\t{}", p.name, pair_name(pairs[k]), d);
            }
        }
    }
    if let Some(t) = &r.trees {
        out!(o, "# split_frequencies");
        out!(o, "split\trun\tfrequency\tess");
        for (run, f) in t.frequencies.iter().enumerate() {
            for (i, v) in f.iter().enumerate() {
                if *v > 0.0 {
                    let e = t.ess[run][i].map_or(String::from("NA"), |e| e.to_string());
                    out!(o, "{}\t{}\t{}\t{}", t.split_name(i), r.run_names[run], v, e);
                }
            }
        }
        out!(o, "# split_comparisons");
        out!(o, "split\tpair\tmean\tdiff\tthreshold\tfailed");
        for (k, cs) in t.comparisons.iter().enumerate() {
            for c in cs {
                let thr = c.threshold.map_or(String::from("NA"), |v| v.to_string());
                out!(
                    o,
                    "{}\t{}\t{}\t{}\t{}\t{}",
                    t.split_name(c.split),
                    pair_name(pairs[k]),
                    c.mean,
                    c.diff,
                    thr,
                    c.failed()
                );
            }
        }
    }
}

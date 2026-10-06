use std::io::IsTerminal as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use lumberjack_core::diagnostics::convergence;
use lumberjack_core::{Burnin, NumericSummary, TraceLog, TreeSample};
use lumberjack_core::{splitfreq, trees};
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

fn main() -> Result<()> {
    let mut o = String::new();
    match Cli::parse().command {
        Command::Summary { files, burnin, tsv } => summary(&mut o, &load(&files)?, burnin, tsv),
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

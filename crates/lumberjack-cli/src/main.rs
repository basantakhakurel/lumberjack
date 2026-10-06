use std::io::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use lumberjack_core::diagnostics::convergence;
use lumberjack_core::{Burnin, NumericSummary, TraceLog};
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

fn load(files: &[PathBuf]) -> Result<Vec<TraceLog>> {
    if files.is_empty() {
        bail!("no input files given");
    }
    files
        .par_iter()
        .map(|f| TraceLog::from_path(f).with_context(|| format!("reading {}", f.display())))
        .collect()
}

fn main() -> Result<()> {
    let mut o = String::new();
    match Cli::parse().command {
        Command::Summary { files, burnin, tsv } => summary(&mut o, &load(&files)?, burnin, tsv),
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

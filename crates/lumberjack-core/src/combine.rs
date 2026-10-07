//! Combining several runs into one trace, as RevBayes's `combine` option
//! (`sequential` / `mixed`) and BEAST's LogCombiner do.
//!
//! A [`Plan`] decides which samples go into the combined trace, in which
//! order, and how they are numbered. It is used in two ways:
//! * [`combine_logs`] builds the combined trace in memory, for analysis;
//! * [`write_logs`] and [`write_trees`] stream the original files and copy
//!   each kept row or tree verbatim, rewriting only its state (and adding a
//!   `Replicate_ID` column). Values keep their exact original text, tree
//!   annotations survive, and files of any size can be combined.
//!
//! With no burn-in, no thinning, sample-index numbering and the
//! `Replicate_ID` column, the output is byte-for-byte what RevBayes writes
//! for `combine="sequential"` and `combine="mixed"`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::log::{Delimiter, STATE_COLUMNS, Trace, TraceLog, TraceValues};
use crate::trees::{
    Scan, nexus_tree_statement, split_unquoted, statement, trailing_number, unquote,
};

/// How runs are joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// All of run 1, then all of run 2, … (RevBayes `sequential`, LogCombiner).
    #[default]
    Sequential,
    /// One sample from each run in turn (RevBayes `mixed`). Runs are cut to
    /// the shortest so that every round has one sample from each.
    Mixed,
}

/// How the combined samples are numbered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Numbering {
    /// 0, 1, 2, … (RevBayes).
    #[default]
    SampleIndex,
    /// 0, k, 2k, … with k the first run's sampling interval times the
    /// thinning, as if one long run had been sampled (LogCombiner).
    Continuing,
    /// Each sample keeps its original state; states repeat across runs.
    Original,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub mode: Mode,
    /// Keep every `thin`-th sample of each run after burn-in.
    pub thin: usize,
    pub numbering: Numbering,
    /// Add a `Replicate_ID` column (0-based run number) after the state, as
    /// RevBayes does. Only used when writing files.
    pub replicate_column: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            mode: Mode::Sequential,
            thin: 1,
            numbering: Numbering::SampleIndex,
            replicate_column: true,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CombineError {
    #[error("{0}")]
    Mismatch(String),
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("writing output: {0}")]
    Write(#[from] std::io::Error),
}

fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> CombineError + '_ {
    move |source| CombineError::Io {
        path: path.to_owned(),
        source,
    }
}

/// Which samples go into the combined trace, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// `(run, sample index within that run)`, in output order.
    pub entries: Vec<(usize, usize)>,
    /// State of each combined sample.
    pub states: Vec<u64>,
    /// Samples left out because mixed mode needs the same count from every run.
    pub truncated: usize,
}

/// Index of the first sample kept after a burn-in given in states (samples
/// with state ≤ `cutoff` are dropped; a cutoff of 0 keeps everything), as
/// [`TraceLog::burnin_index`] does.
pub fn start_index(states: &[u64], cutoff: u64) -> usize {
    if cutoff == 0 {
        0
    } else {
        states.partition_point(|&s| s <= cutoff)
    }
}

/// Plan a combination of runs with the given states, keeping each run from
/// `starts[r]` on.
pub fn plan(run_states: &[&[u64]], starts: &[usize], opts: &Options) -> Plan {
    let thin = opts.thin.max(1);
    let kept: Vec<Vec<usize>> = run_states
        .iter()
        .zip(starts)
        .map(|(s, &start)| (start.min(s.len())..s.len()).step_by(thin).collect())
        .collect();
    let mut truncated = 0;
    let entries: Vec<(usize, usize)> = match opts.mode {
        Mode::Sequential => kept
            .iter()
            .enumerate()
            .flat_map(|(r, k)| k.iter().map(move |&i| (r, i)))
            .collect(),
        Mode::Mixed => {
            let n = kept.iter().map(Vec::len).min().unwrap_or(0);
            truncated = kept.iter().map(|k| k.len() - n).sum();
            (0..n)
                .flat_map(|k| kept.iter().enumerate().map(move |(r, v)| (r, v[k])))
                .collect()
        }
    };
    let step = run_states
        .first()
        .filter(|s| s.len() >= 2)
        .map_or(1, |s| s[1].saturating_sub(s[0]).max(1))
        * thin as u64;
    let states = entries
        .iter()
        .enumerate()
        .map(|(k, &(r, i))| match opts.numbering {
            Numbering::SampleIndex => k as u64,
            Numbering::Continuing => k as u64 * step,
            Numbering::Original => run_states[r][i],
        })
        .collect();
    Plan {
        entries,
        states,
        truncated,
    }
}

/// Combine parsed logs into one, for analysis. All logs must have the same
/// traces (in any order); the first log's order is kept. A trace that is
/// categorical in any run becomes categorical in the result.
pub fn combine_logs(
    logs: &[&TraceLog],
    starts: &[usize],
    opts: &Options,
) -> Result<(TraceLog, Plan), CombineError> {
    if logs.len() < 2 {
        return Err(CombineError::Mismatch(
            "combining needs at least two runs".into(),
        ));
    }
    check_same_traces(logs)?;
    let states: Vec<&[u64]> = logs.iter().map(|l| l.states.as_slice()).collect();
    let plan = plan(&states, starts, opts);

    let traces = logs[0]
        .traces
        .iter()
        .map(|t0| {
            let cols: Vec<&Trace> = logs
                .iter()
                .map(|l| l.trace(&t0.name).expect("checked above"))
                .collect();
            let values = if cols.iter().all(|c| c.numeric().is_some()) {
                let data: Vec<f64> = plan
                    .entries
                    .iter()
                    .map(|&(r, i)| cols[r].numeric().unwrap()[i])
                    .collect();
                TraceValues::Numeric {
                    integer: data.iter().all(|v| v.fract() == 0.0),
                    data,
                }
            } else {
                let mut levels: Vec<String> = Vec::new();
                let mut index: HashMap<String, u32> = HashMap::new();
                let codes = plan
                    .entries
                    .iter()
                    .map(|&(r, i)| {
                        let label = match &cols[r].values {
                            TraceValues::Numeric { data, .. } => data[i].to_string(),
                            TraceValues::Categorical { levels, codes } => {
                                levels[codes[i] as usize].clone()
                            }
                        };
                        *index.entry(label.clone()).or_insert_with(|| {
                            levels.push(label);
                            (levels.len() - 1) as u32
                        })
                    })
                    .collect();
                TraceValues::Categorical { levels, codes }
            };
            Trace {
                name: t0.name.clone(),
                values,
            }
        })
        .collect();

    let name = format!(
        "combined ({} runs, {})",
        logs.len(),
        match opts.mode {
            Mode::Sequential => "sequential",
            Mode::Mixed => "mixed",
        }
    );
    let log = TraceLog {
        path: PathBuf::new(),
        name,
        states: plan.states.clone(),
        traces,
        skipped_rows: 0,
    };
    Ok((log, plan))
}

fn check_same_traces(logs: &[&TraceLog]) -> Result<(), CombineError> {
    fn names(l: &TraceLog) -> Vec<&str> {
        let mut n: Vec<&str> = l.traces.iter().map(|t| t.name.as_str()).collect();
        n.sort_unstable();
        n
    }
    let first = names(logs[0]);
    for l in &logs[1..] {
        let other = names(l);
        if other != first {
            let missing: Vec<&str> = first
                .iter()
                .filter(|n| !other.contains(n))
                .copied()
                .collect();
            let extra: Vec<&str> = other
                .iter()
                .filter(|n| !first.contains(n))
                .copied()
                .collect();
            return Err(CombineError::Mismatch(format!(
                "{} and {} have different columns (missing: {}; extra: {})",
                logs[0].name,
                l.name,
                if missing.is_empty() {
                    "none".into()
                } else {
                    missing.join(", ")
                },
                if extra.is_empty() {
                    "none".into()
                } else {
                    extra.join(", ")
                },
            )));
        }
    }
    Ok(())
}

/// Lines of a delimited file, split on `\n` and `\r` as the log parser does.
struct Lines {
    reader: Box<dyn BufRead>,
    pending: std::collections::VecDeque<String>,
    buf: Vec<u8>,
}

impl Lines {
    fn new(reader: Box<dyn BufRead>) -> Self {
        Lines {
            reader,
            pending: Default::default(),
            buf: Vec::new(),
        }
    }

    fn next(&mut self) -> std::io::Result<Option<String>> {
        loop {
            if let Some(l) = self.pending.pop_front() {
                return Ok(Some(l));
            }
            self.buf.clear();
            if self.reader.read_until(b'\n', &mut self.buf)? == 0 {
                return Ok(None);
            }
            let text = String::from_utf8_lossy(&self.buf);
            self.pending.extend(
                text.split(['\n', '\r'])
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned),
            );
        }
    }
}

/// How a row's state field is replaced.
#[derive(Clone, Copy)]
struct Columns {
    delim: Delimiter,
    /// The first column holds the state.
    has_state: bool,
}

impl Columns {
    fn separator(self) -> char {
        match self.delim {
            Delimiter::Comma => ',',
            Delimiter::Tab | Delimiter::Whitespace => '\t',
        }
    }

    /// The row after its state field, starting with the separator (or the
    /// whole row, prefixed by a separator, if there is no state column).
    fn rest(self, row: &str) -> String {
        if !self.has_state {
            return format!("{}{row}", self.separator());
        }
        let pos = match self.delim {
            Delimiter::Tab => row.find('\t'),
            Delimiter::Comma => row.find(','),
            Delimiter::Whitespace => {
                let start = row.len() - row.trim_start().len();
                row[start..].find(char::is_whitespace).map(|p| p + start)
            }
        };
        pos.map_or_else(String::new, |p| row[p..].to_owned())
    }

    fn write_header(
        self,
        out: &mut dyn Write,
        header: &str,
        replicate: bool,
    ) -> std::io::Result<()> {
        let sep = self.separator();
        let first = if self.has_state {
            header
                .trim_start()
                .split(|c: char| c == sep || c.is_whitespace())
                .next()
                .unwrap_or("state")
                .to_owned()
        } else {
            "state".to_owned()
        };
        let rest = self.rest(header);
        if replicate {
            writeln!(out, "{first}{sep}Replicate_ID{rest}")
        } else {
            writeln!(out, "{first}{rest}")
        }
    }

    fn write_row(
        self,
        out: &mut dyn Write,
        row: &str,
        state: u64,
        run: usize,
        replicate: bool,
    ) -> std::io::Result<()> {
        let rest = self.rest(row);
        if replicate {
            writeln!(out, "{state}{}{run}{rest}", self.separator())
        } else {
            writeln!(out, "{state}{rest}")
        }
    }
}

/// Data rows of a parameter log, accepted exactly as [`TraceLog::parse`]
/// accepts them, so row `i` here is sample `i` there.
struct LogRows {
    lines: Lines,
    leading_comments: Vec<String>,
    header: String,
    names: Vec<String>,
    cols: Columns,
    next_index: usize,
}

impl LogRows {
    fn new(reader: Box<dyn BufRead>) -> std::io::Result<Option<Self>> {
        let mut lines = Lines::new(reader);
        let mut leading_comments = Vec::new();
        let header = loop {
            let Some(l) = lines.next()? else {
                return Ok(None);
            };
            let t = l.trim_start();
            if t.is_empty() {
                continue;
            }
            if t.starts_with('#') || t.starts_with('[') {
                leading_comments.push(l);
                continue;
            }
            break l;
        };
        let delim = Delimiter::detect(&header);
        let names: Vec<String> = delim.split(&header).map(|s| s.trim().to_owned()).collect();
        let has_state = names
            .first()
            .is_some_and(|n| STATE_COLUMNS.iter().any(|s| n.eq_ignore_ascii_case(s)));
        Ok(Some(LogRows {
            lines,
            leading_comments,
            header,
            names,
            cols: Columns { delim, has_state },
            next_index: 0,
        }))
    }

    fn next_row(&mut self) -> std::io::Result<Option<String>> {
        while let Some(l) = self.lines.next()? {
            let t = l.trim_start();
            if t.is_empty() || t.starts_with('#') || t.starts_with('[') {
                continue;
            }
            if self.cols.delim.split(&l).count() == self.names.len() {
                return Ok(Some(l));
            }
        }
        Ok(None)
    }

    /// Row `i` (rows are only read forwards).
    fn row(&mut self, i: usize) -> std::io::Result<Option<String>> {
        while self.next_index <= i {
            let row = self.next_row()?;
            self.next_index += 1;
            if self.next_index > i {
                return Ok(row);
            }
            if row.is_none() {
                return Ok(None);
            }
        }
        Ok(None)
    }
}

fn open(path: &Path) -> Result<Box<dyn BufRead>, CombineError> {
    let f = std::fs::File::open(path).map_err(io_error(path))?;
    Ok(Box::new(BufReader::with_capacity(1 << 20, f)))
}

/// Stream the combined log to `out`. `paths` are the runs' log files, in the
/// order used for the plan, which must come from logs parsed from them.
pub fn write_logs(
    paths: &[&Path],
    plan: &Plan,
    opts: &Options,
    out: &mut dyn Write,
) -> Result<(), CombineError> {
    let mut rows: Vec<LogRows> = paths
        .iter()
        .map(|p| {
            LogRows::new(open(p)?)
                .map_err(io_error(p))?
                .ok_or_else(|| CombineError::Mismatch(format!("{}: no header line", p.display())))
        })
        .collect::<Result<_, _>>()?;
    for (r, p) in rows.iter().zip(paths).skip(1) {
        if r.names != rows[0].names {
            return Err(CombineError::Mismatch(format!(
                "{} has different columns (or column order) from {}",
                p.display(),
                paths[0].display()
            )));
        }
    }
    let cols = rows[0].cols;
    for c in &rows[0].leading_comments {
        writeln!(out, "{c}")?;
    }
    cols.write_header(out, &rows[0].header, opts.replicate_column)?;
    for (&(r, i), &state) in plan.entries.iter().zip(&plan.states) {
        let row = rows[r].row(i).map_err(io_error(paths[r]))?.ok_or_else(|| {
            CombineError::Mismatch(format!(
                "{} has fewer samples than expected",
                paths[r].display()
            ))
        })?;
        cols.write_row(out, &row, state, r, opts.replicate_column)?;
    }
    out.flush()?;
    Ok(())
}

/// Trees of a file, as raw text, accepted exactly as the tree reader
/// accepts them (so tree `i` here is tree `i` of the [`crate::TreeSample`]).
enum TreeRows {
    Nexus(NexusRows),
    /// RevBayes tree trace: rows with a Newick column.
    Table(TableRows),
    /// Plain Newick, one tree per line.
    Newick {
        lines: Lines,
        next_index: usize,
    },
}

struct TableRows {
    lines: Lines,
    header: String,
    ncols: usize,
    cols: Columns,
    col: Option<usize>,
    next_index: usize,
}

struct NexusRows {
    reader: Box<dyn BufRead>,
    scan: Scan,
    buf: Vec<u8>,
    /// Statements before the first tree (blocks, `begin trees`, `translate`).
    header: Vec<String>,
    translate: HashMap<String, String>,
    first: Option<String>,
    in_trees: bool,
    /// After the first tree, trees are usually one per line: read lines and
    /// fall back to statements at the first line that is not a simple tree.
    lines_mode: bool,
    next_index: usize,
}

/// A statement's text with leading whitespace and comments removed.
fn statement_head(s: &str) -> &str {
    let mut t = s.trim_start();
    while let Some(rest) = t.strip_prefix('[') {
        t = rest.find(']').map_or("", |p| &rest[p + 1..]).trim_start();
    }
    if t.get(..6).is_some_and(|h| h.eq_ignore_ascii_case("#nexus")) {
        t = t[6..].trim_start();
        while let Some(rest) = t.strip_prefix('[') {
            t = rest.find(']').map_or("", |p| &rest[p + 1..]).trim_start();
        }
    }
    t
}

fn is_tree_statement(head: &str) -> bool {
    let h: String = head.chars().take(6).collect::<String>().to_lowercase();
    h.starts_with("tree ") || h.starts_with("tree\t") || h.starts_with("utree ")
}

impl NexusRows {
    fn new(reader: Box<dyn BufRead>) -> std::io::Result<Self> {
        let mut n = NexusRows {
            reader,
            scan: Scan::Normal,
            buf: Vec::new(),
            header: Vec::new(),
            translate: HashMap::new(),
            first: None,
            in_trees: false,
            lines_mode: false,
            next_index: 0,
        };
        while let Some(s) = n.next_statement()? {
            let head = statement_head(&s);
            let lower: String = head.chars().take(16).collect::<String>().to_lowercase();
            if n.in_trees && is_tree_statement(head) {
                if nexus_tree_statement(head).is_some() {
                    n.first = Some(head.to_owned());
                    break;
                }
                continue;
            }
            if lower.starts_with("begin trees") {
                n.in_trees = true;
            } else if n.in_trees && lower.starts_with("translate") {
                for entry in split_unquoted(&head["translate".len()..], ',') {
                    let entry = entry.trim();
                    if entry.is_empty() {
                        continue;
                    }
                    let (key, label) = entry
                        .split_once(char::is_whitespace)
                        .map(|(k, l)| (k.trim(), l.trim()))
                        .unwrap_or((entry, entry));
                    n.translate.insert(unquote(key), unquote(label));
                }
            }
            n.header.push(head.trim_end().to_owned());
        }
        Ok(n)
    }

    fn next_statement(&mut self) -> std::io::Result<Option<String>> {
        if statement(self.reader.as_mut(), &mut self.scan, &mut self.buf, true)? {
            Ok(Some(String::from_utf8_lossy(&self.buf).into_owned()))
        } else {
            Ok(None)
        }
    }

    fn next_tree(&mut self) -> std::io::Result<Option<String>> {
        if let Some(t) = self.first.take() {
            self.lines_mode = true;
            return Ok(Some(t));
        }
        if self.lines_mode {
            let mut line = Vec::new();
            loop {
                line.clear();
                if self.reader.read_until(b'\n', &mut line)? == 0 {
                    return Ok(None);
                }
                let t = line.trim_ascii();
                if t.is_empty() {
                    continue;
                }
                if crate::trees::simple_tree_line(t) {
                    let t = &t[..t.len() - 1]; // the statement's ';'
                    return Ok(Some(
                        String::from_utf8_lossy(t.trim_ascii_end()).into_owned(),
                    ));
                }
                // Not a one-line tree: put the line back and read statements.
                self.lines_mode = false;
                let rest = std::mem::replace(&mut self.reader, Box::new(std::io::empty()));
                self.reader = Box::new(BufReader::new(std::io::Cursor::new(line).chain(rest)));
                break;
            }
        }
        while let Some(s) = self.next_statement()? {
            let head = statement_head(&s);
            let lower: String = head.chars().take(16).collect::<String>().to_lowercase();
            if lower == "end" || lower == "endblock" {
                self.in_trees = false;
            } else if lower.starts_with("begin trees") {
                self.in_trees = true;
            } else if self.in_trees
                && is_tree_statement(head)
                && nexus_tree_statement(head).is_some()
            {
                return Ok(Some(head.trim_end().to_owned()));
            }
        }
        Ok(None)
    }
}

impl TableRows {
    fn next_tree(&mut self) -> std::io::Result<Option<String>> {
        while let Some(l) = self.lines.next()? {
            let t = l.trim();
            if t.is_empty() || l.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = t.split('\t').collect();
            if fields.len() != self.ncols {
                continue;
            }
            let c = match self.col {
                Some(c) => c,
                None => match fields.iter().position(|f| f.trim_start().starts_with('(')) {
                    Some(c) => *self.col.insert(c),
                    None => return Ok(None),
                },
            };
            if fields[c].trim().ends_with(';') {
                return Ok(Some(l));
            }
        }
        Ok(None)
    }
}

impl TreeRows {
    fn new(reader: Box<dyn BufRead>) -> std::io::Result<Option<Self>> {
        let mut reader = reader;
        let head = reader.fill_buf()?;
        let start = head
            .iter()
            .position(|b| !b.is_ascii_whitespace())
            .unwrap_or(head.len());
        if head[start..]
            .get(..6)
            .is_some_and(|h| h.eq_ignore_ascii_case(b"#nexus"))
        {
            return Ok(Some(TreeRows::Nexus(NexusRows::new(reader)?)));
        }
        let mut lines = Lines::new(reader);
        let first = loop {
            let Some(l) = lines.next()? else {
                return Ok(None);
            };
            if !l.trim().is_empty() && !l.starts_with('#') {
                break l;
            }
        };
        if first.trim_start().starts_with('(') {
            lines.pending.push_front(first);
            return Ok(Some(TreeRows::Newick {
                lines,
                next_index: 0,
            }));
        }
        let header = first.trim_end().to_owned();
        let has_state = header.split('\t').next().is_some_and(|h| {
            ["iteration", "gen", "generation", "state", "sample"]
                .contains(&h.trim().to_lowercase().as_str())
        });
        Ok(Some(TreeRows::Table(TableRows {
            lines,
            ncols: header.split('\t').count(),
            header,
            cols: Columns {
                delim: Delimiter::Tab,
                has_state,
            },
            col: None,
            next_index: 0,
        })))
    }

    fn kind(&self) -> &'static str {
        match self {
            TreeRows::Nexus(_) => "NEXUS",
            TreeRows::Table(_) => "RevBayes tree trace",
            TreeRows::Newick { .. } => "Newick",
        }
    }

    fn next_index(&mut self) -> &mut usize {
        match self {
            TreeRows::Nexus(n) => &mut n.next_index,
            TreeRows::Table(t) => &mut t.next_index,
            TreeRows::Newick { next_index, .. } => next_index,
        }
    }

    fn next_tree(&mut self) -> std::io::Result<Option<String>> {
        match self {
            TreeRows::Nexus(n) => n.next_tree(),
            TreeRows::Table(t) => t.next_tree(),
            TreeRows::Newick { lines, .. } => {
                while let Some(l) = lines.next()? {
                    let t = l.trim();
                    if t.starts_with('(') && t.ends_with(';') {
                        return Ok(Some(t.to_owned()));
                    }
                }
                Ok(None)
            }
        }
    }

    /// Tree `i` (trees are only read forwards).
    fn tree(&mut self, i: usize) -> std::io::Result<Option<String>> {
        while *self.next_index() <= i {
            let t = self.next_tree()?;
            *self.next_index() += 1;
            if *self.next_index() > i || t.is_none() {
                return Ok(t);
            }
        }
        Ok(None)
    }
}

/// Rename a NEXUS `tree NAME … = …` statement to the given state, keeping a
/// prefix such as `STATE_` or `gen.` and everything after the name.
fn rename_tree(statement: &str, state: u64) -> String {
    let t = statement.trim();
    let Some(kw) = t.find(char::is_whitespace) else {
        return t.to_owned();
    };
    let rest = t[kw..].trim_start();
    let name_start = t.len() - rest.len();
    let name_len = rest
        .find(|c: char| c.is_whitespace() || c == '=' || c == '[')
        .unwrap_or(rest.len());
    let name = &rest[..name_len];
    let prefix = match trailing_number(name) {
        Some(_) => name.trim_end_matches(|c: char| c.is_ascii_digit()),
        None if name.is_empty() => "STATE_",
        None => name,
    };
    let prefix = if prefix.is_empty() { "STATE_" } else { prefix };
    format!(
        "{}{prefix}{state}{}",
        &t[..name_start],
        &t[name_start + name_len..]
    )
}

/// Stream the combined trees to `out`, in the format of the input files
/// (which must all be the same format). `paths` are the runs' tree files,
/// in the order used for the plan, which must come from tree samples read
/// from them.
pub fn write_trees(
    paths: &[&Path],
    plan: &Plan,
    opts: &Options,
    out: &mut dyn Write,
) -> Result<(), CombineError> {
    let mut rows: Vec<TreeRows> = paths
        .iter()
        .map(|p| {
            TreeRows::new(open(p)?)
                .map_err(io_error(p))?
                .ok_or_else(|| CombineError::Mismatch(format!("{}: no trees found", p.display())))
        })
        .collect::<Result<_, _>>()?;
    for (r, p) in rows.iter().zip(paths).skip(1) {
        if r.kind() != rows[0].kind() {
            return Err(CombineError::Mismatch(format!(
                "{} is a {} file but {} is a {} file",
                p.display(),
                r.kind(),
                paths[0].display(),
                rows[0].kind()
            )));
        }
        let mismatch = match (r, &rows[0]) {
            (TreeRows::Nexus(a), TreeRows::Nexus(b)) => a.translate != b.translate,
            (TreeRows::Table(a), TreeRows::Table(b)) => {
                a.header.split('\t').ne(b.header.split('\t'))
            }
            _ => false,
        };
        if mismatch {
            return Err(CombineError::Mismatch(format!(
                "{} and {} label their taxa (translate table) or columns differently",
                p.display(),
                paths[0].display()
            )));
        }
    }

    match &rows[0] {
        TreeRows::Nexus(n) => {
            writeln!(out, "#NEXUS")?;
            writeln!(out)?;
            for s in &n.header {
                writeln!(out, "{s};")?;
            }
        }
        TreeRows::Table(t) => t.cols.write_header(out, &t.header, opts.replicate_column)?,
        TreeRows::Newick { .. } => {}
    }
    for (&(r, i), &state) in plan.entries.iter().zip(&plan.states) {
        let tree = rows[r]
            .tree(i)
            .map_err(io_error(paths[r]))?
            .ok_or_else(|| {
                CombineError::Mismatch(format!(
                    "{} has fewer trees than expected",
                    paths[r].display()
                ))
            })?;
        match &rows[r] {
            TreeRows::Nexus(_) => writeln!(out, "\t{};", rename_tree(&tree, state))?,
            TreeRows::Table(t) => t
                .cols
                .write_row(out, &tree, state, r, opts.replicate_column)?,
            TreeRows::Newick { .. } => writeln!(out, "{tree}")?,
        }
    }
    if matches!(rows[0], TreeRows::Nexus(_)) {
        writeln!(out, "End;")?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log(text: &str) -> TraceLog {
        TraceLog::parse(text).unwrap()
    }

    #[test]
    fn plans_sequential_and_mixed() {
        let a: Vec<u64> = vec![0, 10, 20, 30];
        let b: Vec<u64> = vec![0, 10, 20];
        let opts = Options::default();
        let p = plan(&[&a, &b], &[1, 0], &opts);
        assert_eq!(
            p.entries,
            vec![(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]
        );
        assert_eq!(p.states, vec![0, 1, 2, 3, 4, 5]);

        let mixed = Options {
            mode: Mode::Mixed,
            ..opts
        };
        let p = plan(&[&a, &b], &[0, 0], &mixed);
        assert_eq!(
            p.entries,
            vec![(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
        );
        assert_eq!(p.truncated, 1);

        let cont = Options {
            thin: 2,
            numbering: Numbering::Continuing,
            ..opts
        };
        let p = plan(&[&a, &b], &[0, 0], &cont);
        assert_eq!(p.entries, vec![(0, 0), (0, 2), (1, 0), (1, 2)]);
        assert_eq!(p.states, vec![0, 20, 40, 60]);

        let orig = Options {
            numbering: Numbering::Original,
            ..opts
        };
        assert_eq!(plan(&[&a, &b], &[2, 2], &orig).states, vec![20, 30, 20]);
    }

    #[test]
    fn combines_logs_in_memory_with_categorical_traces() {
        let a = log("state\tx\tloc\n0\t1.5\tA\n10\t2.5\tB\n");
        let b = log("state\tloc\tx\n0\tB\t3\n10\tC\t4\n");
        let (c, p) = combine_logs(&[&a, &b], &[0, 0], &Options::default()).unwrap();
        assert_eq!(p.entries.len(), 4);
        assert_eq!(c.states, vec![0, 1, 2, 3]);
        assert_eq!(
            c.trace("x").unwrap().numeric().unwrap(),
            &[1.5, 2.5, 3.0, 4.0]
        );
        match &c.trace("loc").unwrap().values {
            TraceValues::Categorical { levels, codes } => {
                assert_eq!(levels, &["A", "B", "C"]);
                assert_eq!(codes, &[0, 1, 1, 2]);
            }
            _ => panic!("expected categorical"),
        }
        let d = log("state\ty\n0\t1\n");
        assert!(combine_logs(&[&a, &d], &[0, 0], &Options::default()).is_err());
    }

    #[test]
    fn rows_are_copied_verbatim_with_new_state_and_replicate() {
        let cols = Columns {
            delim: Delimiter::Tab,
            has_state: true,
        };
        let mut out = Vec::new();
        cols.write_header(&mut out, "Iteration\tPosterior\tmu", true)
            .unwrap();
        cols.write_row(&mut out, "100\t-1.50E-3\t0.20", 7, 2, true)
            .unwrap();
        cols.write_row(&mut out, "100\t-1.50E-3\t0.20", 7, 2, false)
            .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Iteration\tReplicate_ID\tPosterior\tmu\n7\t2\t-1.50E-3\t0.20\n7\t-1.50E-3\t0.20\n"
        );
    }

    /// Write `text` to a fresh temporary file; removed when the guard drops.
    struct TempFile(PathBuf);
    impl TempFile {
        fn new(name: &str, text: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "lumberjack_core_combine_{}_{name}",
                std::process::id()
            ));
            std::fs::write(&p, text).unwrap();
            TempFile(p)
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn streamed_logs_read_back_as_the_in_memory_combination() {
        // A BEAST-style log (comment lines, trailing tab), a comma-separated one
        // would not combine with it, so use two of the same kind.
        let make = |offset: f64| {
            let mut t = String::from("# BEAST v10\n# Generated\nstate\tposterior\tkappa\tloc\t\n");
            for i in 0..40 {
                t.push_str(&format!(
                    "{}\t{:.4}\t{}\t{}\t\n",
                    i * 1000,
                    -100.0 - i as f64 - offset,
                    2.5E-3 * i as f64,
                    ["A", "B"][i % 2]
                ));
            }
            t
        };
        let (fa, fb) = (
            TempFile::new("a.log", &make(0.0)),
            TempFile::new("b.log", &make(0.5)),
        );
        let (a, b) = (
            TraceLog::from_path(&fa.0).unwrap(),
            TraceLog::from_path(&fb.0).unwrap(),
        );
        for opts in [
            Options {
                mode: Mode::Sequential,
                thin: 3,
                numbering: Numbering::Continuing,
                replicate_column: true,
            },
            Options {
                mode: Mode::Mixed,
                thin: 2,
                numbering: Numbering::Original,
                replicate_column: false,
            },
        ] {
            let starts = [
                a.burnin_index(crate::Burnin::Fraction(0.1)),
                b.burnin_index(crate::Burnin::States(15000)),
            ];
            let (mem, plan) = combine_logs(&[&a, &b], &starts, &opts).unwrap();
            let mut out = Vec::new();
            write_logs(&[&fa.0, &fb.0], &plan, &opts, &mut out).unwrap();
            let text = String::from_utf8(out).unwrap();
            assert!(text.starts_with("# BEAST v10\n# Generated\n"));
            let back = TraceLog::parse(&text).unwrap();
            assert_eq!(back.states, mem.states);
            for t in &mem.traces {
                let bt = back.trace(&t.name).unwrap();
                match (&t.values, &bt.values) {
                    (
                        TraceValues::Numeric { data: x, .. },
                        TraceValues::Numeric { data: y, .. },
                    ) => assert_eq!(x, y),
                    (
                        TraceValues::Categorical {
                            levels: l1,
                            codes: c1,
                        },
                        TraceValues::Categorical {
                            levels: l2,
                            codes: c2,
                        },
                    ) => {
                        let v1: Vec<&String> = c1.iter().map(|&c| &l1[c as usize]).collect();
                        let v2: Vec<&String> = c2.iter().map(|&c| &l2[c as usize]).collect();
                        assert_eq!(v1, v2);
                    }
                    _ => panic!("{} changed type", t.name),
                }
            }
            let rep = back.trace("Replicate_ID");
            assert_eq!(rep.is_some(), opts.replicate_column);
            if let Some(r) = rep {
                let want: Vec<f64> = plan.entries.iter().map(|&(run, _)| run as f64).collect();
                assert_eq!(r.numeric().unwrap(), want.as_slice());
            }
        }
    }

    #[test]
    fn streamed_nexus_trees_keep_the_planned_trees_and_annotations() {
        let make = |flip: bool| {
            let mut t = String::from(
                "#NEXUS\nBegin taxa;\n Dimensions ntax=4;\n Taxlabels A B C D;\nEnd;\nBegin trees;\n Translate 1 A, 2 B, 3 C, 4 D;\n",
            );
            for i in 0..20 {
                let tree = if (i % 3 == 0) ^ flip {
                    "((1[&rate=0.1]:1,2):1,(3,4))"
                } else {
                    "((1,3):1,(2[&rate=0.2]:1,4))"
                };
                t.push_str(&format!(
                    "tree STATE_{} [&lnP=-{i}.5] = [&R] {tree};\n",
                    i * 100
                ));
            }
            t.push_str("End;\n");
            t
        };
        let (fa, fb) = (
            TempFile::new("a.trees", &make(false)),
            TempFile::new("b.trees", &make(true)),
        );
        let (a, b) = (
            crate::TreeSample::from_path(&fa.0).unwrap(),
            crate::TreeSample::from_path(&fb.0).unwrap(),
        );
        let opts = Options {
            mode: Mode::Mixed,
            thin: 2,
            numbering: Numbering::Continuing,
            replicate_column: true,
        };
        let plan = plan(
            &[&a.states, &b.states],
            &[start_index(&a.states, 300), 0],
            &opts,
        );
        let mut out = Vec::new();
        write_trees(&[&fa.0, &fb.0], &plan, &opts, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Translate 1 A, 2 B, 3 C, 4 D;"));
        assert!(text.contains("[&rate=0.1]") && text.contains("[&lnP=-"));
        let back = crate::TreeSample::parse(&text).unwrap();
        assert_eq!(back.states, plan.states);
        // Same splits, tree by tree, as the trees the plan picked.
        let name = |s: &crate::TreeSample, ids: &[u32]| -> Vec<String> {
            ids.iter()
                .map(|&i| s.split_taxa(&s.splits[i as usize]).join(" "))
                .collect()
        };
        for (k, &(run, i)) in plan.entries.iter().enumerate() {
            let src = [&a, &b][run];
            assert_eq!(name(&back, &back.trees[k]), name(src, &src.trees[i]));
        }
    }

    #[test]
    fn nexus_rows_fall_back_from_lines_to_statements() {
        let text = "#NEXUS\nbegin trees;\n translate 1 A, 2 B, 3 C, 4 'D d';\n\
            tree s_0 = ((1,2),(3,4));\n\
            tree s_1 [&lnP=-1] = ((1[&r=1],3),(2,4));\n\
            tree s_2 = ((1,4),\n(2,3));\n\
            tree s_3 = ((1,2),(3,'D d'));\n\
            tree s_4 = ((1,3),(2,4));\nEnd;\n";
        let mut rows = TreeRows::new(Box::new(std::io::Cursor::new(text.as_bytes().to_vec())))
            .unwrap()
            .unwrap();
        let got: Vec<String> = (0..5).map(|i| rows.tree(i).unwrap().unwrap()).collect();
        assert_eq!(
            got,
            vec![
                "tree s_0 = ((1,2),(3,4))",
                "tree s_1 [&lnP=-1] = ((1[&r=1],3),(2,4))",
                "tree s_2 = ((1,4),\n(2,3))",
                "tree s_3 = ((1,2),(3,'D d'))",
                "tree s_4 = ((1,3),(2,4))",
            ]
        );
        assert_eq!(rows.tree(5).unwrap(), None);
        // The same trees, in the same order, as the reader sees.
        assert_eq!(crate::TreeSample::parse(text).unwrap().len(), 5);
    }

    #[test]
    fn renames_nexus_trees() {
        assert_eq!(
            rename_tree("tree STATE_1000 [&lnP=-3] = [&R] (a,b);", 5),
            "tree STATE_5 [&lnP=-3] = [&R] (a,b);"
        );
        assert_eq!(
            rename_tree("tree gen.100 = [&U] (1,2,3);", 2),
            "tree gen.2 = [&U] (1,2,3);"
        );
        assert_eq!(
            rename_tree("tree con = (1,2,3);", 2),
            "tree con2 = (1,2,3);"
        );
    }

    #[test]
    fn nexus_rows_keep_header_and_annotations() {
        let text = "#NEXUS\n[ID: 1]\nbegin trees;\n translate 1 A, 2 B, 3 C, 4 D;\n tree STATE_0 [&lnP=-1] = [&R] ((1[&rate=1]:1,2):1,(3,4));\n tree STATE_10 = ((1,3),(2,4));\nEnd;\n";
        let mut rows = TreeRows::new(Box::new(std::io::Cursor::new(text.as_bytes().to_vec())))
            .unwrap()
            .unwrap();
        let TreeRows::Nexus(n) = &rows else {
            panic!("expected NEXUS")
        };
        assert_eq!(
            n.header,
            vec!["begin trees", "translate 1 A, 2 B, 3 C, 4 D"]
        );
        assert_eq!(n.translate.get("3").map(String::as_str), Some("C"));
        assert_eq!(
            rows.tree(0).unwrap().unwrap(),
            "tree STATE_0 [&lnP=-1] = [&R] ((1[&rate=1]:1,2):1,(3,4))"
        );
        assert_eq!(
            rows.tree(1).unwrap().unwrap(),
            "tree STATE_10 = ((1,3),(2,4))"
        );
        assert_eq!(rows.tree(2).unwrap(), None);
    }
}

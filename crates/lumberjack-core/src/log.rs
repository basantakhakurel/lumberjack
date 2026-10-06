//! Parsing of tab/comma-delimited MCMC log files.
//!
//! Handles BEAST/BEAST2 `.log`, MrBayes `.p`, RevBayes, and generic delimited
//! files. Lines starting with `#` or `[` are treated as comments, and `\n`,
//! `\r\n` and bare `\r` line endings are all accepted (older BEAST logs written
//! on classic Mac OS use `\r`).

use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("could not read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("no header line found")]
    NoHeader,
    #[error("no data rows found")]
    NoData,
    #[error("line {line}: invalid state value {value:?}")]
    BadState { line: usize, value: String },
}

/// Column names (case-insensitive) recognised as the MCMC state/generation counter.
pub(crate) const STATE_COLUMNS: &[&str] =
    &["state", "gen", "generation", "iteration", "iter", "sample"];

#[derive(Debug, Clone)]
pub enum TraceValues {
    /// Numeric samples. `integer` is true when every value is integral, which
    /// lets the UI show bar charts instead of densities.
    Numeric { data: Vec<f64>, integer: bool },
    /// Non-numeric samples (e.g. ancestral host/location), stored as indices into `levels`.
    Categorical {
        levels: Vec<String>,
        codes: Vec<u32>,
    },
}

#[derive(Debug, Clone)]
pub struct Trace {
    pub name: String,
    pub values: TraceValues,
}

impl Trace {
    pub fn numeric(&self) -> Option<&[f64]> {
        match &self.values {
            TraceValues::Numeric { data, .. } => Some(data),
            TraceValues::Categorical { .. } => None,
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(self.values, TraceValues::Numeric { integer: true, .. })
    }

    pub fn len(&self) -> usize {
        match &self.values {
            TraceValues::Numeric { data, .. } => data.len(),
            TraceValues::Categorical { codes, .. } => codes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// How many initial samples to discard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Burnin {
    /// Fraction (0..1) of the final state.
    Fraction(f64),
    /// Discard all samples whose state is `<=` this value.
    States(u64),
}

impl Default for Burnin {
    fn default() -> Self {
        Burnin::Fraction(0.1)
    }
}

#[derive(Debug, Clone)]
pub struct TraceLog {
    pub path: PathBuf,
    pub name: String,
    pub states: Vec<u64>,
    pub traces: Vec<Trace>,
    /// Rows dropped because their column count did not match the header
    /// (typically a partially written last line of a running analysis).
    pub skipped_rows: usize,
}

impl TraceLog {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ParseError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ParseError::Io {
            path: path.to_owned(),
            source,
        })?;
        let mut log = Self::parse(&text)?;
        log.name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        log.path = path.to_owned();
        Ok(log)
    }

    pub fn parse(text: &str) -> Result<Self, ParseError> {
        let mut lines = text
            .split(['\n', '\r'])
            .enumerate()
            .map(|(i, l)| (i + 1, l))
            .filter(|(_, l)| {
                let t = l.trim_start();
                !t.is_empty() && !t.starts_with('#') && !t.starts_with('[')
            });

        let (_, header) = lines.next().ok_or(ParseError::NoHeader)?;
        let delim = Delimiter::detect(header);
        let names: Vec<String> = delim.split(header).map(|s| s.trim().to_owned()).collect();

        let has_state = names
            .first()
            .is_some_and(|n| STATE_COLUMNS.iter().any(|s| n.eq_ignore_ascii_case(s)));
        let first_value_col = usize::from(has_state);

        let rows: Vec<(usize, &str)> = lines.collect();
        let mut kept: Vec<&str> = Vec::with_capacity(rows.len());
        let mut states = Vec::with_capacity(rows.len());
        let mut columns: Vec<Column> = (first_value_col..names.len())
            .map(|_| Column::new(rows.len()))
            .collect();
        let mut skipped_rows = 0;

        for (line_no, row) in &rows {
            let fields: Vec<&str> = delim.split(row).collect();
            if fields.len() != names.len() {
                skipped_rows += 1;
                continue;
            }
            if has_state {
                states.push(parse_state(fields[0]).ok_or_else(|| ParseError::BadState {
                    line: *line_no,
                    value: fields[0].to_owned(),
                })?);
            } else {
                states.push(kept.len() as u64);
            }
            for (col, field) in columns.iter_mut().zip(&fields[first_value_col..]) {
                col.push(field.trim());
            }
            kept.push(row);
        }

        if kept.is_empty() {
            return Err(ParseError::NoData);
        }

        let traces = columns
            .into_iter()
            .enumerate()
            .map(|(i, col)| {
                let col_idx = i + first_value_col;
                let values = match col {
                    Column::Numeric(data) => {
                        let integer = data.iter().all(|v| v.fract() == 0.0);
                        TraceValues::Numeric { data, integer }
                    }
                    // Second pass only for the (rare) non-numeric columns, so we
                    // never hold every field as a String.
                    Column::Categorical => categorical(&kept, delim, col_idx),
                };
                Trace {
                    name: names[col_idx].clone(),
                    values,
                }
            })
            .collect();

        Ok(TraceLog {
            path: PathBuf::new(),
            name: String::new(),
            states,
            traces,
            skipped_rows,
        })
    }

    pub fn trace(&self, name: &str) -> Option<&Trace> {
        self.traces.iter().find(|t| t.name == name)
    }

    pub fn sample_count(&self) -> usize {
        self.states.len()
    }

    pub fn max_state(&self) -> u64 {
        self.states.last().copied().unwrap_or(0)
    }

    /// Index of the first sample kept after burn-in.
    pub fn burnin_index(&self, burnin: Burnin) -> usize {
        let cutoff = match burnin {
            Burnin::States(s) => s,
            Burnin::Fraction(f) => (f.clamp(0.0, 1.0) * self.max_state() as f64).round() as u64,
        };
        if cutoff == 0 {
            return 0;
        }
        self.states.partition_point(|&s| s <= cutoff)
    }
}

fn parse_state(s: &str) -> Option<u64> {
    let s = s.trim();
    s.parse::<u64>().ok().or_else(|| {
        // Some programs write large states in scientific notation (e.g. 1.0E7).
        s.parse::<f64>()
            .ok()
            .filter(|v| *v >= 0.0 && v.fract() == 0.0)
            .map(|v| v as u64)
    })
}

enum Column {
    Numeric(Vec<f64>),
    Categorical,
}

impl Column {
    fn new(capacity: usize) -> Self {
        Column::Numeric(Vec::with_capacity(capacity))
    }

    fn push(&mut self, field: &str) {
        if let Column::Numeric(data) = self {
            match field.parse::<f64>() {
                Ok(v) => data.push(v),
                Err(_) => *self = Column::Categorical,
            }
        }
    }
}

fn categorical(rows: &[&str], delim: Delimiter, col: usize) -> TraceValues {
    let mut levels: Vec<String> = Vec::new();
    let codes = rows
        .iter()
        .map(|row| {
            let field = delim.split(row).nth(col).unwrap_or("").trim();
            match levels.iter().position(|l| l == field) {
                Some(i) => i as u32,
                None => {
                    levels.push(field.to_owned());
                    (levels.len() - 1) as u32
                }
            }
        })
        .collect();
    TraceValues::Categorical { levels, codes }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Delimiter {
    Tab,
    Comma,
    Whitespace,
}

impl Delimiter {
    pub(crate) fn detect(header: &str) -> Self {
        if header.contains('\t') {
            Delimiter::Tab
        } else if header.contains(',') {
            Delimiter::Comma
        } else {
            Delimiter::Whitespace
        }
    }

    pub(crate) fn split<'a>(self, line: &'a str) -> Box<dyn Iterator<Item = &'a str> + 'a> {
        match self {
            // BEAST writes a trailing tab on some lines; ignore a single empty last field.
            Delimiter::Tab => Box::new(line.strip_suffix('\t').unwrap_or(line).split('\t')),
            Delimiter::Comma => Box::new(line.split(',')),
            Delimiter::Whitespace => Box::new(line.split_whitespace()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_beast_style_log_with_comments_and_cr() {
        let text = "# BEAST v10\r# comment\rstate\tposterior\troot.host\tk\r0\t-1.5\tTb\t3\r10\t-1.0\tLc\t4\r20\t-0.5\tTb\t5\r";
        let log = TraceLog::parse(text).unwrap();
        assert_eq!(log.states, vec![0, 10, 20]);
        assert_eq!(log.traces.len(), 3);
        assert_eq!(
            log.trace("posterior").unwrap().numeric().unwrap(),
            &[-1.5, -1.0, -0.5]
        );
        assert!(!log.trace("posterior").unwrap().is_integer());
        assert!(log.trace("k").unwrap().is_integer());
        match &log.trace("root.host").unwrap().values {
            TraceValues::Categorical { levels, codes } => {
                assert_eq!(levels, &["Tb", "Lc"]);
                assert_eq!(codes, &[0, 1, 0]);
            }
            _ => panic!("expected categorical"),
        }
    }

    #[test]
    fn mrbayes_header_and_truncated_last_row() {
        let text = "[ID: 123]\nGen\tLnL\tTL\n1\t-10\t0.5\n2\t-9\t0.6\n3\t-8";
        let log = TraceLog::parse(text).unwrap();
        assert_eq!(log.states, vec![1, 2]);
        assert_eq!(log.skipped_rows, 1);
    }

    #[test]
    fn burnin_drops_states_up_to_the_cutoff() {
        let text = "state\tx\n0\t1\n10\t1\n20\t1\n30\t1\n40\t1\n";
        let log = TraceLog::parse(text).unwrap();
        assert_eq!(log.burnin_index(Burnin::States(10)), 2);
        assert_eq!(log.burnin_index(Burnin::Fraction(0.5)), 3);
        assert_eq!(log.burnin_index(Burnin::Fraction(0.0)), 0);
    }
}

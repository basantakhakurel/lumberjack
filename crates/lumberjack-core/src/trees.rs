//! Reading posterior tree samples and reducing each tree to its set of
//! splits (bipartitions of the taxa).
//!
//! Supported inputs:
//! * NEXUS tree files from BEAST/BEAST2 (`.trees`) and MrBayes (`.t`), with
//!   or without a `translate` block;
//! * RevBayes tree traces: tab-delimited, one column holding Newick strings;
//! * plain Newick, one tree per line.
//!
//! Only topology is kept. Comments (`[&R]`, `[&rate=…]`, `[&index=…]`),
//! branch lengths and internal-node labels are skipped. Each split is
//! stored as a bitset of taxa, oriented to exclude the first taxon in sorted
//! order. Rooted and unrooted trees therefore give the same splits: a
//! rooted tree's two root clades describe one split, as in `convenience`,
//! which reroots on the alphabetically first taxon and unroots before calling
//! `ape::prop.part`.
//!
//! Files are streamed: a reader thread scans the input into one record per
//! tree (dropping comments such as BEAST's per-node annotations as it goes),
//! and batches of trees are parsed in parallel. Memory therefore grows with
//! the number of trees and splits kept, not with the file size.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

#[derive(Debug, thiserror::Error)]
pub enum TreeError {
    #[error("could not read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("no trees found")]
    NoTrees,
    #[error("tree {index}: {message}")]
    Newick { index: usize, message: String },
    #[error("tree {index} has taxa {found:?} not in the first tree, or is missing some")]
    TaxonMismatch { index: usize, found: Vec<String> },
    #[error("read error: {0}")]
    Read(#[from] std::io::Error),
    #[error("reading was cancelled")]
    Cancelled,
}

/// Progress callback: `(bytes read, total bytes)`; return `false` to cancel.
pub type Progress<'a> = &'a (dyn Fn(u64, u64) -> bool + Sync);

/// Options for reading tree files.
#[derive(Clone, Copy, Default)]
pub struct ReadOptions<'a> {
    /// Keep every `thin`-th tree, starting with the first (0 or 1 keeps all).
    pub thin: usize,
    /// Called after each batch of trees.
    pub progress: Option<Progress<'a>>,
}

/// A set of taxa, as a bitset over taxon indices.
pub type Bits = Box<[u64]>;

pub fn bits_count(b: &Bits) -> u32 {
    b.iter().map(|w| w.count_ones()).sum()
}

pub fn bits_contains(b: &Bits, i: usize) -> bool {
    b[i / 64] >> (i % 64) & 1 == 1
}

fn bits_new(n: usize) -> Vec<u64> {
    vec![0; n.div_ceil(64)]
}

#[derive(Debug, Clone)]
pub struct TreeSample {
    pub path: PathBuf,
    pub name: String,
    /// Taxon names, sorted; split bit `i` refers to `taxa[i]`.
    pub taxa: Vec<String>,
    pub states: Vec<u64>,
    /// Distinct splits seen in this file.
    pub splits: Vec<Bits>,
    /// For each tree, the indices (into `splits`) of its splits, sorted.
    pub trees: Vec<Vec<u32>>,
}

impl TreeSample {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, TreeError> {
        Self::from_path_with(path, &ReadOptions::default())
    }

    pub fn from_path_with(path: impl AsRef<Path>, opts: &ReadOptions) -> Result<Self, TreeError> {
        let path = path.as_ref();
        let io = |source| TreeError::Io {
            path: path.to_owned(),
            source,
        };
        let file = std::fs::File::open(path).map_err(io)?;
        let total = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut t = Self::from_reader(file, total, opts).map_err(|e| match e {
            TreeError::Read(source) => io(source),
            e => e,
        })?;
        t.name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        t.path = path.to_owned();
        Ok(t)
    }

    pub fn parse(text: &str) -> Result<Self, TreeError> {
        Self::from_reader(text.as_bytes(), text.len() as u64, &ReadOptions::default())
    }

    /// Stream trees from `reader` (`total` bytes, for progress reports).
    pub fn from_reader<R: Read + Send>(
        reader: R,
        total: u64,
        opts: &ReadOptions,
    ) -> Result<Self, TreeError> {
        let (taxa, builder) = stream_trees(reader, total, opts, |taxa| {
            SplitBuilder::new(taxa.taxa.len())
        })?;
        Ok(builder.finish(taxa))
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// Taxa on the side of `split` that excludes `taxa[0]`, sorted.
    pub fn split_taxa(&self, split: &Bits) -> Vec<&str> {
        (0..self.taxa.len())
            .filter(|&i| bits_contains(split, i))
            .map(|i| self.taxa[i].as_str())
            .collect()
    }
}

/// One split table for several tree samples (which must share taxa).
/// Returns the distinct splits and, for each sample, the mapping from its
/// own split ids to indices in that table.
pub fn shared_split_table(samples: &[&TreeSample]) -> (Vec<Bits>, Vec<Vec<usize>>) {
    let mut index: HashMap<&Bits, usize> = HashMap::new();
    let mut splits: Vec<Bits> = Vec::new();
    let maps = samples
        .iter()
        .map(|t| {
            t.splits
                .iter()
                .map(|b| {
                    *index.entry(b).or_insert_with(|| {
                        splits.push(b.clone());
                        splits.len() - 1
                    })
                })
                .collect()
        })
        .collect();
    (splits, maps)
}

/// Whether a file looks like a tree file (by extension, then by content).
pub fn is_tree_file(path: &Path) -> bool {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        "trees" | "t" | "tre" | "tree" | "treelist" | "nex" | "nexus" | "nwk" | "newick"
    ) {
        return true;
    }
    // Peek at the start: NEXUS files and RevBayes tree traces.
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = vec![0u8; 64 * 1024];
    let n = std::io::Read::read(&mut f, &mut buf).unwrap_or(0);
    let head = String::from_utf8_lossy(&buf[..n]);
    if head
        .trim_start()
        .get(..6)
        .is_some_and(|s| s.eq_ignore_ascii_case("#nexus"))
    {
        return head.to_lowercase().contains("begin trees");
    }
    head.lines()
        .nth(1)
        .is_some_and(|l| l.split('\t').any(|f| f.trim_start().starts_with('(')))
}

/// Remove a NEXUS/Newick label's quotes (`'a b'` → `a b`, `''` → `'`).
pub(crate) fn unquote(s: &str) -> String {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|r| r.strip_suffix('\'')) {
        inner.replace("''", "'")
    } else if let Some(inner) = s.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
        inner.to_owned()
    } else {
        s.to_owned()
    }
}

/// Trailing integer of a tree name such as `STATE_1000` or `gen.100`.
pub(crate) fn trailing_number(name: &str) -> Option<u64> {
    let digits: String = name
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.chars().rev().collect::<String>().parse().ok()
}

/// Split on `sep` outside single quotes.
pub(crate) fn split_unquoted(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in s.chars() {
        if c == '\'' {
            quoted = !quoted;
        }
        if c == sep && !quoted {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

/// Leaf labels of a Newick string (in order of appearance).
fn newick_leaves(newick: &str) -> Result<Vec<String>, String> {
    let mut leaves = Vec::new();
    walk_newick(newick, |ev| {
        if let Event::Leaf(label) = ev {
            leaves.push(label.to_owned());
        }
    })?;
    Ok(leaves)
}

pub(crate) enum Event<'a> {
    Open,
    Close,
    Leaf(&'a str),
    /// Branch length of the node just closed or read.
    Length(f64),
}

/// Stream a Newick string as open/close/leaf/length events, skipping
/// comments and internal-node labels.
pub(crate) fn walk_newick<'a>(s: &'a str, mut f: impl FnMut(Event<'a>)) -> Result<(), String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut depth = 0usize;
    // After ')' or a leaf, labels/lengths belong to that node and are skipped.
    let mut after_node = false;
    while i < b.len() {
        match b[i] {
            b'[' => {
                i = s[i..].find(']').map_or(b.len(), |j| i + j + 1);
            }
            b'(' => {
                depth += 1;
                f(Event::Open);
                after_node = false;
                i += 1;
            }
            b')' => {
                if depth == 0 {
                    return Err("unbalanced ')'".into());
                }
                depth -= 1;
                f(Event::Close);
                after_node = true;
                i += 1;
            }
            b',' => {
                after_node = false;
                i += 1;
            }
            b';' => break,
            b':' => {
                // Branch length (BEAST may put a comment before the number).
                i += 1;
                loop {
                    while i < b.len() && b[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if b.get(i) == Some(&b'[') {
                        i = s[i..].find(']').map_or(b.len(), |j| i + j + 1);
                    } else {
                        break;
                    }
                }
                let start = i;
                while i < b.len()
                    && !matches!(b[i], b',' | b')' | b'(' | b';' | b'[')
                    && !b[i].is_ascii_whitespace()
                {
                    i += 1;
                }
                if let Ok(v) = s[start..i].parse::<f64>() {
                    f(Event::Length(v));
                }
            }
            c if c.is_ascii_whitespace() => i += 1,
            b'\'' | b'"' => {
                let q = b[i];
                let start = i;
                i += 1;
                while i < b.len() {
                    if b[i] == q {
                        if q == b'\'' && b.get(i + 1) == Some(&b'\'') {
                            i += 2;
                            continue;
                        }
                        break;
                    }
                    i += 1;
                }
                i += 1;
                if !after_node {
                    f(Event::Leaf(&s[start..i.min(b.len())]));
                    after_node = true;
                }
            }
            _ => {
                let start = i;
                while i < b.len()
                    && !matches!(b[i], b'(' | b')' | b',' | b':' | b';' | b'[')
                    && !b[i].is_ascii_whitespace()
                {
                    i += 1;
                }
                if !after_node {
                    f(Event::Leaf(&s[start..i]));
                    after_node = true;
                }
            }
        }
    }
    if depth != 0 {
        return Err("unbalanced '('".into());
    }
    Ok(())
}

/// Trees per parallel batch, and the batch size in bytes at which a batch
/// is sent early (very large trees).
const BATCH_TREES: usize = 512;
const BATCH_BYTES: usize = 32 << 20;

/// One tree as read from the file. Extracting the Newick text is left to
/// the parsing workers, so the reader thread only has to find line or
/// statement boundaries.
struct Record {
    /// Position of the tree in the file (before thinning), for messages
    /// and as the state when the file gives none.
    index: usize,
    /// Raw bytes; UTF-8 is checked by the worker that parses it.
    text: Vec<u8>,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    /// `text` is a Newick string.
    Newick { state: u64 },
    /// `text` is a whole NEXUS `tree name = newick;` statement, comments included.
    NexusLine,
    /// `text` is a tab-separated row with the tree in column `col` of `ncols`.
    TableRow {
        col: usize,
        ncols: usize,
        state_col: bool,
    },
}

impl Record {
    /// Call `f` with the tree's state and Newick text; `None` for a row to
    /// skip (e.g. a partially written last line).
    fn with_tree<T>(&self, f: impl FnOnce(u64, &str) -> T) -> Option<T> {
        let text = match std::str::from_utf8(&self.text) {
            Ok(t) => std::borrow::Cow::Borrowed(t),
            Err(_) => String::from_utf8_lossy(&self.text),
        };
        self.tree(text.trim())
            .map(|(state, newick)| f(state, newick))
    }

    fn tree<'t>(&self, text: &'t str) -> Option<(u64, &'t str)> {
        let fallback = self.index as u64;
        match self.kind {
            Kind::Newick { state } => Some((state, text)),
            Kind::NexusLine => nexus_tree_statement(text)
                .map(|(name, newick)| (trailing_number(name).unwrap_or(fallback), newick)),
            Kind::TableRow {
                col,
                ncols,
                state_col,
            } => {
                let fields: Vec<&str> = text.split('\t').collect();
                if fields.len() != ncols {
                    return None;
                }
                let newick = fields[col].trim();
                if !newick.ends_with(';') {
                    return None;
                }
                let state = if state_col {
                    fields[0].trim().parse().ok()
                } else {
                    None
                };
                Some((state.unwrap_or(fallback), newick))
            }
        }
    }
}

/// Split a `tree name [comment] = [&R] newick` statement into its name and
/// Newick text. The `=` is searched outside comments, which may contain
/// `=` themselves (BEAST's `[&lnP=…]`).
pub(crate) fn nexus_tree_statement(text: &str) -> Option<(&str, &str)> {
    let b = text.as_bytes();
    let after_keyword = text.find(char::is_whitespace)?;
    let rest = text[after_keyword..].trim_start();
    let name_start = text.len() - rest.len();
    let name_len = rest
        .find(|c: char| c.is_whitespace() || c == '=' || c == '[')
        .unwrap_or(rest.len());
    let name = &rest[..name_len];
    let mut p = name_start + name_len;
    loop {
        let q = p + memchr::memchr2(b'=', b'[', &b[p..])?;
        if b[q] == b'=' {
            return Some((name, text[q + 1..].trim()));
        }
        p = q + 1 + memchr::memchr(b']', &b[q + 1..])? + 1;
    }
}

enum Msg {
    Translate(HashMap<String, String>),
    Batch(Vec<Record>),
    Done(Result<(), TreeError>),
}

/// Counts bytes read, for progress reports.
struct Counting<'a, R> {
    inner: R,
    read: &'a AtomicU64,
}

impl<R: Read> Read for Counting<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

/// Collects records into batches and sends them on.
struct Batcher<'a> {
    tx: &'a SyncSender<Msg>,
    cancel: &'a AtomicBool,
    thin: usize,
    seen: usize,
    bytes: usize,
    records: Vec<Record>,
}

impl Batcher<'_> {
    /// Count the next tree; its index if thinning keeps it.
    fn take(&mut self) -> Option<usize> {
        let index = self.seen;
        self.seen += 1;
        index.is_multiple_of(self.thin).then_some(index)
    }

    fn push(&mut self, index: usize, text: Vec<u8>, kind: Kind) -> Result<(), TreeError> {
        self.bytes += text.len();
        self.records.push(Record { index, text, kind });
        if self.records.len() >= BATCH_TREES || self.bytes >= BATCH_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), TreeError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(TreeError::Cancelled);
        }
        if !self.records.is_empty() {
            self.bytes = 0;
            let batch = std::mem::take(&mut self.records);
            self.tx
                .send(Msg::Batch(batch))
                .map_err(|_| TreeError::Cancelled)?;
        }
        Ok(())
    }
}

/// Reader thread: detect the format and send translate tables and batches
/// of tree records.
fn produce<R: Read>(
    mut reader: R,
    thin: usize,
    cancel: &AtomicBool,
    tx: &SyncSender<Msg>,
) -> Result<(), TreeError> {
    // Read enough to recognise "#NEXUS" even from readers that return a few
    // bytes at a time (pipes), then put those bytes back in front.
    let mut prefix: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    while prefix.iter().filter(|b| !b.is_ascii_whitespace()).count() < 6 {
        let k = reader.read(&mut chunk)?;
        if k == 0 {
            break;
        }
        prefix.extend_from_slice(&chunk[..k]);
    }
    let start = prefix
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(prefix.len());
    let nexus = prefix[start..]
        .get(..6)
        .is_some_and(|h| h.eq_ignore_ascii_case(b"#nexus"));
    let mut r = BufReader::with_capacity(1 << 20, std::io::Cursor::new(prefix).chain(reader));
    let mut batcher = Batcher {
        tx,
        cancel,
        thin,
        seen: 0,
        bytes: 0,
        records: Vec::new(),
    };
    if nexus {
        read_nexus(&mut r, &mut batcher, false, true)?;
    } else {
        read_lines(&mut r, &mut batcher)?;
    }
    batcher.flush()
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Scan {
    Normal,
    Comment,
    Quote,
}

/// Read the next `;`-terminated NEXUS statement into `out`, replacing
/// comments by a space and keeping quoted text intact. Returns `false` at
/// the end of input when nothing but whitespace remains.
fn next_statement(
    r: &mut dyn BufRead,
    state: &mut Scan,
    out: &mut Vec<u8>,
) -> std::io::Result<bool> {
    statement(r, state, out, false)
}

/// Like [`next_statement`], optionally keeping comments verbatim (for
/// rewriting files, where annotations must survive).
pub(crate) fn statement(
    r: &mut dyn BufRead,
    state: &mut Scan,
    out: &mut Vec<u8>,
    keep_comments: bool,
) -> std::io::Result<bool> {
    out.clear();
    loop {
        let (used, finished) = {
            let buf = r.fill_buf()?;
            if buf.is_empty() {
                return Ok(!out.iter().all(u8::is_ascii_whitespace));
            }
            let mut i = 0;
            let mut finished = false;
            while i < buf.len() && !finished {
                let rest = &buf[i..];
                match *state {
                    Scan::Normal => match memchr::memchr3(b'[', b';', b'\'', rest) {
                        None => {
                            out.extend_from_slice(rest);
                            i = buf.len();
                        }
                        Some(p) => {
                            out.extend_from_slice(&rest[..p]);
                            match rest[p] {
                                b'[' => {
                                    *state = Scan::Comment;
                                    out.push(if keep_comments { b'[' } else { b' ' });
                                }
                                b'\'' => {
                                    *state = Scan::Quote;
                                    out.push(b'\'');
                                }
                                _ => finished = true,
                            }
                            i += p + 1;
                        }
                    },
                    Scan::Comment => match memchr::memchr(b']', rest) {
                        None => {
                            if keep_comments {
                                out.extend_from_slice(rest);
                            }
                            i = buf.len();
                        }
                        Some(p) => {
                            if keep_comments {
                                out.extend_from_slice(&rest[..=p]);
                            }
                            *state = Scan::Normal;
                            i += p + 1;
                        }
                    },
                    // A doubled quote ('') closes and immediately reopens,
                    // which copies both characters through.
                    Scan::Quote => match memchr::memchr(b'\'', rest) {
                        None => {
                            out.extend_from_slice(rest);
                            i = buf.len();
                        }
                        Some(p) => {
                            out.extend_from_slice(&rest[..=p]);
                            *state = Scan::Normal;
                            i += p + 1;
                        }
                    },
                }
            }
            (i, finished)
        };
        r.consume(used);
        if finished {
            return Ok(true);
        }
    }
}

/// NEXUS input, statement by statement. After the first tree, trees are
/// usually written one per line, so reading switches to [`read_tree_lines`]
/// (when `lines` allows), which leaves comment handling to the workers.
fn read_nexus(
    r: &mut dyn BufRead,
    batcher: &mut Batcher,
    mut in_trees: bool,
    lines: bool,
) -> Result<(), TreeError> {
    let mut state = Scan::Normal;
    let mut buf = Vec::new();
    while next_statement(r, &mut state, &mut buf)? {
        let text = String::from_utf8_lossy(&buf);
        let mut s = text.trim();
        // The first statement also carries the "#NEXUS" header line.
        if s.get(..6).is_some_and(|h| h.eq_ignore_ascii_case("#nexus")) {
            s = s[6..].trim_start();
        }
        // Only the start of a (possibly huge) statement decides its kind.
        let head: String = s.chars().take(16).collect::<String>().to_lowercase();
        if head.starts_with("begin trees") {
            in_trees = true;
        } else if head == "end" || head == "endblock" {
            in_trees = false;
        } else if !in_trees {
            continue;
        } else if head.starts_with("translate") {
            let mut map = HashMap::new();
            for entry in split_unquoted(&s["translate".len()..], ',') {
                let entry = entry.trim();
                if entry.is_empty() {
                    continue;
                }
                let (key, label) = entry
                    .split_once(char::is_whitespace)
                    .map(|(k, l)| (k.trim(), l.trim()))
                    .unwrap_or((entry, entry));
                map.insert(unquote(key), unquote(label));
            }
            batcher
                .tx
                .send(Msg::Translate(map))
                .map_err(|_| TreeError::Cancelled)?;
        } else if head.starts_with("tree ") || head.starts_with("utree ") {
            if let Some((name, newick)) = s.split_once('=')
                && let Some(index) = batcher.take()
            {
                let name = name.split_whitespace().nth(1).unwrap_or("");
                let state = trailing_number(name).unwrap_or(index as u64);
                batcher.push(
                    index,
                    newick.trim().as_bytes().to_vec(),
                    Kind::Newick { state },
                )?;
            }
            if lines {
                return match read_tree_lines(r, batcher)? {
                    None => Ok(()),
                    // An unusual line: carry on statement by statement.
                    Some(pending) => {
                        let mut rest = BufReader::new(std::io::Cursor::new(pending).chain(r));
                        read_nexus(&mut rest, batcher, true, false)
                    }
                };
            }
        }
    }
    Ok(())
}

/// Whether a line is exactly one self-contained `tree … ;` statement that
/// the workers can parse on their own: it starts with `tree`/`utree`, its
/// only `;` is the last character, its comments are balanced and it has no
/// quotes (which could hide `;` or `[`).
pub(crate) fn simple_tree_line(t: &[u8]) -> bool {
    let starts = t.len() > 6
        && (t[..5].eq_ignore_ascii_case(b"tree ")
            || t[..5].eq_ignore_ascii_case(b"tree\t")
            || t[..6].eq_ignore_ascii_case(b"utree "));
    if !starts || t.last() != Some(&b';') {
        return false;
    }
    // One counting pass. Byte-wide counters over 255-byte chunks let the
    // compiler vectorise it.
    let (mut open, mut close, mut semi, mut quote) = (0u32, 0u32, 0u32, 0u32);
    for chunk in t.chunks(255) {
        let (mut o, mut c, mut s, mut q) = (0u8, 0u8, 0u8, 0u8);
        for &b in chunk {
            o += u8::from(b == b'[');
            c += u8::from(b == b']');
            s += u8::from(b == b';');
            q += u8::from(b == b'\'');
        }
        open += u32::from(o);
        close += u32::from(c);
        semi += u32::from(s);
        quote += u32::from(q);
    }
    open == close && semi == 1 && quote == 0
}

/// Read one tree per line until the trees end. Returns the first line that
/// is not a simple tree statement (e.g. `End;`), for statement-based
/// reading to continue from, or `None` at the end of input.
fn read_tree_lines(
    r: &mut dyn BufRead,
    batcher: &mut Batcher,
) -> Result<Option<Vec<u8>>, TreeError> {
    // Each kept line's buffer moves into its record (no copy); the next
    // buffer is sized like the last line.
    let mut line = Vec::new();
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line)? == 0 {
            return Ok(None);
        }
        let t = line.trim_ascii();
        if t.is_empty() {
            continue;
        }
        if !simple_tree_line(t) {
            return Ok(Some(line));
        }
        if let Some(index) = batcher.take() {
            let next = Vec::with_capacity(line.len() + 256);
            batcher.push(index, std::mem::replace(&mut line, next), Kind::NexusLine)?;
        }
    }
}

/// Read the next line that is neither blank nor a `#` comment into `line`
/// (raw bytes, line ending included). Returns `false` at the end of input.
fn next_content_line(r: &mut dyn BufRead, line: &mut Vec<u8>) -> std::io::Result<bool> {
    loop {
        line.clear();
        if r.read_until(b'\n', line)? == 0 {
            return Ok(false);
        }
        let t = line.trim_ascii();
        if !t.is_empty() && t[0] != b'#' {
            return Ok(true);
        }
    }
}

/// Line-based input: a RevBayes tree trace (a header line, then rows with
/// one Newick column) or plain Newick, one tree per line. Lines are passed
/// to the workers as raw bytes; they split columns and check UTF-8.
fn read_lines(r: &mut dyn BufRead, batcher: &mut Batcher) -> Result<(), TreeError> {
    let mut line = Vec::new();
    if !next_content_line(r, &mut line)? {
        return Ok(());
    }
    if line.trim_ascii_start().starts_with(b"(") {
        // Plain Newick: the first line is already a tree.
        loop {
            let t = line.trim_ascii();
            if t.starts_with(b"(")
                && t.ends_with(b";")
                && let Some(index) = batcher.take()
            {
                let next = Vec::with_capacity(line.len() + 256);
                batcher.push(
                    index,
                    std::mem::replace(&mut line, next),
                    Kind::Newick {
                        state: index as u64,
                    },
                )?;
            }
            if !next_content_line(r, &mut line)? {
                return Ok(());
            }
        }
    }

    let header = String::from_utf8_lossy(line.trim_ascii_end()).into_owned();
    let ncols = header.split('\t').count();
    let state_col = header.split('\t').next().is_some_and(|h| {
        ["iteration", "gen", "generation", "state", "sample"]
            .contains(&h.trim().to_lowercase().as_str())
    });
    let mut col: Option<usize> = None;
    while next_content_line(r, &mut line)? {
        // The tree column is found from the first complete data row.
        let c = match col {
            Some(c) => c,
            None => {
                let row = String::from_utf8_lossy(line.trim_ascii_end());
                let fields: Vec<&str> = row.split('\t').collect();
                if fields.len() != ncols {
                    continue;
                }
                match fields.iter().position(|f| f.trim_start().starts_with('(')) {
                    Some(c) => *col.insert(c),
                    None => return Ok(()),
                }
            }
        };
        if let Some(index) = batcher.take() {
            let next = Vec::with_capacity(line.len() + 256);
            batcher.push(
                index,
                std::mem::replace(&mut line, next),
                Kind::TableRow {
                    col: c,
                    ncols,
                    state_col,
                },
            )?;
        }
    }
    Ok(())
}

/// The taxa of a tree file, taken from its first tree, and the lookup from
/// leaf labels (names or `translate` keys) to taxon indices.
pub struct TaxonIndex {
    /// Taxon names, sorted.
    pub taxa: Vec<String>,
    index: HashMap<String, usize>,
    translate: HashMap<String, String>,
}

impl TaxonIndex {
    fn from_first(
        first_index: usize,
        first: &str,
        translate: &HashMap<String, String>,
    ) -> Result<Self, TreeError> {
        let label = |l: &str| -> String {
            let l = unquote(l);
            translate.get(&l).cloned().unwrap_or(l)
        };
        let leaves = newick_leaves(first).map_err(|message| TreeError::Newick {
            index: first_index,
            message,
        })?;
        let mut taxa: Vec<String> = leaves.iter().map(|l| label(l)).collect();
        taxa.sort();
        taxa.dedup();
        let mut index: HashMap<String, usize> = taxa
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();
        for (key, name) in translate {
            if let Some(&i) = index.get(name) {
                index.insert(key.clone(), i);
            }
        }
        Ok(TaxonIndex {
            taxa,
            index,
            translate: translate.clone(),
        })
    }

    /// Taxon index of a raw leaf label as it appears in the Newick string.
    pub(crate) fn lookup(&self, label: &str) -> Option<usize> {
        if label.starts_with(['\'', '"']) {
            self.index.get(&unquote(label)).copied()
        } else {
            self.index.get(label).copied()
        }
    }

    /// The error for a tree whose leaves are not exactly these taxa.
    pub(crate) fn mismatch(&self, index: usize, newick: &str) -> TreeError {
        let mut found: Vec<String> = newick_leaves(newick)
            .unwrap_or_default()
            .iter()
            .map(|l| {
                let l = unquote(l);
                self.translate.get(&l).cloned().unwrap_or(l)
            })
            .collect();
        found.sort();
        TreeError::TaxonMismatch { index, found }
    }
}

/// A per-tree analysis plugged into the streaming reader: `parse` runs in
/// parallel on every tree, `add` receives the results in file order.
pub(crate) trait TreeConsumer: Sync {
    type Parsed: Send;
    fn parse(
        &self,
        taxa: &TaxonIndex,
        index: usize,
        state: u64,
        newick: &str,
    ) -> Result<Self::Parsed, TreeError>;
    fn add(&mut self, parsed: Self::Parsed) -> Result<(), TreeError>;
}

/// Stream the trees of `reader` through a consumer made by `make` once the
/// taxa are known (from the first tree).
pub(crate) fn stream_trees<R: Read + Send, C: TreeConsumer>(
    reader: R,
    total: u64,
    opts: &ReadOptions,
    make: impl FnOnce(&TaxonIndex) -> C,
) -> Result<(TaxonIndex, C), TreeError> {
    let read = AtomicU64::new(0);
    let cancel = AtomicBool::new(false);
    let thin = opts.thin.max(1);
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel::<Msg>(2);
        let (read, cancel) = (&read, &cancel);
        scope.spawn(move || {
            let counting = Counting {
                inner: reader,
                read,
            };
            let result = produce(counting, thin, cancel, &tx);
            let _ = tx.send(Msg::Done(result));
        });
        let result = (|| {
            let mut translate = HashMap::new();
            let mut make = Some(make);
            let mut state: Option<(TaxonIndex, C)> = None;
            for msg in &rx {
                match msg {
                    Msg::Translate(t) => translate = t,
                    Msg::Batch(records) => {
                        if state.is_none() {
                            // Taxa come from the first record that holds a tree.
                            let Some(taxa) = records.iter().find_map(|r| {
                                r.with_tree(|_, t| TaxonIndex::from_first(r.index, t, &translate))
                            }) else {
                                continue;
                            };
                            let taxa = taxa?;
                            let consumer = (make.take().expect("made once"))(&taxa);
                            state = Some((taxa, consumer));
                        }
                        let (taxa, consumer) = state.as_mut().expect("set above");
                        let parsed: Vec<Option<Result<C::Parsed, TreeError>>> = records
                            .par_iter()
                            .map(|r| {
                                r.with_tree(|st, newick| consumer.parse(taxa, r.index, st, newick))
                            })
                            .collect();
                        for p in parsed.into_iter().flatten() {
                            consumer.add(p?)?;
                        }
                        if let Some(progress) = opts.progress
                            && !progress(read.load(Ordering::Relaxed), total)
                        {
                            return Err(TreeError::Cancelled);
                        }
                    }
                    Msg::Done(r) => {
                        r?;
                        break;
                    }
                }
            }
            state.ok_or(TreeError::NoTrees)
        })();
        // Stop the reader early on errors or cancellation.
        cancel.store(true, Ordering::Relaxed);
        drop(rx);
        result
    })
}

/// A parsed tree: its state, ids of splits already in the table, and new
/// clades (flat, `words` per clade) still to be added.
type Lookup = (u64, Vec<u32>, Vec<u64>);

/// Turns trees into split ids; owns the split table.
struct SplitBuilder {
    n: usize,
    words: usize,
    full: Vec<u64>,
    /// Split → id. FxHash: fast on multi-word keys, and inputs are not adversarial.
    interner: FxHashMap<Bits, u32>,
    splits: Vec<Bits>,
    states: Vec<u64>,
    trees: Vec<Vec<u32>>,
}

impl SplitBuilder {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let mut full = bits_new(n);
        for i in 0..n {
            full[i / 64] |= 1 << (i % 64);
        }
        SplitBuilder {
            n,
            words,
            full,
            interner: FxHashMap::default(),
            splits: Vec::new(),
            states: Vec::new(),
            trees: Vec::new(),
        }
    }

    /// Non-trivial clades of one tree, oriented to exclude taxon 0, as a
    /// flat array of `words`-long bitsets.
    fn clades(&self, taxa: &TaxonIndex, index: usize, newick: &str) -> Result<Vec<u64>, TreeError> {
        let (w, n) = (self.words, self.n);
        // One `w`-word frame per open parenthesis.
        let mut stack: Vec<u64> = Vec::with_capacity(w * 64);
        let mut out: Vec<u64> = Vec::with_capacity(w * n);
        let mut seen = 0usize;
        let mut unknown = false;
        walk_newick(newick, |ev| match ev {
            Event::Open => stack.resize(stack.len() + w, 0),
            Event::Close => {
                let top = stack.len() - w;
                if top >= w {
                    for k in 0..w {
                        let v = stack[top + k];
                        stack[top - w + k] |= v;
                    }
                    let at = out.len();
                    out.extend_from_slice(&stack[top..]);
                    let c = &mut out[at..];
                    if c[0] & 1 == 1 {
                        c.iter_mut().zip(&self.full).for_each(|(x, f)| *x = !*x & f);
                    }
                    let k: u32 = c.iter().map(|x| x.count_ones()).sum();
                    if k < 2 || k as usize > n.saturating_sub(2) {
                        out.truncate(at); // trivial: a single taxon versus the rest
                    }
                }
                stack.truncate(top);
            }
            Event::Leaf(l) => match taxa.lookup(l) {
                Some(i) => {
                    seen += 1;
                    if stack.len() >= w {
                        let top = stack.len() - w;
                        stack[top + i / 64] |= 1 << (i % 64);
                    }
                }
                None => unknown = true,
            },
            Event::Length(_) => {}
        })
        .map_err(|message| TreeError::Newick { index, message })?;
        if unknown || seen != n {
            return Err(taxa.mismatch(index, newick));
        }
        Ok(out)
    }

    fn finish(self, taxa: TaxonIndex) -> TreeSample {
        TreeSample {
            path: PathBuf::new(),
            name: String::new(),
            taxa: taxa.taxa,
            states: self.states,
            splits: self.splits,
            trees: self.trees,
        }
    }
}

impl TreeConsumer for SplitBuilder {
    type Parsed = Lookup;

    /// Ids of a tree's splits already in the table, plus the clades that
    /// are new. Runs in parallel across trees.
    fn parse(
        &self,
        taxa: &TaxonIndex,
        index: usize,
        state: u64,
        newick: &str,
    ) -> Result<Lookup, TreeError> {
        let clades = self.clades(taxa, index, newick)?;
        let mut ids = Vec::with_capacity(clades.len() / self.words.max(1));
        let mut new = Vec::new();
        for c in clades.chunks_exact(self.words.max(1)) {
            match self.interner.get(c) {
                Some(&id) => ids.push(id),
                None => new.extend_from_slice(c),
            }
        }
        Ok((state, ids, new))
    }

    /// Only splits never seen before are added here, one tree at a time.
    fn add(&mut self, (state, mut ids, new): Lookup) -> Result<(), TreeError> {
        for c in new.chunks_exact(self.words.max(1)) {
            let id = match self.interner.get(c) {
                Some(&id) => id, // added by an earlier tree of this batch
                None => {
                    let id = self.splits.len() as u32;
                    let b: Bits = c.into();
                    self.interner.insert(b.clone(), id);
                    self.splits.push(b);
                    id
                }
            };
            ids.push(id);
        }
        // A rooted tree's two root clades are the same split.
        ids.sort_unstable();
        ids.dedup();
        self.states.push(state);
        self.trees.push(ids);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(t: &TreeSample, id: u32) -> Vec<&str> {
        t.split_taxa(&t.splits[id as usize])
    }

    #[test]
    fn rooted_and_unrooted_give_the_same_splits() {
        let rooted = TreeSample::parse("((A,B),(C,(D,E)));\n").unwrap();
        let unrooted = TreeSample::parse("(A,B,(C,(D,E)));\n").unwrap();
        let mut a: Vec<Vec<&str>> = rooted.trees[0].iter().map(|&i| names(&rooted, i)).collect();
        let mut b: Vec<Vec<&str>> = unrooted.trees[0]
            .iter()
            .map(|&i| names(&unrooted, i))
            .collect();
        a.sort();
        b.sort();
        // AB|CDE and DE|ABC, each on the side without A.
        assert_eq!(a, vec![vec!["C", "D", "E"], vec!["D", "E"]]);
        assert_eq!(a, b);
    }

    #[test]
    fn nexus_with_translate_comments_and_quotes() {
        let text = "#NEXUS\n[ID: 1]\nbegin taxa;\n dimensions ntax=4;\nend;\nbegin trees;\n translate\n  1 'Homo sapiens',\n  2 Pan,\n  3 Gorilla,\n  4 Pongo;\n tree STATE_0 [&lnP=-1.0] = [&R] ((1[&rate=1.0]:0.1,2:[&rate=2]0.1):0.2,(3:0.3,4:0.3):0.1);\n tree STATE_1000 = [&R] ((1:0.1,3:0.1):0.2,(2:0.3,4:0.3):0.1);\nend;\n";
        let t = TreeSample::parse(text).unwrap();
        assert_eq!(t.taxa, vec!["Gorilla", "Homo sapiens", "Pan", "Pongo"]);
        assert_eq!(t.states, vec![0, 1000]);
        assert_eq!(t.trees.len(), 2);
        // Tree 1: {Homo, Pan} | {Gorilla, Pongo}; tree 2: {Homo, Gorilla} | {Pan, Pongo}.
        // Each split is reported on the side without Gorilla (first in sort order).
        assert_eq!(names(&t, t.trees[0][0]), vec!["Homo sapiens", "Pan"]);
        assert_eq!(names(&t, t.trees[1][0]), vec!["Pan", "Pongo"]);
    }

    #[test]
    fn mrbayes_header_directly_before_trees_block() {
        let text = "#NEXUS\n[ID: 8406682598]\n[Param: tree]\nbegin trees;\n   translate\n       1 T_1,\n       2 T_2,\n       3 T_3,\n       4 T_4;\n   tree gen.0 = [&U] (4:2.0e-02,(2:2.0e-02,3:2.0e-02):2.0e-02,1:2.0e-02);\nend;\n";
        let t = TreeSample::parse(text).unwrap();
        assert_eq!(t.states, vec![0]);
        assert_eq!(names(&t, t.trees[0][0]), vec!["T_2", "T_3"]);
    }

    #[test]
    fn revbayes_table_with_index_comments() {
        let text = "Iteration\tPosterior\tpsi\n0\t-1.0\t(T_4[&index=4]:0.2,(T_3[&index=3]:0.2,T_2[&index=2]:0.1)[&index=5]:0.1,T_1[&index=1]:0.1)[&index=6]:0.0;\n20\t-2.0\t(T_1:0.3,(T_2:0.1,T_3:0.5):0.04,T_4:0.03);\n40\t-3.0\t(T_1:0.3,(T_2";
        let t = TreeSample::parse(text).unwrap();
        assert_eq!(t.states, vec![0, 20]);
        assert_eq!(t.trees.len(), 2, "truncated last row is skipped");
        assert_eq!(t.splits.len(), 1);
        assert_eq!(names(&t, 0), vec!["T_2", "T_3"]);
    }

    #[test]
    fn semicolons_in_quotes_and_comments_and_crlf() {
        let text = "#NEXUS\r\nbegin trees;\r\n translate 1 'a;b', 2 B, 3 C, 4 D;\r\n tree t1 = [&R; odd comment] ((1,2),(3,4));\r\n tree t2 = ((1,3),(2,4));\r\nend;\r\n";
        let t = TreeSample::parse(text).unwrap();
        assert_eq!(t.taxa, vec!["B", "C", "D", "a;b"]);
        assert_eq!(t.states, vec![1, 2]);
        assert_eq!(t.len(), 2);
    }

    #[test]
    fn statements_split_across_reads() {
        // A reader that hands out one byte at a time exercises every buffer boundary.
        struct Trickle<'a>(&'a [u8]);
        impl Read for Trickle<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.0.is_empty() || buf.is_empty() {
                    return Ok(0);
                }
                buf[0] = self.0[0];
                self.0 = &self.0[1..];
                Ok(1)
            }
        }
        let text = "#NEXUS\nbegin trees; translate 1 A, 2 'B C', 3 D, 4 E;\ntree s_0 = [&R] ((1[&x=1]:1,2:[&y=2]1),(3,4));\ntree s_10 = ((1,3),(2,4));\nend;";
        let a =
            TreeSample::from_reader(Trickle(text.as_bytes()), 0, &ReadOptions::default()).unwrap();
        let b = TreeSample::parse(text).unwrap();
        assert_eq!(a.taxa, b.taxa);
        assert_eq!(a.trees, b.trees);
        assert_eq!(a.states, vec![0, 10]);
    }

    #[test]
    fn thinning_and_progress_and_cancel() {
        let trees: String = (0..2000)
            .map(|i| {
                if i % 2 == 0 {
                    "((A,B),(C,D));\n"
                } else {
                    "((A,C),(B,D));\n"
                }
            })
            .collect();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let progress = |read: u64, total: u64| {
            assert!(read <= total);
            calls.fetch_add(1, Ordering::Relaxed);
            true
        };
        let t = TreeSample::from_reader(
            trees.as_bytes(),
            trees.len() as u64,
            &ReadOptions {
                thin: 2,
                progress: Some(&progress),
            },
        )
        .unwrap();
        assert_eq!(t.len(), 1000);
        assert_eq!(t.splits.len(), 1, "every other tree kept: always AB|CD");
        assert_eq!(t.states[1], 2);
        assert!(calls.load(Ordering::Relaxed) >= 2);

        let stop = |_: u64, _: u64| false;
        let r = TreeSample::from_reader(
            trees.as_bytes(),
            trees.len() as u64,
            &ReadOptions {
                thin: 1,
                progress: Some(&stop),
            },
        );
        assert!(matches!(r, Err(TreeError::Cancelled)));
    }

    #[test]
    fn line_fast_path_falls_back_on_unusual_lines() {
        let text = "#NEXUS\nbegin trees;\n translate 1 A, 2 B, 3 C, 4 'D d';\n\
            tree STATE_0 = [&R] ((1,2),(3,4));\n\
            tree STATE_10 [&lnP=-5.0,joint=-6] = [&R] ((1[&rate=1]:1,3[&x={1,2}]:1):1,(2,4));\n\
            tree STATE_20 = [&R] ((1,4),\n(2,3));\n\
            tree STATE_30 = ((1,2),(3,'D d'));\n\
            tree STATE_40 = ((1,3),(2,4));\n\
            End;\n";
        let t = TreeSample::parse(text).unwrap();
        assert_eq!(t.states, vec![0, 10, 20, 30, 40]);
        let first: Vec<Vec<&str>> = t.trees.iter().map(|ids| names(&t, ids[0])).collect();
        // Each tree's only split, on the side without A.
        assert_eq!(
            first,
            vec![
                vec!["C", "D d"],
                vec!["B", "D d"],
                vec!["B", "C"],
                vec!["C", "D d"],
                vec!["B", "D d"]
            ]
        );
    }

    #[test]
    fn nexus_statement_name_and_newick() {
        assert_eq!(
            nexus_tree_statement("tree STATE_5 [&lnP=-1=2] = [&R] (a,b);"),
            Some(("STATE_5", "[&R] (a,b);"))
        );
        assert_eq!(
            nexus_tree_statement("tree gen.100 = [&U] (1,2,3);"),
            Some(("gen.100", "[&U] (1,2,3);"))
        );
        assert_eq!(nexus_tree_statement("tree x [unclosed = (a,b);"), None);
    }

    #[test]
    fn taxon_mismatch_is_an_error() {
        assert!(matches!(
            TreeSample::parse("((A,B),(C,D));\n((A,B),(C,E));\n"),
            Err(TreeError::TaxonMismatch { index: 1, .. })
        ));
    }

    #[test]
    fn many_taxa_use_multiple_words() {
        let leaves: Vec<String> = (0..130).map(|i| format!("t{i:03}")).collect();
        let newick = format!(
            "(({},{}),({}));",
            leaves[0],
            leaves[1],
            leaves[2..].join(",")
        );
        let t = TreeSample::parse(&newick).unwrap();
        assert_eq!(t.taxa.len(), 130);
        let sizes: Vec<u32> = t.splits.iter().map(bits_count).collect();
        assert_eq!(sizes, vec![128]);
    }
}

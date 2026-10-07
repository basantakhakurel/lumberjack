//! Summary (point-estimate) trees from a posterior tree sample, annotated
//! like BEAST's TreeAnnotator.
//!
//! Topologies:
//! * **CCD0** – the MAP tree of the CCD0 distribution of Berling, Bouckaert
//!   & Gavryushkin (2025): among all trees that can be assembled from sampled
//!   clades (not only sampled trees), the one maximising the product of
//!   clade frequencies. Recommended by the authors; computed as in the BEAST
//!   CCD package (`-topology CCD0`), including its tie-breaking.
//! * **CCD1** – the MAP tree of the conditional clade distribution of Larget
//!   (2013), built from sampled clade splits (`-topology CCD1`).
//! * **MCC** – the sampled tree with the highest product of clade
//!   frequencies (TreeAnnotator's maximum clade credibility tree).
//! * **MAP** – the most frequently sampled topology (RevBayes's `mapTree`).
//!
//! Node heights (rooted trees): common-ancestor heights (TreeAnnotator's
//! default; Heled & Bouckaert 2013), mean or median clade heights, or the
//! heights of the chosen sampled tree.
//!
//! Unrooted samples (MrBayes, unrooted RevBayes) are rooted on the
//! alphabetically first taxon, as RevBayes does, summarised with branch
//! lengths, and written unrooted again.

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::trees::{
    Bits, Event, ReadOptions, TaxonIndex, TreeConsumer, TreeError, stream_trees, walk_newick,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TopologyMethod {
    #[default]
    Ccd0,
    Ccd1,
    Mcc,
    /// Most frequently sampled topology.
    Map,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HeightMethod {
    /// Mean height of each clade's most recent common ancestor over all trees.
    #[default]
    CommonAncestor,
    /// Mean height of the clade over the trees that contain it.
    Mean,
    /// Median height of the clade over the trees that contain it.
    Median,
    /// Heights of the chosen sampled tree (MCC or MAP only).
    Keep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rooting {
    /// Rooted if trees have a bifurcating root, else unrooted.
    #[default]
    Auto,
    Rooted,
    Unrooted,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    pub topology: TopologyMethod,
    pub heights: HeightMethod,
    pub rooting: Rooting,
    /// Fraction of each file's trees discarded first (rounded down, as TreeAnnotator does).
    pub burnin: f64,
    pub thin: usize,
    /// Probability mass of the HPD intervals.
    pub hpd: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            topology: TopologyMethod::Ccd0,
            heights: HeightMethod::CommonAncestor,
            rooting: Rooting::Auto,
            burnin: 0.1,
            thin: 1,
            hpd: 0.95,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(f64),
    Range(f64, f64),
}

#[derive(Debug, Clone)]
pub struct Node {
    pub children: Vec<usize>,
    pub taxon: Option<usize>,
    /// Height (rooted trees) or length of the branch above (unrooted trees).
    pub value: f64,
    pub annotations: Vec<(String, Value)>,
}

#[derive(Debug, Clone)]
pub struct SummaryTree {
    pub taxa: Vec<String>,
    pub nodes: Vec<Node>,
    pub root: usize,
    pub rooted: bool,
    pub trees_used: usize,
    /// Plain-language notes on how the tree was made.
    pub notes: Vec<String>,
}

const NONE: usize = usize::MAX;

/// A parsed tree: parent/children links, branch lengths and tip taxa.
#[derive(Debug, Clone)]
struct RTree {
    parent: Vec<usize>,
    children: Vec<Vec<usize>>,
    length: Vec<f64>,
    taxon: Vec<Option<usize>>,
    root: usize,
}

impl RTree {
    fn parse(taxa: &TaxonIndex, index: usize, newick: &str) -> Result<RTree, TreeError> {
        let mut t = RTree {
            parent: Vec::new(),
            children: Vec::new(),
            length: Vec::new(),
            taxon: Vec::new(),
            root: NONE,
        };
        let mut stack: Vec<usize> = Vec::new();
        let mut last = NONE;
        let mut seen = vec![false; taxa.taxa.len()];
        let mut bad = false;
        let new_node = |t: &mut RTree, stack: &Vec<usize>, taxon: Option<usize>| {
            let id = t.parent.len();
            let p = stack.last().copied().unwrap_or(NONE);
            t.parent.push(p);
            t.children.push(Vec::new());
            t.length.push(0.0);
            t.taxon.push(taxon);
            if p == NONE {
                t.root = id;
            } else {
                t.children[p].push(id);
            }
            id
        };
        walk_newick(newick, |ev| match ev {
            Event::Open => {
                let id = new_node(&mut t, &stack, None);
                stack.push(id);
                last = id;
            }
            Event::Leaf(l) => match taxa.lookup(l) {
                Some(i) if !seen[i] => {
                    seen[i] = true;
                    last = new_node(&mut t, &stack, Some(i));
                }
                _ => bad = true,
            },
            Event::Close => last = stack.pop().unwrap_or(NONE),
            Event::Length(v) => {
                if last != NONE {
                    t.length[last] = v;
                }
            }
        })
        .map_err(|message| TreeError::Newick { index, message })?;
        if bad || seen.iter().any(|s| !s) {
            return Err(taxa.mismatch(index, newick));
        }
        Ok(t)
    }

    fn len(&self) -> usize {
        self.parent.len()
    }

    /// Nodes in pre-order (parents before children).
    fn preorder(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.len());
        let mut stack = vec![self.root];
        while let Some(v) = stack.pop() {
            out.push(v);
            stack.extend(self.children[v].iter().rev());
        }
        out
    }

    /// Root on the branch above `tip`: a new root with children `tip` and the
    /// rest of the tree (whose branch gets length 0). Nodes left with a single
    /// child (e.g. an old bifurcating root) are removed.
    fn root_on_tip(&self, tip: usize) -> RTree {
        let n = self.len();
        // Undirected adjacency with the length of each edge.
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for v in 0..n {
            let p = self.parent[v];
            if p != NONE {
                adj[v].push((p, self.length[v]));
                adj[p].push((v, self.length[v]));
            }
        }
        let anchor = self.parent[tip];
        let mut t = RTree {
            parent: vec![NONE; n + 1],
            children: vec![Vec::new(); n + 1],
            length: vec![0.0; n + 1],
            taxon: self
                .taxon
                .iter()
                .copied()
                .chain(std::iter::once(None))
                .collect(),
            root: n,
        };
        t.children[n] = vec![tip, anchor];
        t.parent[tip] = n;
        t.parent[anchor] = n;
        t.length[tip] = self.length[tip];
        let mut stack = vec![anchor];
        while let Some(u) = stack.pop() {
            for &(w, len) in &adj[u] {
                if w == tip || w == t.parent[u] {
                    continue;
                }
                t.parent[w] = u;
                t.length[w] = len;
                t.children[u].push(w);
                stack.push(w);
            }
        }
        t.remove_unary();
        t
    }

    /// Splice out internal nodes with one child, joining their branches.
    fn remove_unary(&mut self) {
        for v in 0..self.len() {
            if self.children[v].len() == 1 && self.taxon[v].is_none() {
                let c = self.children[v][0];
                let p = self.parent[v];
                if p == NONE {
                    continue;
                }
                self.length[c] += self.length[v];
                self.parent[c] = p;
                for x in self.children[p].iter_mut() {
                    if *x == v {
                        *x = c;
                    }
                }
                self.children[v].clear();
                self.parent[v] = NONE;
            }
        }
    }

    /// Node heights: distance below the deepest tip (youngest tip at 0).
    fn heights(&self, order: &[usize]) -> Vec<f64> {
        let mut depth = vec![0.0; self.len()];
        for &v in order {
            if self.parent[v] != NONE {
                depth[v] = depth[self.parent[v]] + self.length[v];
            }
        }
        let max = order
            .iter()
            .filter(|&&v| self.taxon[v].is_some())
            .map(|&v| depth[v])
            .fold(f64::NEG_INFINITY, f64::max);
        depth.iter().map(|d| max - d).collect()
    }

    /// Clade of every node, as a flat array of `words`-long bitsets.
    fn clades(&self, order: &[usize], words: usize) -> Vec<u64> {
        let mut bits = vec![0u64; self.len() * words];
        for &v in order.iter().rev() {
            if let Some(i) = self.taxon[v] {
                bits[v * words + i / 64] |= 1 << (i % 64);
            }
            let p = self.parent[v];
            if p != NONE {
                for k in 0..words {
                    let x = bits[v * words + k];
                    bits[p * words + k] |= x;
                }
            }
        }
        bits
    }
}

/// A tree prepared for summarising: rooted (or rooted on the first taxon),
/// with each node's clade and its height or branch length.
struct Prepared {
    t: RTree,
    order: Vec<usize>,
    bits: Vec<u64>,
    /// Height (rooted) or branch length (unrooted) per node.
    value: Vec<f64>,
    /// Branch length per node from the heights (rooted trees only; 0 at the root).
    length: Vec<f64>,
    rooted: bool,
}

fn prepare(
    taxa: &TaxonIndex,
    index: usize,
    newick: &str,
    rooting: Rooting,
    words: usize,
) -> Result<Prepared, TreeError> {
    let t = RTree::parse(taxa, index, newick)?;
    let rooted = match rooting {
        Rooting::Rooted => true,
        Rooting::Unrooted => false,
        Rooting::Auto => t.children[t.root].len() == 2,
    };
    let t = if rooted {
        t
    } else {
        // Taxon 0 (first in sort order) is the outgroup, as in RevBayes.
        let tip = (0..t.len())
            .find(|&v| t.taxon[v] == Some(0))
            .expect("all taxa present");
        t.root_on_tip(tip)
    };
    let order = t.preorder();
    let bits = t.clades(&order, words);
    let value = if rooted {
        t.heights(&order)
    } else {
        t.length.clone()
    };
    // As TreeAnnotator: parent height minus node height.
    let length = if rooted {
        (0..t.len())
            .map(|v| match t.parent[v] {
                NONE => 0.0,
                p => value[p] - value[v],
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(Prepared {
        t,
        order,
        bits,
        value,
        length,
        rooted,
    })
}

/// How often a topology was sampled, and where first: `(count, (file, tree index))`.
type TopologyCount = (u32, (usize, usize));

/// Everything gathered from the sample in the first pass.
#[derive(Default)]
struct Sample {
    words: usize,
    interner: FxHashMap<Bits, u32>,
    clades: Vec<Bits>,
    sizes: Vec<u32>,
    counts: Vec<u32>,
    /// Heights (rooted) or branch lengths (unrooted) of each clade, over the trees containing it.
    values: Vec<Vec<f64>>,
    /// Branch lengths of each clade (rooted trees only).
    lengths: Vec<Vec<f64>>,
    /// Observed clade splits `(parent, child, child)` with children ordered by id.
    partitions: FxHashMap<(u32, u32, u32), u32>,
    /// Internal clade ids of each sampled topology → (count, first tree).
    topologies: FxHashMap<Box<[u32]>, TopologyCount>,
    trees: usize,
    rooted: Option<bool>,
    polytomies: bool,
}

impl Sample {
    fn id(&mut self, c: &[u64]) -> u32 {
        if let Some(&id) = self.interner.get(c) {
            return id;
        }
        let id = self.clades.len() as u32;
        let b: Bits = c.into();
        self.sizes.push(b.iter().map(|w| w.count_ones()).sum());
        self.interner.insert(b.clone(), id);
        self.clades.push(b);
        self.counts.push(0);
        self.values.push(Vec::new());
        self.lengths.push(Vec::new());
        id
    }
}

struct Pass1 {
    sample: Sample,
    rooting: Rooting,
    file: usize,
    skip: usize,
}

impl TreeConsumer for Pass1 {
    type Parsed = Option<(usize, Prepared)>;

    fn parse(
        &self,
        taxa: &TaxonIndex,
        index: usize,
        _state: u64,
        newick: &str,
    ) -> Result<Self::Parsed, TreeError> {
        if index < self.skip {
            return Ok(None);
        }
        Ok(Some((
            index,
            prepare(taxa, index, newick, self.rooting, self.sample.words)?,
        )))
    }

    fn add(&mut self, parsed: Self::Parsed) -> Result<(), TreeError> {
        let Some((index, p)) = parsed else {
            return Ok(());
        };
        let s = &mut self.sample;
        match s.rooted {
            None => s.rooted = Some(p.rooted),
            Some(r) if r != p.rooted => {
                return Err(TreeError::Newick {
                    index,
                    message: "some trees are rooted and some unrooted; choose a rooting explicitly"
                        .into(),
                });
            }
            _ => {}
        }
        let w = s.words;
        let mut ids = vec![0u32; p.t.len()];
        for &v in &p.order {
            let id = s.id(&p.bits[v * w..(v + 1) * w]);
            ids[v] = id;
            s.counts[id as usize] += 1;
            s.values[id as usize].push(p.value[v]);
            if p.rooted {
                s.lengths[id as usize].push(p.length[v]);
            }
        }
        let mut internal: Vec<u32> = Vec::new();
        for &v in &p.order {
            let kids = &p.t.children[v];
            if kids.is_empty() {
                continue;
            }
            internal.push(ids[v]);
            if kids.len() == 2 {
                let (a, b) = (ids[kids[0]], ids[kids[1]]);
                *s.partitions
                    .entry((ids[v], a.min(b), a.max(b)))
                    .or_default() += 1;
            } else {
                s.polytomies = true;
            }
        }
        internal.sort_unstable();
        let e = s
            .topologies
            .entry(internal.into_boxed_slice())
            .or_insert((0, (self.file, index)));
        e.0 += 1;
        s.trees += 1;
        Ok(())
    }
}

/// A chosen topology: for each internal clade, its child clades.
struct Topology {
    root: u32,
    children: HashMap<u32, Vec<u32>>,
    /// Log CCP of each internal clade's chosen split (CCD point estimates only).
    log_ccp: HashMap<u32, f64>,
    note: String,
}

fn ln(x: f64) -> f64 {
    x.ln()
}

/// Topology from a set of internal clade ids (a sampled tree): each clade's
/// parent is the smallest clade strictly containing it.
fn topology_from_clades(s: &Sample, internal: &[u32], n: usize, note: String) -> Topology {
    let words = s.words;
    let mut all: Vec<u32> = internal.to_vec();
    for i in 0..n {
        let mut b = vec![0u64; words];
        b[i / 64] |= 1 << (i % 64);
        all.push(*s.interner.get(&b[..]).expect("every tip is a clade"));
    }
    let subset = |a: &Bits, b: &Bits| a.iter().zip(b.iter()).all(|(x, y)| x & !y == 0);
    let root = *internal
        .iter()
        .max_by_key(|&&c| s.sizes[c as usize])
        .expect("a tree has a root");
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for &c in &all {
        if c == root {
            continue;
        }
        let parent = internal
            .iter()
            .filter(|&&p| {
                p != c
                    && s.sizes[p as usize] > s.sizes[c as usize]
                    && subset(&s.clades[c as usize], &s.clades[p as usize])
            })
            .min_by_key(|&&p| s.sizes[p as usize])
            .copied()
            .expect("the root contains every clade");
        children.entry(parent).or_default().push(c);
    }
    Topology {
        root,
        children,
        log_ccp: HashMap::new(),
        note,
    }
}

fn mcc(s: &Sample, n: usize) -> Topology {
    let total = s.trees as f64;
    let (key, (count, _), score) = s
        .topologies
        .iter()
        .map(|(k, v)| {
            let score: f64 = k
                .iter()
                .map(|&c| ln(s.counts[c as usize] as f64 / total))
                .sum();
            (k, v, score)
        })
        // Highest score; ties go to the tree sampled first, as in TreeAnnotator.
        .max_by(|a, b| a.2.total_cmp(&b.2).then(b.1.1.cmp(&a.1.1)))
        .expect("at least one tree");
    let note = format!(
        "Maximum clade credibility tree: log clade credibility {score:.4}; topology sampled {count} of {} times",
        s.trees
    );
    topology_from_clades(s, key, n, note)
}

fn map_topology(s: &Sample, n: usize) -> Topology {
    let (key, (count, _)) = s
        .topologies
        .iter()
        .max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.1.1.cmp(&a.1.1)))
        .expect("at least one tree");
    let note = format!(
        "MAP topology: the most frequent of {} sampled topologies, sampled {count} of {} times ({:.1}%)",
        s.topologies.len(),
        s.trees,
        100.0 * *count as f64 / s.trees as f64
    );
    topology_from_clades(s, key, n, note)
}

/// Lexicographic order of the CCD package: the set containing the smallest
/// taxon in which the two differ comes first.
fn lex_first(a: &Bits, b: &Bits) -> bool {
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x ^ y;
        if d != 0 {
            let bit = d & d.wrapping_neg();
            return x & bit != 0;
        }
    }
    true
}

/// A CCD: for each clade, its partitions `(child, child, log CCP)`.
struct Ccd {
    partitions: Vec<Vec<(u32, u32, f64)>>,
}

impl Ccd {
    /// Larget's CCD1: observed splits, CCP = split count / clade count.
    fn ccd1(s: &Sample) -> Ccd {
        let mut partitions = vec![Vec::new(); s.clades.len()];
        for (&(p, a, b), &count) in &s.partitions {
            let lp = ln(count as f64) - ln(s.counts[p as usize] as f64);
            partitions[p as usize].push((a, b, lp));
        }
        Ccd { partitions }
    }

    /// CCD0: every split of a sampled clade into two sampled clades, with
    /// probabilities from products of clade frequencies (BEAST CCD package).
    fn ccd0(s: &Sample) -> Ccd {
        let m = s.clades.len();
        // Buckets of clades by size, each sorted by lowest taxon.
        let first_bit = |b: &Bits| {
            b.iter()
                .enumerate()
                .find(|(_, w)| **w != 0)
                .map_or(0, |(i, w)| i * 64 + w.trailing_zeros() as usize)
        };
        let last_bit = |b: &Bits| {
            b.iter()
                .enumerate()
                .rev()
                .find(|(_, w)| **w != 0)
                .map_or(0, |(i, w)| i * 64 + 63 - w.leading_zeros() as usize)
        };
        let max_size = s.sizes.iter().copied().max().unwrap_or(0) as usize;
        let mut buckets: Vec<Vec<(usize, u32)>> = vec![Vec::new(); max_size + 1];
        for c in 0..m {
            buckets[s.sizes[c] as usize].push((first_bit(&s.clades[c]), c as u32));
        }
        for b in &mut buckets {
            b.sort_unstable();
        }
        let raw: Vec<Vec<(u32, u32)>> = (0..m)
            .into_par_iter()
            .map(|c| {
                let size = s.sizes[c] as usize;
                if size < 2 {
                    return Vec::new();
                }
                let parent = &s.clades[c];
                let (lo, hi) = (first_bit(parent), last_bit(parent));
                let mut found = Vec::new();
                let mut rest = vec![0u64; parent.len()];
                for (j, bucket) in buckets.iter().enumerate().take(size / 2 + 1).skip(1) {
                    let start = bucket.partition_point(|&(f, _)| f < lo);
                    for &(f, a) in &bucket[start..] {
                        if f > hi {
                            break;
                        }
                        let child = &s.clades[a as usize];
                        if child.iter().zip(parent.iter()).any(|(x, y)| x & !y != 0) {
                            continue;
                        }
                        for k in 0..rest.len() {
                            rest[k] = parent[k] & !child[k];
                        }
                        if let Some(&b) = s.interner.get(&rest[..]) {
                            // Equal halves would be found twice.
                            if j * 2 == size && b < a {
                                continue;
                            }
                            found.push((a, b));
                        }
                    }
                }
                found
            })
            .collect();

        // S(C) = f(C) · Σ_{(A,B)} S(A)·S(B), processed from small to large clades.
        let total = s.trees as f64;
        let mut by_size: Vec<u32> = (0..m as u32).collect();
        by_size.sort_by_key(|&c| s.sizes[c as usize]);
        let linear = Self::ccd0_probabilities(s, &raw, &by_size, total, false);
        let partitions = match linear {
            Some(p) => p,
            None => Self::ccd0_probabilities(s, &raw, &by_size, total, true)
                .expect("log space cannot underflow"),
        };
        Ccd { partitions }
    }

    /// CCPs for CCD0, as `setPartitionProbabilities` (linear) or
    /// `setPartitionLogProbabilities` (log space, used after an underflow).
    fn ccd0_probabilities(
        s: &Sample,
        raw: &[Vec<(u32, u32)>],
        by_size: &[u32],
        total: f64,
        log_space: bool,
    ) -> Option<Vec<Vec<(u32, u32, f64)>>> {
        let m = s.clades.len();
        // S in linear space, or log S.
        let mut sum = vec![if log_space { 0.0 } else { 1.0 }; m];
        let mut out = vec![Vec::new(); m];
        for &c in by_size {
            let c = c as usize;
            let parts = &raw[c];
            if parts.is_empty() {
                continue; // a tip
            }
            let f = s.counts[c] as f64 / total;
            if parts.len() == 1 && s.sizes[c] == 2 {
                // A cherry has one split, with probability 1.
                let (a, b) = parts[0];
                out[c] = vec![(a, b, 0.0)];
                sum[c] = if log_space { ln(f) } else { f };
                continue;
            }
            if log_space {
                let lp: Vec<f64> = parts
                    .iter()
                    .map(|&(a, b)| sum[a as usize] + sum[b as usize])
                    .collect();
                let max = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lsum = max + lp.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
                out[c] = parts
                    .iter()
                    .zip(&lp)
                    .map(|(&(a, b), &x)| (a, b, x - lsum))
                    .collect();
                sum[c] = lsum.min(0.0) + ln(f);
            } else {
                let sp: Vec<f64> = parts
                    .iter()
                    .map(|&(a, b)| sum[a as usize] * sum[b as usize])
                    .collect();
                let total_sp: f64 = sp.iter().sum();
                if total_sp == 0.0 {
                    return None; // underflow: redo in log space
                }
                out[c] = parts
                    .iter()
                    .zip(&sp)
                    .map(|(&(a, b), &x)| (a, b, ln(x / total_sp)))
                    .collect();
                sum[c] = total_sp * f;
            }
        }
        Some(out)
    }

    /// The tree maximising the product of CCPs, with the CCD package's
    /// tie-breaking (more balanced split, then lexicographically first
    /// smaller child).
    fn map_tree(&self, s: &Sample, root: u32, note: String) -> Topology {
        let m = s.clades.len();
        let mut by_size: Vec<u32> = (0..m as u32).collect();
        by_size.sort_by_key(|&c| s.sizes[c as usize]);
        let mut best_log = vec![0.0f64; m];
        let mut best: Vec<Option<(u32, u32, f64)>> = vec![None; m];
        let smaller = |a: u32, b: u32| {
            let (sa, sb) = (s.sizes[a as usize], s.sizes[b as usize]);
            if sa < sb || (sa == sb && lex_first(&s.clades[a as usize], &s.clades[b as usize])) {
                a
            } else {
                b
            }
        };
        for &c in &by_size {
            let c = c as usize;
            for &(a, b, lccp) in &self.partitions[c] {
                let v = lccp + best_log[a as usize] + best_log[b as usize];
                let take = match best[c] {
                    None => true,
                    Some((ba, bb, _)) => {
                        if v > best_log[c] {
                            true
                        } else if v == best_log[c] {
                            let (sm_best, sm_cur) = (smaller(ba, bb), smaller(a, b));
                            let (zb, zc) = (s.sizes[sm_best as usize], s.sizes[sm_cur as usize]);
                            zb < zc
                                || (zb == zc
                                    && !lex_first(
                                        &s.clades[sm_best as usize],
                                        &s.clades[sm_cur as usize],
                                    ))
                        } else {
                            false
                        }
                    }
                };
                if take {
                    best_log[c] = v;
                    best[c] = Some((a, b, lccp));
                }
            }
        }
        let mut children = HashMap::new();
        let mut log_ccp = HashMap::new();
        let mut stack = vec![root];
        while let Some(c) = stack.pop() {
            if let Some((a, b, lccp)) = best[c as usize] {
                children.insert(c, vec![a, b]);
                log_ccp.insert(c, lccp);
                stack.push(a);
                stack.push(b);
            }
        }
        Topology {
            root,
            children,
            log_ccp,
            note: format!(
                "{note}; log probability of the tree {:.4}",
                best_log[root as usize]
            ),
        }
    }
}

/// Common-ancestor heights of the target clades, and the heights or branch
/// lengths of the target tree's own clades for "keep".
struct Pass2<'a> {
    targets: &'a [Bits],
    rooting: Rooting,
    words: usize,
    file: usize,
    skip: usize,
    keep_tree: Option<(usize, usize)>,
    ca: Vec<Vec<f64>>,
    kept: Option<Vec<f64>>,
}

impl TreeConsumer for Pass2<'_> {
    type Parsed = Option<(Vec<f64>, Option<Vec<f64>>)>;

    fn parse(
        &self,
        taxa: &TaxonIndex,
        index: usize,
        _state: u64,
        newick: &str,
    ) -> Result<Self::Parsed, TreeError> {
        if index < self.skip {
            return Ok(None);
        }
        let p = prepare(taxa, index, newick, self.rooting, self.words)?;
        let w = self.words;
        let mut tip_of = vec![0usize; taxa.taxa.len()];
        for (v, taxon) in p.t.taxon.iter().enumerate() {
            if let Some(i) = *taxon {
                tip_of[i] = v;
            }
        }
        let contains = |v: usize, target: &Bits| {
            p.bits[v * w..(v + 1) * w]
                .iter()
                .zip(target.iter())
                .all(|(x, y)| y & !x == 0)
        };
        // MRCA: walk up from one of the clade's taxa until the clade is covered.
        let ca: Vec<f64> = self
            .targets
            .iter()
            .map(|target| {
                let first = target
                    .iter()
                    .enumerate()
                    .find(|(_, x)| **x != 0)
                    .map_or(0, |(i, x)| i * 64 + x.trailing_zeros() as usize);
                let mut v = tip_of[first];
                while !contains(v, target) && p.t.parent[v] != NONE {
                    v = p.t.parent[v];
                }
                p.value[v]
            })
            .collect();
        let kept = (self.keep_tree == Some((self.file, index))).then(|| {
            self.targets
                .iter()
                .map(|target| {
                    p.order
                        .iter()
                        .find(|&&v| p.bits[v * w..(v + 1) * w] == target[..])
                        .map_or(f64::NAN, |&v| p.value[v])
                })
                .collect()
        });
        Ok(Some((ca, kept)))
    }

    fn add(&mut self, parsed: Self::Parsed) -> Result<(), TreeError> {
        if let Some((ca, kept)) = parsed {
            for (acc, v) in self.ca.iter_mut().zip(ca) {
                acc.push(v);
            }
            if kept.is_some() {
                self.kept = kept;
            }
        }
        Ok(())
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Median with the middle two averaged (BEAST's `DiscreteStatistics.median`).
fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Shortest interval holding `round(p · n)` values (as BEAST does).
fn hpd(x: &[f64], p: f64) -> (f64, f64) {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    crate::stats::hpd_sorted(&v, p)
}

fn spread(prefix: &str, x: &[f64], p: f64, out: &mut Vec<(String, Value)>) {
    let (min, max) = x
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    if min < max {
        let (lo, hi) = hpd(x, p);
        let pct = (p * 100.0).round() as u32;
        out.push((format!("{prefix}_median"), Value::Num(median(x))));
        out.push((format!("{prefix}_{pct}%_HPD"), Value::Range(lo, hi)));
        out.push((format!("{prefix}_range"), Value::Range(min, max)));
    }
}

/// Number of trees in a tree file (a fast pass that does not parse trees).
pub fn count_trees(path: &Path) -> Result<usize, TreeError> {
    struct Count(usize);
    impl TreeConsumer for Count {
        type Parsed = ();
        fn parse(&self, _: &TaxonIndex, _: usize, _: u64, _: &str) -> Result<(), TreeError> {
            Ok(())
        }
        fn add(&mut self, _: ()) -> Result<(), TreeError> {
            self.0 += 1;
            Ok(())
        }
    }
    let file = std::fs::File::open(path).map_err(|source| TreeError::Io {
        path: path.to_owned(),
        source,
    })?;
    let (_, c) = stream_trees(file, 0, &ReadOptions::default(), |_| Count(0))?;
    Ok(c.0)
}

fn open(path: &Path) -> Result<(std::fs::File, u64), TreeError> {
    let f = std::fs::File::open(path).map_err(|source| TreeError::Io {
        path: path.to_owned(),
        source,
    })?;
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    Ok((f, len))
}

/// Stage of a summary-tree computation, for progress reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// First pass over the files: counting clades and their heights.
    Clades,
    /// Choosing the topology (building the CCD for CCD0/CCD1).
    Topology,
    /// Second pass: common-ancestor heights, or the kept tree's heights.
    Heights,
}

/// Progress callback: `(stage, fraction of the whole job done)`. Return
/// `false` to cancel; the computation then stops with `TreeError::Cancelled`.
pub type SummaryProgress<'a> = &'a (dyn Fn(Stage, f64) -> bool + Sync);

/// Summarise the trees of one or more files (runs), skipping `skips[i]`
/// trees of file `i` (burn-in).
pub fn summarize(
    paths: &[&Path],
    skips: &[usize],
    opts: &Options,
) -> Result<SummaryTree, TreeError> {
    summarize_with(paths, skips, opts, None)
}

/// [`summarize`] with progress reports and cancelling.
pub fn summarize_with(
    paths: &[&Path],
    skips: &[usize],
    opts: &Options,
    progress: Option<SummaryProgress>,
) -> Result<SummaryTree, TreeError> {
    // Work is measured in bytes read: one pass over the files, or two when
    // heights need a second pass (unrooted samples then skip it).
    let sizes: Vec<u64> = paths
        .iter()
        .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
        .collect();
    let passes = if matches!(
        opts.heights,
        HeightMethod::CommonAncestor | HeightMethod::Keep
    ) {
        2
    } else {
        1
    };
    let work = (sizes.iter().sum::<u64>() * passes).max(1) as f64;
    let report = |stage: Stage, done: u64| progress.is_none_or(|p| p(stage, done as f64 / work));

    let mut taxa: Option<Vec<String>> = None;
    let mut sample = Sample::default();
    let mut offset = 0u64;
    for (file, (path, &skip)) in paths.iter().zip(skips).enumerate() {
        let (f, len) = open(path)?;
        let file_progress = |read: u64, _: u64| report(Stage::Clades, offset + read);
        let read = ReadOptions {
            thin: opts.thin,
            progress: progress.map(|_| &file_progress as crate::trees::Progress<'_>),
        };
        let words_hint = sample.words;
        let (ti, pass) = stream_trees(f, len, &read, |ti| {
            let mut s = std::mem::take(&mut sample);
            if words_hint == 0 {
                s.words = ti.taxa.len().div_ceil(64);
            }
            Pass1 {
                sample: s,
                rooting: opts.rooting,
                file,
                skip,
            }
        })?;
        match &taxa {
            None => taxa = Some(ti.taxa),
            Some(t) if *t != ti.taxa => {
                return Err(TreeError::Newick {
                    index: 0,
                    message: format!(
                        "{} has different taxa from {}",
                        path.display(),
                        paths[0].display()
                    ),
                });
            }
            _ => {}
        }
        sample = pass.sample;
        offset += sizes[file];
    }
    let taxa = taxa.ok_or(TreeError::NoTrees)?;
    if sample.trees == 0 {
        return Err(TreeError::NoTrees);
    }
    let n = taxa.len();
    let rooted = sample.rooted.unwrap_or(true);
    let mut root_bits = vec![0u64; sample.words];
    for i in 0..n {
        root_bits[i / 64] |= 1 << (i % 64);
    }
    let root = *sample.interner.get(&root_bits[..]).expect("root clade");

    if !report(Stage::Topology, offset) {
        return Err(TreeError::Cancelled);
    }
    let mut notes = Vec::new();
    let topology = match opts.topology {
        TopologyMethod::Mcc => mcc(&sample, n),
        TopologyMethod::Map => map_topology(&sample, n),
        TopologyMethod::Ccd0 | TopologyMethod::Ccd1 => {
            if sample.polytomies {
                return Err(TreeError::Newick {
                    index: 0,
                    message:
                        "CCD point estimates need fully resolved (binary) trees; use MCC or MAP"
                            .into(),
                });
            }
            let (ccd, name) = if opts.topology == TopologyMethod::Ccd0 {
                (Ccd::ccd0(&sample), "CCD0")
            } else {
                (Ccd::ccd1(&sample), "CCD1")
            };
            ccd.map_tree(&sample, root, format!("{name} MAP tree"))
        }
    };
    notes.push(topology.note.clone());
    if !report(Stage::Topology, offset) {
        return Err(TreeError::Cancelled);
    }

    // Summary-tree nodes, in pre-order, with the clade of each.
    let mut clade_of: Vec<u32> = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    let mut stack = vec![(topology.root, NONE)];
    while let Some((c, parent)) = stack.pop() {
        let id = nodes.len();
        let bits = &sample.clades[c as usize];
        let taxon = (sample.sizes[c as usize] == 1).then(|| {
            bits.iter()
                .enumerate()
                .find(|(_, w)| **w != 0)
                .map_or(0, |(i, w)| i * 64 + w.trailing_zeros() as usize)
        });
        nodes.push(Node {
            children: Vec::new(),
            taxon,
            value: 0.0,
            annotations: Vec::new(),
        });
        clade_of.push(c);
        if parent != NONE {
            nodes[parent].children.push(id);
        }
        if let Some(kids) = topology.children.get(&c) {
            // Larger child first, so trees read top-down like TreeAnnotator's.
            let mut kids = kids.clone();
            kids.sort_by_key(|&k| (sample.sizes[k as usize], k));
            for &k in &kids {
                stack.push((k, id));
            }
        }
    }

    let method = if rooted {
        opts.heights
    } else if opts.heights == HeightMethod::CommonAncestor {
        HeightMethod::Mean // common ancestors need heights; use mean branch lengths
    } else {
        opts.heights
    };
    let sampled_target = matches!(opts.topology, TopologyMethod::Mcc | TopologyMethod::Map);
    if method == HeightMethod::Keep && !sampled_target {
        return Err(TreeError::Newick {
            index: 0,
            message: "\"keep\" heights need a sampled target tree (MCC or MAP)".into(),
        });
    }
    let targets: Vec<Bits> = clade_of
        .iter()
        .map(|&c| sample.clades[c as usize].clone())
        .collect();
    let (ca, kept) = if method == HeightMethod::CommonAncestor || method == HeightMethod::Keep {
        let keep_tree = if method == HeightMethod::Keep {
            let key: Vec<u32> = {
                let mut k: Vec<u32> = topology.children.keys().copied().collect();
                k.sort_unstable();
                k
            };
            sample.topologies.get(&key[..]).map(|&(_, first)| first)
        } else {
            None
        };
        let mut ca = vec![Vec::with_capacity(sample.trees); targets.len()];
        let mut kept = None;
        for (file, (path, &skip)) in paths.iter().zip(skips).enumerate() {
            let (f, len) = open(path)?;
            let file_progress = |read: u64, _: u64| report(Stage::Heights, offset + read);
            let read = ReadOptions {
                thin: opts.thin,
                progress: progress.map(|_| &file_progress as crate::trees::Progress<'_>),
            };
            let words = sample.words;
            let (_, pass) = stream_trees(f, len, &read, |_| Pass2 {
                targets: &targets,
                rooting: opts.rooting,
                words,
                file,
                skip,
                keep_tree,
                ca: std::mem::take(&mut ca),
                kept: None,
            })?;
            ca = pass.ca;
            if pass.kept.is_some() {
                kept = pass.kept;
            }
            offset += sizes[file];
        }
        (ca, kept)
    } else {
        (Vec::new(), None)
    };

    // Subtree probabilities under the CCD (as the CCD package annotates them):
    // the product of the chosen splits' CCPs below each node. Nodes are in
    // pre-order, so children come after their parent.
    let mut log_p_subtree = vec![0.0f64; nodes.len()];
    if !topology.log_ccp.is_empty() {
        for v in (0..nodes.len()).rev() {
            let own = topology.log_ccp.get(&clade_of[v]).copied().unwrap_or(0.0);
            log_p_subtree[v] = own
                + nodes[v]
                    .children
                    .iter()
                    .map(|&c| log_p_subtree[c])
                    .sum::<f64>();
        }
    }

    let total = sample.trees as f64;
    let what = if rooted { "height" } else { "length" };
    for (i, node) in nodes.iter_mut().enumerate() {
        let c = clade_of[i] as usize;
        let values = &sample.values[c];
        let mut ann = Vec::new();
        if node.taxon.is_none() {
            ann.push((
                "posterior".to_string(),
                Value::Num(sample.counts[c] as f64 / total),
            ));
        }
        ann.push((what.to_string(), Value::Num(mean(values))));
        spread(what, values, opts.hpd, &mut ann);
        node.value = match method {
            HeightMethod::Mean => mean(values),
            HeightMethod::Median => median(values),
            HeightMethod::CommonAncestor => {
                let x = &ca[i];
                let (min, max) = x
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                        (a.min(v), b.max(v))
                    });
                if (max - min).abs() > 1e-10 {
                    ann.push(("CAheight_mean".into(), Value::Num(mean(x))));
                    spread("CAheight", x, opts.hpd, &mut ann);
                }
                mean(x)
            }
            HeightMethod::Keep => kept.as_ref().map_or(f64::NAN, |k| k[i]),
        };
        if rooted {
            let lengths = &sample.lengths[c];
            ann.push(("length".into(), Value::Num(mean(lengths))));
            spread("length", lengths, opts.hpd, &mut ann);
        }
        if !topology.log_ccp.is_empty() {
            let lp = log_p_subtree[i];
            ann.push(("pSubtree".into(), Value::Num(lp.exp())));
            ann.push(("logPSubtree".into(), Value::Num(lp)));
        }
        node.annotations = ann;
    }

    let mut negative = 0;
    if rooted {
        for v in 0..nodes.len() {
            for &c in &nodes[v].children {
                if nodes[c].value > nodes[v].value {
                    negative += 1;
                }
            }
        }
    }
    notes.push(format!(
        "{} trees summarised; {}",
        sample.trees,
        match method {
            HeightMethod::CommonAncestor => "common-ancestor heights",
            HeightMethod::Mean if rooted => "mean clade heights",
            HeightMethod::Median if rooted => "median clade heights",
            HeightMethod::Mean => "mean branch lengths (unrooted trees, rooted on the first taxon)",
            HeightMethod::Median =>
                "median branch lengths (unrooted trees, rooted on the first taxon)",
            HeightMethod::Keep => "heights of the chosen sampled tree",
        }
    ));
    if negative > 0 {
        notes.push(format!("{negative} branches have negative length (a child older than its parent), as can happen with mean or median heights"));
    }

    let mut tree = SummaryTree {
        taxa,
        nodes,
        root: 0,
        rooted,
        trees_used: sample.trees,
        notes,
    };
    if !rooted {
        unroot(&mut tree);
    }
    Ok(tree)
}

/// Undo the rooting on the first taxon: the root's non-tip child takes the
/// tip as a child, giving a basal multifurcation.
fn unroot(t: &mut SummaryTree) {
    let r = t.root;
    let kids = t.nodes[r].children.clone();
    let (Some(&tip), Some(&rest)) = (
        kids.iter().find(|&&k| t.nodes[k].taxon.is_some()),
        kids.iter().find(|&&k| t.nodes[k].taxon.is_none()),
    ) else {
        return;
    };
    t.nodes[rest].children.insert(0, tip);
    t.nodes[rest].annotations.retain(|(k, _)| k == "posterior");
    t.root = rest;
    // Drop the old root: renumber the nodes reachable from the new root.
    let mut map = vec![NONE; t.nodes.len()];
    let mut order = Vec::new();
    let mut stack = vec![t.root];
    while let Some(v) = stack.pop() {
        map[v] = order.len();
        order.push(v);
        stack.extend(t.nodes[v].children.iter().rev());
    }
    let old = std::mem::take(&mut t.nodes);
    t.nodes = order
        .iter()
        .map(|&v| {
            let mut n = old[v].clone();
            n.children = n.children.iter().map(|&c| map[c]).collect();
            n
        })
        .collect();
    t.root = 0;
}

fn quote(name: &str) -> String {
    if name
        .chars()
        .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
    {
        name.to_string()
    } else {
        format!("'{}'", name.replace('\'', "''"))
    }
}

fn fmt_value(v: &Value) -> String {
    match v {
        Value::Num(x) => format!("{x}"),
        Value::Range(a, b) => format!("{{{a},{b}}}"),
    }
}

impl SummaryTree {
    /// Newick text with BEAST-style `[&…]` annotations; tips are written as
    /// 1-based taxon numbers (for use with a translate block) or names.
    pub fn newick(&self, numbers: bool) -> String {
        let mut s = String::new();
        self.write_node(self.root, None, numbers, &mut s);
        s.push(';');
        s
    }

    fn write_node(&self, v: usize, parent: Option<usize>, numbers: bool, s: &mut String) {
        use std::fmt::Write as _;
        let node = &self.nodes[v];
        if node.children.is_empty() {
            let t = node.taxon.unwrap_or(0);
            if numbers {
                let _ = write!(s, "{}", t + 1);
            } else {
                s.push_str(&quote(&self.taxa[t]));
            }
        } else {
            s.push('(');
            for (i, &c) in node.children.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                self.write_node(c, Some(v), numbers, s);
            }
            s.push(')');
        }
        if !node.annotations.is_empty() {
            s.push_str("[&");
            let parts: Vec<String> = node
                .annotations
                .iter()
                .map(|(k, v)| format!("{k}={}", fmt_value(v)))
                .collect();
            s.push_str(&parts.join(","));
            s.push(']');
        }
        if let Some(p) = parent {
            let len = if self.rooted {
                self.nodes[p].value - node.value
            } else {
                node.value
            };
            let _ = write!(s, ":{len}");
        }
    }

    /// The tree as a NEXUS file, in the layout TreeAnnotator writes.
    pub fn write_nexus(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        writeln!(out, "#NEXUS")?;
        writeln!(out)?;
        writeln!(out, "Begin taxa;")?;
        writeln!(out, "\tDimensions ntax={};", self.taxa.len())?;
        writeln!(out, "\t\tTaxlabels")?;
        for t in &self.taxa {
            writeln!(out, "\t\t\t{}", quote(t))?;
        }
        writeln!(out, "\t\t\t;")?;
        writeln!(out, "End;")?;
        writeln!(out, "Begin trees;")?;
        writeln!(out, "\tTranslate")?;
        for (i, t) in self.taxa.iter().enumerate() {
            let sep = if i + 1 < self.taxa.len() { "," } else { "" };
            writeln!(out, "\t\t{} {}{sep}", i + 1, quote(t))?;
        }
        writeln!(out, ";")?;
        writeln!(
            out,
            "tree TREE1 = [&{}] {}",
            if self.rooted { "R" } else { "U" },
            self.newick(true)
        )?;
        writeln!(out, "End;")?;
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempFile(std::path::PathBuf);
    impl TempFile {
        fn new(name: &str, text: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "lumberjack_core_sumtree_{}_{name}",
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

    fn opts(topology: TopologyMethod, heights: HeightMethod) -> Options {
        Options {
            topology,
            heights,
            burnin: 0.0,
            ..Options::default()
        }
    }

    fn clades_of(t: &SummaryTree) -> Vec<Vec<String>> {
        fn tips(t: &SummaryTree, v: usize, out: &mut Vec<String>) {
            if let Some(i) = t.nodes[v].taxon {
                out.push(t.taxa[i].clone());
            }
            for &c in &t.nodes[v].children {
                tips(t, c, out);
            }
        }
        let mut all = Vec::new();
        for v in 0..t.nodes.len() {
            if t.nodes[v].taxon.is_none() {
                let mut x = Vec::new();
                tips(t, v, &mut x);
                x.sort();
                all.push(x);
            }
        }
        all.sort();
        all
    }

    #[test]
    fn mcc_and_map_pick_the_expected_sampled_trees() {
        // ((A,B),(C,D)) ×3, ((A,C),(B,D)) ×2.
        let mut text = String::new();
        for _ in 0..3 {
            text.push_str("((A:1,B:1):1,(C:1.5,D:1.5):0.5);\n");
        }
        for _ in 0..2 {
            text.push_str("((A:1,C:1):1,(B:1,D:1):1);\n");
        }
        let f = TempFile::new("a.trees", &text);
        for method in [
            TopologyMethod::Mcc,
            TopologyMethod::Map,
            TopologyMethod::Ccd0,
            TopologyMethod::Ccd1,
        ] {
            let t = summarize(&[&f.0], &[0], &opts(method, HeightMethod::Mean)).unwrap();
            assert_eq!(
                clades_of(&t),
                vec![vec!["A", "B"], vec!["A", "B", "C", "D"], vec!["C", "D"]],
                "{method:?}"
            );
            // Root height 2 in every tree; clade AB height 1, CD 1.5.
            let root = &t.nodes[t.root];
            assert!((root.value - 2.0).abs() < 1e-12);
            assert!(
                root.annotations
                    .contains(&("posterior".into(), Value::Num(1.0)))
            );
        }
    }

    #[test]
    fn ccd0_can_assemble_an_unsampled_tree() {
        // AB and CD are each in half the trees but never together. The
        // product of clade frequencies is 0.5 · 0.5 = 0.25 for the unsampled
        // ((A,B),(C,D)), against at most 0.5 · 0.3 = 0.15 for any sampled
        // tree, so CCD0 assembles it while MCC cannot.
        let mut text = String::new();
        for (tree, k) in [
            ("(((A:1,B:1):1,C:2):1,D:3);", 3),
            ("(((A:1,B:1):1,D:2):1,C:3);", 2),
            ("(((C:1,D:1):1,A:2):1,B:3);", 3),
            ("(((C:1,D:1):1,B:2):1,A:3);", 2),
        ] {
            for _ in 0..k {
                text.push_str(tree);
                text.push('\n');
            }
        }
        let f = TempFile::new("b.trees", &text);
        let ccd0 = summarize(
            &[&f.0],
            &[0],
            &opts(TopologyMethod::Ccd0, HeightMethod::Mean),
        )
        .unwrap();
        assert_eq!(
            clades_of(&ccd0),
            vec![vec!["A", "B"], vec!["A", "B", "C", "D"], vec!["C", "D"]]
        );
        let mcc = summarize(
            &[&f.0],
            &[0],
            &opts(TopologyMethod::Mcc, HeightMethod::Mean),
        )
        .unwrap();
        assert_ne!(clades_of(&mcc), clades_of(&ccd0));

        // Root splits weigh S(AB)·S(CD) = 0.25 against 0.15 + 0.1 + 0.15 + 0.1
        // for the four (3,1) splits, so CCP(AB|CD) = 0.25 / 0.75 and, with
        // cherries certain, the whole tree has probability 1/3.
        let ann = |v: usize, key: &str| {
            ccd0.nodes[v]
                .annotations
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        };
        let Some(Value::Num(lp)) = ann(ccd0.root, "logPSubtree") else {
            panic!("no logPSubtree")
        };
        assert!((lp - (1.0f64 / 3.0).ln()).abs() < 1e-12, "{lp}");
        let tip = (0..ccd0.nodes.len())
            .find(|&v| ccd0.nodes[v].taxon.is_some())
            .unwrap();
        assert_eq!(ann(tip, "pSubtree"), Some(Value::Num(1.0)));
        assert!(
            mcc.nodes
                .iter()
                .all(|n| n.annotations.iter().all(|(k, _)| k != "pSubtree")),
            "only CCD trees"
        );
    }

    #[test]
    fn branch_lengths_are_summarised_from_the_heights() {
        // AB: length 1 in all three trees; CD: lengths 0.5, 0.5, 1.
        let text = "((A:1,B:1):1,(C:1.5,D:1.5):0.5);\n".repeat(2) + "((A:1,B:1):1,(C:1,D:1):1);\n";
        let f = TempFile::new("e.trees", &text);
        let t = summarize(
            &[&f.0],
            &[0],
            &opts(TopologyMethod::Mcc, HeightMethod::Mean),
        )
        .unwrap();
        let length = |n: &Node| {
            n.annotations
                .iter()
                .find(|(k, _)| k == "length")
                .map(|(_, v)| v.clone())
        };
        let mut lengths: Vec<f64> = t
            .nodes
            .iter()
            .filter(|n| n.taxon.is_none() && n.children.iter().all(|&c| t.nodes[c].taxon.is_some()))
            .map(|n| match length(n) {
                Some(Value::Num(x)) => x,
                other => panic!("{other:?}"),
            })
            .collect();
        lengths.sort_by(f64::total_cmp);
        assert!((lengths[0] - 2.0 / 3.0).abs() < 1e-12, "{lengths:?}");
        assert!((lengths[1] - 1.0).abs() < 1e-12, "{lengths:?}");
        assert_eq!(length(&t.nodes[t.root]), Some(Value::Num(0.0)));
    }

    #[test]
    fn common_ancestor_heights_use_every_tree() {
        // In tree 2, A and B are not a clade; their MRCA is the root (height 3).
        let text = "((A:1,B:1):2,C:3);\n((A:3,C:3):0,B:3);\n";
        let f = TempFile::new("c.trees", text);
        let t = summarize(
            &[&f.0],
            &[0],
            &opts(TopologyMethod::Mcc, HeightMethod::CommonAncestor),
        )
        .unwrap();
        let ab = t
            .nodes
            .iter()
            .find(|n| {
                n.taxon.is_none()
                    && n.annotations
                        .contains(&("posterior".into(), Value::Num(0.5)))
            })
            .unwrap();
        assert!(
            (ab.value - 2.0).abs() < 1e-12,
            "CA height of AB = mean(1, 3) = 2, got {}",
            ab.value
        );
    }

    #[test]
    fn unrooted_trees_are_rooted_on_the_first_taxon_and_written_unrooted() {
        let text = "(B:0.1,(C:0.2,D:0.3):0.4,A:0.5);\n(A:0.5,B:0.1,(C:0.2,D:0.3):0.6);\n";
        let f = TempFile::new("d.trees", text);
        let t = summarize(
            &[&f.0],
            &[0],
            &opts(TopologyMethod::Mcc, HeightMethod::Mean),
        )
        .unwrap();
        assert!(!t.rooted);
        let nw = t.newick(false);
        assert!(nw.starts_with("(A[&length=0.5]:0.5,"), "{nw}");
        assert!(
            nw.contains("(D[&length=0.3]:0.3,C[&length=0.2]:0.2)")
                || nw.contains("(C[&length=0.2]:0.2,D[&length=0.3]:0.3)"),
            "{nw}"
        );
        let cd = t
            .nodes
            .iter()
            .find(|n| n.children.len() == 2 && n.taxon.is_none())
            .unwrap();
        assert!((cd.value - 0.5).abs() < 1e-12, "mean of 0.4 and 0.6");
    }

    #[test]
    fn progress_covers_both_passes_and_cancel_stops() {
        let text = "((A:1,B:1):1,(C:1.5,D:1.5):0.5);\n".repeat(200);
        let f = TempFile::new("f.trees", &text);
        let seen = std::sync::Mutex::new(Vec::new());
        let record = |stage: Stage, fraction: f64| {
            seen.lock().unwrap().push((stage, fraction));
            true
        };
        let o = opts(TopologyMethod::Ccd0, HeightMethod::CommonAncestor);
        summarize_with(&[&f.0], &[0], &o, Some(&record)).unwrap();
        let seen = seen.into_inner().unwrap();
        for stage in [Stage::Clades, Stage::Topology, Stage::Heights] {
            assert!(seen.iter().any(|&(s, _)| s == stage), "{stage:?}: {seen:?}");
        }
        assert!(seen.windows(2).all(|w| w[0].1 <= w[1].1), "{seen:?}");
        let last = seen.last().unwrap().1;
        assert!((last - 1.0).abs() < 1e-12, "{last}");

        let stop = |_: Stage, _: f64| false;
        assert!(matches!(
            summarize_with(&[&f.0], &[0], &o, Some(&stop)),
            Err(TreeError::Cancelled)
        ));
    }
}

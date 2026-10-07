//! The "Summary tree" dialog: a CCD0, CCD1, MCC or MAP point estimate of the
//! loaded tree files, previewed and saved as an annotated NEXUS tree.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use egui::{Color32, RichText, Stroke, pos2, vec2};
use lumberjack_core::sumtree::{
    self, HeightMethod, Options, Rooting, Stage, SummaryTree, TopologyMethod, Value,
};
use lumberjack_core::trees::TreeError;

use crate::progress::{TaskProgress, fmt_duration, progress_row};

/// A tree file offered for summarising.
#[derive(Clone)]
pub struct Input {
    pub name: String,
    pub path: PathBuf,
    pub trees: usize,
}

/// Everything needed to summarise on a background thread.
pub struct Job {
    paths: Vec<PathBuf>,
    skips: Vec<usize>,
    opts: Options,
    progress: Arc<TaskProgress>,
}

impl Job {
    /// Summarise the trees; `Err(None)` when cancelled.
    pub fn run(&self) -> Result<SummaryTree, Option<String>> {
        let paths: Vec<&std::path::Path> = self.paths.iter().map(PathBuf::as_path).collect();
        let report = |stage: Stage, fraction: f64| {
            let s = match stage {
                Stage::Clades => 0,
                Stage::Topology => 1,
                Stage::Heights => 2,
            };
            self.progress.report(s, fraction)
        };
        match sumtree::summarize_with(&paths, &self.skips, &self.opts, Some(&report)) {
            Ok(t) => Ok(t),
            Err(TreeError::Cancelled) => Err(None),
            Err(e) => Err(Some(e.to_string())),
        }
    }
}

/// Label of a progress stage (as numbered in [`Job::run`]).
fn stage_label(stage: u8, opts: &Options) -> &'static str {
    match stage {
        0 => "Counting clades",
        1 if matches!(opts.topology, TopologyMethod::Ccd0 | TopologyMethod::Ccd1) => {
            "Building the conditional clade distribution"
        }
        1 => "Choosing the topology",
        _ if opts.heights == HeightMethod::Keep => "Reading the chosen tree's heights",
        _ => "Common-ancestor heights (second pass)",
    }
}

pub struct SummaryDialog {
    pub opts: Options,
    /// Tree files left out by the user.
    excluded: HashSet<PathBuf>,
    result: Option<Result<Arc<SummaryTree>, String>>,
    /// Settings and files the result was computed for.
    result_for: Option<(Options, Vec<PathBuf>)>,
    /// The running computation, with the settings it uses.
    task: Option<(Arc<TaskProgress>, Options)>,
    /// How the last computation ended ("Done in 8.3 s", "Cancelled").
    outcome: Option<String>,
    show_posterior: bool,
    show_hpd: bool,
    save_status: Option<Result<String, String>>,
}

impl Default for SummaryDialog {
    fn default() -> Self {
        SummaryDialog {
            opts: Options::default(),
            excluded: HashSet::new(),
            result: None,
            result_for: None,
            task: None,
            outcome: None,
            show_posterior: true,
            show_hpd: true,
            save_status: None,
        }
    }
}

impl SummaryDialog {
    pub fn busy(&self) -> bool {
        self.task.is_some()
    }

    /// Stop the running computation, if any.
    pub fn cancel(&self) {
        if let Some((p, _)) = &self.task {
            p.cancel();
        }
    }

    /// Start summarising `inputs`. Burn-in is a fraction of each file's
    /// trees, rounded down (TreeAnnotator).
    pub fn start(&mut self, ctx: &egui::Context, inputs: &[Input]) -> Job {
        let progress = Arc::new(TaskProgress::new(ctx));
        self.task = Some((progress.clone(), self.opts));
        self.save_status = None;
        self.outcome = None;
        let paths: Vec<PathBuf> = inputs.iter().map(|i| i.path.clone()).collect();
        self.result_for = Some((self.opts, paths.clone()));
        Job {
            paths,
            skips: inputs
                .iter()
                .map(|i| (self.opts.burnin * i.trees as f64).floor() as usize)
                .collect(),
            opts: self.opts,
            progress,
        }
    }

    /// The background job finished (`Err(None)`: cancelled). A cancelled
    /// run keeps the previous tree.
    pub fn finish(&mut self, result: Result<SummaryTree, Option<String>>) {
        let elapsed = self.task.take().map(|(p, _)| p.elapsed());
        match result {
            Ok(t) => {
                self.result = Some(Ok(Arc::new(t)));
                self.outcome = elapsed.map(|d| format!("Done in {}", fmt_duration(d)));
            }
            Err(None) => self.outcome = Some("Cancelled".into()),
            Err(Some(e)) => {
                self.result = Some(Err(e));
                self.outcome = None;
            }
        }
    }

    /// Draw the dialog. Returns a job to start, if any, and whether the
    /// dialog should stay open.
    /// `loading` is the number of tree files still being read.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        inputs: &[Input],
        loading: usize,
    ) -> (Option<Job>, bool) {
        let mut open = true;
        let mut job = None;
        let screen = ctx.content_rect();
        egui::Window::new("Summary tree")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .min_size([
                880.0f32.min(screen.width() - 20.0),
                420.0f32.min(screen.height() - 60.0),
            ])
            .default_size([
                1000.0f32.min(screen.width() - 40.0),
                660.0f32.min(screen.height() - 60.0),
            ])
            .show(ctx, |ui| {
                if inputs.is_empty() {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if loading > 0 {
                            ui.spinner();
                            ui.label("Waiting for the tree files to finish loading…");
                        } else {
                            ui.label(
                                "Open one or more tree files (.trees, .t, …) to summarise them.",
                            );
                        }
                    });
                    ui.add_space(8.0);
                    return;
                }
                let tree = match &self.result {
                    Some(Ok(t)) => Some(t.clone()),
                    _ => None,
                };
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(390.0);
                        job = self.controls(ui, inputs, tree.as_ref());
                    });
                    ui.separator();
                    ui.vertical(|ui| match (&self.task, &tree) {
                        (Some((progress, opts)), _) => {
                            ui.add_space(ui.available_height() / 3.0);
                            ui.vertical_centered(|ui| {
                                ui.add(egui::Spinner::new().size(36.0));
                                ui.add_space(10.0);
                                ui.label(
                                    RichText::new(stage_label(progress.stage(), opts)).size(15.0),
                                );
                                if tree.is_some() {
                                    ui.label(
                                        RichText::new("Cancel to go back to the previous tree")
                                            .weak(),
                                    );
                                }
                            });
                        }
                        (None, Some(tree)) => {
                            egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| {
                                draw_tree(
                                    ui,
                                    tree,
                                    self.show_posterior,
                                    self.show_hpd && tree.rooted,
                                );
                            });
                        }
                        (None, None) => {
                            ui.add_space(ui.available_height() / 3.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("Choose the settings and press Summarise")
                                        .weak()
                                        .size(15.0),
                                );
                            });
                        }
                    });
                });
            });
        (job, open)
    }

    /// Settings, the Summarise button, notes on the result, and saving.
    fn controls(
        &mut self,
        ui: &mut egui::Ui,
        inputs: &[Input],
        tree: Option<&Arc<SummaryTree>>,
    ) -> Option<Job> {
        let mut job = None;
        ui.add_enabled_ui(!self.busy(), |ui| self.settings(ui, inputs));
        let chosen: Vec<Input> = inputs
            .iter()
            .filter(|i| !self.excluded.contains(&i.path))
            .cloned()
            .collect();
        let current: Vec<PathBuf> = chosen.iter().map(|i| i.path.clone()).collect();

        ui.add_space(8.0);
        if let Some((progress, opts)) = &self.task {
            let label = stage_label(progress.stage(), opts);
            progress_row(ui, progress, label, 260.0);
        } else {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !chosen.is_empty(),
                        egui::Button::new(RichText::new("Summarise").strong())
                            .min_size(vec2(110.0, 26.0)),
                    )
                    .clicked()
                {
                    job = Some(self.start(ui.ctx(), &chosen));
                }
                let stale = self.result.is_some()
                    && self
                        .result_for
                        .as_ref()
                        .is_some_and(|(o, p)| *o != self.opts || *p != current);
                if stale {
                    ui.label(RichText::new("Settings changed since this tree was made").weak());
                } else if let Some(o) = &self.outcome {
                    ui.label(RichText::new(o).weak());
                }
            });
        }
        if let Some(Err(e)) = &self.result {
            ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {e}"));
        }
        if let Some(tree) = tree {
            self.result_view(ui, tree);
        }
        job
    }

    fn settings(&mut self, ui: &mut egui::Ui, inputs: &[Input]) {
        egui::Grid::new("sumtree_grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Tree files");
            ui.vertical(|ui| {
                for i in inputs {
                    let mut on = !self.excluded.contains(&i.path);
                    if ui
                        .checkbox(&mut on, format!("{} ({} trees)", i.name, i.trees))
                        .on_hover_text(i.path.display().to_string())
                        .changed()
                    {
                        if on {
                            self.excluded.remove(&i.path);
                        } else {
                            self.excluded.insert(i.path.clone());
                        }
                    }
                }
            });
            ui.end_row();

            ui.label("Topology");
            ui.vertical(|ui| {
                let t = &mut self.opts.topology;
                ui.radio_value(t, TopologyMethod::Ccd0, "MAP tree of CCD0 (recommended)").on_hover_text(
                    "Conditional clade distribution of Berling et al. (2025): the most probable tree \
                     that can be built from sampled clades, whether or not it was sampled as a whole.",
                );
                ui.radio_value(t, TopologyMethod::Ccd1, "MAP tree of CCD1")
                    .on_hover_text("Larget's (2013) conditional clade distribution, built from sampled clade splits.");
                ui.radio_value(t, TopologyMethod::Mcc, "Maximum clade credibility (MCC)")
                    .on_hover_text("The sampled tree with the highest product of clade frequencies.");
                ui.radio_value(t, TopologyMethod::Map, "Most frequent sampled topology (MAP)")
                    .on_hover_text("As RevBayes's mapTree.");
            });
            ui.end_row();

            ui.label("Node heights");
            ui.vertical(|ui| {
                let sampled = matches!(self.opts.topology, TopologyMethod::Mcc | TopologyMethod::Map);
                if !sampled && self.opts.heights == HeightMethod::Keep {
                    self.opts.heights = HeightMethod::CommonAncestor;
                }
                let h = &mut self.opts.heights;
                ui.radio_value(h, HeightMethod::CommonAncestor, "Common ancestor (TreeAnnotator default)")
                    .on_hover_text(
                        "Mean height of each clade's most recent common ancestor over every tree, \
                         so no node is younger than its children (Heled & Bouckaert 2013).",
                    );
                ui.radio_value(h, HeightMethod::Mean, "Mean clade height");
                ui.radio_value(h, HeightMethod::Median, "Median clade height");
                ui.add_enabled_ui(sampled, |ui| {
                    ui.radio_value(h, HeightMethod::Keep, "Heights of the chosen sampled tree")
                        .on_disabled_hover_text("Only for MCC and MAP, whose tree is one of the samples.");
                });
                ui.label(RichText::new("Unrooted trees get mean or median branch lengths.").weak());
            });
            ui.end_row();

            ui.label("Rooting");
            egui::ComboBox::from_id_salt("sumtree_rooting")
                .selected_text(match self.opts.rooting {
                    Rooting::Auto => "Automatic",
                    Rooting::Rooted => "Rooted",
                    Rooting::Unrooted => "Unrooted",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.opts.rooting, Rooting::Auto, "Automatic")
                        .on_hover_text("Rooted when the trees have a bifurcating root");
                    ui.selectable_value(&mut self.opts.rooting, Rooting::Rooted, "Rooted");
                    ui.selectable_value(&mut self.opts.rooting, Rooting::Unrooted, "Unrooted")
                        .on_hover_text("Rooted on the alphabetically first taxon, as RevBayes does");
                });
            ui.end_row();

            ui.label("Burn-in");
            ui.add(
                egui::DragValue::new(&mut self.opts.burnin)
                    .range(0.0..=0.9)
                    .speed(0.005)
                    .custom_formatter(|v, _| format!("{:.0}% of each file's trees", v * 100.0))
                    .custom_parser(|s| s.split('%').next().and_then(|v| v.trim().parse::<f64>().ok()).map(|v| v / 100.0)),
            );
            ui.end_row();

            ui.label("Thinning");
            ui.add(egui::DragValue::new(&mut self.opts.thin).range(1..=10_000).prefix("every ").suffix(" trees"));
            ui.end_row();
        });
    }

    fn result_view(&mut self, ui: &mut egui::Ui, tree: &Arc<SummaryTree>) {
        ui.add_space(4.0);
        for n in &tree.notes {
            ui.label(RichText::new(n).weak());
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_posterior, "Clade posteriors");
            if tree.rooted {
                ui.checkbox(&mut self.show_hpd, "Height HPD bars");
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .button("Save tree…")
                .on_hover_text(
                    "Annotated NEXUS as TreeAnnotator writes it, for FigTree, IcyTree or ggtree",
                )
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_file_name("summary.tree")
                    .save_file()
            {
                self.save_status = Some(save(tree, &path));
            }
            if ui
                .button("Copy Newick")
                .on_hover_text("Taxon names, branch lengths and annotations")
                .clicked()
            {
                ui.ctx().copy_text(tree.newick(false));
                self.save_status = Some(Ok("Copied to the clipboard".into()));
            }
        });
        match &self.save_status {
            Some(Ok(m)) => {
                ui.label(m);
            }
            Some(Err(e)) => {
                ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {e}"));
            }
            None => {}
        }
    }
}

fn save(tree: &SummaryTree, path: &std::path::Path) -> Result<String, String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    tree.write_nexus(&mut w)
        .and_then(|_| std::io::Write::flush(&mut w))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("Saved to {}", path.display()))
}

fn annotation<'a>(node: &'a sumtree::Node, key: &str) -> Option<&'a Value> {
    node.annotations
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
}

/// HPD interval of the node height, whatever its probability mass.
fn height_hpd(node: &sumtree::Node) -> Option<(f64, f64)> {
    node.annotations.iter().find_map(|(k, v)| match v {
        Value::Range(a, b) if k.starts_with("height_") && k.ends_with("_HPD") => Some((*a, *b)),
        _ => None,
    })
}

/// Tips in depth-first order, one row each; parents midway between their
/// first and last child.
fn place(v: usize, nodes: &[sumtree::Node], y: &mut [f32], next: &mut usize, top: f32, row: f32) {
    let kids = &nodes[v].children;
    if kids.is_empty() {
        y[v] = top + (*next as f32 + 0.5) * row;
        *next += 1;
        return;
    }
    for &c in kids {
        place(c, nodes, y, next, top, row);
    }
    y[v] = (y[kids[0]] + y[kids[kids.len() - 1]]) / 2.0;
}

/// A rectangular tree: x by age (rooted, with a time axis) or by distance
/// from the root (unrooted).
fn draw_tree(ui: &mut egui::Ui, tree: &SummaryTree, show_posterior: bool, show_hpd: bool) {
    let nodes = &tree.nodes;
    let n_tips = nodes
        .iter()
        .filter(|n| n.children.is_empty())
        .count()
        .max(1);
    let row = 16.0;
    let font = egui::FontId::proportional(11.0);
    let label_w = tree
        .taxa
        .iter()
        .map(|t| {
            ui.fonts_mut(|f| {
                f.layout_no_wrap(t.clone(), font.clone(), Color32::WHITE)
                    .size()
                    .x
            })
        })
        .fold(0.0f32, f32::max)
        + 8.0;
    let width = ui.available_width().max(360.0);
    let axis_h = if tree.rooted { 28.0 } else { 0.0 };
    let (rect, _) = ui.allocate_exact_size(
        vec2(width, n_tips as f32 * row + 8.0 + axis_h),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    let line = Stroke::new(1.2, visuals.text_color());
    let weak = visuals.weak_text_color();
    let hpd_color = Color32::from_rgba_unmultiplied(80, 140, 230, 90);

    // Distance from the root of every node.
    let root_h = nodes[tree.root].value;
    let mut depth = vec![0.0f64; nodes.len()];
    let mut stack = vec![tree.root];
    while let Some(v) = stack.pop() {
        for &c in &nodes[v].children {
            depth[c] = if tree.rooted {
                root_h - nodes[c].value
            } else {
                depth[v] + nodes[c].value.max(0.0)
            };
            stack.push(c);
        }
    }
    let max_depth = depth.iter().copied().fold(0.0f64, f64::max);
    // Room on the left for HPD bars older than the root.
    let root_offset = if show_hpd {
        nodes
            .iter()
            .filter_map(height_hpd)
            .map(|(_, hi)| hi - root_h)
            .fold(0.0f64, f64::max)
    } else {
        0.0
    };
    let span = (max_depth + root_offset).max(f64::MIN_POSITIVE);
    let left = rect.left() + 6.0;
    let plot_w = (rect.width() - label_w - 12.0).max(80.0);
    let x_of = |d: f64| left + ((d + root_offset) / span) as f32 * plot_w;

    let mut y = vec![0.0f32; nodes.len()];
    place(tree.root, nodes, &mut y, &mut 0, rect.top() + 4.0, row);

    for (v, node) in nodes.iter().enumerate() {
        let x = x_of(depth[v]);
        if show_hpd
            && !node.children.is_empty()
            && let Some((lo, hi)) = height_hpd(node)
        {
            let r = egui::Rect::from_min_max(
                pos2(x_of(root_h - hi), y[v] - 3.0),
                pos2(x_of(root_h - lo), y[v] + 3.0),
            );
            painter.rect_filled(r, 1.5, hpd_color);
        }
        if let (Some(&first), Some(&last)) = (node.children.first(), node.children.last()) {
            painter.line_segment([pos2(x, y[first]), pos2(x, y[last])], line);
            for &c in &node.children {
                painter.line_segment([pos2(x, y[c]), pos2(x_of(depth[c]), y[c])], line);
            }
            if show_posterior
                && v != tree.root
                && let Some(Value::Num(p)) = annotation(node, "posterior")
            {
                let text = if *p >= 0.995 {
                    "1".to_string()
                } else {
                    format!("{p:.2}")
                };
                painter.text(
                    pos2(x - 2.0, y[v] - 2.0),
                    egui::Align2::RIGHT_BOTTOM,
                    text,
                    font.clone(),
                    weak,
                );
            }
        } else if let Some(t) = node.taxon {
            painter.text(
                pos2(x + 4.0, y[v]),
                egui::Align2::LEFT_CENTER,
                &tree.taxa[t],
                font.clone(),
                visuals.text_color(),
            );
        }
    }

    if tree.rooted {
        // Time axis: age before the youngest tip.
        let base = rect.bottom() - axis_h + 6.0;
        let axis = Stroke::new(1.0, weak);
        painter.line_segment(
            [pos2(x_of(-root_offset), base), pos2(x_of(root_h), base)],
            axis,
        );
        let oldest = root_h + root_offset;
        let step = nice_step(oldest / 5.0);
        let mut i = 0;
        while i as f64 * step <= oldest + 1e-9 * oldest {
            let age = i as f64 * step;
            let x = x_of(root_h - age);
            painter.line_segment([pos2(x, base), pos2(x, base + 4.0)], axis);
            painter.text(
                pos2(x, base + 5.0),
                egui::Align2::CENTER_TOP,
                trim(age),
                font.clone(),
                weak,
            );
            i += 1;
        }
    }
}

/// 1, 2 or 5 times a power of ten, near `raw`.
fn nice_step(raw: f64) -> f64 {
    if raw.is_nan() || raw <= 0.0 || !raw.is_finite() {
        return 1.0;
    }
    let mag = 10f64.powf(raw.log10().floor());
    let f = raw / mag;
    let nice = if f < 1.5 {
        1.0
    } else if f < 3.5 {
        2.0
    } else if f < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

fn trim(x: f64) -> String {
    let s = format!("{x:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

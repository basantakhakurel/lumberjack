use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use egui::{Color32, RichText};
use egui_extras::{Column, TableBuilder};
use lumberjack_core::convenience::{self, Report, Settings};
use lumberjack_core::diagnostics::{Convergence, RankHistogram, Ties};
use lumberjack_core::ecdf::EcdfDifference;
use lumberjack_core::splitfreq::{AsdsfPoint, SplitTraces};

use crate::combine_ui::{Action as CombineAction, CombineDialog, Input as CombineInput};
use crate::model::{CheckRun, JobResult, Jobs, Run, TraceStats, TreeFile};
use crate::plot_ui::{self, ExportDialog};
use crate::sumtree_ui::{Input as SummaryInput, SummaryDialog};
use crate::views;

/// Identifies a set of runs and their burn-ins: (run id, burn-in index) each.
pub type RunsKey = Vec<(u64, usize)>;

/// Settings of the Splits tab.
#[derive(Clone, Copy, PartialEq)]
pub struct SplitsView {
    /// ASDSF: fraction of the trees so far discarded at each point (MrBayes).
    pub relative_burnin: f64,
    /// ASDSF: splits below this frequency in every run are ignored.
    pub min_freq: f64,
    /// Traces: fraction of each run discarded first.
    pub trace_burnin: f64,
    /// Traces: trees per window; `None` picks about 50 windows.
    pub window: Option<usize>,
    pub cumulative: bool,
    /// Number of splits drawn (most variable first).
    pub top: usize,
}

impl Default for SplitsView {
    fn default() -> Self {
        SplitsView {
            relative_burnin: 0.25,
            min_freq: 0.1,
            trace_burnin: 0.0,
            window: None,
            cumulative: false,
            top: 5,
        }
    }
}

/// Tree file ids plus the settings that affect a cached result.
pub type SplitsKey = (Vec<u64>, [u64; 3]);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RankMode {
    Histogram,
    EcdfDifference,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Estimates,
    Density,
    Joint,
    Trace,
    Autocorrelation,
    Rank,
    Splits,
    Convergence,
}

impl Tab {
    const ALL: [(Tab, &'static str); 8] = [
        (Tab::Estimates, "Estimates"),
        (Tab::Density, "Marginal density"),
        (Tab::Joint, "Joint marginal"),
        (Tab::Trace, "Trace"),
        (Tab::Autocorrelation, "Autocorrelation"),
        (Tab::Rank, "Rank"),
        (Tab::Splits, "Splits"),
        (Tab::Convergence, "Convergence"),
    ];
}

pub struct CheckState {
    pub precision: f64,
    pub auto_burnin: bool,
    pub burnin: f64,
    /// Result of the last convergence check (an error explains why it could not run).
    pub report: Option<Result<Report, String>>,
    /// Compare only splits seen in both runs, as `convenience` does.
    pub splits_in_both_only: bool,
    pub report_pending: bool,
    pub rhat: Option<Vec<(String, Convergence)>>,
    pub rhat_pending: bool,
}

impl Default for CheckState {
    fn default() -> Self {
        CheckState {
            precision: 0.01,
            auto_burnin: true,
            burnin: 0.1,
            report: None,
            splits_in_both_only: false,
            report_pending: false,
            rhat: None,
            rhat_pending: false,
        }
    }
}

pub struct App {
    pub runs: Vec<Run>,
    /// Posterior tree samples, paired with logs by file name for the convergence check.
    pub tree_files: Vec<TreeFile>,
    /// Indices into `runs`.
    pub selected_runs: BTreeSet<usize>,
    /// Trace names in the order they were selected.
    pub selected_traces: Vec<String>,
    /// Anchor for shift-click range selection in the trace list.
    trace_anchor: Option<usize>,
    pub tab: Tab,
    pub check: CheckState,
    /// Multi-run diagnostics for the Estimates tab, keyed by trace name and
    /// the (run id, burn-in index) of each run involved.
    pub conv_cache: HashMap<(String, RunsKey), Convergence>,
    /// Rank histograms keyed like `conv_cache`, plus the number of bins.
    pub rank_cache: HashMap<(String, RunsKey, usize, Ties), RankHistogram>,
    /// Simultaneous-band level γ keyed by (draws per chain, chains, K, prob bits).
    pub gamma_cache: HashMap<(usize, usize, usize, u64), f64>,
    /// ECDF differences keyed by trace, runs, K, γ bits and tie handling.
    pub ecdf_cache: HashMap<(String, RunsKey, usize, u64, Ties), EcdfDifference>,
    pub rank_mode: RankMode,
    /// Break tied values at random in rank plots (recommended for discrete traces).
    pub rank_random_ties: bool,
    /// ECDF evaluation points; `None` uses min(draws, 200).
    pub ecdf_points: Option<usize>,
    pub ecdf_prob: f64,
    pub splits_view: SplitsView,
    /// ASDSF trace keyed by the tree files and settings it was computed for.
    pub asdsf_cache: Option<(SplitsKey, Vec<AsdsfPoint>)>,
    pub traces_cache: Option<(SplitsKey, SplitTraces)>,
    /// Full post-burn-in ACF keyed by (run id, burn-in index, trace index).
    pub acf_cache: HashMap<(u64, usize, usize), Vec<f64>>,
    pub rank_bins: usize,
    /// Largest lag shown in the autocorrelation tab; `None` picks it from the ACT.
    pub acf_max_lag: Option<usize>,
    jobs: Jobs,
    errors: Vec<String>,
    /// Figures drawn in the previous frame (what the export dialog offers).
    last_figures: Vec<(String, lumberjack_plot::Figure)>,
    export: Option<ExportDialog>,
    combine: Option<CombineDialog>,
    summary_tree: Option<SummaryDialog>,
    /// Debug builds: summarise the trees once the startup files have loaded.
    debug_summary_run: bool,
    /// Debug builds: save a screenshot (PPM) here once idle, then quit.
    /// With `LUMBERJACK_DEBUG_SCREENSHOT_AT`, the time to take it instead.
    debug_screenshot: Option<(PathBuf, bool)>,
    debug_screenshot_at: Option<std::time::Instant>,
    /// Debug builds: cancel the summary tree at this time (`LUMBERJACK_DEBUG_CANCEL_AT`).
    debug_cancel_at: Option<std::time::Instant>,
    /// Run to select once it has loaded (a newly combined run).
    select_on_load: Option<u64>,
    /// Debug builds: add a combined run once the startup files have loaded.
    debug_combine_add: bool,
    debug_theme: Option<egui::Theme>,
    /// Frames drawn with no background work pending (for the debug export hook).
    idle_frames: u32,
    /// Files given on the command line; each is selected once it has loaded.
    startup_files: Vec<PathBuf>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, files: Vec<PathBuf>) -> Self {
        let mut app = App {
            runs: Vec::new(),
            tree_files: Vec::new(),
            selected_runs: BTreeSet::new(),
            selected_traces: Vec::new(),
            trace_anchor: None,
            tab: Tab::Estimates,
            check: CheckState::default(),
            conv_cache: HashMap::new(),
            rank_cache: HashMap::new(),
            gamma_cache: HashMap::new(),
            ecdf_cache: HashMap::new(),
            rank_mode: RankMode::EcdfDifference,
            rank_random_ties: true,
            ecdf_points: None,
            ecdf_prob: 0.99,
            splits_view: SplitsView::default(),
            asdsf_cache: None,
            traces_cache: None,
            acf_cache: HashMap::new(),
            rank_bins: 20,
            acf_max_lag: None,
            jobs: Jobs::default(),
            errors: Vec::new(),
            last_figures: Vec::new(),
            export: None,
            combine: None,
            summary_tree: None,
            debug_summary_run: false,
            debug_screenshot: None,
            debug_screenshot_at: None,
            debug_cancel_at: None,
            select_on_load: None,
            debug_combine_add: false,
            idle_frames: 0,
            debug_theme: None,
            startup_files: files.clone(),
        };
        for f in files {
            app.jobs.load(&cc.egui_ctx, f);
        }
        app.apply_debug_env();
        app
    }

    /// Debug builds only: `LUMBERJACK_DEBUG_TAB` (estimates|density|joint|trace|convergence)
    /// and `LUMBERJACK_DEBUG_TRACES` (comma-separated names) set the initial view,
    /// so screenshots of each tab can be taken without driving the mouse.
    fn apply_debug_env(&mut self) {
        if !cfg!(debug_assertions) {
            return;
        }
        if let Ok(tab) = std::env::var("LUMBERJACK_DEBUG_TAB")
            && let Some((t, _)) = Tab::ALL
                .iter()
                .find(|(_, l)| l.to_lowercase().starts_with(&tab))
        {
            self.tab = *t;
        }
        if let Ok(theme) = std::env::var("LUMBERJACK_DEBUG_THEME") {
            self.debug_theme = Some(if theme == "light" {
                egui::Theme::Light
            } else {
                egui::Theme::Dark
            });
        }
        if let Ok(c) = std::env::var("LUMBERJACK_DEBUG_COMBINE") {
            self.combine = Some(CombineDialog::default());
            self.debug_combine_add = c == "add";
        }
        if let Ok(p) = std::env::var("LUMBERJACK_DEBUG_SCREENSHOT") {
            self.debug_screenshot = Some((p.into(), false));
            self.debug_screenshot_at = std::env::var("LUMBERJACK_DEBUG_SCREENSHOT_AT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .map(|s| std::time::Instant::now() + std::time::Duration::from_secs_f64(s));
        }
        if let Ok(t) = std::env::var("LUMBERJACK_DEBUG_SUMMARY_TREE") {
            let mut d = SummaryDialog::default();
            match t.as_str() {
                "ccd1" => d.opts.topology = lumberjack_core::sumtree::TopologyMethod::Ccd1,
                "mcc" => d.opts.topology = lumberjack_core::sumtree::TopologyMethod::Mcc,
                "map" => d.opts.topology = lumberjack_core::sumtree::TopologyMethod::Map,
                _ => {}
            }
            self.summary_tree = Some(d);
            self.debug_summary_run = true;
            self.debug_cancel_at = std::env::var("LUMBERJACK_DEBUG_CANCEL_AT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .map(|s| std::time::Instant::now() + std::time::Duration::from_secs_f64(s));
        }
        if let Ok(traces) = std::env::var("LUMBERJACK_DEBUG_TRACES") {
            self.selected_traces = traces.split(',').map(str::to_owned).collect();
        }
    }

    /// Selected runs, or the first run if nothing is selected.
    pub fn active_runs(&self) -> Vec<&Run> {
        if self.selected_runs.is_empty() {
            self.runs.first().into_iter().collect()
        } else {
            self.selected_runs
                .iter()
                .filter_map(|&i| self.runs.get(i))
                .collect()
        }
    }

    fn poll_jobs(&mut self) {
        while let Ok(result) = self.jobs.rx.try_recv() {
            self.jobs.running -= 1;
            if let JobResult::LoadedTrees { id, .. } = &result {
                self.jobs.loading.retain(|l| l.id != *id);
            }
            match result {
                JobResult::Loaded { path, result } => match result {
                    Ok(run) => {
                        // Keep runs in the order they were opened, whatever
                        // order the loads finish in.
                        let pos = self.runs.partition_point(|r| r.id < run.id);
                        self.selected_runs = self
                            .selected_runs
                            .iter()
                            .map(|&i| if i >= pos { i + 1 } else { i })
                            .collect();
                        if self.selected_traces.is_empty() {
                            self.selected_traces = run
                                .log
                                .traces
                                .first()
                                .map(|t| vec![t.name.clone()])
                                .unwrap_or_default();
                        }
                        let select_alone = self.select_on_load == Some(run.id);
                        if select_alone {
                            self.selected_runs.clear();
                            self.select_on_load = None;
                        }
                        if select_alone
                            || self.runs.is_empty()
                            || self.startup_files.contains(&path)
                        {
                            self.selected_runs.insert(pos);
                        }
                        self.runs.insert(pos, *run);
                        self.invalidate_diagnostics();
                    }
                    Err(e) => self.errors.push(format!("{}: {e}", path.display())),
                },
                JobResult::Restat {
                    run_id,
                    burnin,
                    start,
                    stats,
                } => {
                    if let Some(run) = self.runs.iter_mut().find(|r| r.id == run_id) {
                        run.burnin = burnin;
                        run.start = start;
                        run.stats = stats;
                        run.recomputing = false;
                    }
                    self.invalidate_diagnostics();
                }
                JobResult::LoadedTrees { path, result, .. } => match result {
                    Ok(t) => {
                        let pos = self.tree_files.partition_point(|f| f.id < t.id);
                        self.tree_files.insert(pos, *t);
                        // Without parameter logs, the convergence check is all there is to see.
                        if self.runs.is_empty() && self.tab == Tab::Estimates {
                            self.tab = Tab::Convergence;
                        }
                        self.invalidate_diagnostics();
                    }
                    Err(Some(e)) => self.errors.push(format!("{}: {e}", path.display())),
                    Err(None) => {} // cancelled
                },
                JobResult::Check(report) => self.check.report = Some(report),
                JobResult::Exported(r) => {
                    if let Some(d) = &mut self.combine {
                        d.busy = false;
                        d.status = Some(r);
                    } else if let Err(e) = r {
                        self.errors.push(e);
                    }
                }
                JobResult::Rhat(rows) => self.check.rhat = Some(rows),
                JobResult::SummaryTree(r) => {
                    if let Some(d) = &mut self.summary_tree {
                        d.finish(r.map(|t| *t));
                    }
                }
            }
        }
    }

    fn invalidate_diagnostics(&mut self) {
        self.check.report = None;
        self.check.report_pending = false;
        self.check.rhat = None;
        self.check.rhat_pending = false;
        self.conv_cache.clear();
        self.rank_cache.clear();
        self.ecdf_cache.clear();
        self.asdsf_cache = None;
        self.traces_cache = None;
        self.acf_cache.clear();
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter(
                "MCMC logs and trees",
                &[
                    "log", "p", "txt", "tsv", "csv", "out", "trees", "t", "tre", "tree", "nex",
                    "nexus",
                ],
            )
            .add_filter("All files", &["*"])
            .pick_files()
        {
            for f in files {
                self.jobs.load(ctx, f);
            }
        }
    }

    fn remove_selected_runs(&mut self) {
        let selected = std::mem::take(&mut self.selected_runs);
        let mut i = 0;
        self.runs.retain(|_| {
            let keep = !selected.contains(&i);
            i += 1;
            keep
        });
        if !self.runs.is_empty() {
            self.selected_runs.insert(0);
        }
        self.invalidate_diagnostics();
    }

    /// Tree files used by the Splits tab: those of the convergence-check runs.
    pub fn split_tree_files(&self) -> Vec<&TreeFile> {
        let (runs, _) = self.check_runs();
        runs.iter()
            .filter_map(|(_, t)| t.as_ref())
            .filter_map(|t| {
                self.tree_files
                    .iter()
                    .find(|f| std::sync::Arc::ptr_eq(&f.sample, t))
            })
            .collect()
    }

    /// Runs for the convergence check: the active logs, each with the tree
    /// file of the same name if every one has one; or, with no logs loaded,
    /// every tree file. The note explains tree files that were left out.
    pub fn check_runs(&self) -> (Vec<CheckRun>, Option<String>) {
        if self.runs.is_empty() {
            let runs = self
                .tree_files
                .iter()
                .map(|t| (None, Some(t.sample.clone())))
                .collect();
            return (runs, None);
        }
        let logs = self.active_runs();
        // Match among all loaded logs, so that a selected log cannot take the
        // tree file of one that is not selected.
        let log_paths: Vec<&Path> = self.runs.iter().map(|r| r.log.path.as_path()).collect();
        let tree_paths: Vec<&Path> = self
            .tree_files
            .iter()
            .map(|t| t.sample.path.as_path())
            .collect();
        let matches = convenience::match_trees(&log_paths, &tree_paths);
        let paired: Vec<Option<&TreeFile>> = logs
            .iter()
            .map(|r| {
                let i = self.runs.iter().position(|q| q.id == r.id)?;
                matches[i].map(|j| &self.tree_files[j])
            })
            .collect();
        let all_paired = paired.iter().all(Option::is_some);
        let note = (!self.tree_files.is_empty() && !all_paired).then(|| {
            "Tree files are only used when every selected log has one with the same name \
             (e.g. run_1.log and run_1.trees), in the same folder if several share that name."
                .to_string()
        });
        let runs = logs
            .iter()
            .zip(paired)
            .map(|(r, t)| {
                (
                    Some(r.log.clone()),
                    t.filter(|_| all_paired).map(|t| t.sample.clone()),
                )
            })
            .collect();
        (runs, note)
    }

    /// Debug builds only: with `LUMBERJACK_DEBUG_EXPORT=<dir>`, once loading has
    /// finished, export every figure on the current tab as PNG in both themes
    /// (through the same code as the export dialog) and quit.
    fn debug_export(&mut self, ctx: &egui::Context) {
        if !cfg!(debug_assertions) {
            return;
        }
        let Ok(dir) = std::env::var("LUMBERJACK_DEBUG_EXPORT") else {
            return;
        };
        self.idle_frames = if self.jobs.running == 0 {
            self.idle_frames + 1
        } else {
            0
        };
        ctx.request_repaint();
        if self.idle_frames < 20 {
            return;
        }
        for (i, (name, fig)) in self.last_figures.iter().enumerate() {
            for (theme, t) in [
                (lumberjack_plot::Theme::Light, "light"),
                (lumberjack_plot::Theme::Dark, "dark"),
            ] {
                let mut d = ExportDialog::new(vec![(name.clone(), fig.clone())], theme);
                d.scale = 1.0;
                let path = std::path::Path::new(&dir).join(format!("{i}_{t}.png"));
                if let Err(e) = d.write(&path) {
                    eprintln!("export {}: {e}", path.display());
                }
            }
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    /// Debug builds only: with `LUMBERJACK_DEBUG_SCREENSHOT=<file.ppm>`, once no
    /// background work has been pending for a while, save the window as a
    /// binary PPM and quit.
    fn debug_screenshot(&mut self, ctx: &egui::Context) {
        if !cfg!(debug_assertions) {
            return;
        }
        let Some((path, requested)) = &mut self.debug_screenshot else {
            return;
        };
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = shot {
            let [w, h] = image.size;
            let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
            for p in &image.pixels {
                ppm.extend_from_slice(&[p.r(), p.g(), p.b()]);
            }
            if let Err(e) = std::fs::write(&*path, ppm) {
                eprintln!("screenshot {}: {e}", path.display());
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        self.idle_frames = if self.jobs.running == 0 {
            self.idle_frames + 1
        } else {
            0
        };
        ctx.request_repaint();
        let due = match self.debug_screenshot_at {
            Some(at) => std::time::Instant::now() >= at,
            None => self.idle_frames >= 30,
        };
        if due && !*requested {
            *requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
    }

    /// Runs offered for combining: the selected logs (with their paired
    /// tree files), or every tree file when no logs are loaded.
    fn combine_inputs(&self) -> Vec<CombineInput> {
        let (runs, _) = self.check_runs();
        if self.runs.is_empty() {
            return runs
                .into_iter()
                .filter_map(|(_, t)| t)
                .map(|t| CombineInput {
                    name: t.name.clone(),
                    log: None,
                    burnin_states: 0,
                    trees: Some(t),
                })
                .collect();
        }
        self.active_runs()
            .iter()
            .zip(runs)
            .map(|(r, (_, t))| CombineInput {
                name: r.log.name.clone(),
                log: Some(r.log.clone()),
                burnin_states: r.burnin,
                trees: t,
            })
            .collect()
    }

    fn open_export(&mut self, ui: &egui::Ui) {
        self.export = Some(ExportDialog::new(
            self.last_figures.clone(),
            plot_ui::ui_theme(ui),
        ));
    }

    fn tree_files_table(&mut self, ui: &mut egui::Ui) {
        if self.tree_files.is_empty() && self.jobs.loading.is_empty() {
            return;
        }
        ui.add_space(4.0);
        ui.strong("Tree files");
        for l in &self.jobs.loading {
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(&l.name).truncate());
                let p = &l.progress;
                let time = match p.remaining() {
                    Some(left) => format!("About {} left", crate::progress::fmt_duration(left)),
                    None => format!("Reading for {}", crate::progress::fmt_duration(p.elapsed())),
                };
                ui.add(
                    egui::ProgressBar::new(p.fraction())
                        .desired_width(110.0)
                        .show_percentage(),
                )
                .on_hover_text(time);
                if p.cancelled() {
                    ui.label(RichText::new("stopping…").weak());
                } else if ui
                    .small_button("×")
                    .on_hover_text("Stop reading this file")
                    .clicked()
                {
                    p.cancel();
                }
            });
        }
        let mut remove = None;
        egui::Grid::new("tree_files").striped(true).show(ui, |ui| {
            for (i, t) in self.tree_files.iter().enumerate() {
                ui.label(&t.sample.name)
                    .on_hover_text(t.sample.path.display().to_string());
                ui.label(format!(
                    "{} trees, {} taxa",
                    t.sample.len(),
                    t.sample.taxa.len()
                ));
                if ui
                    .small_button("×")
                    .on_hover_text("Remove this tree file")
                    .clicked()
                {
                    remove = Some(i);
                }
                ui.end_row();
            }
        });
        if let Some(i) = remove {
            self.tree_files.remove(i);
            self.invalidate_diagnostics();
        }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui
                    .button("Combine runs…")
                    .on_hover_text("Join the selected runs into one trace, and export it")
                    .clicked()
                {
                    self.combine.get_or_insert_with(CombineDialog::default);
                }
                if ui
                    .button("Summary tree…")
                    .on_hover_text("A CCD0, CCD1, MCC or MAP summary tree of the loaded tree files")
                    .clicked()
                {
                    self.summary_tree.get_or_insert_with(SummaryDialog::default);
                }
                if ui.button("Open…").clicked() {
                    self.open_dialog(ui.ctx());
                }
                let any = !self.selected_runs.is_empty();
                if ui
                    .add_enabled(any, egui::Button::new("Remove selected"))
                    .clicked()
                {
                    self.remove_selected_runs();
                }
                ui.separator();
                if ui
                    .add_enabled(
                        !self.last_figures.is_empty(),
                        egui::Button::new("Export figure…"),
                    )
                    .clicked()
                {
                    self.open_export(ui);
                }
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("View", |ui| {
                ui.label(RichText::new("Theme").weak());
                let mut pref = ui.ctx().options(|o| o.theme_preference);
                let before = pref;
                ui.radio_value(&mut pref, egui::ThemePreference::System, "Follow system");
                ui.radio_value(&mut pref, egui::ThemePreference::Light, "Light");
                ui.radio_value(&mut pref, egui::ThemePreference::Dark, "Dark");
                if pref != before {
                    ui.ctx().set_theme(pref);
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                egui::widgets::global_theme_preference_switch(ui);
                if self.jobs.running > 0 {
                    ui.spinner();
                    ui.label(RichText::new("working…").weak());
                }
            });
        });
    }

    fn files_table(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Trace files");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button("−")
                    .on_hover_text("Remove selected files")
                    .clicked()
                {
                    self.remove_selected_runs();
                }
                if ui
                    .small_button("+")
                    .on_hover_text("Open trace files")
                    .clicked()
                {
                    self.open_dialog(ui.ctx());
                }
            });
        });
        if self.runs.is_empty() {
            if self.tree_files.is_empty() && self.jobs.loading.is_empty() {
                ui.label(RichText::new("Open or drop .log and .trees files here").weak());
            }
            return;
        }

        let modifiers = ui.input(|i| i.modifiers);
        let mut clicked = None;
        let mut restat = Vec::new();
        TableBuilder::new(ui)
            .id_salt("files")
            .striped(true)
            .sense(egui::Sense::click())
            .max_scroll_height(150.0)
            .column(Column::remainder().at_least(100.0).clip(true))
            .column(Column::auto())
            .column(Column::auto())
            .header(18.0, |mut h| {
                h.col(|ui| {
                    ui.strong("File");
                });
                h.col(|ui| {
                    ui.strong("States");
                });
                h.col(|ui| {
                    ui.strong("Burn-in");
                });
            })
            .body(|body| {
                body.rows(20.0, self.runs.len(), |mut row| {
                    let i = row.index();
                    row.set_selected(self.selected_runs.contains(&i));
                    let run = &mut self.runs[i];
                    row.col(|ui| {
                        ui.label(&run.log.name)
                            .on_hover_text(run.log.path.display().to_string());
                    });
                    row.col(|ui| {
                        ui.label(run.log.max_state().to_string());
                    });
                    row.col(|ui| {
                        let speed = (run.log.max_state() as f64 / 200.0).max(1.0);
                        let r = ui.add(
                            egui::DragValue::new(&mut run.burnin_edit)
                                .range(0..=run.log.max_state())
                                .speed(speed),
                        );
                        let editing = r.dragged() || r.has_focus();
                        if !editing && !run.recomputing && run.burnin_edit != run.burnin {
                            restat.push(i);
                        }
                    });
                    if row.response().clicked() {
                        clicked = Some(i);
                    }
                });
            });
        for i in restat {
            self.jobs.restat(ui.ctx(), &mut self.runs[i]);
        }
        if let Some(i) = clicked {
            if modifiers.command || modifiers.shift {
                if !self.selected_runs.remove(&i) {
                    self.selected_runs.insert(i);
                }
            } else {
                self.selected_runs = BTreeSet::from([i]);
            }
        }
    }

    fn traces_table(&mut self, ui: &mut egui::Ui) {
        let Some(&first) = self.active_runs().first() else {
            return;
        };
        let names: Vec<String> = first.log.traces.iter().map(|t| t.name.clone()).collect();
        let ess: Vec<Option<f64>> = first.stats.iter().map(TraceStats::ess).collect();
        let means: Vec<Option<f64>> = first
            .stats
            .iter()
            .map(|s| match s {
                TraceStats::Numeric { summary, .. } => Some(summary.mean),
                TraceStats::Categorical(_) => None,
            })
            .collect();
        let warn = ui.visuals().warn_fg_color;
        let error = ui.visuals().error_fg_color;
        let modifiers = ui.input(|i| i.modifiers);
        let mut clicked = None;

        ui.strong(format!("Traces — {}", first.log.name));
        TableBuilder::new(ui)
            .id_salt("traces")
            .striped(true)
            .sense(egui::Sense::click())
            .column(Column::remainder().at_least(120.0).clip(true))
            .column(Column::auto().at_least(70.0))
            .column(Column::auto().at_least(60.0))
            .header(18.0, |mut h| {
                h.col(|ui| {
                    ui.strong("Trace");
                });
                h.col(|ui| {
                    ui.strong("Mean");
                });
                h.col(|ui| {
                    ui.strong("ESS");
                });
            })
            .body(|body| {
                body.rows(18.0, names.len(), |mut row| {
                    let i = row.index();
                    row.set_selected(self.selected_traces.contains(&names[i]));
                    row.col(|ui| {
                        ui.label(&names[i]);
                    });
                    row.col(|ui| {
                        ui.label(means[i].map(views::fmt).unwrap_or_else(|| "—".into()));
                    });
                    row.col(|ui| match ess[i] {
                        Some(e) if e < 100.0 => {
                            ui.colored_label(error, format!("{} ⚠", views::fmt_ess(e)))
                                .on_hover_text("ESS < 100: estimates are unreliable");
                        }
                        Some(e) if e < 200.0 => {
                            ui.colored_label(warn, format!("{} !", views::fmt_ess(e)))
                                .on_hover_text("ESS < 200: consider running longer");
                        }
                        Some(e) => {
                            ui.label(views::fmt_ess(e));
                        }
                        None => {
                            ui.label("—");
                        }
                    });
                    if row.response().clicked() {
                        clicked = Some(i);
                    }
                });
            });

        if let Some(i) = clicked {
            let name = names[i].clone();
            if modifiers.shift {
                let anchor = self.trace_anchor.unwrap_or(i);
                let (a, b) = (anchor.min(i), anchor.max(i));
                self.selected_traces = names[a..=b].to_vec();
            } else if modifiers.command {
                if let Some(p) = self.selected_traces.iter().position(|n| *n == name) {
                    self.selected_traces.remove(p);
                } else {
                    self.selected_traces.push(name);
                }
                self.trace_anchor = Some(i);
            } else {
                self.selected_traces = vec![name];
                self.trace_anchor = Some(i);
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_owned())
                .collect()
        });
        for path in dropped {
            self.jobs.load(ctx, path);
        }
    }

    pub fn start_check(&mut self, ctx: &egui::Context) {
        let (runs, _) = self.check_runs();
        let settings = Settings {
            precision: self.check.precision,
            burnin: (!self.check.auto_burnin).then_some(self.check.burnin),
            splits_in_both_only: self.check.splits_in_both_only,
            ..Settings::default()
        };
        self.check.report = None;
        self.jobs.check(ctx, runs, settings);
    }

    pub fn start_rhat(&mut self, ctx: &egui::Context) {
        let runs = self
            .active_runs()
            .iter()
            .map(|r| (r.log.clone(), r.start))
            .collect();
        self.check.rhat = None;
        self.jobs.rhat(ctx, runs);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_jobs();
        self.handle_dropped_files(ui.ctx());
        plot_ui::begin_frame(ui.ctx());
        if let Some(t) = self.debug_theme.take() {
            ui.ctx().set_theme(t);
        }

        egui::Panel::top("menu").show(ui, |ui| self.menu_bar(ui));

        if !self.errors.is_empty() {
            egui::Panel::bottom("errors").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(ui.visuals().error_fg_color, self.errors.join("\n"));
                    if ui.small_button("Dismiss").clicked() {
                        self.errors.clear();
                    }
                });
            });
        }

        egui::Panel::left("lists")
            .resizable(true)
            .default_size(340.0)
            .min_size(240.0)
            .show(ui, |ui| {
                self.files_table(ui);
                self.tree_files_table(ui);
                ui.separator();
                self.traces_table(ui);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                for (tab, label) in Tab::ALL {
                    ui.selectable_value(&mut self.tab, tab, label);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let r = ui
                        .add_enabled(!self.last_figures.is_empty(), egui::Button::new("Export…"))
                        .on_hover_text("Save the figures on this tab as PNG, SVG or PDF, in a light or dark theme");
                    if r.clicked() {
                        self.open_export(ui);
                    }
                });
            });
            ui.separator();
            if self.runs.is_empty()
                && (self.tree_files.is_empty() || !matches!(self.tab, Tab::Convergence | Tab::Splits))
            {
                ui.centered_and_justified(|ui| {
                    let text = if !self.jobs.loading.is_empty() {
                        "Reading tree files…"
                    } else if self.tree_files.is_empty() {
                        "Drop MCMC log or tree files here, or use File > Open…"
                    } else {
                        "Only tree files are loaded: see the Splits and Convergence tabs, or add parameter logs."
                    };
                    ui.label(
                        RichText::new(text)
                            .size(16.0)
                            .color(Color32::GRAY),
                    );
                });
                return;
            }
            match self.tab {
                Tab::Estimates => views::estimates(ui, self),
                Tab::Density => views::density(ui, self),
                Tab::Joint => views::joint(ui, self),
                Tab::Trace => views::trace(ui, self),
                Tab::Autocorrelation => views::autocorrelation(ui, self),
                Tab::Rank => views::rank(ui, self),
                Tab::Splits => views::splits(ui, self),
                Tab::Convergence => views::convergence(ui, self),
            }
        });

        self.last_figures = plot_ui::recorded(ui.ctx());
        self.debug_export(ui.ctx());
        self.debug_screenshot(ui.ctx());
        if self.debug_combine_add
            && self.jobs.running == 0
            && self.runs.len() >= self.startup_files.len().min(2)
        {
            self.debug_combine_add = false;
            let inputs = self.combine_inputs();
            let logs: Vec<&lumberjack_core::TraceLog> =
                inputs.iter().filter_map(|i| i.log.as_deref()).collect();
            let starts: Vec<usize> = inputs
                .iter()
                .zip(&logs)
                .map(|(i, l)| l.burnin_index(lumberjack_core::Burnin::States(i.burnin_states)))
                .collect();
            if let Ok((log, _)) =
                lumberjack_core::combine::combine_logs(&logs, &starts, &Default::default())
            {
                self.select_on_load = Some(self.jobs.add_log(ui.ctx(), log));
            }
        }
        if self.combine.is_some() {
            let inputs = self.combine_inputs();
            let dialog = self.combine.as_mut().unwrap();
            let (action, open) = dialog.show(ui.ctx(), &inputs);
            if !open {
                self.combine = None;
            }
            match action {
                Some(CombineAction::AddRun(log)) => {
                    self.select_on_load = Some(self.jobs.add_log(ui.ctx(), log));
                    self.combine = None;
                }
                Some(CombineAction::Export { path, job }) => self.jobs.export(ui.ctx(), job, path),
                None => {}
            }
        }
        if self.summary_tree.is_some() {
            let inputs: Vec<SummaryInput> = self
                .tree_files
                .iter()
                .filter(|t| !t.sample.path.as_os_str().is_empty())
                .map(|t| SummaryInput {
                    name: t.sample.name.clone(),
                    path: t.sample.path.clone(),
                    trees: t.sample.len(),
                })
                .collect();
            let dialog = self.summary_tree.as_mut().unwrap();
            let (mut job, open) = dialog.show(ui.ctx(), &inputs, self.jobs.loading.len());
            if self.debug_summary_run && self.jobs.loading.is_empty() && !inputs.is_empty() {
                self.debug_summary_run = false;
                job = Some(dialog.start(ui.ctx(), &inputs));
            }
            if self
                .debug_cancel_at
                .is_some_and(|at| std::time::Instant::now() >= at)
            {
                self.debug_cancel_at = None;
                dialog.cancel();
            }
            if !open {
                // Closing the dialog stops its computation.
                dialog.cancel();
                self.summary_tree = None;
            }
            if let Some(job) = job {
                self.jobs.summary_tree(ui.ctx(), job);
            }
        }
        if let Some(dialog) = &mut self.export
            && !dialog.show(ui.ctx())
        {
            self.export = None;
        }
    }
}

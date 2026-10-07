//! The "Combine runs" dialog.

use std::path::PathBuf;
use std::sync::Arc;

use egui::RichText;
use lumberjack_core::combine::{self, Mode, Numbering, Options};
use lumberjack_core::{Burnin, TraceLog, TreeSample};

/// One run offered for combining: its log (if any), the log's burn-in in
/// states from the file list, and its tree sample (if any).
pub struct Input {
    pub name: String,
    pub log: Option<Arc<TraceLog>>,
    pub burnin_states: u64,
    pub trees: Option<Arc<TreeSample>>,
}

/// What the user asked for.
pub enum Action {
    AddRun(TraceLog),
    Export { path: PathBuf, job: ExportJob },
}

/// Everything needed to write a combined file on a background thread.
pub struct ExportJob {
    pub paths: Vec<PathBuf>,
    pub plan: combine::Plan,
    pub opts: Options,
    pub trees: bool,
}

impl ExportJob {
    pub fn run(&self, out: &std::path::Path) -> Result<String, String> {
        let file = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let mut w = std::io::BufWriter::new(file);
        let paths: Vec<&std::path::Path> = self.paths.iter().map(PathBuf::as_path).collect();
        let r = if self.trees {
            combine::write_trees(&paths, &self.plan, &self.opts, &mut w)
        } else {
            combine::write_logs(&paths, &self.plan, &self.opts, &mut w)
        };
        r.map_err(|e| e.to_string())?;
        Ok(format!(
            "Saved {} samples to {}",
            self.plan.entries.len(),
            out.display()
        ))
    }
}

pub struct CombineDialog {
    pub opts: Options,
    /// Use each run's burn-in from the file list (else `fraction`).
    pub from_file_list: bool,
    pub fraction: f64,
    pub status: Option<Result<String, String>>,
    pub busy: bool,
}

impl Default for CombineDialog {
    fn default() -> Self {
        CombineDialog {
            opts: Options::default(),
            from_file_list: true,
            fraction: 0.1,
            status: None,
            busy: false,
        }
    }
}

impl CombineDialog {
    /// First kept sample of a log and of a tree sample, by the current burn-in setting.
    fn log_start(&self, input: &Input, log: &TraceLog) -> usize {
        if self.from_file_list {
            log.burnin_index(Burnin::States(input.burnin_states))
        } else {
            log.burnin_index(Burnin::Fraction(self.fraction))
        }
    }

    fn tree_start(&self, input: &Input, trees: &TreeSample) -> usize {
        let cutoff = if self.from_file_list && input.log.is_some() {
            input.burnin_states
        } else {
            let max = trees.states.last().copied().unwrap_or(0);
            (self.fraction * max as f64).round() as u64
        };
        combine::start_index(&trees.states, cutoff)
    }

    fn log_plan(&self, inputs: &[Input]) -> Option<combine::Plan> {
        let logs: Option<Vec<&TraceLog>> = inputs.iter().map(|i| i.log.as_deref()).collect();
        let logs = logs?;
        let starts: Vec<usize> = inputs
            .iter()
            .zip(&logs)
            .map(|(i, l)| self.log_start(i, l))
            .collect();
        let states: Vec<&[u64]> = logs.iter().map(|l| l.states.as_slice()).collect();
        Some(combine::plan(&states, &starts, &self.opts))
    }

    fn tree_plan(&self, inputs: &[Input]) -> Option<combine::Plan> {
        let trees: Option<Vec<&TreeSample>> = inputs.iter().map(|i| i.trees.as_deref()).collect();
        let trees = trees?;
        let starts: Vec<usize> = inputs
            .iter()
            .zip(&trees)
            .map(|(i, t)| self.tree_start(i, t))
            .collect();
        let states: Vec<&[u64]> = trees.iter().map(|t| t.states.as_slice()).collect();
        Some(combine::plan(&states, &starts, &self.opts))
    }

    /// Draw the dialog. Returns the requested action, if any, and whether it
    /// should stay open.
    pub fn show(&mut self, ctx: &egui::Context, inputs: &[Input]) -> (Option<Action>, bool) {
        let mut open = true;
        let mut action = None;
        let has_logs = inputs.iter().all(|i| i.log.is_some());
        let has_trees = inputs.iter().all(|i| i.trees.is_some());
        egui::Window::new("Combine runs")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                if inputs.len() < 2 {
                    ui.label("Select two or more runs (Ctrl/⌘-click in the file list) to combine them.");
                    return;
                }
                ui.label(RichText::new(inputs.iter().map(|i| i.name.as_str()).collect::<Vec<_>>().join(", ")).weak());
                ui.add_space(4.0);
                egui::Grid::new("combine_grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Order");
                    ui.vertical(|ui| {
                        ui.radio_value(&mut self.opts.mode, Mode::Sequential, "Sequential: run 1, then run 2, …");
                        ui.radio_value(&mut self.opts.mode, Mode::Mixed, "Mixed: one sample from each run in turn");
                    });
                    ui.end_row();

                    ui.label("Burn-in");
                    ui.vertical(|ui| {
                        if has_logs {
                            ui.radio_value(&mut self.from_file_list, true, "Each run's burn-in from the file list");
                        } else {
                            self.from_file_list = false;
                        }
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut self.from_file_list, false, "Fraction of each run");
                            ui.add_enabled(
                                !self.from_file_list,
                                egui::DragValue::new(&mut self.fraction)
                                    .range(0.0..=0.9)
                                    .speed(0.005)
                                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                    .custom_parser(|s| s.trim_end_matches('%').trim().parse::<f64>().ok().map(|v| v / 100.0)),
                            );
                        });
                    });
                    ui.end_row();

                    ui.label("Thinning");
                    ui.add(egui::DragValue::new(&mut self.opts.thin).range(1..=10_000).prefix("every ").suffix(" samples"));
                    ui.end_row();

                    ui.label("Numbering");
                    ui.vertical(|ui| {
                        ui.radio_value(&mut self.opts.numbering, Numbering::SampleIndex, "Sample index 0, 1, 2, … (RevBayes)");
                        ui.radio_value(&mut self.opts.numbering, Numbering::Continuing, "Continuing states, as one long run (LogCombiner)");
                        ui.radio_value(&mut self.opts.numbering, Numbering::Original, "Original states (repeat across runs)");
                    });
                    ui.end_row();

                    ui.label("Columns");
                    ui.checkbox(&mut self.opts.replicate_column, "Add Replicate_ID (exported files)");
                    ui.end_row();
                });

                let log_plan = has_logs.then(|| self.log_plan(inputs)).flatten();
                let tree_plan = has_trees.then(|| self.tree_plan(inputs)).flatten();
                ui.add_space(4.0);
                for (what, p) in [("Log", &log_plan), ("Trees", &tree_plan)] {
                    if let Some(p) = p {
                        let mut line = format!("{what}: {} samples", p.entries.len());
                        if p.truncated > 0 {
                            line.push_str(&format!(" ({} left out so every run contributes equally)", p.truncated));
                        }
                        ui.label(line);
                    }
                }
                if !has_trees && inputs.iter().any(|i| i.trees.is_some()) {
                    ui.label(RichText::new("Trees are only combined when every run has a tree file.").weak());
                }
                let exportable = |i: &Input, trees: bool| {
                    if trees {
                        i.trees.as_ref().is_some_and(|t| !t.path.as_os_str().is_empty())
                    } else {
                        i.log.as_ref().is_some_and(|l| !l.path.as_os_str().is_empty())
                    }
                };

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if has_logs
                        && ui
                            .button("Add combined run")
                            .on_hover_text("Add the combined trace to the file list, to analyse it like any run")
                            .clicked()
                    {
                        let logs: Vec<&TraceLog> = inputs.iter().filter_map(|i| i.log.as_deref()).collect();
                        let starts: Vec<usize> = inputs.iter().zip(&logs).map(|(i, l)| self.log_start(i, l)).collect();
                        match combine::combine_logs(&logs, &starts, &self.opts) {
                            Ok((log, _)) => action = Some(Action::AddRun(log)),
                            Err(e) => self.status = Some(Err(e.to_string())),
                        }
                    }
                    for (trees, label, plan) in [(false, "Export log…", &log_plan), (true, "Export trees…", &tree_plan)] {
                        let Some(plan) = plan else { continue };
                        let enabled = !self.busy && inputs.iter().all(|i| exportable(i, trees));
                        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                            let ext = if trees {
                                inputs[0]
                                    .trees
                                    .as_ref()
                                    .and_then(|t| t.path.extension())
                                    .map_or("trees".into(), |e| e.to_string_lossy().into_owned())
                            } else {
                                "log".into()
                            };
                            if let Some(path) = rfd::FileDialog::new().set_file_name(format!("combined.{ext}")).save_file() {
                                let paths = inputs
                                    .iter()
                                    .map(|i| {
                                        if trees {
                                            i.trees.as_ref().unwrap().path.clone()
                                        } else {
                                            i.log.as_ref().unwrap().path.clone()
                                        }
                                    })
                                    .collect();
                                self.busy = true;
                                self.status = None;
                                action = Some(Action::Export {
                                    path,
                                    job: ExportJob {
                                        paths,
                                        plan: plan.clone(),
                                        opts: self.opts,
                                        trees,
                                    },
                                });
                            }
                        }
                    }
                    if self.busy {
                        ui.spinner();
                    }
                });
                if inputs.iter().any(|i| !exportable(i, false) && i.log.is_some()) {
                    ui.label(RichText::new("Combined runs exist only in memory; export combines the original files.").weak());
                }
                match &self.status {
                    Some(Ok(m)) => {
                        ui.label(m);
                    }
                    Some(Err(e)) => {
                        ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {e}"));
                    }
                    None => {}
                }
            });
        (action, open)
    }
}

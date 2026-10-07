//! The central-panel tabs.

use egui::{Color32, RichText, Ui};
use egui_extras::{Column, TableBuilder};
use lumberjack_core::decimate;
use lumberjack_core::diagnostics::{
    Convergence, Ties, convergence as compute_convergence, rank_histograms,
};
use lumberjack_core::ecdf::ecdf_difference_with_gamma;
use lumberjack_core::ess::autocorrelation as compute_acf;
use lumberjack_plot::{self as plot, Dash, Figure, Item, Marker, Paint, Panel};

use crate::app::{App, RankMode, RunsKey, SplitsKey};
use crate::model::{Run, TraceStats};
use crate::palette::{self, MAX_SCATTER_SERIES, MAX_SERIES};
use crate::plot_ui;
use lumberjack_core::convenience::{Report, TreeReport};

pub fn fmt(v: f64) -> String {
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

pub fn fmt_ess(e: f64) -> String {
    if e.is_finite() {
        format!("{e:.1}")
    } else {
        "NaN".into()
    }
}

/// One (run, trace) combination to draw.
struct Series<'a> {
    run: &'a Run,
    trace: usize,
    label: String,
}

/// Every selected trace in every active run, labelled as compactly as the
/// selection allows.
fn series(app: &App) -> Vec<Series<'_>> {
    let runs = app.active_runs();
    let many_runs = runs.len() > 1;
    let many_traces = app.selected_traces.len() > 1;
    app.selected_traces
        .iter()
        .flat_map(|name| {
            runs.iter().filter_map(move |run| {
                let trace = run.trace_index(name)?;
                let label = match (many_runs, many_traces) {
                    (true, true) => format!("{name} — {}", run.log.name),
                    (true, false) => run.log.name.clone(),
                    _ => name.clone(),
                };
                Some(Series { run, trace, label })
            })
        })
        .collect()
}

fn too_many_note(ui: &mut Ui, total: usize, max: usize) {
    if total > max {
        ui.label(
            RichText::new(format!(
                "Showing the first {max} of {total} series; select fewer traces or files to compare the rest."
            ))
            .weak(),
        );
    }
}

fn nothing_selected(ui: &mut Ui) {
    ui.label(RichText::new("Select one or more traces on the left.").weak());
}

pub fn estimates(ui: &mut Ui, app: &mut App) {
    if app.selected_traces.is_empty() {
        return nothing_selected(ui);
    }
    let names = app.selected_traces.clone();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for name in &names {
            ui.heading(name);
            estimates_table(ui, app, name);
            ui.add_space(6.0);
            let s: Vec<Series> = series(app)
                .into_iter()
                .filter(|s| s.run.log.traces[s.trace].name == *name)
                .collect();
            plot_ui::show(
                ui,
                ("est_density", name.as_str()),
                &format!("Density of {name}"),
                &density_figure(&s, Some(180.0)),
            );
            ui.add_space(12.0);
        }
    });
}

type StatRow = (&'static str, fn(&lumberjack_core::NumericSummary) -> String);

fn estimates_table(ui: &mut Ui, app: &mut App, name: &str) {
    let runs = app.active_runs();
    let cols: Vec<(&Run, &TraceStats)> = runs
        .iter()
        .filter_map(|r| r.trace_index(name).map(|i| (*r, &r.stats[i])))
        .collect();
    if cols.is_empty() {
        return;
    }

    if let TraceStats::Categorical(_) = cols[0].1 {
        egui::Grid::new(("cat", name)).striped(true).show(ui, |ui| {
            ui.strong("Value");
            for (run, _) in &cols {
                ui.strong(&run.log.name);
            }
            ui.end_row();
            let TraceStats::Categorical(first) = cols[0].1 else {
                unreachable!()
            };
            for (level, _) in &first.counts {
                ui.label(level);
                for (_, stats) in &cols {
                    let p = match stats {
                        TraceStats::Categorical(c) => c
                            .counts
                            .iter()
                            .find(|(l, _)| l == level)
                            .map_or(0.0, |(_, n)| *n as f64 / c.n as f64),
                        _ => f64::NAN,
                    };
                    ui.label(format!("{p:.4}"));
                }
                ui.end_row();
            }
        });
        return;
    }

    // Multi-run diagnostics: cached, since they cost several FFTs and sorts.
    let (multi, fresh) = if cols.len() > 1 {
        let key: Vec<(u64, usize)> = cols.iter().map(|(r, _)| (r.id, r.start)).collect();
        let cache_key = (name.to_string(), key);
        match app.conv_cache.get(&cache_key) {
            Some(c) => (Some(*c), None),
            None => {
                let chains: Vec<&[f64]> = cols
                    .iter()
                    .filter_map(|(r, _)| r.trace_index(name).and_then(|i| r.kept(i)))
                    .collect();
                let c = compute_convergence(&chains);
                (Some(c), Some((cache_key, c)))
            }
        }
    } else {
        (None, None)
    };
    if let Some((k, c)) = fresh {
        app.conv_cache.insert(k, c);
    }

    let runs = app.active_runs();
    let cols: Vec<(&Run, &TraceStats)> = runs
        .iter()
        .filter_map(|r| r.trace_index(name).map(|i| (*r, &r.stats[i])))
        .collect();
    let rows: [StatRow; 10] = [
        ("Mean", |s| fmt(s.mean)),
        ("Stderr of mean", |s| fmt(s.stderr_mean)),
        ("Std. deviation", |s| fmt(s.sd)),
        ("Median", |s| fmt(s.median)),
        ("95% HPD", |s| {
            format!("[{}, {}]", fmt(s.hpd95.0), fmt(s.hpd95.1))
        }),
        ("95% CPD", |s| {
            format!("[{}, {}]", fmt(s.cpd95.0), fmt(s.cpd95.1))
        }),
        ("Range", |s| format!("[{}, {}]", fmt(s.min), fmt(s.max))),
        ("Auto-correlation time (samples)", |s| fmt(s.act)),
        ("ESS", |s| fmt_ess(s.ess)),
        ("Samples", |s| s.n.to_string()),
    ];
    egui::Grid::new(("est", name))
        .striped(true)
        .min_col_width(90.0)
        .show(ui, |ui| {
            ui.strong("Statistic");
            for (run, _) in &cols {
                ui.strong(&run.log.name);
            }
            ui.end_row();
            for (label, f) in rows {
                ui.label(label);
                for (_, stats) in &cols {
                    match stats {
                        TraceStats::Numeric { summary, .. } => ui.label(f(summary)),
                        TraceStats::Categorical(_) => ui.label("—"),
                    };
                }
                ui.end_row();
            }
        });

    if let Some(c) = multi {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(format!("Across {} runs:", cols.len()));
            rhat_label(ui, c.rhat);
            ui.label(format!("bulk ESS {}", fmt_ess(c.ess_bulk)));
            ui.label(format!("tail ESS {}", fmt_ess(c.ess_tail)));
        });
    }
}

fn rhat_label(ui: &mut Ui, rhat: f64) {
    let text = format!(
        "R-hat {}",
        if rhat.is_finite() {
            format!("{rhat:.4}")
        } else {
            "NaN".into()
        }
    );
    if rhat > 1.01 {
        ui.colored_label(ui.visuals().error_fg_color, format!("{text} ⚠"))
            .on_hover_text("R-hat > 1.01: the runs have not mixed (Vehtari et al. 2021)");
    } else {
        ui.label(text);
    }
}

pub fn density(ui: &mut Ui, app: &mut App) {
    let s = series(app);
    if s.is_empty() {
        return nothing_selected(ui);
    }
    too_many_note(ui, s.len(), MAX_SERIES);
    plot_ui::show(ui, "density", "Marginal density", &density_figure(&s, None));
}

fn density_figure(series: &[Series], height: Option<f32>) -> Figure {
    let x_label = series
        .first()
        .map(|s| s.run.log.traces[s.trace].name.clone())
        .unwrap_or_default();
    let mut panel = Panel::new(x_label, "Density");
    panel.height = height;
    // Discrete series are drawn as side-by-side (dodged) bars so that several
    // runs or traces can be compared at each value.
    let shown = &series[..series.len().min(MAX_SERIES)];
    panel.legend = shown.len() > 1;
    let is_discrete = |s: &Series| {
        matches!(
            &s.run.stats[s.trace],
            TraceStats::Numeric {
                frequencies: Some(_),
                ..
            } | TraceStats::Categorical(_)
        )
    };
    let n_discrete = shown.iter().filter(|s| is_discrete(s)).count().max(1);
    let bar_width = 0.8 / n_discrete as f64;
    let mut dodge = 0;
    for (i, s) in shown.iter().enumerate() {
        let offset = (dodge as f64 - (n_discrete - 1) as f64 / 2.0) * bar_width;
        if is_discrete(s) {
            dodge += 1;
        }
        let bar = |x: f64, h: f64, label: Option<String>| plot::Bar {
            x: x + offset,
            height: h,
            width: bar_width,
            label,
        };
        match &s.run.stats[s.trace] {
            TraceStats::Numeric {
                frequencies: Some(freqs),
                ..
            } => {
                panel.items.push(Item::Bars {
                    name: s.label.clone(),
                    bars: freqs.iter().map(|&(v, f)| bar(v, f, None)).collect(),
                    paint: Paint::Series(i),
                });
            }
            TraceStats::Numeric {
                density: Some(d), ..
            } => {
                let pts = d.x.iter().zip(&d.y).map(|(&x, &y)| [x, y]).collect();
                panel
                    .items
                    .push(Item::line(s.label.clone(), pts, Paint::Series(i)));
            }
            TraceStats::Numeric { .. } => {}
            TraceStats::Categorical(c) => {
                panel.items.push(Item::Bars {
                    name: s.label.clone(),
                    bars: c
                        .counts
                        .iter()
                        .enumerate()
                        .map(|(k, (level, n))| {
                            bar(k as f64, *n as f64 / c.n as f64, Some(level.clone()))
                        })
                        .collect(),
                    paint: Paint::Series(i),
                });
            }
        }
    }
    Figure::single(panel)
}

pub fn trace(ui: &mut Ui, app: &mut App) {
    let s = series(app);
    if s.is_empty() {
        return nothing_selected(ui);
    }
    too_many_note(ui, s.len(), MAX_SERIES);
    let buckets = ui.available_width().max(100.0) as usize;
    let mut panel = Panel::new("State", "");
    panel.legend = s.len() > 1;
    // Shade each distinct burn-in range once; only the first carries the
    // "burn-in" label so overlapping ranges don't stack their labels.
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for s in s.iter().take(MAX_SERIES) {
        let first = s.run.log.states.first().copied().unwrap_or(0);
        let range = (first, s.run.burnin);
        if s.run.burnin > first && !ranges.contains(&range) {
            panel.items.push(Item::XSpan {
                name: if ranges.is_empty() {
                    "burn-in".into()
                } else {
                    String::new()
                },
                from: range.0 as f64,
                to: range.1 as f64,
                paint: Paint::Neutral,
                opacity: 0.18,
            });
            ranges.push(range);
        }
    }
    for (i, s) in s.iter().take(MAX_SERIES).enumerate() {
        let Some(y) = s.run.log.traces[s.trace].numeric() else {
            continue;
        };
        let x: Vec<f64> = s.run.log.states.iter().map(|&v| v as f64).collect();
        panel.items.push(Item::Line {
            name: s.label.clone(),
            points: decimate::min_max(&x, y, buckets),
            paint: Paint::Series(i),
            width: 1.0,
            dash: Dash::Solid,
        });
    }
    if app.selected_traces.len() == 1 {
        panel.y_label = app.selected_traces[0].clone();
    }
    plot_ui::show(ui, "trace", "Trace", &Figure::single(panel));
}

/// Small filled circle in a series color, placed beside text that names the
/// series (text itself stays in the normal text color).
fn swatch(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
}

pub fn autocorrelation(ui: &mut Ui, app: &mut App) {
    struct AcfSeries {
        key: (u64, usize, usize),
        label: String,
        act: f64,
        interval: f64,
        n: usize,
    }

    let mut fresh: Vec<((u64, usize, usize), Vec<f64>)> = Vec::new();
    let items: Vec<AcfSeries> = {
        let s = series(app);
        if s.is_empty() {
            return nothing_selected(ui);
        }
        too_many_note(ui, s.len(), MAX_SERIES);
        s.iter()
            .take(MAX_SERIES)
            .filter_map(|s| {
                let x = s.run.kept(s.trace)?;
                let key = (s.run.id, s.run.start, s.trace);
                if !app.acf_cache.contains_key(&key) && !fresh.iter().any(|(k, _)| *k == key) {
                    fresh.push((key, compute_acf(x, x.len().saturating_sub(1))));
                }
                let act = match &s.run.stats[s.trace] {
                    TraceStats::Numeric { summary, .. } => summary.act,
                    TraceStats::Categorical(_) => f64::NAN,
                };
                let st = &s.run.log.states;
                let interval = if st.len() > 1 {
                    (st[1] - st[0]) as f64
                } else {
                    1.0
                };
                Some(AcfSeries {
                    key,
                    label: s.label.clone(),
                    act,
                    interval,
                    n: x.len(),
                })
            })
            .collect()
    };
    app.acf_cache.extend(fresh);
    if items.is_empty() {
        ui.label(RichText::new("Autocorrelation is only defined for numeric traces.").weak());
        return;
    }

    let n_min = items.iter().map(|i| i.n).min().unwrap_or(2);
    let cap = n_min.saturating_sub(1).max(1);
    let largest_act = items
        .iter()
        .map(|i| i.act)
        .filter(|a| a.is_finite())
        .fold(0.0, f64::max);
    let auto_lag = ((largest_act * 4.0).ceil() as usize)
        .clamp(20, 1000)
        .min(cap);
    ui.horizontal(|ui| {
        let mut automatic = app.acf_max_lag.is_none();
        if ui.checkbox(&mut automatic, "Automatic max lag").changed() {
            app.acf_max_lag = (!automatic).then_some(auto_lag);
        }
        match &mut app.acf_max_lag {
            Some(lag) => {
                ui.add(egui::DragValue::new(lag).range(1..=cap).prefix("max lag "));
            }
            None => {
                ui.label(
                    RichText::new(format!(
                        "max lag {auto_lag} (4 × largest autocorrelation time)"
                    ))
                    .weak(),
                );
            }
        }
    });
    let max_lag = app.acf_max_lag.unwrap_or(auto_lag).min(cap);

    let colors: Vec<Color32> = (0..items.len()).map(|i| palette::series(ui, i)).collect();
    let band = 1.96 / (n_min as f64).sqrt();
    let footer = 22.0 * items.len() as f32 + 8.0;
    let mut panel = Panel::new("Lag (samples)", "Autocorrelation")
        .with(Item::YSpan {
            name: String::new(),
            from: -band,
            to: band,
            paint: Paint::Neutral,
            opacity: 0.15,
        })
        .with(Item::hline("", 0.0, Dash::Solid));
    panel.legend = items.len() > 1;
    panel.height = Some((ui.available_height() - footer).max(150.0));
    for (i, item) in items.iter().enumerate() {
        let Some(acf) = app.acf_cache.get(&item.key) else {
            continue;
        };
        let pts = acf
            .iter()
            .take(max_lag + 1)
            .enumerate()
            .map(|(k, &r)| [k as f64, r])
            .collect();
        panel
            .items
            .push(Item::line(item.label.clone(), pts, Paint::Series(i)));
    }
    plot_ui::show(ui, "acf", "Autocorrelation", &Figure::single(panel));
    ui.label(
        RichText::new(format!(
            "Shaded: ±1.96/√n ({band:.3}), the range expected for uncorrelated samples."
        ))
        .weak(),
    );
    for (i, item) in items.iter().enumerate() {
        ui.horizontal(|ui| {
            swatch(ui, colors[i]);
            ui.label(format!(
                "{}: autocorrelation time {} samples = {} states",
                item.label,
                fmt(item.act),
                fmt(item.act * item.interval)
            ));
        });
    }
}

pub fn rank(ui: &mut Ui, app: &mut App) {
    let (run_keys, run_names, n_min) = {
        let runs = app.active_runs();
        if runs.len() < 2 {
            ui.label(
                RichText::new(
                    "Rank plots compare independent runs. Load two or more log files and select them (Ctrl/⌘-click) in the file list.",
                )
                .weak(),
            );
            return;
        }
        let run_keys: RunsKey = runs.iter().map(|r| (r.id, r.start)).collect();
        let run_names: Vec<String> = runs.iter().map(|r| r.log.name.clone()).collect();
        let n_min = runs
            .iter()
            .map(|r| r.log.sample_count() - r.start)
            .min()
            .unwrap_or(0);
        (run_keys, run_names, n_min)
    };
    if n_min < 2 {
        ui.label(RichText::new("Too few samples after burn-in.").weak());
        return;
    }

    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut app.rank_mode,
            RankMode::EcdfDifference,
            "ECDF difference",
        );
        ui.selectable_value(&mut app.rank_mode, RankMode::Histogram, "Histogram");
        ui.separator();
        ui.checkbox(&mut app.rank_random_ties, "Break ties at random")
            .on_hover_text(
                "Tied values (common in discrete traces) are ranked in a random but fixed order. \
             If the runs agree, the ranks are then exactly uniform, so the plots stay valid. \
             Off: ties share their average rank, as in R, ArviZ and bayesplot.",
            );
        ui.separator();
        match app.rank_mode {
            RankMode::Histogram => {
                ui.label("Bins");
                ui.add(egui::DragValue::new(&mut app.rank_bins).range(5..=100));
            }
            RankMode::EcdfDifference => {
                let auto_k = n_min.min(200);
                let mut automatic = app.ecdf_points.is_none();
                if ui.checkbox(&mut automatic, "Automatic K").changed() {
                    app.ecdf_points = (!automatic).then_some(auto_k);
                }
                match &mut app.ecdf_points {
                    Some(k) => {
                        ui.add(
                            egui::DragValue::new(k)
                                .range(2..=n_min.max(2))
                                .prefix("K = "),
                        );
                    }
                    None => {
                        ui.label(RichText::new(format!("K = {auto_k}")).weak());
                    }
                }
                ui.label("Band");
                ui.add(
                    egui::DragValue::new(&mut app.ecdf_prob)
                        .range(0.5..=0.999)
                        .speed(0.001)
                        .custom_formatter(|v, _| format!("{:.1}%", v * 100.0))
                        .custom_parser(|s| {
                            s.trim_end_matches('%')
                                .trim()
                                .parse::<f64>()
                                .ok()
                                .map(|v| v / 100.0)
                        }),
                );
            }
        }
    });
    let ties = if app.rank_random_ties {
        Ties::Random(lumberjack_core::ecdf::SEED)
    } else {
        Ties::Average
    };

    match app.rank_mode {
        RankMode::Histogram => {
            ui.label(
                RichText::new(
                    "All runs' samples are ranked together; each panel is one run's histogram of those ranks \
                     (Vehtari et al. 2021). If the runs agree, every panel is flat, within the shaded 99% band \
                     around the dashed expected count. Slopes or humps mean a run is sampling a different region.",
                )
                .weak(),
            );
        }
        RankMode::EcdfDifference => {
            ui.label(
                RichText::new(
                    "All runs' samples are ranked together; each curve is a run's empirical CDF of those ranks \
                     minus the uniform CDF (Säilynoja, Bürkner & Vehtari 2022). If the runs agree, every curve stays \
                     inside the shaded band, which holds all curves simultaneously with the chosen probability. \
                     A curve above zero means that run has too many low values; below zero, too many high values. \
                     The band assumes roughly independent draws: strongly autocorrelated runs (low ESS) can drift \
                     outside it even when they agree.",
                )
                .weak(),
            );
        }
    }
    if app.selected_traces.is_empty() {
        return nothing_selected(ui);
    }
    too_many_note(ui, run_names.len(), MAX_SERIES);

    match app.rank_mode {
        RankMode::Histogram => rank_histogram_view(ui, app, &run_keys, &run_names, ties),
        RankMode::EcdfDifference => rank_ecdf_view(ui, app, &run_keys, &run_names, n_min, ties),
    }
}

/// Chains for `name` in every active run (after burn-in), if numeric in all.
fn chains_for<'a>(app: &'a App, name: &str) -> Option<Vec<&'a [f64]>> {
    app.active_runs()
        .into_iter()
        .map(|r| r.trace_index(name).and_then(|i| r.kept(i)))
        .collect()
}

fn rank_histogram_view(
    ui: &mut Ui,
    app: &mut App,
    run_keys: &RunsKey,
    run_names: &[String],
    ties: Ties,
) {
    let bins = app.rank_bins;
    let fresh: Vec<_> = app
        .selected_traces
        .iter()
        .filter_map(|name| {
            let key = (name.clone(), run_keys.clone(), bins, ties);
            if app.rank_cache.contains_key(&key) {
                return None;
            }
            chains_for(app, name).map(|c| (key, rank_histograms(&c, bins, ties)))
        })
        .collect();
    app.rank_cache.extend(fresh);

    let names = app.selected_traces.clone();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for name in &names {
            ui.add_space(8.0);
            ui.heading(name);
            let key = (name.clone(), run_keys.clone(), bins, ties);
            let Some(h) = app.rank_cache.get(&key) else {
                ui.label(RichText::new("Not numeric in all selected runs.").weak());
                continue;
            };
            let shown = h.counts.len().min(MAX_SERIES);
            let mut fig = Figure {
                link_x: true,
                link_y: true,
                ..Default::default()
            };
            for (c, counts) in h.counts.iter().take(shown).enumerate() {
                let x_label = if c + 1 == shown {
                    format!("Rank bin (of {bins})")
                } else {
                    String::new()
                };
                let mut panel = Panel::new(x_label, "Count")
                    .with(Item::YSpan {
                        name: String::new(),
                        from: h.band.0,
                        to: h.band.1,
                        paint: Paint::Neutral,
                        opacity: 0.15,
                    })
                    .with(Item::hline("", h.expected, Dash::Dashed))
                    .with(Item::Bars {
                        name: run_names[c].clone(),
                        bars: counts
                            .iter()
                            .enumerate()
                            .map(|(b, &n)| plot::Bar {
                                x: b as f64 + 0.5,
                                height: n,
                                width: 0.9,
                                label: None,
                            })
                            .collect(),
                        paint: Paint::Series(c),
                    });
                panel.title = Some(run_names[c].clone());
                panel.height = Some(110.0);
                fig.panels.push(panel);
            }
            plot_ui::show(
                ui,
                ("rank", name.as_str()),
                &format!("Rank histograms of {name}"),
                &fig,
            );
        }
    });
}

/// Points for a step plot that holds `y[i]` from `x[i]` to `x[i + 1]`.
fn steps(x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(2 * x.len());
    for i in 0..x.len() {
        out.push([x[i], y[i]]);
        if let Some(&next) = x.get(i + 1) {
            out.push([next, y[i]]);
        }
    }
    out
}

fn rank_ecdf_view(
    ui: &mut Ui,
    app: &mut App,
    run_keys: &RunsKey,
    run_names: &[String],
    n_min: usize,
    ties: Ties,
) {
    let k = app
        .ecdf_points
        .unwrap_or(n_min.min(200))
        .clamp(2, n_min.max(2));
    let prob = app.ecdf_prob;
    let gamma_key = (n_min, run_names.len(), k, prob.to_bits());
    let gamma = *app.gamma_cache.entry(gamma_key).or_insert_with(|| {
        lumberjack_core::ecdf::simultaneous_gamma(
            n_min,
            run_names.len(),
            k,
            prob,
            lumberjack_core::ecdf::DEFAULT_SIMULATIONS,
            lumberjack_core::ecdf::SEED,
        )
    });
    let fresh: Vec<_> = app
        .selected_traces
        .iter()
        .filter_map(|name| {
            let key = (name.clone(), run_keys.clone(), k, gamma.to_bits(), ties);
            if app.ecdf_cache.contains_key(&key) {
                return None;
            }
            chains_for(app, name).map(|c| (key, ecdf_difference_with_gamma(&c, k, gamma, ties)))
        })
        .collect();
    app.ecdf_cache.extend(fresh);

    let error = ui.visuals().error_fg_color;
    let names = app.selected_traces.clone();
    let band_label = format!("{:.1}% simultaneous band", prob * 100.0);
    egui::ScrollArea::vertical().show(ui, |ui| {
        for name in &names {
            ui.add_space(8.0);
            ui.heading(name);
            let key = (name.clone(), run_keys.clone(), k, gamma.to_bits(), ties);
            let Some(d) = app.ecdf_cache.get(&key) else {
                ui.label(RichText::new("Not numeric in all selected runs.").weak());
                continue;
            };
            let leaving: Vec<&str> = d
                .outside
                .iter()
                .zip(run_names)
                .filter(|(o, _)| **o)
                .map(|(_, n)| n.as_str())
                .collect();
            if leaving.is_empty() {
                ui.label(RichText::new(format!("All runs stay inside the {band_label}.")).weak());
            } else {
                ui.colored_label(
                    error,
                    format!("⚠ Outside the {band_label}: {}", leaving.join(", ")),
                );
            }

            let band_lo: Vec<[f64; 2]> = steps(&d.z, &d.lower);
            let band_hi: Vec<[f64; 2]> = steps(&d.z, &d.upper);
            let mut panel = Panel::new("Fractional rank", "ECDF − uniform")
                .with(Item::Band {
                    name: band_label.clone(),
                    x: band_lo.iter().map(|p| p[0]).collect(),
                    lo: band_lo.iter().map(|p| p[1]).collect(),
                    hi: band_hi.iter().map(|p| p[1]).collect(),
                    paint: Paint::Neutral,
                    opacity: 0.25,
                })
                .with(Item::hline("", 0.0, Dash::Solid));
            for (c, diff) in d.diff.iter().take(MAX_SERIES).enumerate() {
                panel.items.push(Item::line(
                    run_names[c].clone(),
                    steps(&d.z, diff),
                    Paint::Series(c),
                ));
            }
            panel.legend = true;
            panel.height = Some(240.0);
            plot_ui::show(
                ui,
                ("ecdf", name.as_str()),
                &format!("Rank ECDF difference of {name}"),
                &Figure::single(panel),
            );
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new(format!(
                "K = {k} evaluation points, {} draws per run, pointwise level γ = {gamma:.2e} \
                 (calibrated by {} null simulations).",
                n_min,
                lumberjack_core::ecdf::DEFAULT_SIMULATIONS
            ))
            .weak(),
        );
    });
}

pub fn joint(ui: &mut Ui, app: &mut App) {
    if app.selected_traces.len() != 2 {
        ui.label(
            RichText::new(
                "Select exactly two traces (Ctrl/⌘-click) to see their joint distribution.",
            )
            .weak(),
        );
        return;
    }
    let (a, b) = (&app.selected_traces[0], &app.selected_traces[1]);
    let runs = app.active_runs();
    too_many_note(ui, runs.len(), MAX_SCATTER_SERIES);
    let mut panel = Panel::new(a.clone(), b.clone());
    panel.legend = runs.len() > 1;
    let mut unsupported = false;
    for (i, run) in runs.iter().take(MAX_SCATTER_SERIES).enumerate() {
        let (Some(ia), Some(ib)) = (run.trace_index(a), run.trace_index(b)) else {
            continue;
        };
        let (Some(xa), Some(xb)) = (run.kept(ia), run.kept(ib)) else {
            unsupported = true;
            continue;
        };
        // Thin to keep the scatter readable and fast.
        let stride = (xa.len() / 4000).max(1);
        panel.items.push(Item::Points {
            name: run.log.name.clone(),
            points: xa
                .iter()
                .zip(xb)
                .step_by(stride)
                .map(|(&x, &y)| [x, y])
                .collect(),
            paint: Paint::Series(i),
            radius: 2.0,
            marker: Marker::Circle,
            opacity: 0.6,
        });
    }
    let title = format!("Joint marginal of {a} and {b}");
    plot_ui::show(ui, "joint", &title, &Figure::single(panel));
    if unsupported {
        ui.label(RichText::new("Joint plots of categorical traces are not supported yet.").weak());
    }
}

pub fn convergence(ui: &mut Ui, app: &mut App) {
    let (check_runs, pairing_note) = app.check_runs();
    let n_runs = check_runs.len();
    let has_trees = check_runs.iter().any(|(_, t)| t.is_some());
    let n_log_runs = if app.runs.is_empty() {
        0
    } else {
        app.active_runs().len()
    };
    if n_runs < 2 {
        ui.label(
            RichText::new(
                "Convergence diagnostics compare independent runs. Load two or more log or tree files \
                 and select the logs (Ctrl/⌘-click) in the file list.",
            )
            .weak(),
        );
        return;
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading(format!("Agreement between runs (convenience) — {n_runs} runs"));
        ui.label(
            RichText::new(
                "Fabreti & Höhna (2022): every run must reach the minimum ESS for the chosen precision, \
                 and every pair of runs must pass a Kolmogorov–Smirnov test calibrated for that ESS. \
                 With tree files, each split's presence must also reach that ESS, and split frequencies \
                 must agree between runs within the difference expected at that ESS.",
            )
            .weak(),
        );
        if let Some(note) = &pairing_note {
            ui.label(RichText::new(note).color(ui.visuals().warn_fg_color));
        }
        ui.horizontal(|ui| {
            ui.label("Precision");
            ui.add(egui::DragValue::new(&mut app.check.precision).range(0.001..=0.1).speed(0.001));
            ui.label(format!("(minimum ESS {})", lumberjack_core::convenience::min_ess(app.check.precision).round()));
            ui.separator();
            ui.checkbox(&mut app.check.auto_burnin, "Automatic burn-in");
            ui.add_enabled(
                !app.check.auto_burnin,
                egui::Slider::new(&mut app.check.burnin, 0.0..=0.9).text("of samples"),
            );
            if has_trees
                && ui
                    .checkbox(&mut app.check.splits_in_both_only, "Only splits seen in both runs")
                    .on_hover_text(
                        "Compare only splits present in both runs, as convenience does. \
                         Off: a split missing from one run counts as frequency 0 there, \
                         so splits found by only one run are compared too.",
                    )
                    .changed()
            {
                app.check.report = None;
                app.check.report_pending = false;
            }
            if ui.button("Run check").clicked() {
                app.start_check(ui.ctx());
                app.check.report_pending = true;
            }
        });
        if app.check.report.is_none() && !app.check.report_pending {
            app.start_check(ui.ctx());
            app.check.report_pending = true;
        }
        if app.check.report_pending && app.check.report.is_none() {
            ui.spinner();
        }
        match &app.check.report {
            Some(Ok(r)) => {
                app.check.report_pending = false;
                convenience_report(ui, r);
            }
            Some(Err(e)) => {
                app.check.report_pending = false;
                ui.colored_label(ui.visuals().error_fg_color, format!("⚠ Could not run the check: {e}"));
            }
            None => {}
        }

        if n_log_runs < 2 {
            return;
        }
        ui.add_space(16.0);
        ui.separator();
        ui.heading("Rank-normalized R-hat and bulk/tail ESS");
        ui.label(
            RichText::new(
                "Vehtari et al. (2021). Uses each file's burn-in from the file list. R-hat > 1.01 indicates the runs have not mixed.",
            )
            .weak(),
        );
        if app.check.rhat.is_none() && !app.check.rhat_pending {
            app.start_rhat(ui.ctx());
            app.check.rhat_pending = true;
        }
        match &app.check.rhat {
            None => {
                ui.spinner();
            }
            Some(rows) => {
                app.check.rhat_pending = false;
                rhat_table(ui, rows);
            }
        }
    });
}

fn convenience_report(ui: &mut Ui, r: &Report) {
    ui.add_space(8.0);
    if r.converged() {
        ui.label(RichText::new("ACHIEVED CONVERGENCE").strong().size(16.0));
    } else {
        ui.label(
            RichText::new("⚠ FAILED CONVERGENCE")
                .strong()
                .size(16.0)
                .color(ui.visuals().error_fg_color),
        );
    }
    if r.burnin_failed {
        ui.label("No burn-in up to 50% made the first and last 20% of each run agree.");
    }
    ui.label(format!(
        "Burn-in {:.0}% of samples · minimum ESS {} · KS threshold {:.4}",
        r.burnin * 100.0,
        r.min_ess,
        r.ks_threshold
    ));
    if !r.constant.is_empty() {
        ui.label(
            RichText::new(format!(
                "Excluded (no variation): {}",
                r.constant.join(", ")
            ))
            .weak(),
        );
    }

    if let Some(t) = &r.trees {
        tree_report(ui, r, t);
    }
    if r.parameters.is_empty() {
        return;
    }
    ui.add_space(10.0);
    ui.strong("Parameters");
    let pairs = r.pairs();
    ui.add_space(6.0);
    let error = ui.visuals().error_fg_color;
    TableBuilder::new(ui)
        .id_salt("convenience")
        .striped(true)
        .vscroll(false)
        .column(Column::auto().at_least(160.0))
        .columns(
            Column::auto().at_least(80.0),
            r.run_names.len() + pairs.len(),
        )
        .header(20.0, |mut h| {
            h.col(|ui| {
                ui.strong("Parameter");
            });
            for n in &r.run_names {
                h.col(|ui| {
                    ui.strong(format!("ESS {n}"));
                });
            }
            for (a, b) in &pairs {
                h.col(|ui| {
                    ui.strong(format!("KS {}–{}", a + 1, b + 1));
                });
            }
        })
        .body(|body| {
            body.rows(18.0, r.parameters.len(), |mut row| {
                let p = &r.parameters[row.index()];
                row.col(|ui| {
                    ui.label(&p.name);
                });
                for &e in &p.ess {
                    row.col(|ui| {
                        if e >= r.min_ess {
                            ui.label(fmt_ess(e));
                        } else {
                            ui.colored_label(error, format!("{} ⚠", fmt_ess(e)));
                        }
                    });
                }
                for &d in &p.ks {
                    row.col(|ui| {
                        if d <= r.ks_threshold {
                            ui.label(format!("{d:.4}"));
                        } else {
                            ui.colored_label(error, format!("{d:.4} ⚠"));
                        }
                    });
                }
            });
        });
}

fn rhat_table(ui: &mut Ui, rows: &[(String, Convergence)]) {
    let error = ui.visuals().error_fg_color;
    TableBuilder::new(ui)
        .id_salt("rhat")
        .striped(true)
        .vscroll(false)
        .column(Column::auto().at_least(160.0))
        .columns(Column::auto().at_least(90.0), 3)
        .header(20.0, |mut h| {
            for t in ["Parameter", "R-hat", "Bulk ESS", "Tail ESS"] {
                h.col(|ui| {
                    ui.strong(t);
                });
            }
        })
        .body(|body| {
            body.rows(18.0, rows.len(), |mut row| {
                let (name, c) = &rows[row.index()];
                row.col(|ui| {
                    ui.label(name);
                });
                row.col(|ui| {
                    if c.rhat > 1.01 {
                        ui.colored_label(error, format!("{:.4} ⚠", c.rhat));
                    } else {
                        ui.label(if c.rhat.is_finite() {
                            format!("{:.4}", c.rhat)
                        } else {
                            "NaN".into()
                        });
                    }
                });
                row.col(|ui| {
                    ui.label(fmt_ess(c.ess_bulk));
                });
                row.col(|ui| {
                    ui.label(fmt_ess(c.ess_tail));
                });
            });
        });
}

/// Both sides of a split: the smaller one (for display) and a full label.
fn split_label(taxa: &[String], bits: &lumberjack_core::trees::Bits) -> (String, String) {
    let (mut inside, mut outside) = (Vec::new(), Vec::new());
    for (k, name) in taxa.iter().enumerate() {
        if lumberjack_core::trees::bits_contains(bits, k) {
            inside.push(name.as_str());
        } else {
            outside.push(name.as_str());
        }
    }
    let short = if inside.len() <= outside.len() {
        inside.join(", ")
    } else {
        outside.join(", ")
    };
    (
        short,
        format!("{}\n|\n{}", inside.join(", "), outside.join(", ")),
    )
}

fn split_sides(t: &TreeReport, i: usize) -> (String, String) {
    split_label(&t.taxa, &t.splits[i])
}

fn tree_report(ui: &mut Ui, r: &Report, t: &TreeReport) {
    let error = ui.visuals().error_fg_color;
    let pairs = r.pairs();
    let ess_fail = t.ess_failures(r.min_ess);
    let diff_fail = t.comparison_failures();

    ui.add_space(10.0);
    ui.strong(format!(
        "Splits — {} taxa, {} distinct splits",
        t.taxa.len(),
        t.splits.len()
    ));
    for (run, name) in r.run_names.iter().enumerate() {
        let (high, low) = t.excluded(run);
        let checked = t.ess[run].iter().filter(|e| e.is_some()).count();
        let failing = ess_fail.iter().filter(|(_, rr)| *rr == run).count();
        let line = format!(
            "{name}: {} trees after burn-in · {checked} splits with frequency in [0.025, 0.975] checked for ESS · \
             {} above 0.975 and {} below 0.025 not checked",
            t.trees_used[run],
            high.len(),
            low.len()
        );
        if failing > 0 {
            ui.colored_label(
                error,
                format!("⚠ {line} · {failing} below ESS {}", r.min_ess),
            );
        } else {
            ui.label(line);
        }
    }
    for (p, (a, b)) in pairs.iter().enumerate() {
        let n = diff_fail.iter().filter(|(q, _)| *q == p).count();
        let compared = t.comparisons[p]
            .iter()
            .filter(|c| c.threshold.is_some())
            .count();
        let line = format!(
            "{} vs {}: {compared} split frequencies compared",
            r.run_names[*a], r.run_names[*b]
        );
        if n > 0 {
            ui.colored_label(
                error,
                format!("⚠ {line} · {n} differ by more than expected"),
            );
        } else {
            ui.label(line);
        }
    }

    // Difference against mean frequency, with the threshold curve.
    ui.add_space(6.0);
    let thresholds =
        lumberjack_core::convenience::expected_diff_thresholds(r.min_ess.round() as usize);
    let curve = thresholds
        .iter()
        .enumerate()
        .map(|(k, &v)| [(k + 1) as f64 / 100.0, v])
        .collect();
    let (mut pass, mut fail): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (Vec::new(), Vec::new());
    for cs in &t.comparisons {
        for c in cs.iter().filter(|c| c.threshold.is_some()) {
            if c.failed() { &mut fail } else { &mut pass }.push([c.mean, c.diff]);
        }
    }
    let mut panel = Panel::new("Mean split frequency", "Difference between runs")
        .with(Item::Line {
            name: format!("Threshold (ESS {})", r.min_ess.round()),
            points: curve,
            paint: Paint::Neutral,
            width: 1.5,
            dash: Dash::Dashed,
        })
        .with(Item::Points {
            name: "Within threshold".into(),
            points: pass,
            paint: Paint::Series(0),
            radius: 3.0,
            marker: Marker::Circle,
            opacity: 1.0,
        })
        .with(Item::Points {
            name: "Above threshold".into(),
            points: fail,
            paint: Paint::Error,
            radius: 5.0,
            marker: Marker::Cross,
            opacity: 1.0,
        });
    panel.legend = true;
    panel.height = Some(220.0);
    plot_ui::show(
        ui,
        "split_diffs",
        "Split frequency differences",
        &Figure::single(panel),
    );

    // Splits, worst first: failed comparisons, then lowest ESS.
    let worst_ess = |i: usize| {
        t.ess
            .iter()
            .filter_map(|e| e[i])
            .fold(f64::INFINITY, f64::min)
    };
    let fails = |i: usize| {
        t.comparisons
            .iter()
            .flatten()
            .filter(|c| c.split == i && c.failed())
            .count()
    };
    let mut order: Vec<usize> = (0..t.splits.len()).collect();
    order.sort_by(|&a, &b| {
        fails(b)
            .cmp(&fails(a))
            .then(worst_ess(a).total_cmp(&worst_ess(b)))
    });
    let diff_of = |p: usize, i: usize| t.comparisons[p].iter().find(|c| c.split == i);

    let n = r.run_names.len();
    ui.add_space(6.0);
    ui.label(
        RichText::new(
            r.run_names
                .iter()
                .enumerate()
                .map(|(i, name)| format!("{} = {name}", i + 1))
                .collect::<Vec<_>>()
                .join(" · "),
        )
        .weak(),
    );
    egui::ScrollArea::horizontal()
        .id_salt("split_table_scroll")
        .show(ui, |ui| {
            TableBuilder::new(ui)
                .id_salt("split_table")
                .striped(true)
                .vscroll(true)
                .max_scroll_height(360.0)
                .column(
                    Column::initial(260.0)
                        .at_least(120.0)
                        .clip(true)
                        .resizable(true),
                )
                .columns(Column::auto().at_least(64.0), 2 * n + pairs.len())
                .header(20.0, |mut h| {
                    h.col(|ui| {
                        ui.strong("Split (smaller side)");
                    });
                    for (i, name) in r.run_names.iter().enumerate() {
                        h.col(|ui| {
                            ui.strong(format!("Freq {}", i + 1)).on_hover_text(name);
                        });
                    }
                    for (i, name) in r.run_names.iter().enumerate() {
                        h.col(|ui| {
                            ui.strong(format!("ESS {}", i + 1)).on_hover_text(name);
                        });
                    }
                    for (a, b) in &pairs {
                        h.col(|ui| {
                            ui.strong(format!("Δ {}–{}", a + 1, b + 1));
                        });
                    }
                })
                .body(|body| {
                    body.rows(18.0, order.len(), |mut row| {
                        let i = order[row.index()];
                        let (short, full) = split_sides(t, i);
                        row.col(|ui| {
                            ui.label(short).on_hover_text(full);
                        });
                        for f in &t.frequencies {
                            row.col(|ui| {
                                ui.label(format!("{:.3}", f[i]));
                            });
                        }
                        for e in &t.ess {
                            row.col(|ui| match e[i] {
                                Some(v) if v < r.min_ess || v.is_nan() => {
                                    ui.colored_label(error, format!("{} ⚠", fmt_ess(v)));
                                }
                                Some(v) => {
                                    ui.label(fmt_ess(v));
                                }
                                None => {
                                    ui.label(RichText::new("—").weak()).on_hover_text(
                                        "Frequency outside [0.025, 0.975]: ESS not checked",
                                    );
                                }
                            });
                        }
                        for p in 0..pairs.len() {
                            row.col(|ui| match diff_of(p, i) {
                                Some(c) if c.failed() => {
                                    ui.colored_label(error, format!("{:.3} ⚠", c.diff))
                                        .on_hover_text(format!(
                                            "Threshold {:.3} at mean frequency {:.2}",
                                            c.threshold.unwrap_or(f64::NAN),
                                            c.mean
                                        ));
                                }
                                Some(c) => {
                                    ui.label(format!("{:.3}", c.diff));
                                }
                                None => {
                                    ui.label(RichText::new("—").weak());
                                }
                            });
                        }
                    });
                });
        });
}

pub fn splits(ui: &mut Ui, app: &mut App) {
    let files: Vec<(u64, std::sync::Arc<lumberjack_core::TreeSample>)> = app
        .split_tree_files()
        .iter()
        .map(|f| (f.id, f.sample.clone()))
        .collect();
    if files.is_empty() {
        ui.label(
            RichText::new(
                "Load tree files (e.g. .trees, .t) to see split frequencies. With parameter logs loaded, \
                 tree files are paired with the selected logs by name (run_1.log and run_1.trees).",
            )
            .weak(),
        );
        return;
    }
    if let Some(other) = files.iter().find(|(_, s)| s.taxa != files[0].1.taxa) {
        ui.colored_label(
            ui.visuals().error_fg_color,
            format!(
                "⚠ {} and {} have different taxa.",
                files[0].1.name, other.1.name
            ),
        );
        return;
    }
    let ids: Vec<u64> = files.iter().map(|(id, _)| *id).collect();
    let samples: Vec<&lumberjack_core::TreeSample> =
        files.iter().map(|(_, s)| s.as_ref()).collect();
    let n_min = samples.iter().map(|s| s.len()).min().unwrap_or(0);
    let names: Vec<String> = samples.iter().map(|s| s.name.clone()).collect();
    let v = &mut app.splits_view;

    egui::ScrollArea::vertical().show(ui, |ui| {
        if samples.len() >= 2 {
            ui.heading("Average standard deviation of split frequencies (ASDSF)");
            ui.label(
                RichText::new(
                    "Standard deviation of each split's frequency across runs, averaged over splits; computed as \
                     MrBayes does at each point from the trees sampled so far, minus a relative burn-in. \
                     Values below 0.01 are commonly read as good agreement between runs.",
                )
                .weak(),
            );
            ui.horizontal(|ui| {
                ui.label("Relative burn-in");
                ui.add(percent(&mut v.relative_burnin, 0.0..=0.9));
                ui.label("Minimum split frequency");
                ui.add(egui::DragValue::new(&mut v.min_freq).range(0.0..=0.5).speed(0.005).max_decimals(3));
            });
            let key: SplitsKey = (ids.clone(), [v.relative_burnin.to_bits(), v.min_freq.to_bits(), 0]);
            if app.asdsf_cache.as_ref().is_none_or(|(k, _)| *k != key) {
                let at = lumberjack_core::splitfreq::even_points(n_min, 200);
                let settings = lumberjack_core::splitfreq::AsdsfSettings {
                    relative_burnin: v.relative_burnin,
                    min_freq: v.min_freq,
                };
                app.asdsf_cache = Some((key, lumberjack_core::splitfreq::asdsf_trace(&samples, &at, settings)));
            }
            let points = &app.asdsf_cache.as_ref().unwrap().1;
            if let Some(last) = points.last() {
                let text = format!(
                    "Final ASDSF {:.4} (largest SD {:.4}, {} splits, {} trees per run)",
                    last.asdsf, last.max_sd, last.splits, last.trees
                );
                if last.asdsf < 0.01 {
                    ui.label(text);
                } else {
                    let note = if last.asdsf < 0.05 { "above 0.01" } else { "above 0.05" };
                    ui.colored_label(ui.visuals().warn_fg_color, format!("⚠ {text} — {note}"));
                }
            }
            let mut panel = Panel::new("State", "SD of split frequencies")
                .with(Item::hline("0.01", 0.01, Dash::Dashed))
                .with(Item::hline("0.05", 0.05, Dash::Dotted))
                .with(Item::line("ASDSF", points.iter().map(|p| [p.state as f64, p.asdsf]).collect(), Paint::Series(0)))
                .with(Item::Line {
                    name: "Largest SD".into(),
                    points: points.iter().map(|p| [p.state as f64, p.max_sd]).collect(),
                    paint: Paint::Series(1),
                    width: 1.5,
                    dash: Dash::Solid,
                });
            panel.legend = true;
            panel.height = Some(220.0);
            plot_ui::show(ui, "asdsf", "ASDSF", &Figure::single(panel));
            ui.add_space(12.0);
        } else {
            ui.label(RichText::new("ASDSF compares runs: load two or more tree files.").weak());
        }

        ui.heading("Split frequencies over time");
        ui.label(
            RichText::new(
                "The most variable splits (largest SD of their window frequencies), as in RWTY. \
                 Sliding: frequency within each window of trees. Cumulative: frequency from the first kept \
                 tree up to the end of each window; flat lines mean the estimate has settled.",
            )
            .weak(),
        );
        let auto_window = (n_min / 50).max(1);
        ui.horizontal(|ui| {
            ui.selectable_value(&mut v.cumulative, false, "Sliding window");
            ui.selectable_value(&mut v.cumulative, true, "Cumulative");
            ui.separator();
            ui.label("Burn-in");
            ui.add(percent(&mut v.trace_burnin, 0.0..=0.9));
            let mut automatic = v.window.is_none();
            if ui.checkbox(&mut automatic, "Automatic window").changed() {
                v.window = (!automatic).then_some(auto_window);
            }
            match &mut v.window {
                Some(w) => {
                    ui.add(egui::DragValue::new(w).range(1..=n_min.max(1)).suffix(" trees"));
                }
                None => {
                    ui.label(RichText::new(format!("{auto_window} trees")).weak());
                }
            }
            ui.label("Splits shown");
            ui.add(egui::DragValue::new(&mut v.top).range(1..=MAX_SERIES));
        });
        let window = v.window.unwrap_or(auto_window);
        let key: SplitsKey = (ids.clone(), [v.trace_burnin.to_bits(), window as u64, 1]);
        if app.traces_cache.as_ref().is_none_or(|(k, _)| *k != key) {
            app.traces_cache = Some((key, lumberjack_core::splitfreq::split_traces(&samples, v.trace_burnin, window)));
        }
        let t = &app.traces_cache.as_ref().unwrap().1;
        let order: Vec<usize> = t.by_variability().into_iter().take(v.top).collect();
        let colors: Vec<Color32> = (0..order.len()).map(|i| palette::series(ui, i)).collect();
        for (k, &i) in order.iter().enumerate() {
            let (short, full) = split_label(&samples[0].taxa, &t.splits[i]);
            ui.horizontal(|ui| {
                swatch(ui, colors[k]);
                ui.label(format!("SD {:.3}", t.variability(i)));
                ui.add(egui::Label::new(short).truncate()).on_hover_text(full);
            });
        }
        let cumulative = v.cumulative;
        let mut fig = Figure { link_x: true, link_y: true, ..Default::default() };
        for (r, name) in names.iter().enumerate() {
            if t.states[r].is_empty() {
                ui.label(RichText::new(format!("{name}: too few trees after burn-in for one window.")).weak());
                continue;
            }
            let mut panel = Panel::new("State", "Split frequency");
            panel.title = Some(name.clone());
            panel.include_y = vec![0.0, 1.0];
            panel.height = Some(180.0);
            panel.legend = fig.panels.is_empty();
            for (k, &i) in order.iter().enumerate() {
                let ys = if cumulative { &t.cumulative[r][i] } else { &t.sliding[r][i] };
                let (short, _) = split_label(&samples[0].taxa, &t.splits[i]);
                let short = if short.chars().count() > 40 {
                    format!("{}…", short.chars().take(40).collect::<String>())
                } else {
                    short
                };
                panel.items.push(Item::Line {
                    name: format!("split {}: {short}", k + 1),
                    points: t.states[r].iter().zip(ys).map(|(&x, &y)| [x as f64, y]).collect(),
                    paint: Paint::Series(k),
                    width: 1.5,
                    dash: Dash::Solid,
                });
            }
            fig.panels.push(panel);
        }
        let kind = if cumulative { "Cumulative" } else { "Sliding-window" };
        plot_ui::show(ui, "split_traces", &format!("{kind} split frequencies"), &fig);
    });
}

/// A drag value editing a fraction, shown as a percentage.
fn percent(value: &mut f64, range: std::ops::RangeInclusive<f64>) -> egui::DragValue<'_> {
    egui::DragValue::new(value)
        .range(range)
        .speed(0.005)
        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
        .custom_parser(|s| {
            s.trim_end_matches('%')
                .trim()
                .parse::<f64>()
                .ok()
                .map(|v| v / 100.0)
        })
}

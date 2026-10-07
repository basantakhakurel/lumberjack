//! Drawing [`Figure`]s with egui_plot, and exporting them.
//!
//! Every figure drawn during a frame is also recorded, so the export dialog
//! can offer exactly what the current tab shows.

use egui::{Color32, Ui};
use egui_plot::{
    Axis, BarChart, FilledArea, HLine, Legend, Line, LineStyle, MarkerShape, Plot, Points, Span,
};
use lumberjack_plot::export::ExportOptions;
use lumberjack_plot::{Dash, Figure, Format, Item, Marker, Rgba, Theme};

/// Figures drawn in the current frame, as (title, figure).
#[derive(Clone, Default)]
struct Recorded(Vec<(String, Figure)>);

fn recorded_id() -> egui::Id {
    egui::Id::new("lumberjack_plot_recorded_figures")
}

/// Forget figures recorded in the previous frame.
pub fn begin_frame(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(recorded_id(), Recorded::default()));
}

/// Figures drawn so far in this frame.
pub fn recorded(ctx: &egui::Context) -> Vec<(String, Figure)> {
    ctx.data(|d| d.get_temp::<Recorded>(recorded_id()))
        .unwrap_or_default()
        .0
}

pub fn ui_theme(ui: &Ui) -> Theme {
    if ui.visuals().dark_mode {
        Theme::Dark
    } else {
        Theme::Light
    }
}

fn color(c: Rgba, opacity: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(c.0, c.1, c.2, (opacity.clamp(0.0, 1.0) * 255.0) as u8)
}

fn style(d: Dash) -> LineStyle {
    match d {
        Dash::Solid => LineStyle::Solid,
        Dash::Dashed => LineStyle::dashed_loose(),
        Dash::Dotted => LineStyle::dotted_loose(),
    }
}

/// Draw `fig` and record it for export under `title`. Panels without a
/// preferred height share the remaining space.
pub fn show(
    ui: &mut Ui,
    id: impl std::hash::Hash + std::fmt::Debug + Copy,
    title: &str,
    fig: &Figure,
) {
    ui.ctx().data_mut(|d| {
        d.get_temp_mut_or_default::<Recorded>(recorded_id())
            .0
            .push((title.to_string(), fig.clone()))
    });
    let colors = ui_theme(ui).colors();
    if let Some(t) = &fig.title {
        ui.strong(t);
    }
    let flexible = fig
        .panels
        .iter()
        .filter(|p| p.height.is_none())
        .count()
        .max(1) as f32;
    let fixed: f32 = fig.panels.iter().filter_map(|p| p.height).sum();
    let title_space = 22.0 * fig.panels.iter().filter(|p| p.title.is_some()).count() as f32;
    let share = ((ui.available_height() - fixed - title_space) / flexible).max(140.0);
    let link = egui::Id::new((id, "link"));

    for (i, panel) in fig.panels.iter().enumerate() {
        if let Some(t) = &panel.title {
            ui.label(t);
        }
        let mut plot = Plot::new((id, i))
            .height(panel.height.unwrap_or(share))
            .x_axis_label(panel.x_label.clone())
            .y_axis_label(panel.y_label.clone())
            .allow_scroll(false);
        if fig.link_x || fig.link_y {
            plot = plot.link_axis(link, [fig.link_x, fig.link_y]);
        }
        for &x in &panel.include_x {
            plot = plot.include_x(x);
        }
        for &y in &panel.include_y {
            plot = plot.include_y(y);
        }
        if panel.legend {
            plot = plot.legend(Legend::default().follow_insertion_order(true));
        }
        plot.show(ui, |p| {
            for item in &panel.items {
                match item {
                    Item::Line {
                        name,
                        points,
                        paint,
                        width,
                        dash,
                    } => {
                        p.line(
                            Line::new(name.clone(), points.clone())
                                .color(color(paint.resolve(&colors), 1.0))
                                .width(*width)
                                .style(style(*dash)),
                        );
                    }
                    Item::Points {
                        name,
                        points,
                        paint,
                        radius,
                        marker,
                        opacity,
                    } => {
                        let shape = match marker {
                            Marker::Circle => MarkerShape::Circle,
                            Marker::Cross => MarkerShape::Cross,
                        };
                        p.points(
                            Points::new(name.clone(), points.clone())
                                .color(color(paint.resolve(&colors), *opacity))
                                .radius(*radius)
                                .shape(shape)
                                .filled(true),
                        );
                    }
                    Item::Bars { name, bars, paint } => {
                        let c = color(paint.resolve(&colors), 1.0);
                        let bars = bars
                            .iter()
                            .map(|b| {
                                let bar = egui_plot::Bar::new(b.x, b.height).width(b.width).fill(c);
                                match &b.label {
                                    Some(l) => bar.name(l),
                                    None => bar,
                                }
                            })
                            .collect();
                        p.bar_chart(BarChart::new(name.clone(), bars).color(c));
                    }
                    Item::Band {
                        name,
                        x,
                        lo,
                        hi,
                        paint,
                        opacity,
                    } => {
                        p.add(
                            FilledArea::new(name.clone(), x, lo, hi)
                                .fill_color(color(paint.resolve(&colors), *opacity)),
                        );
                    }
                    Item::HLine {
                        name,
                        y,
                        paint,
                        width,
                        dash,
                    } => {
                        p.hline(
                            HLine::new(name.clone(), *y)
                                .color(color(paint.resolve(&colors), 1.0))
                                .width(*width)
                                .style(style(*dash)),
                        );
                    }
                    Item::XSpan {
                        name,
                        from,
                        to,
                        paint,
                        opacity,
                    } => {
                        p.span(
                            Span::new(name.clone(), *from..=*to)
                                .fill(color(paint.resolve(&colors), *opacity)),
                        );
                    }
                    Item::YSpan {
                        name,
                        from,
                        to,
                        paint,
                        opacity,
                    } => {
                        p.span(
                            Span::new(name.clone(), *from..=*to)
                                .axis(Axis::Y)
                                .fill(color(paint.resolve(&colors), *opacity)),
                        );
                    }
                }
            }
        });
    }
}

/// State of the export dialog.
pub struct ExportDialog {
    pub figures: Vec<(String, Figure)>,
    pub selected: usize,
    pub format: Format,
    pub theme: Theme,
    pub width: f32,
    pub height: f32,
    pub scale: f32,
    pub status: Option<Result<String, String>>,
}

impl ExportDialog {
    pub fn new(figures: Vec<(String, Figure)>, theme: Theme) -> Self {
        let mut d = ExportDialog {
            figures,
            selected: 0,
            format: Format::Png,
            theme,
            width: 1000.0,
            height: 600.0,
            scale: 2.0,
            status: None,
        };
        d.fit_height();
        d
    }

    /// A height that gives each panel room, for the selected figure.
    fn fit_height(&mut self) {
        let panels = self
            .figures
            .get(self.selected)
            .map_or(1, |(_, f)| f.panels.len().max(1));
        self.height = (if panels == 1 {
            600.0
        } else {
            80.0 + 260.0 * panels as f32
        })
        .min(3000.0);
    }

    /// Draw the dialog; returns false once it should close.
    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let mut open = true;
        let mut close = false;
        egui::Window::new("Export figure")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                egui::Grid::new("export_grid")
                    .num_columns(2)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("Figure");
                        let before = self.selected;
                        egui::ComboBox::from_id_salt("export_figure")
                            .width(320.0)
                            .selected_text(
                                self.figures.get(self.selected).map_or("", |f| f.0.as_str()),
                            )
                            .show_ui(ui, |ui| {
                                for (i, (name, _)) in self.figures.iter().enumerate() {
                                    ui.selectable_value(&mut self.selected, i, name);
                                }
                            });
                        if self.selected != before {
                            self.fit_height();
                        }
                        ui.end_row();

                        ui.label("Format");
                        ui.horizontal(|ui| {
                            for f in Format::ALL {
                                ui.radio_value(&mut self.format, f, f.label());
                            }
                        });
                        ui.end_row();

                        ui.label("Theme");
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut self.theme, Theme::Light, "Light");
                            ui.radio_value(&mut self.theme, Theme::Dark, "Dark");
                        });
                        ui.end_row();

                        ui.label("Size");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.width)
                                    .range(300.0..=6000.0)
                                    .suffix(" px"),
                            );
                            ui.label("×");
                            ui.add(
                                egui::DragValue::new(&mut self.height)
                                    .range(200.0..=6000.0)
                                    .suffix(" px"),
                            );
                        });
                        ui.end_row();

                        if self.format == Format::Png {
                            ui.label("Resolution");
                            ui.horizontal(|ui| {
                                for s in [1.0, 2.0, 3.0] {
                                    ui.radio_value(&mut self.scale, s, format!("{s}×"));
                                }
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} × {} pixels",
                                        (self.width * self.scale).round(),
                                        (self.height * self.scale).round()
                                    ))
                                    .weak(),
                                );
                            });
                            ui.end_row();
                        }
                    });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Save…").clicked() {
                        self.save();
                    }
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                });
                match &self.status {
                    Some(Ok(msg)) => {
                        ui.label(msg);
                    }
                    Some(Err(e)) => {
                        ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {e}"));
                    }
                    None => {}
                }
            });
        open && !close
    }

    fn save(&mut self) {
        let Some((name, _)) = self.figures.get(self.selected) else {
            return;
        };
        let ext = self.format.extension();
        let file_name = format!("{}.{ext}", sanitize(name));
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&file_name)
            .add_filter(self.format.label(), &[ext])
            .save_file()
        else {
            return;
        };
        self.status = Some(
            self.write(&path)
                .map(|()| format!("Saved {}", path.display())),
        );
    }

    /// Export the selected figure with the current settings to `path`.
    pub fn write(&self, path: &std::path::Path) -> Result<(), String> {
        let (_, fig) = self
            .figures
            .get(self.selected)
            .ok_or("no figure selected")?;
        let opts = ExportOptions {
            format: self.format,
            theme: self.theme,
            width: self.width,
            height: self.height,
            scale: self.scale,
        };
        let bytes = lumberjack_plot::export(fig, &opts)?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())
    }
}

/// A file name from a figure title.
fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "figure".into() } else { s }
}

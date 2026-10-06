//! Rendering a [`Figure`] to SVG.
//!
//! Panels are stacked vertically and share the figure's width. Text is
//! measured with the font that PNG/PDF export embeds (egui's Ubuntu Light),
//! so margins fit the labels exactly; standalone SVG viewers fall back to a
//! similar sans-serif if that font is not installed.

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::figure::{Dash, Figure, Item, Marker, Panel};
use crate::theme::{Rgba, Theme, ThemeColors};

pub const FONT_FAMILY: &str = "Ubuntu, 'Helvetica Neue', Arial, sans-serif";

const TICK_SIZE: f32 = 11.0;
const LABEL_SIZE: f32 = 12.0;
const TITLE_SIZE: f32 = 12.5;
const FIGURE_TITLE_SIZE: f32 = 14.0;
const LEGEND_SIZE: f32 = 11.0;
const OUTER: f32 = 14.0;
const PANEL_GAP: f32 = 14.0;

#[derive(Debug, Clone, Copy)]
pub struct SvgOptions {
    pub theme: Theme,
    /// Size in CSS pixels (1/96 in); PDF pages use the same size in points × 0.75.
    pub width: f32,
    pub height: f32,
}

/// Advance width of `text` at `size` px in the embedded font.
pub fn text_width(text: &str, size: f32) -> f32 {
    static FACE: OnceLock<Option<ttf_parser::Face<'static>>> = OnceLock::new();
    let face =
        FACE.get_or_init(|| ttf_parser::Face::parse(epaint_default_fonts::UBUNTU_LIGHT, 0).ok());
    let Some(face) = face else {
        return text.chars().count() as f32 * size * 0.55;
    };
    let scale = size / face.units_per_em() as f32;
    text.chars()
        .map(|c| {
            face.glyph_index(c)
                .and_then(|g| face.glyph_hor_advance(g))
                .map_or(size * 0.55, |a| a as f32 * scale)
        })
        .sum()
}

/// Tick positions and labels for a range, aiming at about `target` ticks.
pub fn ticks(lo: f64, hi: f64, target: usize) -> Vec<(f64, String)> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Vec::new();
    }
    let raw = (hi - lo) / target.max(2) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = mag
        * if norm < 1.5 {
            1.0
        } else if norm < 3.0 {
            2.0
        } else if norm < 7.0 {
            5.0
        } else {
            10.0
        };
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    let max_abs = lo.abs().max(hi.abs());
    let step_exp = step.log10().floor() as i32;
    (first..=last)
        .map(|k| {
            let v = k as f64 * step;
            let v = if v.abs() < step * 1e-9 { 0.0 } else { v };
            (v, format_tick(v, max_abs, step_exp))
        })
        .collect()
}

fn format_tick(v: f64, max_abs: f64, step_exp: i32) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if max_abs >= 1e6 || max_abs < 1e-3 {
        let e = max_abs.log10().floor() as i32;
        let decimals = (e - step_exp).max(0) as usize;
        let m = v / 10f64.powi(e);
        return format!("{m:.decimals$}e{e}");
    }
    let decimals = (-step_exp).max(0) as usize;
    format!("{v:.decimals$}")
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn dash_attr(d: Dash, width: f32) -> String {
    match d {
        Dash::Solid => String::new(),
        Dash::Dashed => format!(
            " stroke-dasharray=\"{} {}\"",
            6.0 * width.max(1.0),
            4.0 * width.max(1.0)
        ),
        Dash::Dotted => format!(
            " stroke-dasharray=\"0.1 {}\" stroke-linecap=\"round\"",
            3.0 * width.max(1.0)
        ),
    }
}

#[allow(clippy::too_many_arguments)] // position, size, color, anchor and extra attributes
fn text(
    out: &mut String,
    x: f32,
    y: f32,
    size: f32,
    fill: Rgba,
    anchor: &str,
    extra: &str,
    s: &str,
) {
    let _ = writeln!(
        out,
        r#"<text x="{x:.1}" y="{y:.1}" font-family="{FONT_FAMILY}" font-weight="300" font-size="{size}" fill="{}" text-anchor="{anchor}"{extra}>{}</text>"#,
        fill.hex(),
        escape(s)
    );
}

struct Area {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    x: (f64, f64),
    y: (f64, f64),
}

impl Area {
    fn px(&self, x: f64) -> f32 {
        self.left + ((x - self.x.0) / (self.x.1 - self.x.0)) as f32 * self.width
    }
    fn py(&self, y: f64) -> f32 {
        self.top + (1.0 - ((y - self.y.0) / (self.y.1 - self.y.0)) as f32) * self.height
    }
}

/// Render `fig` as a standalone SVG document.
pub fn render(fig: &Figure, opts: &SvgOptions) -> String {
    let c = opts.theme.colors();
    let (w, h) = (opts.width.max(200.0), opts.height.max(150.0));
    let mut out = String::new();
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"#
    );
    let _ = writeln!(
        out,
        r#"<rect width="100%" height="100%" fill="{}"/>"#,
        c.background.hex()
    );

    let mut top = OUTER;
    if let Some(title) = &fig.title {
        text(
            &mut out,
            OUTER,
            top + FIGURE_TITLE_SIZE,
            FIGURE_TITLE_SIZE,
            c.text,
            "start",
            "",
            title,
        );
        top += FIGURE_TITLE_SIZE + 10.0;
    }
    let n = fig.panels.len().max(1) as f32;
    let panel_h = (h - top - OUTER - PANEL_GAP * (n - 1.0)) / n;
    let bounds = fig.panel_bounds();

    // A common left margin so that stacked panels line up.
    let y_ticks: Vec<Vec<(f64, String)>> = fig
        .panels
        .iter()
        .zip(&bounds)
        .map(|(_, b)| ticks(b.1.0, b.1.1, ((panel_h / 45.0) as usize).clamp(2, 10)))
        .collect();
    let tick_w = y_ticks
        .iter()
        .flatten()
        .map(|(_, s)| text_width(s, TICK_SIZE))
        .fold(0.0, f32::max);
    let any_y_label = fig.panels.iter().any(|p| !p.y_label.is_empty());
    let left = OUTER + if any_y_label { LABEL_SIZE + 8.0 } else { 0.0 } + tick_w + 8.0;

    // Two passes: find the widest legend that must sit outside its plot,
    // then draw every panel with that right margin so stacked axes align.
    let draw = |out: &mut String, reserve: f32| {
        let mut needed: f32 = 0.0;
        for (i, (panel, b)) in fig.panels.iter().zip(&bounds).enumerate() {
            let y0 = top + i as f32 * (panel_h + PANEL_GAP);
            let frame = PanelFrame {
                left,
                top: y0,
                width: w - OUTER - left,
                height: panel_h,
                reserve,
            };
            needed = needed.max(render_panel(out, &c, panel, *b, &y_ticks[i], i, &frame));
        }
        needed
    };
    let reserve = draw(&mut String::new(), 0.0);
    draw(&mut out, reserve);
    out.push_str("</svg>\n");
    out
}

/// Where a panel goes, and how much width on its right is kept for legends
/// placed outside the plot.
struct PanelFrame {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    reserve: f32,
}

/// Draw one panel; returns the right margin its legend needs outside the
/// plot (0 if the legend fits inside).
fn render_panel(
    out: &mut String,
    c: &ThemeColors,
    panel: &Panel,
    bounds: crate::figure::Bounds,
    y_ticks: &[(f64, String)],
    index: usize,
    frame: &PanelFrame,
) -> f32 {
    let PanelFrame {
        left,
        top,
        width,
        height,
        reserve,
    } = *frame;
    let mut plot_top = top;
    if let Some(title) = &panel.title {
        text(
            out,
            left,
            top + TITLE_SIZE,
            TITLE_SIZE,
            c.text,
            "start",
            "",
            title,
        );
        plot_top += TITLE_SIZE + 8.0;
    }
    let bottom_space = TICK_SIZE
        + 8.0
        + if panel.x_label.is_empty() {
            0.0
        } else {
            LABEL_SIZE + 8.0
        };
    let mut a = Area {
        left,
        top: plot_top,
        width: width - reserve,
        height: (top + height - bottom_space - plot_top).max(20.0),
        x: bounds.0,
        y: bounds.1,
    };
    // Legend inside the plot if a corner is free of data, else to the right.
    let entries = if panel.legend {
        legend_entries(panel)
    } else {
        Vec::new()
    };
    let mut legend_at = None;
    let mut needed = 0.0;
    if !entries.is_empty() {
        let (bw, bh) = legend_size(&entries);
        // Corners are judged on the full width, so the choice does not depend
        // on the margin reserved by other panels.
        let full = Area { width, ..a };
        let (_, covered) = legend_corner(panel, &full, bw, bh);
        if covered > 0 && width - bw - 16.0 > 250.0 {
            needed = bw + 16.0;
            a.width = width - reserve.max(needed);
            legend_at = Some((a.left + a.width + 16.0, a.top));
        } else {
            legend_at = Some(legend_corner(panel, &a, bw, bh).0);
        }
    }
    let bottom = a.top + a.height;

    let x_ticks = ticks(a.x.0, a.x.1, ((width / 90.0) as usize).clamp(2, 12));
    for (v, _) in &x_ticks {
        let x = a.px(*v);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{bottom:.2}" stroke="{}" stroke-width="1"/>"#,
            a.top,
            c.grid.hex()
        );
    }
    for (v, _) in y_ticks {
        let y = a.py(*v);
        let _ = writeln!(
            out,
            r#"<line x1="{:.2}" y1="{y:.2}" x2="{:.2}" y2="{y:.2}" stroke="{}" stroke-width="1"/>"#,
            a.left,
            a.left + a.width,
            c.grid.hex()
        );
    }

    // Marks, clipped to the plot area.
    let _ = writeln!(
        out,
        r#"<clipPath id="clip{index}"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath><g clip-path="url(#clip{index})">"#,
        a.left, a.top, a.width, a.height
    );
    for item in &panel.items {
        render_item(out, c, item, &a);
    }
    out.push_str("</g>\n");

    let _ = writeln!(
        out,
        r#"<path d="M{:.2} {:.2}V{bottom:.2}H{:.2}" fill="none" stroke="{}" stroke-width="1"/>"#,
        a.left,
        a.top,
        a.left + a.width,
        c.axis.hex()
    );
    for (v, s) in &x_ticks {
        text(
            out,
            a.px(*v),
            bottom + TICK_SIZE + 4.0,
            TICK_SIZE,
            c.text_muted,
            "middle",
            "",
            s,
        );
    }
    for (v, s) in y_ticks {
        text(
            out,
            a.left - 6.0,
            a.py(*v) + TICK_SIZE * 0.35,
            TICK_SIZE,
            c.text_muted,
            "end",
            "",
            s,
        );
    }
    if !panel.x_label.is_empty() {
        text(
            out,
            a.left + a.width / 2.0,
            bottom + TICK_SIZE + LABEL_SIZE + 12.0,
            LABEL_SIZE,
            c.text_muted,
            "middle",
            "",
            &panel.x_label,
        );
    }
    if !panel.y_label.is_empty() {
        let (x, y) = (OUTER + LABEL_SIZE * 0.8, a.top + a.height / 2.0);
        let rot = format!(r#" transform="rotate(-90 {x:.1} {y:.1})""#);
        text(
            out,
            x,
            y,
            LABEL_SIZE,
            c.text_muted,
            "middle",
            &rot,
            &panel.y_label,
        );
    }
    if let Some(pos) = legend_at {
        render_legend(out, c, &entries, pos);
    }
    needed
}

fn path_data(points: &[[f64; 2]], a: &Area) -> String {
    let mut d = String::new();
    let mut pen_down = false;
    for p in points {
        if !(p[0].is_finite() && p[1].is_finite()) {
            pen_down = false;
            continue;
        }
        let _ = write!(
            d,
            "{}{:.2} {:.2}",
            if pen_down { "L" } else { "M" },
            a.px(p[0]),
            a.py(p[1])
        );
        pen_down = true;
    }
    d
}

fn render_item(out: &mut String, c: &ThemeColors, item: &Item, a: &Area) {
    match item {
        Item::Line {
            points,
            paint,
            width,
            dash,
            ..
        } => {
            let _ = writeln!(
                out,
                r#"<path d="{}" fill="none" stroke="{}" stroke-width="{width}" stroke-linejoin="round"{}/>"#,
                path_data(points, a),
                paint.resolve(c).hex(),
                dash_attr(*dash, *width)
            );
        }
        Item::Points {
            points,
            paint,
            radius,
            marker,
            opacity,
            ..
        } => {
            let col = paint.resolve(c).hex();
            let _ = write!(
                out,
                r#"<g fill="{col}" stroke="{col}" fill-opacity="{opacity}" stroke-opacity="{opacity}">"#
            );
            for p in points
                .iter()
                .filter(|p| p[0].is_finite() && p[1].is_finite())
            {
                let (x, y) = (a.px(p[0]), a.py(p[1]));
                match marker {
                    Marker::Circle => {
                        let _ = write!(
                            out,
                            r#"<circle cx="{x:.2}" cy="{y:.2}" r="{radius}" stroke="none"/>"#
                        );
                    }
                    Marker::Cross => {
                        let r = radius * 0.8;
                        let _ = write!(
                            out,
                            r#"<path d="M{:.2} {:.2}L{:.2} {:.2}M{:.2} {:.2}L{:.2} {:.2}" stroke-width="1.6" fill="none"/>"#,
                            x - r,
                            y - r,
                            x + r,
                            y + r,
                            x - r,
                            y + r,
                            x + r,
                            y - r
                        );
                    }
                }
            }
            out.push_str("</g>\n");
        }
        Item::Bars { bars, paint, .. } => {
            let col = paint.resolve(c).hex();
            for b in bars {
                let (x0, x1) = (a.px(b.x - b.width / 2.0), a.px(b.x + b.width / 2.0));
                let (y0, y1) = (a.py(b.height.max(0.0)), a.py(b.height.min(0.0)));
                // A thin outline in the background color keeps adjacent bars apart.
                let _ = writeln!(
                    out,
                    r#"<rect x="{:.2}" y="{y0:.2}" width="{:.2}" height="{:.2}" fill="{col}" stroke="{}" stroke-width="1"/>"#,
                    x0.min(x1),
                    (x1 - x0).abs(),
                    (y1 - y0).max(0.0),
                    c.background.hex()
                );
            }
        }
        Item::Band {
            x,
            lo,
            hi,
            paint,
            opacity,
            ..
        } => {
            let mut d = String::new();
            for (i, (&xv, &l)) in x.iter().zip(lo).enumerate() {
                let _ = write!(
                    d,
                    "{}{:.2} {:.2}",
                    if i == 0 { "M" } else { "L" },
                    a.px(xv),
                    a.py(l)
                );
            }
            for (&xv, &u) in x.iter().zip(hi).rev() {
                let _ = write!(d, "L{:.2} {:.2}", a.px(xv), a.py(u));
            }
            let _ = writeln!(
                out,
                r#"<path d="{d}Z" fill="{}" fill-opacity="{opacity}" stroke="none"/>"#,
                paint.resolve(c).hex()
            );
        }
        Item::HLine {
            y,
            paint,
            width,
            dash,
            ..
        } => {
            let py = a.py(*y);
            let _ = writeln!(
                out,
                r#"<line x1="{:.2}" y1="{py:.2}" x2="{:.2}" y2="{py:.2}" stroke="{}" stroke-width="{width}"{}/>"#,
                a.left,
                a.left + a.width,
                paint.resolve(c).hex(),
                dash_attr(*dash, *width)
            );
        }
        Item::XSpan {
            from,
            to,
            paint,
            opacity,
            ..
        } => {
            let (x0, x1) = (a.px(*from), a.px(*to));
            let _ = writeln!(
                out,
                r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{}" fill-opacity="{opacity}"/>"#,
                x0.min(x1),
                a.top,
                (x1 - x0).abs(),
                a.height,
                paint.resolve(c).hex()
            );
        }
        Item::YSpan {
            from,
            to,
            paint,
            opacity,
            ..
        } => {
            let (y0, y1) = (a.py(*to), a.py(*from));
            let _ = writeln!(
                out,
                r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{}" fill-opacity="{opacity}"/>"#,
                a.left,
                y0.min(y1),
                a.width,
                (y1 - y0).abs(),
                paint.resolve(c).hex()
            );
        }
    }
}

/// Top-left corner of the legend box: whichever plot corner covers the
/// fewest data points (top-right wins ties), with the number covered.
fn legend_corner(panel: &Panel, a: &Area, bw: f32, bh: f32) -> ((f32, f32), usize) {
    let (l, r) = (a.left + 8.0, a.left + a.width - bw - 8.0);
    let (t, b) = (a.top + 8.0, a.top + a.height - bh - 8.0);
    let mut pts: Vec<(f32, f32)> = Vec::new();
    for item in &panel.items {
        match item {
            Item::Line { points, .. } | Item::Points { points, .. } => {
                // Long series are sampled; placement only needs a rough count.
                let step = (points.len() / 2000).max(1);
                pts.extend(
                    points
                        .iter()
                        .step_by(step)
                        .map(|p| (a.px(p[0]), a.py(p[1]))),
                );
            }
            Item::Bars { bars, .. } => pts.extend(bars.iter().map(|b| (a.px(b.x), a.py(b.height)))),
            _ => {}
        }
    }
    let covered = |(x, y): (f32, f32)| {
        pts.iter()
            .filter(|(px, py)| *px >= x && *px <= x + bw && *py >= y && *py <= y + bh)
            .count()
    };
    [(r, t), (l, t), (r, b), (l, b)]
        .into_iter()
        .map(|c| (c, covered(c)))
        .min_by_key(|&(_, n)| n)
        .unwrap_or(((r, t), 0))
}

/// Items shown in a panel's legend: named ones, first of each name.
fn legend_entries(panel: &Panel) -> Vec<&Item> {
    let mut entries: Vec<&Item> = Vec::new();
    for item in &panel.items {
        if !item.name().is_empty() && !entries.iter().any(|e| e.name() == item.name()) {
            entries.push(item);
        }
    }
    entries
}

const LEGEND_ROW: f32 = LEGEND_SIZE + 6.0;
const LEGEND_SWATCH: f32 = 18.0;

fn legend_size(entries: &[&Item]) -> (f32, f32) {
    let text_w = entries
        .iter()
        .map(|e| text_width(e.name(), LEGEND_SIZE))
        .fold(0.0, f32::max);
    (
        LEGEND_SWATCH + 6.0 + text_w + 16.0,
        LEGEND_ROW * entries.len() as f32 + 8.0,
    )
}

fn render_legend(out: &mut String, c: &ThemeColors, entries: &[&Item], (bx, by): (f32, f32)) {
    let (bw, bh) = legend_size(entries);
    let (row, swatch) = (LEGEND_ROW, LEGEND_SWATCH);
    let _ = writeln!(
        out,
        r#"<rect x="{bx:.1}" y="{by:.1}" width="{bw:.1}" height="{bh:.1}" rx="4" fill="{}" fill-opacity="0.9" stroke="{}"/>"#,
        c.background.hex(),
        c.grid.hex()
    );
    for (i, e) in entries.iter().enumerate() {
        let cy = by + 4.0 + row * (i as f32 + 0.5);
        let sx = bx + 8.0;
        match e {
            Item::Line {
                paint, width, dash, ..
            }
            | Item::HLine {
                paint, width, dash, ..
            } => {
                let _ = writeln!(
                    out,
                    r#"<line x1="{sx:.1}" y1="{cy:.1}" x2="{:.1}" y2="{cy:.1}" stroke="{}" stroke-width="{}"{}/>"#,
                    sx + swatch,
                    paint.resolve(c).hex(),
                    width.max(1.5),
                    dash_attr(*dash, *width)
                );
            }
            Item::Points { paint, marker, .. } => {
                let col = paint.resolve(c).hex();
                let x = sx + swatch / 2.0;
                match marker {
                    Marker::Circle => {
                        let _ = writeln!(
                            out,
                            r#"<circle cx="{x:.1}" cy="{cy:.1}" r="3.5" fill="{col}"/>"#
                        );
                    }
                    Marker::Cross => {
                        let _ = writeln!(
                            out,
                            r#"<path d="M{:.1} {:.1}L{:.1} {:.1}M{:.1} {:.1}L{:.1} {:.1}" stroke="{col}" stroke-width="1.6"/>"#,
                            x - 4.0,
                            cy - 4.0,
                            x + 4.0,
                            cy + 4.0,
                            x - 4.0,
                            cy + 4.0,
                            x + 4.0,
                            cy - 4.0
                        );
                    }
                }
            }
            Item::Bars { paint, .. } => {
                let _ = writeln!(
                    out,
                    r#"<rect x="{:.1}" y="{:.1}" width="10" height="10" fill="{}"/>"#,
                    sx + 4.0,
                    cy - 5.0,
                    paint.resolve(c).hex()
                );
            }
            Item::Band { paint, opacity, .. }
            | Item::XSpan { paint, opacity, .. }
            | Item::YSpan { paint, opacity, .. } => {
                let _ = writeln!(
                    out,
                    r#"<rect x="{:.1}" y="{:.1}" width="{swatch}" height="10" fill="{}" fill-opacity="{}"/>"#,
                    sx,
                    cy - 5.0,
                    paint.resolve(c).hex(),
                    opacity.max(0.3)
                );
            }
        }
        text(
            out,
            sx + swatch + 6.0,
            cy + LEGEND_SIZE * 0.35,
            LEGEND_SIZE,
            c.text,
            "start",
            "",
            e.name(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::{Item, Paint, Panel};

    #[test]
    fn nice_ticks() {
        let t: Vec<String> = ticks(0.0, 1.0, 5).into_iter().map(|t| t.1).collect();
        assert_eq!(t, vec!["0", "0.2", "0.4", "0.6", "0.8", "1.0"]);
        let t: Vec<String> = ticks(0.0, 2e8, 4).into_iter().map(|t| t.1).collect();
        assert_eq!(t, vec!["0", "0.5e8", "1.0e8", "1.5e8", "2.0e8"]);
        let t: Vec<String> = ticks(-18100.0, -17750.0, 4)
            .into_iter()
            .map(|t| t.1)
            .collect();
        assert_eq!(t, vec!["-18100", "-18000", "-17900", "-17800"]);
    }

    #[test]
    fn text_is_measured_with_the_embedded_font() {
        let w = text_width("Mean split frequency", 12.0);
        assert!(w > 60.0 && w < 160.0, "{w}");
        assert!(text_width("WWW", 12.0) > text_width("iii", 12.0));
    }

    #[test]
    fn renders_valid_looking_svg_in_both_themes() {
        let fig = Figure::single(
            Panel::new("x", "y")
                .with(Item::line(
                    "a & b",
                    vec![[0.0, 0.0], [1.0, 1.0]],
                    Paint::Series(0),
                ))
                .with(Item::hline("ref", 0.5, Dash::Dashed)),
        );
        for theme in [Theme::Light, Theme::Dark] {
            let mut f = fig.clone();
            f.panels[0].legend = true;
            let s = render(
                &f,
                &SvgOptions {
                    theme,
                    width: 400.0,
                    height: 300.0,
                },
            );
            assert!(s.starts_with("<svg") && s.trim_end().ends_with("</svg>"));
            assert!(s.contains("a &amp; b"));
            assert!(s.contains(&theme.colors().background.hex()));
        }
    }
}

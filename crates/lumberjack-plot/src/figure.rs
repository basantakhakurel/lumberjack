//! The figure description shared by the GUI and the exporters.

use crate::theme::{Rgba, ThemeColors};

/// A closed interval `(low, high)`.
pub type Range = (f64, f64);

/// Visible x and y ranges of a panel.
pub type Bounds = (Range, Range);

/// A color by role, resolved per theme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Paint {
    /// Categorical slot (fixed order; wraps after 8).
    Series(usize),
    /// Reference lines, bands and other neutral marks.
    Neutral,
    Error,
    Warn,
    Text,
}

impl Paint {
    pub fn resolve(self, c: &ThemeColors) -> Rgba {
        match self {
            Paint::Series(i) => c.series[i % c.series.len()],
            Paint::Neutral => c.neutral,
            Paint::Error => c.error,
            Paint::Warn => c.warn,
            Paint::Text => c.text,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dash {
    Solid,
    Dashed,
    Dotted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Marker {
    Circle,
    Cross,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bar {
    pub x: f64,
    pub height: f64,
    pub width: f64,
    /// Shown on hover in the GUI (e.g. a category name).
    pub label: Option<String>,
}

/// One mark in a panel. Items with an empty name are left out of legends.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Line {
        name: String,
        points: Vec<[f64; 2]>,
        paint: Paint,
        width: f32,
        dash: Dash,
    },
    Points {
        name: String,
        points: Vec<[f64; 2]>,
        paint: Paint,
        radius: f32,
        marker: Marker,
        opacity: f32,
    },
    Bars {
        name: String,
        bars: Vec<Bar>,
        paint: Paint,
    },
    /// Filled region between `lo` and `hi` over `x`.
    Band {
        name: String,
        x: Vec<f64>,
        lo: Vec<f64>,
        hi: Vec<f64>,
        paint: Paint,
        opacity: f32,
    },
    HLine {
        name: String,
        y: f64,
        paint: Paint,
        width: f32,
        dash: Dash,
    },
    /// Shaded range of x across the full height.
    XSpan {
        name: String,
        from: f64,
        to: f64,
        paint: Paint,
        opacity: f32,
    },
    /// Shaded range of y across the full width.
    YSpan {
        name: String,
        from: f64,
        to: f64,
        paint: Paint,
        opacity: f32,
    },
}

impl Item {
    pub fn name(&self) -> &str {
        match self {
            Item::Line { name, .. }
            | Item::Points { name, .. }
            | Item::Bars { name, .. }
            | Item::Band { name, .. }
            | Item::HLine { name, .. }
            | Item::XSpan { name, .. }
            | Item::YSpan { name, .. } => name,
        }
    }

    pub fn line(name: impl Into<String>, points: Vec<[f64; 2]>, paint: Paint) -> Self {
        Item::Line {
            name: name.into(),
            points,
            paint,
            width: 2.0,
            dash: Dash::Solid,
        }
    }

    pub fn hline(name: impl Into<String>, y: f64, dash: Dash) -> Self {
        Item::HLine {
            name: name.into(),
            y,
            paint: Paint::Neutral,
            width: 1.0,
            dash,
        }
    }

    /// Data extent along x and y, if the item constrains it.
    pub(crate) fn extent(&self) -> (Option<Range>, Option<Range>) {
        fn span(v: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
            v.filter(|x| x.is_finite()).fold(None, |acc, x| {
                Some(acc.map_or((x, x), |(a, b): (f64, f64)| (a.min(x), b.max(x))))
            })
        }
        match self {
            Item::Line { points, .. } | Item::Points { points, .. } => (
                span(points.iter().map(|p| p[0])),
                span(points.iter().map(|p| p[1])),
            ),
            Item::Bars { bars, .. } => (
                span(
                    bars.iter()
                        .flat_map(|b| [b.x - b.width / 2.0, b.x + b.width / 2.0]),
                ),
                span(bars.iter().flat_map(|b| [0.0, b.height])),
            ),
            Item::Band { x, lo, hi, .. } => {
                (span(x.iter().copied()), span(lo.iter().chain(hi).copied()))
            }
            Item::HLine { y, .. } => (None, Some((*y, *y))),
            Item::XSpan { from, to, .. } => (Some((*from, *to)), None),
            Item::YSpan { from, to, .. } => (None, Some((*from, *to))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Panel {
    /// Shown above the plot area (e.g. the run of a small multiple).
    pub title: Option<String>,
    pub x_label: String,
    pub y_label: String,
    pub items: Vec<Item>,
    /// Values that must be inside the visible range (e.g. 0 and 1).
    pub include_x: Vec<f64>,
    pub include_y: Vec<f64>,
    pub legend: bool,
    /// Preferred height in the GUI, in points; `None` fills the space.
    pub height: Option<f32>,
}

impl Panel {
    pub fn new(x_label: impl Into<String>, y_label: impl Into<String>) -> Self {
        Panel {
            x_label: x_label.into(),
            y_label: y_label.into(),
            ..Default::default()
        }
    }

    pub fn with(mut self, item: Item) -> Self {
        self.items.push(item);
        self
    }

    /// Visible range with a small margin, as `((x0, x1), (y0, y1))`.
    pub fn bounds(&self) -> Bounds {
        let mut x: Option<(f64, f64)> = None;
        let mut y: Option<(f64, f64)> = None;
        let merge = |acc: &mut Option<(f64, f64)>, r: Option<(f64, f64)>| {
            if let Some((a, b)) = r {
                *acc = Some(acc.map_or((a, b), |(c, d)| (c.min(a), d.max(b))));
            }
        };
        for item in &self.items {
            let (ix, iy) = item.extent();
            merge(&mut x, ix);
            merge(&mut y, iy);
        }
        for &v in &self.include_x {
            merge(&mut x, Some((v, v)));
        }
        for &v in &self.include_y {
            merge(&mut y, Some((v, v)));
        }
        let pad = |r: Option<(f64, f64)>, frac: f64| {
            let (a, b) = r.unwrap_or((0.0, 1.0));
            let w = if b > a { b - a } else { a.abs().max(1.0) };
            (a - w * frac, b + w * frac)
        };
        (pad(x, 0.02), pad(y, 0.05))
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Figure {
    pub title: Option<String>,
    pub panels: Vec<Panel>,
    /// Panels share their x / y range (small multiples).
    pub link_x: bool,
    pub link_y: bool,
}

impl Figure {
    pub fn single(panel: Panel) -> Self {
        Figure {
            panels: vec![panel],
            ..Default::default()
        }
    }

    /// Per-panel bounds, unified across panels where linked.
    pub fn panel_bounds(&self) -> Vec<Bounds> {
        let mut b: Vec<Bounds> = self.panels.iter().map(Panel::bounds).collect();
        let hull = |rs: &mut dyn Iterator<Item = Range>| {
            rs.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (a, c)| {
                (lo.min(a), hi.max(c))
            })
        };
        if self.link_x {
            let x = hull(&mut b.iter().map(|r| r.0));
            b.iter_mut().for_each(|r| r.0 = x);
        }
        if self.link_y {
            let y = hull(&mut b.iter().map(|r| r.1));
            b.iter_mut().for_each(|r| r.1 = y);
        }
        b
    }
}

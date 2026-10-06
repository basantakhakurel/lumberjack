//! Backend-independent figures for Lumberjack.
//!
//! Views describe each plot once as a [`Figure`]. The GUI draws it with
//! egui_plot, and [`export`] renders the same description to SVG, PNG or
//! PDF in a light or dark [`Theme`]. Colors are stored by role
//! ([`Paint`]) and resolved for a theme only when drawing, so an exported
//! figure matches what is on screen apart from the colors.

pub mod export;
pub mod figure;
pub mod svg;
pub mod theme;

pub use export::{Format, export};
pub use figure::{Bar, Dash, Figure, Item, Marker, Paint, Panel};
pub use theme::{Rgba, Theme, ThemeColors};

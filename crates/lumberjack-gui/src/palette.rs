//! Series colors: a fixed-order categorical palette validated for color-vision
//! deficiency, with separate steps for light and dark themes.

use egui::Color32;

/// The categorical palette, from the same tables used for exported figures.
fn table(dark: bool) -> &'static [lumberjack_plot::Rgba; 8] {
    if dark {
        &lumberjack_plot::theme::DARK_SERIES
    } else {
        &lumberjack_plot::theme::LIGHT_SERIES
    }
}

/// Maximum number of series drawn in one plot. More than this cannot be told
/// apart by color, so the views show the first `MAX_SERIES` and say so.
pub const MAX_SERIES: usize = 8;

/// Scatter plots overlap every series with every other, where only the first
/// three colors stay distinguishable.
pub const MAX_SCATTER_SERIES: usize = 3;

pub fn series(ui: &egui::Ui, slot: usize) -> Color32 {
    let c = table(ui.visuals().dark_mode)[slot % 8];
    Color32::from_rgb(c.0, c.1, c.2)
}

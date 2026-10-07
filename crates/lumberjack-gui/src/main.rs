//! Desktop GUI for inspecting MCMC trace logs.
//!
//! Rendered natively with egui (wgpu/OpenGL); no webview.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod combine_ui;
mod model;
mod palette;
mod plot_ui;
mod progress;
mod sumtree_ui;
mod views;

fn main() -> eframe::Result {
    let files: Vec<std::path::PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Lumberjack")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([800.0, 500.0])
            .with_drag_and_drop(true)
            .with_app_id("io.github.basantakhakurel.Lumberjack")
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!(
                    "../../../packaging/icons/png/256.png"
                ))
                .expect("embedded icon is a valid PNG"),
            )),
        ..Default::default()
    };
    eframe::run_native(
        "Lumberjack",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, files)))),
    )
}

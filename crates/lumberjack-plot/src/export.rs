//! Writing figures as SVG, PNG or PDF.
//!
//! PNG and PDF are produced from the SVG with `resvg` / `svg2pdf`, using the
//! embedded font only, so the output looks the same on every platform and
//! needs no system fonts.

use std::sync::{Arc, OnceLock};

use resvg::{tiny_skia, usvg};

use crate::figure::Figure;
use crate::svg::{SvgOptions, render};
use crate::theme::Theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    Svg,
    Png,
    Pdf,
}

impl Format {
    pub const ALL: [Format; 3] = [Format::Png, Format::Svg, Format::Pdf];

    pub fn extension(self) -> &'static str {
        match self {
            Format::Svg => "svg",
            Format::Png => "png",
            Format::Pdf => "pdf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Format::Svg => "SVG (vector)",
            Format::Png => "PNG (image)",
            Format::Pdf => "PDF (vector)",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    pub format: Format,
    pub theme: Theme,
    /// Figure size in CSS pixels.
    pub width: f32,
    pub height: f32,
    /// Pixel density for PNG (2 = twice the size, for print/HiDPI).
    pub scale: f32,
}

fn usvg_options() -> &'static usvg::Options<'static> {
    static OPTS: OnceLock<usvg::Options<'static>> = OnceLock::new();
    OPTS.get_or_init(|| {
        let mut db = usvg::fontdb::Database::new();
        db.load_font_data(epaint_default_fonts::UBUNTU_LIGHT.to_vec());
        // Whatever family the SVG asks for resolves to the embedded font.
        let family = db
            .faces()
            .next()
            .and_then(|f| f.families.first().map(|(n, _)| n.clone()));
        if let Some(family) = family {
            db.set_sans_serif_family(family.clone());
            db.set_serif_family(family.clone());
            db.set_monospace_family(family);
        }
        usvg::Options {
            fontdb: Arc::new(db),
            ..Default::default()
        }
    })
}

fn tree(svg: &str) -> Result<usvg::Tree, String> {
    usvg::Tree::from_str(svg, usvg_options()).map_err(|e| e.to_string())
}

/// Render `fig` to the bytes of a file in the requested format.
pub fn export(fig: &Figure, opts: &ExportOptions) -> Result<Vec<u8>, String> {
    let svg = render(
        fig,
        &SvgOptions {
            theme: opts.theme,
            width: opts.width,
            height: opts.height,
        },
    );
    match opts.format {
        Format::Svg => Ok(svg.into_bytes()),
        Format::Png => {
            let tree = tree(&svg)?;
            let scale = opts.scale.clamp(0.25, 8.0);
            let size = tree.size();
            let (w, h) = (
                (size.width() * scale).ceil() as u32,
                (size.height() * scale).ceil() as u32,
            );
            let mut pixmap = tiny_skia::Pixmap::new(w, h).ok_or("figure size is zero")?;
            resvg::render(
                &tree,
                tiny_skia::Transform::from_scale(scale, scale),
                &mut pixmap.as_mut(),
            );
            pixmap.encode_png().map_err(|e| e.to_string())
        }
        Format::Pdf => {
            // resvg and svg2pdf share one usvg version (see Cargo.toml).
            let tree = tree(&svg)?;
            svg2pdf::to_pdf(
                &tree,
                svg2pdf::ConversionOptions::default(),
                svg2pdf::PageOptions::default(),
            )
            .map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::{Dash, Item, Paint, Panel};

    fn sample() -> Figure {
        let mut p = Panel::new("State", "Value")
            .with(Item::line(
                "run 1",
                (0..50)
                    .map(|i| [i as f64, (i as f64 / 5.0).sin()])
                    .collect(),
                Paint::Series(0),
            ))
            .with(Item::hline("zero", 0.0, Dash::Dashed));
        p.legend = true;
        Figure::single(p)
    }

    fn opts(format: Format, theme: Theme) -> ExportOptions {
        ExportOptions {
            format,
            theme,
            width: 600.0,
            height: 400.0,
            scale: 2.0,
        }
    }

    #[test]
    #[ignore = "writes sample files for manual inspection"]
    fn write_samples() {
        let dir = std::env::var("TRACE_PLOT_SAMPLES").unwrap_or_else(|_| ".".into());
        for (theme, name) in [(Theme::Light, "light"), (Theme::Dark, "dark")] {
            for f in Format::ALL {
                let bytes = export(&sample(), &opts(f, theme)).unwrap();
                std::fs::write(format!("{dir}/sample_{name}.{}", f.extension()), bytes).unwrap();
            }
        }
    }

    #[test]
    fn png_has_the_requested_size_and_theme_background() {
        for theme in [Theme::Light, Theme::Dark] {
            let png = export(&sample(), &opts(Format::Png, theme)).unwrap();
            assert_eq!(&png[1..4], b"PNG");
            let img = tiny_skia::Pixmap::decode_png(&png).unwrap();
            assert_eq!((img.width(), img.height()), (1200, 800));
            let corner = img.pixel(1, 1).unwrap();
            let bg = theme.colors().background;
            assert_eq!(
                (corner.red(), corner.green(), corner.blue()),
                (bg.0, bg.1, bg.2)
            );
        }
    }

    #[test]
    fn png_contains_rendered_text() {
        // Rendering the same figure without any text must change many pixels.
        let with = export(&sample(), &opts(Format::Png, Theme::Light)).unwrap();
        let mut bare = sample();
        bare.panels[0].legend = false;
        bare.panels[0].x_label.clear();
        bare.panels[0].y_label.clear();
        let without = export(&bare, &opts(Format::Png, Theme::Light)).unwrap();
        let (a, b) = (
            tiny_skia::Pixmap::decode_png(&with).unwrap(),
            tiny_skia::Pixmap::decode_png(&without).unwrap(),
        );
        let differing = a
            .pixels()
            .iter()
            .zip(b.pixels())
            .filter(|(p, q)| p != q)
            .count();
        assert!(
            differing > 2000,
            "labels changed only {differing} pixels: text missing?"
        );
    }

    #[test]
    fn pdf_is_a_pdf_with_an_embedded_font() {
        let pdf = export(&sample(), &opts(Format::Pdf, Theme::Dark)).unwrap();
        assert!(pdf.starts_with(b"%PDF-"));
        let s = String::from_utf8_lossy(&pdf);
        assert!(
            s.contains("/FontFile2") || s.contains("/FontFile3"),
            "font not embedded"
        );
    }
}

//! Light and dark color sets.
//!
//! The categorical series colors are a fixed-order palette validated for
//! color-vision deficiency, with separate steps for each theme (not an
//! automatic inversion).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Theme {
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgba(pub u8, pub u8, pub u8, pub u8);

impl Rgba {
    pub const fn rgb(hex: u32) -> Self {
        Rgba((hex >> 16) as u8, (hex >> 8) as u8, hex as u8, 255)
    }

    /// `#rrggbb` (alpha is written separately as an opacity).
    pub fn hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }
}

/// Every color a figure can use, for one theme.
#[derive(Debug, Clone, Copy)]
pub struct ThemeColors {
    pub background: Rgba,
    pub text: Rgba,
    pub text_muted: Rgba,
    pub grid: Rgba,
    pub axis: Rgba,
    /// Neutral marks such as reference lines and bands.
    pub neutral: Rgba,
    pub error: Rgba,
    pub warn: Rgba,
    pub series: [Rgba; 8],
}

pub const LIGHT_SERIES: [Rgba; 8] = [
    Rgba::rgb(0x2a78d6), // blue
    Rgba::rgb(0xeb6834), // orange
    Rgba::rgb(0x1baf7a), // aqua
    Rgba::rgb(0xeda100), // yellow
    Rgba::rgb(0xe87ba4), // magenta
    Rgba::rgb(0x008300), // green
    Rgba::rgb(0x4a3aa7), // violet
    Rgba::rgb(0xe34948), // red
];

pub const DARK_SERIES: [Rgba; 8] = [
    Rgba::rgb(0x3987e5),
    Rgba::rgb(0xd95926),
    Rgba::rgb(0x199e70),
    Rgba::rgb(0xc98500),
    Rgba::rgb(0xd55181),
    Rgba::rgb(0x008300),
    Rgba::rgb(0x9085e9),
    Rgba::rgb(0xe66767),
];

impl Theme {
    pub fn colors(self) -> ThemeColors {
        match self {
            Theme::Light => ThemeColors {
                background: Rgba::rgb(0xfcfcfb),
                text: Rgba::rgb(0x0b0b0b),
                text_muted: Rgba::rgb(0x52514e),
                grid: Rgba::rgb(0xe8e7e3),
                axis: Rgba::rgb(0x8a8984),
                neutral: Rgba::rgb(0x6b6a66),
                error: Rgba::rgb(0xc62828),
                warn: Rgba::rgb(0xa15c00),
                series: LIGHT_SERIES,
            },
            Theme::Dark => ThemeColors {
                background: Rgba::rgb(0x1a1a19),
                text: Rgba::rgb(0xffffff),
                text_muted: Rgba::rgb(0xc3c2b7),
                grid: Rgba::rgb(0x2f2f2d),
                axis: Rgba::rgb(0x77766f),
                neutral: Rgba::rgb(0xa3a29b),
                error: Rgba::rgb(0xff6b6b),
                warn: Rgba::rgb(0xf0a500),
                series: DARK_SERIES,
            },
        }
    }
}

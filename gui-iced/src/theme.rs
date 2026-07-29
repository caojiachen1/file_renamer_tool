use iced::theme::palette::Palette;
use iced::Theme;

/// Fluent-style dark theme, matched to the egui build.
pub fn fluent_dark() -> Theme {
    Theme::custom(
        "Fluent Dark".to_string(),
        Palette {
            background: colors::BG,
            text: colors::TEXT,
            primary: colors::ACCENT,
            success: colors::BTN_SUCCESS,
            warning: iced::Color::from_rgb(255.0 / 255.0, 185.0 / 255.0, 0.0),
            danger: colors::BTN_DANGER,
        },
    )
}

/// Color constants (kept in sync with the egui build's theme.rs)
pub mod colors {
    use iced::Color;

    // Backgrounds (layered dark neutrals with a hint of cool tone)
    pub const BG: Color = Color::from_rgb(24.0 / 255.0, 24.0 / 255.0, 27.0 / 255.0);
    pub const SURFACE: Color = Color::from_rgb(32.0 / 255.0, 32.0 / 255.0, 36.0 / 255.0);
    pub const CARD: Color = Color::from_rgb(37.0 / 255.0, 37.0 / 255.0, 42.0 / 255.0);
    pub const ELEVATED: Color = Color::from_rgb(48.0 / 255.0, 48.0 / 255.0, 54.0 / 255.0);
    pub const INPUT_BG: Color = Color::from_rgb(30.0 / 255.0, 30.0 / 255.0, 34.0 / 255.0);

    // Borders
    pub const BORDER: Color = Color::from_rgb(54.0 / 255.0, 54.0 / 255.0, 61.0 / 255.0);
    pub const BORDER_SUBTLE: Color = Color::from_rgb(74.0 / 255.0, 74.0 / 255.0, 82.0 / 255.0);

    // Text
    pub const TEXT: Color = Color::from_rgb(242.0 / 255.0, 242.0 / 255.0, 245.0 / 255.0);
    pub const TEXT_SECONDARY: Color = Color::from_rgb(168.0 / 255.0, 168.0 / 255.0, 179.0 / 255.0);
    pub const TEXT_DISABLED: Color = Color::from_rgb(108.0 / 255.0, 108.0 / 255.0, 118.0 / 255.0);

    // Accent
    pub const ACCENT: Color = Color::from_rgb(58.0 / 255.0, 142.0 / 255.0, 240.0 / 255.0);

    // Buttons
    pub const BTN_SECONDARY: Color = Color::from_rgb(48.0 / 255.0, 48.0 / 255.0, 54.0 / 255.0);
    pub const BTN_SECONDARY_HOVER: Color = Color::from_rgb(64.0 / 255.0, 64.0 / 255.0, 72.0 / 255.0);
    pub const BTN_DANGER: Color = Color::from_rgb(224.0 / 255.0, 74.0 / 255.0, 79.0 / 255.0);
    pub const BTN_DANGER_HOVER: Color = Color::from_rgb(238.0 / 255.0, 96.0 / 255.0, 101.0 / 255.0);
    pub const BTN_SUCCESS: Color = Color::from_rgb(52.0 / 255.0, 168.0 / 255.0, 92.0 / 255.0);
    pub const BTN_SUCCESS_HOVER: Color = Color::from_rgb(66.0 / 255.0, 188.0 / 255.0, 108.0 / 255.0);
}

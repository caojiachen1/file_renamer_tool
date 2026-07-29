use eframe::egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle};

pub mod colors {
    use eframe::egui::Color32;

    // Backgrounds
    pub const BG: Color32 = Color32::from_rgb(32, 32, 32); // #202020
    pub const SURFACE: Color32 = Color32::from_rgb(44, 44, 44); // #2C2C2C
    pub const CARD: Color32 = Color32::from_rgb(50, 50, 50); // #323232
    pub const ELEVATED: Color32 = Color32::from_rgb(58, 58, 58); // #3A3A3A

    // Borders
    pub const BORDER: Color32 = Color32::from_rgb(64, 64, 64); // #404040
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(80, 80, 80); // #505050

    // Text
    pub const TEXT: Color32 = Color32::from_rgb(255, 255, 255); // #FFFFFF
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(180, 180, 180); // #B4B4B4
    pub const TEXT_DISABLED: Color32 = Color32::from_rgb(120, 120, 120); // #787878

    // Fluent accent
    pub const ACCENT: Color32 = Color32::from_rgb(0, 120, 212); // #0078D4

    // Button colors
    pub const BTN_SECONDARY: Color32 = Color32::from_rgb(50, 50, 50); // #323232
    pub const BTN_SECONDARY_HOVER: Color32 = Color32::from_rgb(68, 68, 68); // #444444
    pub const BTN_DANGER: Color32 = Color32::from_rgb(196, 43, 28); // #C42B1C
    pub const BTN_SUCCESS: Color32 = Color32::from_rgb(108, 201, 114); // #6CC972

    // Input
    pub const INPUT_BG: Color32 = Color32::from_rgb(44, 44, 44); // #2C2C2C
    pub const INPUT_FOCUS: Color32 = Color32::from_rgb(0, 120, 212); // #0078D4
}

/// Load a CJK-capable system font so Chinese text renders correctly.
pub fn setup_fonts(ctx: &egui::Context) {
    let candidates = [
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\msyh.ttf",
        "C:\\Windows\\Fonts\\simhei.ttf",
        "C:\\Windows\\Fonts\\simsun.ttc",
    ];
    let mut fonts = egui::FontDefinitions::default();
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "cjk".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            for family in [FontFamily::Proportional, FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .push("cjk".to_owned());
            }
            break;
        }
    }
    ctx.set_fonts(fonts);
}

pub fn apply(ctx: &egui::Context) {
    setup_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);

    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Heading, FontId::new(16.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(12.0, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
        ]
        .into();

        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);

        let v = &mut style.visuals;
        v.panel_fill = colors::BG;
        v.window_fill = colors::BG;
        v.extreme_bg_color = colors::INPUT_BG;
        v.override_text_color = Some(colors::TEXT);

        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, colors::BORDER);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, colors::TEXT);

        v.widgets.inactive.bg_fill = colors::ELEVATED;
        v.widgets.inactive.weak_bg_fill = colors::ELEVATED;
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, colors::BORDER);
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, colors::TEXT_SECONDARY);

        v.widgets.hovered.bg_fill = colors::SURFACE;
        v.widgets.hovered.weak_bg_fill = colors::BTN_SECONDARY_HOVER;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, colors::BORDER_SUBTLE);
        v.widgets.hovered.fg_stroke = Stroke::new(1.0, colors::TEXT);

        v.widgets.active.bg_fill = colors::ELEVATED;
        v.widgets.active.weak_bg_fill = colors::ELEVATED;
        v.widgets.active.bg_stroke = Stroke::new(1.0, colors::INPUT_FOCUS);
        v.widgets.active.fg_stroke = Stroke::new(1.0, colors::TEXT);

        v.selection.bg_fill = colors::ACCENT;
        v.selection.stroke = Stroke::new(1.0, colors::TEXT);
    });
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(colors::CARD)
        .stroke(Stroke::new(1.0, colors::BORDER))
        .corner_radius(8)
        .inner_margin(16)
}

pub fn toggle_button(ui: &mut egui::Ui, selected: bool, label: &str) -> egui::Response {
    let text = egui::RichText::new(label).color(if selected {
        colors::TEXT
    } else {
        colors::TEXT_SECONDARY
    });
    let button = egui::Button::new(text)
        .fill(if selected {
            colors::ACCENT
        } else {
            colors::ELEVATED
        })
        .stroke(if selected {
            Stroke::NONE
        } else {
            Stroke::new(1.0, colors::BORDER)
        })
        .corner_radius(4);
    ui.add(button)
}

pub fn action_button(ui: &mut egui::Ui, label: &str, fill: Color32, text_color: Color32, enabled: bool) -> egui::Response {
    let button = egui::Button::new(egui::RichText::new(label).color(text_color))
        .fill(fill)
        .corner_radius(4)
        .min_size(egui::vec2(72.0, 32.0));
    ui.add_enabled(enabled, button)
}

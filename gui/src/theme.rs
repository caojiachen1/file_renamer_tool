use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Sense, Stroke, TextStyle};

pub mod colors {
    use eframe::egui::Color32;

    // Backgrounds (layered dark neutrals with a hint of cool tone)
    pub const BG: Color32 = Color32::from_rgb(24, 24, 27); // window
    pub const SURFACE: Color32 = Color32::from_rgb(32, 32, 36);
    pub const CARD: Color32 = Color32::from_rgb(37, 37, 42);
    pub const ELEVATED: Color32 = Color32::from_rgb(48, 48, 54);
    pub const INPUT_BG: Color32 = Color32::from_rgb(30, 30, 34);

    // Borders
    pub const BORDER: Color32 = Color32::from_rgb(54, 54, 61);
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(74, 74, 82);

    // Text
    pub const TEXT: Color32 = Color32::from_rgb(242, 242, 245);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(168, 168, 179);
    pub const TEXT_DISABLED: Color32 = Color32::from_rgb(108, 108, 118);

    // Accent
    pub const ACCENT: Color32 = Color32::from_rgb(58, 142, 240);

    // Buttons
    pub const BTN_SECONDARY: Color32 = Color32::from_rgb(48, 48, 54);
    pub const BTN_SECONDARY_HOVER: Color32 = Color32::from_rgb(64, 64, 72);
    pub const BTN_DANGER: Color32 = Color32::from_rgb(224, 74, 79);
    pub const BTN_DANGER_HOVER: Color32 = Color32::from_rgb(238, 96, 101);
    pub const BTN_SUCCESS: Color32 = Color32::from_rgb(52, 168, 92);
    pub const BTN_SUCCESS_HOVER: Color32 = Color32::from_rgb(66, 188, 108);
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
            (TextStyle::Heading, FontId::new(18.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(12.0, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
        ]
        .into();

        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(14.0, 8.0);
        style.spacing.interact_size.y = 32.0;
        style.spacing.icon_width = 18.0;
        style.spacing.icon_width_inner = 10.0;

        let v = &mut style.visuals;
        v.panel_fill = colors::BG;
        v.window_fill = colors::BG;
        v.extreme_bg_color = colors::INPUT_BG;
        v.override_text_color = Some(colors::TEXT);
        v.selection.bg_fill = colors::ACCENT.gamma_multiply(0.45);
        v.selection.stroke = Stroke::new(1.0, colors::ACCENT);

        let radius = CornerRadius::same(6);
        for w in [
            &mut v.widgets.noninteractive,
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
        ] {
            w.corner_radius = radius;
        }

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
        v.widgets.active.bg_stroke = Stroke::new(1.5, colors::ACCENT);
        v.widgets.active.fg_stroke = Stroke::new(1.0, colors::TEXT);
    });
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(colors::CARD)
        .stroke(Stroke::new(1.0, colors::BORDER))
        .corner_radius(10)
        .inner_margin(18)
}

/// A small accent bar used as a decoration to the left of section titles.
fn accent_bar(ui: &mut egui::Ui, height: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(4.0, height), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(2), colors::ACCENT);
}

/// Panel-level heading with an accent bar. Returns the horizontal `Ui` so the
/// caller can append extra widgets (e.g. buttons) on the same row.
pub fn heading(ui: &mut egui::Ui, text: &str) {
    ui.horizontal(|ui| {
        accent_bar(ui, 20.0);
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(text)
                .size(18.0)
                .color(colors::TEXT)
                .strong(),
        );
    });
}

/// Small uppercase-ish group label above a control.
pub fn section_label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(text)
            .size(13.0)
            .color(colors::TEXT_SECONDARY)
            .strong(),
    );
    ui.add_space(3.0);
}

pub fn toggle_button(ui: &mut egui::Ui, selected: bool, label: &str) -> egui::Response {
    let text = egui::RichText::new(label).color(if selected {
        Color32::WHITE
    } else {
        colors::TEXT_SECONDARY
    });
    let text = if selected { text.strong() } else { text };
    let mut button = egui::Button::new(text)
        .corner_radius(6)
        .min_size(egui::vec2(0.0, 32.0));
    button = if selected {
        button.fill(colors::ACCENT).stroke(Stroke::NONE)
    } else {
        button.stroke(Stroke::new(1.0, colors::BORDER))
    };
    ui.add(button)
}

/// A filled action button with distinct base / hover colors and its own text color.
pub fn action_button(
    ui: &mut egui::Ui,
    label: &str,
    base: Color32,
    hover: Color32,
    text_color: Color32,
    enabled: bool,
) -> egui::Response {
    let text_col = if enabled { text_color } else { text_color.gamma_multiply(0.5) };
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        FontId::new(14.0, FontFamily::Proportional),
        text_col,
    );
    let padding = egui::vec2(16.0, 8.0);
    let desired = (galley.size() + padding * 2.0).max(egui::vec2(88.0, 38.0));
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(desired, sense);

    if ui.is_rect_visible(rect) {
        let fill = if !enabled {
            base.gamma_multiply(0.5)
        } else if response.hovered() {
            hover
        } else {
            base
        };
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(6), fill);
        let text_pos = rect.center() - galley.size() / 2.0;
        painter.galley(text_pos, galley, text_col);
    }
    response
}

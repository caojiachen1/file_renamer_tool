#![windows_subsystem = "windows"]

mod app;
mod theme;

use iced::window;

fn main() -> iced::Result {
    let icon = window::icon::from_file_data(include_bytes!("../icon.png"), None)
        .expect("Failed to load window icon");

    iced::application(app::new, app::update, app::view)
        .theme(app::theme)
        .subscription(app::subscription)
        .window(window::Settings {
            size: iced::Size::new(1200.0, 800.0),
            maximized: true,
            icon: Some(icon),
            ..Default::default()
        })
        .run()
}

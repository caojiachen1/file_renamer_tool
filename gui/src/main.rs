#![windows_subsystem = "windows"]

mod app;
mod theme;

use eframe::egui;

fn main() -> eframe::Result {
    std::panic::set_hook(Box::new(|info| {
        let dir = std::env::temp_dir().join("FileRenamerTool");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join("crash.log"), info.to_string());
    }));

    let icon = {
        let image = image::load_from_memory(include_bytes!("../icon.png"))
            .expect("Failed to load window icon")
            .into_rgba8();
        let (width, height) = image.dimensions();
        egui::IconData {
            rgba: image.into_raw(),
            width,
            height,
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_maximized(true)
            .with_icon(icon),
        ..Default::default()
    };

    let result = eframe::run_native(
        "File Renamer",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    );
    if let Err(e) = &result {
        let dir = std::env::temp_dir().join("FileRenamerTool");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join("crash.log"), format!("eframe error: {e}"));
    }
    result
}

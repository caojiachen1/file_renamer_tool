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

    let mut viewport = egui::ViewportBuilder::default()
        .with_icon(icon)
        .with_position(egui::Pos2::ZERO);
    viewport = match work_area_client_size_points() {
        Some(size) => viewport.with_inner_size(size),
        None => viewport.with_maximized(true),
    };

    let options = eframe::NativeOptions {
        viewport,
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

/// 主屏工作区扣掉边框与标题栏后的客户区尺寸(egui 点)。
///
/// 不用 `ViewportBuilder::with_maximized`:winit 是用 `ShowWindow(SW_MAXIMIZE)` 落地最大化的,
/// 这一步会把还没绘制过的窗口直接推到屏幕上,启动时就先闪一个黑框。
#[repr(C)]
struct WinRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct WinPoint {
    x: i32,
    y: i32,
}

#[repr(C)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: WinRect,
    rc_work: WinRect,
    dw_flags: u32,
}

#[link(name = "user32")]
extern "system" {
    fn GetSystemMetrics(index: i32) -> i32;
    fn GetDpiForSystem() -> u32;
    fn MonitorFromPoint(pt: WinPoint, flags: u32) -> *mut std::ffi::c_void;
    fn GetMonitorInfoW(h: *mut std::ffi::c_void, mi: *mut MonitorInfo) -> i32;
}

/// 主屏去掉任务栏后的工作区,换算成 egui 点。
///
/// 进程 DPI 感知与否都会得到同一个结果:不感知时这些 API 返回的就是逻辑像素,
/// 此时 `GetDpiForSystem` 也是 96,除下来仍然是点。
fn work_area_client_size_points() -> Option<egui::Vec2> {
    const SM_CXSIZEFRAME: i32 = 32;
    const SM_CYSIZEFRAME: i32 = 33;
    const SM_CXPADDEDBORDER: i32 = 92;
    const SM_CYCAPTION: i32 = 4;
    const MONITOR_DEFAULTTONEAREST: u32 = 1;

    let dpi = unsafe { GetDpiForSystem() };
    if dpi == 0 {
        return None;
    }

    let mut info = MonitorInfo {
        cb_size: std::mem::size_of::<MonitorInfo>() as u32,
        rc_monitor: WinRect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        rc_work: WinRect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        dw_flags: 0,
    };
    let monitor = unsafe { MonitorFromPoint(WinPoint { x: 0, y: 0 }, MONITOR_DEFAULTTONEAREST) };
    if monitor.is_null()
        || unsafe { GetMonitorInfoW(monitor, &mut info as *mut MonitorInfo) } == 0
    {
        return None;
    }

    let scale = dpi as f32 / 96.0;
    let border_x = unsafe { GetSystemMetrics(SM_CXSIZEFRAME) + GetSystemMetrics(SM_CXPADDEDBORDER) };
    let border_y = unsafe { GetSystemMetrics(SM_CYSIZEFRAME) + GetSystemMetrics(SM_CXPADDEDBORDER) };
    let caption = unsafe { GetSystemMetrics(SM_CYCAPTION) };

    let w = (info.rc_work.right - info.rc_work.left) - 2 * border_x;
    let h = (info.rc_work.bottom - info.rc_work.top) - caption - 2 * border_y;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some(egui::vec2(w as f32 / scale, h as f32 / scale))
}

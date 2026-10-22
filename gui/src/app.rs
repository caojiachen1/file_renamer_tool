use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crossbeam_channel::TryRecvError;
use eframe::egui;
use file_renamer_lib::{Algorithm, ProcessOptions, ProcessingMode, ProgressReporter};

use crate::theme::{self, colors};

const ALG: &[&str] = &["MD5", "SHA1", "SHA256", "SHA512", "CRC32", "BLAKE2B"];
const MODES: &[(&str, &str)] = &[
    ("multi-thread", "Multi Thread (默认)"),
    ("batch-mode", "Batch Mode"),
    ("single-thread", "Single Thread"),
];
const DISPLAY_LINES: usize = 2000;

fn log_dir() -> PathBuf {
    std::env::temp_dir().join("FileRenamerTool")
}

struct ChannelReporter {
    tx: crossbeam_channel::Sender<String>,
    ctx: egui::Context,
}

impl ProgressReporter for ChannelReporter {
    fn on_output(&self, text: &str) {
        let _ = self.tx.send(text.to_string());
        self.ctx
            .request_repaint_after(std::time::Duration::from_millis(16));
    }
}

pub struct App {
    maximize_pending: bool,
    directory: String,
    algorithm_index: usize,
    mode_index: usize,
    extensions: String,
    threads: String,
    batch_size: String,
    recursive: bool,
    execute: bool,
    is_running: bool,
    lines: VecDeque<String>,
    log_writer: Option<BufWriter<File>>,
    log_path: Option<String>,
    total_lines: usize,
    rx: Option<crossbeam_channel::Receiver<String>>,
    folder_rx: Option<crossbeam_channel::Receiver<Option<String>>>,
    cancel_flag: Arc<AtomicBool>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply(&cc.egui_ctx);
        Self {
            maximize_pending: true,
            directory: String::new(),
            algorithm_index: 0,
            mode_index: 0,
            extensions: "jpg,jpeg,png".into(),
            threads: String::new(),
            batch_size: String::new(),
            recursive: false,
            execute: false,
            is_running: false,
            lines: VecDeque::new(),
            log_writer: None,
            log_path: None,
            total_lines: 0,
            rx: None,
            folder_rx: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    fn push_line(&mut self, line: String) {
        self.total_lines += 1;
        if self.lines.len() >= DISPLAY_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    fn poll_folder(&mut self) {
        let Some(rx) = &self.folder_rx else { return };
        match rx.try_recv() {
            Ok(Some(path)) => {
                self.directory = path;
                self.folder_rx = None;
            }
            Ok(None) | Err(TryRecvError::Disconnected) => self.folder_rx = None,
            Err(TryRecvError::Empty) => {}
        }
    }

    fn drain_output(&mut self) {
        let Some(rx) = &self.rx else { return };
        let mut chunks: Vec<String> = Vec::new();
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok(chunk) => chunks.push(chunk),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }

        if !chunks.is_empty() {
            if let Some(w) = &mut self.log_writer {
                for chunk in &chunks {
                    let _ = w.write_all(chunk.as_bytes());
                }
                let _ = w.flush();
            }
            for chunk in &chunks {
                for line in chunk.split('\n') {
                    if line.is_empty() {
                        continue;
                    }
                    self.push_line(line.to_string());
                }
            }
        }

        if disconnected {
            if let Some(mut w) = self.log_writer.take() {
                let _ = w.flush();
            }
            self.is_running = false;
            self.rx = None;
        }
    }

    fn browse_folder(&mut self, ctx: &egui::Context) {
        if self.folder_rx.is_some() {
            return;
        }
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.folder_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .set_title("选择文件夹")
                .pick_folder()
                .map(|p| p.to_string_lossy().to_string());
            let _ = tx.send(picked);
            ctx.request_repaint();
        });
    }

    fn start_run(&mut self, ctx: &egui::Context) {
        if self.is_running || self.directory.trim().is_empty() {
            return;
        }
        self.lines.clear();
        self.total_lines = 0;
        self.push_line("Starting...".into());

        let dir = log_dir();
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("run_{}.log", timestamp_tag()));
        self.log_path = Some(path.to_string_lossy().to_string());
        self.log_writer = File::create(&path)
            .ok()
            .map(|f| BufWriter::with_capacity(64 * 1024, f));

        let algorithm = match ALG[self.algorithm_index] {
            "SHA1" => Algorithm::Sha1,
            "SHA256" => Algorithm::Sha256,
            "SHA512" => Algorithm::Sha512,
            "CRC32" => Algorithm::Crc32,
            "BLAKE2B" => Algorithm::Blake2b,
            _ => Algorithm::Md5,
        };
        let mode = match MODES[self.mode_index].0 {
            "single-thread" => ProcessingMode::SingleThread,
            "batch-mode" => ProcessingMode::BatchMode,
            _ => ProcessingMode::MultiThread,
        };
        let allowed_extensions: HashSet<String> = self
            .extensions
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .map(|s| if s.starts_with('.') { s } else { format!(".{}", s) })
            .collect();
        let num_threads: usize = self
            .threads
            .trim()
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or_else(num_cpus::get);
        let batch_size: usize = self
            .batch_size
            .trim()
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or_else(|| (num_threads * 4).max(1));

        let options = ProcessOptions {
            directory: PathBuf::from(self.directory.trim()),
            algorithm,
            recursive: self.recursive,
            dry_run: !self.execute,
            allowed_extensions,
            num_threads,
            batch_size,
            mode,
        };

        let (tx, rx) = crossbeam_channel::bounded::<String>(256);
        self.rx = Some(rx);
        self.cancel_flag.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.cancel_flag);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let reporter = Arc::new(ChannelReporter {
                tx,
                ctx: ctx.clone(),
            });
            file_renamer_lib::process_directory(options, reporter, cancel);
            ctx.request_repaint();
        });
        self.is_running = true;
    }

    fn stop_run(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.is_running = false;
        self.rx = None;
        if let Some(mut w) = self.log_writer.take() {
            let _ = w.flush();
        }
    }

    fn load_full_log(&mut self) {
        let Some(path) = &self.log_path else { return };
        let Ok(content) = std::fs::read_to_string(path) else {
            return;
        };
        self.lines.clear();
        self.total_lines = 0;
        for line in content.lines() {
            self.lines.push_back(line.to_string());
            self.total_lines += 1;
        }
    }

    fn view_settings(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        theme::heading(ui, "设置");
        ui.add_space(4.0);
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height(ui.available_height());

            theme::section_label(ui, "目录路径");
            ui.horizontal(|ui| {
                let button_width = 84.0;
                let edit_width = ui.available_width() - button_width - ui.spacing().item_spacing.x;
                ui.add_sized(
                    [edit_width, 34.0],
                    egui::TextEdit::singleline(&mut self.directory)
                        .hint_text("例如：D:\\Downloads")
                        .margin(egui::Margin::symmetric(10, 8)),
                );
                if ui
                    .add_sized([button_width, 34.0], egui::Button::new("选择...").corner_radius(6))
                    .clicked()
                {
                    self.browse_folder(ctx);
                }
            });
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new(
                    "请输入本机磁盘中的文件夹路径，或使用\"选择...\"打开文件夹对话框",
                )
                .size(12.0)
                .color(colors::TEXT_DISABLED),
            );

            theme::section_label(ui, "算法");
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                for (i, name) in ALG.iter().enumerate() {
                    if theme::toggle_button(ui, self.algorithm_index == i, name).clicked() {
                        self.algorithm_index = i;
                    }
                }
            });

            theme::section_label(ui, "模式");
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                for (i, (_, label)) in MODES.iter().enumerate() {
                    if theme::toggle_button(ui, self.mode_index == i, label).clicked() {
                        self.mode_index = i;
                    }
                }
            });

            theme::section_label(ui, "扩展名过滤");
            ui.add_sized(
                [ui.available_width(), 34.0],
                egui::TextEdit::singleline(&mut self.extensions)
                    .hint_text("jpg,png,txt")
                    .margin(egui::Margin::symmetric(10, 8)),
            );

            ui.add_space(14.0);
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.execute, "执行重命名");
                ui.add_space(20.0);
                ui.checkbox(&mut self.recursive, "包含子目录");
            });

            theme::section_label(ui, "高级参数");
            ui.horizontal(|ui| {
                let half = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
                ui.vertical(|ui| {
                    ui.set_width(half);
                    ui.label(egui::RichText::new("线程数").size(12.0).color(colors::TEXT_SECONDARY));
                    ui.add_sized(
                        [half, 34.0],
                        egui::TextEdit::singleline(&mut self.threads)
                            .hint_text("留空=自动")
                            .margin(egui::Margin::symmetric(10, 8)),
                    );
                });
                ui.vertical(|ui| {
                    ui.set_width(half);
                    ui.label(egui::RichText::new("批大小").size(12.0).color(colors::TEXT_SECONDARY));
                    ui.add_sized(
                        [half, 34.0],
                        egui::TextEdit::singleline(&mut self.batch_size)
                            .hint_text("留空=自动")
                            .margin(egui::Margin::symmetric(10, 8)),
                    );
                });
            });

            ui.add_space(20.0);
            ui.separator();
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                if theme::action_button(
                    ui,
                    "运行",
                    colors::BTN_SUCCESS,
                    colors::BTN_SUCCESS_HOVER,
                    egui::Color32::WHITE,
                    !self.is_running,
                )
                .clicked()
                {
                    self.start_run(ctx);
                }
                if theme::action_button(
                    ui,
                    "停止",
                    colors::BTN_DANGER,
                    colors::BTN_DANGER_HOVER,
                    egui::Color32::WHITE,
                    self.is_running,
                )
                .clicked()
                {
                    self.stop_run();
                }
                if theme::action_button(
                    ui,
                    "清空",
                    colors::BTN_SECONDARY,
                    colors::BTN_SECONDARY_HOVER,
                    colors::TEXT,
                    true,
                )
                .clicked()
                {
                    self.lines.clear();
                    self.total_lines = 0;
                }
            });
        });
    }

    fn view_output(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            theme::heading(ui, "输出");
            if self.total_lines > 0 {
                ui.label(
                    egui::RichText::new(format!("{} 行", self.total_lines))
                        .size(12.0)
                        .color(colors::TEXT_SECONDARY),
                );
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.log_path.is_some() && !self.is_running {
                    let btn = egui::Button::new(
                        egui::RichText::new("加载完整日志").size(12.0).color(egui::Color32::WHITE),
                    )
                    .fill(colors::ACCENT)
                    .corner_radius(6);
                    if ui.add(btn).clicked() {
                        self.load_full_log();
                    }
                }
                let (dot, text) = if self.is_running {
                    (colors::BTN_SUCCESS, "运行中")
                } else {
                    (colors::TEXT_DISABLED, "就绪")
                };
                ui.label(egui::RichText::new(text).size(12.0).color(colors::TEXT_SECONDARY));
                let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, dot);
            });
        });
        ui.add_space(4.0);

        let frame = theme::card_frame().fill(colors::INPUT_BG);
        frame.show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            ui.spacing_mut().item_spacing.y = 2.0;
            let row_height = ui.text_style_height(&egui::TextStyle::Monospace);
            egui::ScrollArea::both()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show_rows(ui, row_height, self.lines.len(), |ui, range| {
                    for line in self.lines.range(range) {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(line.as_str())
                                    .monospace()
                                    .color(colors::TEXT),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    }
                });
        });
    }
}

impl eframe::App for App {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_folder();
        self.drain_output();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // 最大化必须等窗口画好并显示之后再发:`ui()` 只在可见时被调用,而 logic() 在隐藏的首帧就跑,
        // 那时发命令会让 winit 走 ShowWindow(SW_MAXIMIZE),把还没绘制过的窗口直接掀出来变成黑框。
        if self.maximize_pending {
            self.maximize_pending = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(colors::BG).inner_margin(16))
            .show(ui, |ui| {
                let height = ui.available_height();
                ui.columns(2, |cols| {
                    cols[0].set_min_height(height);
                    self.view_settings(&mut cols[0], &ctx);
                    cols[1].set_min_height(height);
                    self.view_output(&mut cols[1]);
                });
            });
    }
}

fn timestamp_tag() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86400) as i64;
    let t = secs % 86400;
    // Howard Hinnant's civil_from_days algorithm
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        y,
        m,
        d,
        t / 3600,
        (t % 3600) / 60,
        t % 60
    )
}

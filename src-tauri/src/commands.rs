use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tauri::Emitter;
use file_renamer_lib::{Algorithm, ProcessOptions, ProcessingMode, ProgressReporter, process_directory};

pub struct AppState {
    pub cancel_flag: Arc<AtomicBool>,
    pub log_path: Mutex<Option<String>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            log_path: Mutex::new(None),
        }
    }
}

/// Low-frequency reporter: buffers output, flushes every 200ms or 4KB.
/// Same pattern as iced's crossbeam_channel + 16ms Tick, but tuned for Tauri IPC.
///
/// Writes all output to a log file on disk (64KB write buffer) so the frontend
/// can display a truncated view and load the full log on demand.
///
/// Optimization: checks buf.len() first (1 lock) and only checks time (2nd lock)
/// if the buffer is small — avoids the time lock entirely during high throughput.
struct LowFreqReporter {
    app: tauri::AppHandle,
    buf: Mutex<String>,
    last_flush: Mutex<Instant>,
    log_writer: Option<Mutex<BufWriter<File>>>,
}

impl LowFreqReporter {
    fn new(app: tauri::AppHandle, log_file: Option<File>) -> Self {
        Self {
            app,
            buf: Mutex::new(String::with_capacity(4096)),
            last_flush: Mutex::new(Instant::now()),
            log_writer: log_file.map(|f| Mutex::new(BufWriter::with_capacity(64 * 1024, f))),
        }
    }

    #[inline]
    fn flush(&self) {
        let mut b = self.buf.lock().unwrap();
        if b.is_empty() {
            return;
        }
        let text = std::mem::take(&mut *b);
        drop(b);

        // Write to log file first (before emitting, so disk I/O doesn't block IPC)
        if let Some(ref lw) = self.log_writer {
            if let Ok(mut w) = lw.lock() {
                let _ = w.write_all(text.as_bytes());
            }
        }

        let _ = self.app.emit("cli-output", serde_json::Value::Object({
            let mut m = serde_json::Map::with_capacity(1);
            m.insert("text".into(), serde_json::Value::String(text));
            m
        }));
    }

    #[inline]
    fn try_flush(&self) {
        // Fast path: only need buf lock — if buffer is large, flush immediately
        // without touching the time lock at all.
        let buf_large = {
            let b = self.buf.lock().unwrap();
            b.len() > 4096
        };

        let do_flush = buf_large || {
            // Slow path: buffer is small, check if enough time has passed
            let lf = self.last_flush.lock().unwrap();
            lf.elapsed() > Duration::from_millis(200)
        };

        if do_flush {
            self.flush();
            *self.last_flush.lock().unwrap() = Instant::now();
        }
    }

    /// Flush remaining buffered content and the underlying log file writer.
    fn finish(&self) {
        self.flush();
        if let Some(ref lw) = self.log_writer {
            if let Ok(mut w) = lw.lock() {
                let _ = w.flush();
            }
        }
    }
}

impl ProgressReporter for LowFreqReporter {
    #[inline]
    fn on_output(&self, text: &str) {
        self.buf.lock().unwrap().push_str(text);
        self.try_flush();
    }
}

#[tauri::command]
pub async fn run_cli(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    directory: String,
    algorithm: Option<String>,
    mode: Option<String>,
    extensions: Option<String>,
    threads: Option<String>,
    batch: Option<String>,
    execute: Option<bool>,
    _yes: Option<bool>,
    recursive: Option<bool>,
    _buffer_kb: Option<String>,
    _mmap_chunk_mb: Option<String>,
) -> Result<(), String> {
    let dir = directory.trim().to_string();
    if dir.is_empty() {
        return Err("目录路径不能为空".to_string());
    }
    let dir_path = PathBuf::from(&dir);
    if !dir_path.exists() {
        return Err(format!("目录不存在: {}", dir));
    }
    if !dir_path.is_dir() {
        return Err(format!("路径不是文件夹: {}", dir));
    }

    state.cancel_flag.store(false, Ordering::Relaxed);

    // Create log file (same pattern as iced GUI: logs/run_YYYYMMDD_HHMMSS.log)
    let log_path = {
        let _ = std::fs::create_dir_all("logs");
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let d = secs / 86400;
        let t = secs % 86400;
        let y = 1970u32 + (d as u32 * 4 / 1461);
        let rem = d - (((y - 1970) as u64 * 1461) / 4);
        let m = (rem / 31 + 1).min(12);
        let day = (rem % 31 + 1) as u32;
        let h = (t / 3600) as u32;
        let mi = ((t % 3600) / 60) as u32;
        let s = (t % 60) as u32;
        format!("logs/run_{:04}{:02}{:02}_{:02}{:02}{:02}.log", y, m, day, h, mi, s)
    };

    let log_file = File::create(&log_path).ok();
    *state.log_path.lock().unwrap() = Some(log_path);

    let algo = algorithm.unwrap_or_else(|| "MD5".to_string()).to_uppercase();
    let algorithm = Algorithm::from_str(&algo).ok_or_else(|| {
        format!("不支持的算法: {}", algo)
    })?;

    let m = mode.unwrap_or_else(|| "multi-thread".to_string()).to_lowercase();
    let processing_mode = match m.as_str() {
        "single-thread" => ProcessingMode::SingleThread,
        "batch-mode" => ProcessingMode::BatchMode,
        _ => ProcessingMode::MultiThread,
    };

    let dry_run = !execute.unwrap_or(false);

    let allowed_extensions: HashSet<String> = match extensions.as_ref() {
        Some(ext) if !ext.trim().is_empty() => {
            ext.split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let trimmed = s.trim().trim_start_matches('.').to_lowercase();
                    if trimmed.starts_with('.') { trimmed } else { format!(".{}", trimmed) }
                })
                .collect()
        }
        _ => HashSet::new(),
    };

    let num_threads: usize = threads
        .as_ref()
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| {
            let n = num_cpus::get();
            if n == 0 { 4 } else { n }
        });

    let batch_size: usize = batch
        .as_ref()
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| std::cmp::max(1, num_threads * 4));

    let options = ProcessOptions {
        directory: dir_path,
        algorithm,
        recursive: recursive.unwrap_or(false),
        dry_run,
        allowed_extensions,
        num_threads,
        batch_size,
        mode: processing_mode,
    };

    // std::thread::spawn — same as iced, zero tokio overhead
    let reporter = Arc::new(LowFreqReporter::new(app.clone(), log_file));
    let reporter_clone = reporter.clone();
    let cancel = Arc::clone(&state.cancel_flag);
    std::thread::spawn(move || {
        process_directory(options, reporter_clone, cancel);
        // Final flush (both IPC buffer and log file writer)
        reporter.finish();
        // Signal done
        let _ = app.emit("cli-output", serde_json::Value::Object({
            let mut m = serde_json::Map::with_capacity(2);
            m.insert("text".into(), serde_json::Value::String(String::new()));
            m.insert("done".into(), serde_json::Value::Bool(true));
            m
        }));
    });

    Ok(())
}

#[tauri::command]
pub async fn stop_cli(state: tauri::State<'_, AppState>) -> Result<bool, String> {
    state.cancel_flag.store(true, Ordering::Relaxed);
    Ok(true)
}

#[tauri::command]
pub fn which_exe() -> serde_json::Value {
    serde_json::json!({
        "path": "built-in",
        "exists": true,
    })
}

#[tauri::command]
pub async fn browse_folder(_app: tauri::AppHandle) -> Result<String, String> {
    use tauri_plugin_dialog::DialogExt;
    let folder = _app
        .dialog()
        .file()
        .set_title("选择文件夹")
        .blocking_pick_folder();
    match folder {
        Some(path) => Ok(path.to_string()),
        None => Err("cancelled".to_string()),
    }
}

#[tauri::command]
pub async fn read_log_file(state: tauri::State<'_, AppState>) -> Result<String, String> {
    let path = state.log_path.lock().unwrap().clone();
    match path {
        Some(p) => std::fs::read_to_string(&p).map_err(|e| format!("读取日志失败: {}", e)),
        None => Err("没有可用的日志文件".to_string()),
    }
}

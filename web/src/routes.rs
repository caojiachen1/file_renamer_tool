use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response, Sse};
use axum::response::sse::Event;
use axum::Json;
use futures::StreamExt;
use serde::Deserialize;
use tokio_stream::wrappers::ReceiverStream;

use file_renamer_lib::{
    Algorithm, ProcessOptions, ProcessingMode, ProgressReporter, process_directory,
};

use crate::state::AppState;

#[derive(Deserialize)]
pub struct ProcessRequest {
    pub directory: String,
    pub algorithm: Option<String>,
    pub mode: Option<String>,
    pub extensions: Option<String>,
    pub threads: Option<String>,
    pub batch: Option<String>,
    pub execute: Option<bool>,
    pub recursive: Option<bool>,
}

// ── High-performance reporter: sync mpsc, minimal buffering ──

struct FastReporter {
    tx: mpsc::Sender<String>,
    buf: Mutex<String>,
    last_flush: Mutex<Instant>,
}

impl FastReporter {
    fn new(tx: mpsc::Sender<String>) -> Self {
        Self {
            tx,
            buf: Mutex::new(String::with_capacity(4096)),
            last_flush: Mutex::new(Instant::now()),
        }
    }

    fn flush(&self) {
        let mut b = self.buf.lock().unwrap();
        if b.is_empty() {
            return;
        }
        let text = std::mem::take(&mut *b);
        drop(b);
        let _ = self.tx.send(text);
    }

    #[inline]
    fn try_flush(&self) {
        let do_flush = {
            let b = self.buf.lock().unwrap();
            let lf = self.last_flush.lock().unwrap();
            b.len() > 1024 || lf.elapsed() > Duration::from_millis(5)
        };
        if do_flush {
            self.flush();
            *self.last_flush.lock().unwrap() = Instant::now();
        }
    }
}

impl ProgressReporter for FastReporter {
    #[inline]
    fn on_output(&self, text: &str) {
        self.buf.lock().unwrap().push_str(text);
        self.try_flush();
    }
}

// ── Handlers ──

pub async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

pub async fn browse() -> Result<Json<serde_json::Value>, StatusCode> {
    match rfd::FileDialog::new()
        .set_title("选择文件夹")
        .pick_folder()
    {
        Some(path) => Ok(Json(
            serde_json::json!({ "path": path.to_string_lossy().to_string() }),
        )),
        None => Err(StatusCode::OK),
    }
}

pub async fn process(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ProcessRequest>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    let dir = req.directory.trim().to_string();
    if dir.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "目录路径不能为空" })),
        ));
    }
    let dir_path = PathBuf::from(&dir);
    if !dir_path.exists() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": format!("目录不存在: {}", dir) })),
        ));
    }
    if !dir_path.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": format!("路径不是文件夹: {}", dir) })),
        ));
    }

    state.reset();

    let algo_str = req.algorithm.unwrap_or_else(|| "MD5".to_string()).to_uppercase();
    let algorithm = Algorithm::from_str(&algo_str).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": format!("不支持的算法: {}", algo_str) })),
        )
    })?;

    let m = req.mode.unwrap_or_else(|| "multi-thread".to_string()).to_lowercase();
    let processing_mode = match m.as_str() {
        "single-thread" => ProcessingMode::SingleThread,
        "batch-mode" => ProcessingMode::BatchMode,
        _ => ProcessingMode::MultiThread,
    };

    let dry_run = !req.execute.unwrap_or(false);

    let allowed_extensions: HashSet<String> = match req.extensions.as_ref() {
        Some(ext) if !ext.trim().is_empty() => ext
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| {
                let trimmed = s.trim().trim_start_matches('.').to_lowercase();
                if trimmed.starts_with('.') {
                    trimmed
                } else {
                    format!(".{}", trimmed)
                }
            })
            .collect(),
        _ => HashSet::new(),
    };

    let num_threads: usize = req
        .threads
        .as_ref()
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| {
            let n = num_cpus::get();
            if n == 0 { 4 } else { n }
        });

    let batch_size: usize = req
        .batch
        .as_ref()
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| std::cmp::max(1, num_threads * 4));

    let options = ProcessOptions {
        directory: dir_path,
        algorithm,
        recursive: req.recursive.unwrap_or(false),
        dry_run,
        allowed_extensions,
        num_threads,
        batch_size,
        mode: processing_mode,
    };

    let tx = state.raw_tx.clone();
    let cancel = state.cancel_flag.clone();

    tokio::task::spawn_blocking(move || {
        let reporter = Arc::new(FastReporter::new(tx.clone()));
        process_directory(options, reporter.clone(), cancel);
        reporter.flush();
        // Signal done with a sentinel
        let _ = tx.send(String::new());
    });

    Ok(StatusCode::OK)
}

pub async fn stop(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.cancel();
    Json(serde_json::json!({ "ok": true }))
}

pub async fn sse_handler(
    State(state): State<Arc<AppState>>,
) -> Response {
    // Take the receiver - only one SSE client at a time
    let rx = {
        let mut lock = state.tokio_rx.lock().await;
        lock.take().expect("SSE receiver already taken - only one client supported")
    };
    let stream = ReceiverStream::new(rx).map(|msg| {
        if msg.is_empty() {
            // Done sentinel
            Ok::<_, std::convert::Infallible>(
                Event::default().data(r#"{"text":"","done":true}"#)
            )
        } else {
            // Wrap raw text in minimal JSON for the frontend
            Ok::<_, std::convert::Infallible>(
                Event::default().data(format!(r#"{{"text":"{}"}}"#, escape_json(&msg)))
            )
        }
    });
    Sse::new(stream)
        .keep_alive(
            axum::response::sse::KeepAlive::default()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response()
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

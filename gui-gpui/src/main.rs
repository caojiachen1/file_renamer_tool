#![windows_subsystem = "windows"]
mod menu;
mod view;

use file_renamer_gpui::*;
use gpui::{prelude::*, *};
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{Arc, atomic::Ordering::Relaxed},
    time::Duration,
};

const ALGORITHMS: [Algorithm; 6] = [
    Algorithm::Md5,
    Algorithm::Sha1,
    Algorithm::Sha256,
    Algorithm::Sha512,
    Algorithm::Crc32,
    Algorithm::Blake2b,
];

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    All,
    Ready,
    Issues,
    Done,
}
#[derive(Clone, Copy)]
enum Command {
    Browse,
    Preview,
    Stop,
    Confirm,
    Apply,
    Dismiss,
    Algorithm(Algorithm),
    CycleReadMode,
    Recursive,
    Pictures,
    AllFiles,
    Custom,
    Threads(i32),
    Filter(Filter),
    Select(usize),
    RowAction(RowAction),
}

#[derive(Clone, Copy)]
enum RowAction {
    Open,
    Reveal,
    CopyName,
    CopyTarget,
    CopyHash,
    CopyPath,
}

impl RowAction {
    fn enabled(self, row: &Row, renaming: bool) -> bool {
        match self {
            Self::CopyTarget | Self::CopyHash => !row.target.is_empty(),
            Self::CopyName => true,
            Self::Open | Self::Reveal | Self::CopyPath => !renaming,
        }
    }
}

fn current_path(row: &Row) -> PathBuf {
    let path = if row.status == Status::Renamed {
        row.path.with_file_name(&row.target)
    } else {
        row.path.clone()
    };
    if path.is_absolute() {
        path
    } else {
        std::path::absolute(&path).unwrap_or(path)
    }
}

#[derive(Clone, Copy)]
struct ContextMenu {
    position: Point<Pixels>,
    row: Option<usize>,
}

#[derive(Default)]
struct Stats {
    total: usize,
    completed: usize,
    ready: usize,
    errors: usize,
    conflicts: usize,
    same: usize,
    renamed: usize,
    enumeration_errors: usize,
    links: usize,
    elapsed: f64,
    first: Option<Duration>,
    scan: Option<Duration>,
    bytes: u64,
    rate: f64,
    speed: f64,
    history: VecDeque<f64>,
    types: HashMap<String, (usize, u64)>,
    indexed: usize,
    done: bool,
    cancelled: bool,
    failed: bool,
    scanned: bool,
}

struct Renamer {
    config: Settings,
    focus: FocusHandle,
    job: Option<Arc<Job>>,
    stats: Stats,
    picking: bool,
    confirming: bool,
    editing: Option<String>,
    message: String,
    filter: Filter,
    indices: Vec<usize>,
    selected: Option<usize>,
    scroll: UniformListScrollHandle,
    thumb_grab: Option<f32>,
    menu: Option<ContextMenu>,
}

impl Drop for Renamer {
    fn drop(&mut self) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Relaxed);
        }
    }
}

impl Renamer {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        focus.focus(window);
        cx.observe_window_activation(window, |app, window, cx| {
            if !window.is_window_active() {
                app.thumb_grab = None;
                app.menu = None;
                cx.notify();
            }
        })
        .detach();
        let mut app = Self {
            config: Settings {
                root: PathBuf::new(),
                algorithm: Algorithm::Md5,
                recursive: false,
                extensions: IMAGES.into(),
                threads: 0,
                mode: ReadMode::Auto,
            },
            focus,
            job: None,
            stats: Stats::default(),
            picking: false,
            confirming: false,
            editing: None,
            message: String::new(),
            filter: Filter::All,
            indices: vec![],
            selected: None,
            thumb_grab: None,
            menu: None,
            scroll: UniformListScrollHandle::default(),
        };
        if let Some(path) = std::env::args_os().nth(1) {
            app.config.root = path.into();
        }
        app
    }

    fn busy(&self) -> bool {
        self.job.is_some() && !self.stats.done
    }
    fn thread_count(&self) -> usize {
        if self.config.threads != 0 {
            return self.config.threads;
        }
        self.job
            .as_ref()
            .map(|job| job.workers.load(Relaxed))
            .filter(|&n| n > 0)
            .unwrap_or_else(auto_threads)
    }
    fn applying(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.applying)
    }
    fn can_apply(&self) -> bool {
        self.stats.done
            && !self.stats.failed
            && !self.stats.cancelled
            && self.stats.enumeration_errors == 0
            && self.stats.ready > 0
            && !self.applying()
    }
    fn reset(&mut self) {
        self.job = None;
        self.stats = Stats::default();
        self.select_filter(Filter::All);
        self.message.clear();
    }

    fn select_filter(&mut self, filter: Filter) {
        self.filter = filter;
        self.indices.clear();
        self.selected = None;
        self.menu = None;
        self.thumb_grab = None;
        self.scroll = UniformListScrollHandle::default();
        if filter != Filter::All
            && let Some(job) = &self.job
        {
            let r = job.report.lock().unwrap();
            self.indices
                .extend(r.rows.iter().enumerate().filter_map(|(i, row)| {
                    let show = match filter {
                        Filter::Issues => {
                            !matches!(row.status, Status::Same | Status::Ready | Status::Renamed)
                        }
                        Filter::Ready => row.status == Status::Ready,
                        Filter::Done => matches!(row.status, Status::Same | Status::Renamed),
                        _ => true,
                    };
                    show.then_some(i)
                }));
        }
    }

    fn choose(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.picking || self.busy() || self.confirming || self.editing.is_some() {
            return;
        }
        self.reset();
        self.config.root = path;
        self.act(Command::Preview, cx);
    }

    fn watch(&mut self, job: Arc<Job>, cx: &mut Context<Self>) {
        self.reset();
        self.job = Some(job);
        cx.spawn(async move |this, cx| {
            let mut initial = true;
            loop {
                Timer::after(Duration::from_millis(if initial { 16 } else { 100 })).await;
                initial = false;
                if !this
                    .update(cx, |app, cx| {
                        app.refresh();
                        cx.notify();
                        app.busy()
                    })
                    .unwrap_or(false)
                {
                    break;
                }
            }
        })
        .detach();
    }

    fn refresh(&mut self) {
        let Some(job) = self.job.as_ref() else { return };
        let r = job.report.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut self.stats;
        let elapsed = r
            .finished
            .unwrap_or_else(|| job.start.elapsed())
            .as_secs_f64();
        let dt = (elapsed - s.elapsed).max(0.000001);
        let speed = (r.bytes - s.bytes) as f64 / dt / 1048576.;
        if s.history.len() == 64 {
            s.history.pop_front();
        }
        s.history.push_back(speed);
        s.done = r.finished.is_some();
        let seconds = elapsed.max(0.000001);
        if s.done {
            s.speed = r.bytes as f64 / seconds / 1048576.;
            s.rate = r.completed as f64 / seconds;
        } else {
            s.speed = s.speed * 0.7 + speed * 0.3;
            s.rate = s.rate * 0.7 + (r.completed - s.completed) as f64 / dt * 0.3;
        }
        s.elapsed = elapsed;
        s.scan = r.scanned;
        s.first = r.first;
        s.total = job.discovered.load(Relaxed);
        s.completed = r.completed;
        s.bytes = r.bytes;
        s.ready = r.ready;
        s.errors = r.errors;
        s.conflicts = r.conflicts;
        s.same = r.same;
        s.renamed = r.renamed;
        s.cancelled = r.cancelled;
        s.failed = r.crashed;
        s.enumeration_errors = r.enumeration_errors;
        s.links = r.links;
        s.scanned = r.scanned.is_some() || job.applying;
        for row in &r.rows[s.indexed..] {
            let ext = row
                .path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("无扩展名")
                .to_uppercase();
            let stat = s.types.entry(ext).or_default();
            stat.0 += 1;
            stat.1 += row.size;
        }
        s.indexed = r.rows.len();
    }

    fn show_menu(&mut self, position: Point<Pixels>, row: Option<usize>, cx: &mut Context<Self>) {
        if self.picking || self.confirming || self.editing.is_some() || self.thumb_grab.is_some() {
            return;
        }
        if let Some(i) = row {
            self.selected = Some(i);
            self.message.clear();
        }
        self.menu = Some(ContextMenu { position, row });
        cx.stop_propagation();
        cx.notify();
    }

    fn row_action(&mut self, action: RowAction, cx: &mut Context<Self>) {
        let (Some(i), Some(job)) = (self.selected, &self.job) else {
            return;
        };
        // Don't hold the worker lock across clipboard or shell operations.
        let Some(row) = job.report.lock().unwrap().rows.get(i).cloned() else {
            return;
        };
        if !action.enabled(&row, self.applying() && self.busy()) {
            return;
        }
        use RowAction::*;
        let (text, message) = match action {
            Open => return cx.open_with_system(&current_path(&row)),
            Reveal => return cx.reveal_path(&current_path(&row)),
            CopyName => (
                row.path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                "已复制原文件名",
            ),
            CopyTarget => (
                row.target.to_string_lossy().into_owned(),
                "已复制目标文件名",
            ),
            CopyHash => (
                std::path::Path::new(&row.target)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                "已复制哈希值",
            ),
            CopyPath => (current_path(&row).display().to_string(), "已复制文件路径"),
        };
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.message = message.into();
    }

    fn act(&mut self, a: Command, cx: &mut Context<Self>) {
        use Command::*;
        if self.picking || (self.busy() && !matches!(a, Stop | Select(_) | RowAction(_))) {
            return;
        }
        if (self.confirming || self.editing.is_some()) && !matches!(a, Dismiss | Apply) {
            return;
        }
        self.menu = None;
        self.thumb_grab = None;
        match a {
            Browse => {
                self.picking = true;
                self.message.clear();
                // Keep the native folder dialog on the foreground COM apartment,
                // owned by this window. Worker threads can reject STA initialization.
                let dialog = cx.prompt_for_paths(PathPromptOptions {
                    files: false,
                    directories: true,
                    multiple: false,
                    prompt: Some("选择文件夹".into()),
                });
                cx.spawn(async move |this, cx| {
                    let picked = dialog.await;
                    this.update(cx, |app, cx| {
                        app.picking = false;
                        match picked {
                            Ok(Ok(Some(mut paths))) => {
                                if let Some(path) = paths.pop() {
                                    app.choose(path, cx)
                                }
                            }
                            Ok(Ok(None)) => {}
                            _ => {
                                app.message =
                                    "无法打开文件夹选择器，请拖入文件夹或按 Ctrl + V 粘贴路径"
                                        .into()
                            }
                        }
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }
            Preview => {
                if self.config.root.as_os_str().is_empty() {
                    return self.act(Browse, cx);
                }
                self.watch(Job::preview(self.config.clone(), false), cx);
            }
            Stop => {
                if let Some(job) = &self.job {
                    job.cancel.store(true, Relaxed);
                }
            }
            Confirm => self.confirming = self.can_apply(),
            Dismiss => {
                self.confirming = false;
                self.editing = None;
            }
            Apply => {
                if let Some(text) = self.editing.take() {
                    let values = text
                        .split([',', '，', ';', ' '])
                        .map(|v| v.trim().trim_start_matches('.'))
                        .filter(|v| !v.is_empty())
                        .collect::<Vec<_>>();
                    if !values.is_empty() {
                        self.config.extensions = values.join(",").to_lowercase();
                        self.reset();
                    }
                } else if self.confirming && self.can_apply() {
                    self.confirming = false;
                    if let Some(job) = self.job.as_ref().and_then(|job| job.apply()) {
                        self.watch(job, cx);
                    }
                }
            }
            Algorithm(a) => {
                self.config.algorithm = a;
                self.reset();
            }
            Recursive => {
                self.config.recursive = !self.config.recursive;
                self.reset();
            }
            CycleReadMode => {
                self.config.mode = match self.config.mode {
                    ReadMode::Auto => ReadMode::Steady,
                    ReadMode::Steady => ReadMode::Cached,
                    ReadMode::Cached => ReadMode::Auto,
                };
                self.reset();
            }
            Pictures => {
                self.config.extensions = IMAGES.into();
                self.reset();
            }
            AllFiles => {
                self.config.extensions.clear();
                self.reset();
            }
            Custom => {
                self.editing = Some(if self.config.extensions == IMAGES {
                    String::new()
                } else {
                    self.config.extensions.clone()
                })
            }
            Threads(n) => {
                self.config.threads = if n == 0 {
                    0
                } else {
                    (self.thread_count() as i32 + n).clamp(1, 64) as usize
                };
                self.reset();
            }
            Filter(filter) => self.select_filter(filter),
            Select(i) => {
                self.selected = Some(i);
                self.message.clear();
            }
            RowAction(action) => self.row_action(action, cx),
        }
        cx.notify();
    }

    fn key(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let k = &event.keystroke;
        let ctrl = k.modifiers.control;
        let text = |cx: &mut Context<Self>| {
            cx.read_from_clipboard()
                .and_then(|c| c.text())
                .unwrap_or_default()
        };
        if self.menu.is_some() || self.thumb_grab.is_some() {
            if k.key == "escape" {
                self.menu = None;
                self.thumb_grab = None;
                cx.notify();
                return;
            }
            if self.menu.take().is_some() {
                cx.notify();
            }
        }
        if k.key == "escape" {
            self.act(
                if self.busy() {
                    Command::Stop
                } else {
                    Command::Dismiss
                },
                cx,
            );
            return;
        }
        if let Some(input) = self.editing.as_mut() {
            match k.key.as_str() {
                "enter" => self.act(Command::Apply, cx),
                "backspace" => {
                    input.pop();
                }
                "a" if ctrl => input.clear(),
                key => {
                    let value = if ctrl && key == "v" {
                        text(cx)
                    } else if key == "space" {
                        " ".into()
                    } else if key.len() == 1 {
                        key.to_owned()
                    } else {
                        String::new()
                    };
                    input.extend(
                        value
                            .chars()
                            .filter(|c| c.is_alphanumeric() || ",. ;，".contains(*c))
                            .take(180usize.saturating_sub(input.chars().count())),
                    );
                }
            }
            cx.notify();
            return;
        }
        if self.confirming || self.picking {
            return;
        }
        match k.key.as_str() {
            "o" if ctrl => self.act(Command::Browse, cx),
            "v" if ctrl => {
                let s = text(cx);
                let path = s.trim().trim_matches('"');
                if !path.is_empty() {
                    self.choose(path.into(), cx)
                }
            }
            "f5" => self.act(Command::Preview, cx),
            "c" if ctrl => self.act(Command::RowAction(RowAction::CopyTarget), cx),
            "home" | "end" if self.stats.indexed > 0 => {
                let n = if self.filter == Filter::All {
                    self.stats.indexed
                } else {
                    self.indices.len()
                };
                self.scroll.scroll_to_item(
                    if k.key == "home" {
                        0
                    } else {
                        n.saturating_sub(1)
                    },
                    ScrollStrategy::Top,
                );
                cx.notify();
            }
            _ => {}
        }
    }
}

fn main() {
    Application::new().run(|cx: &mut App| {
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(1260.), px(790.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Maximized(bounds)),
                window_min_size: Some(size(px(1040.), px(640.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("File Renamer  ·  文件重命名".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| Renamer::new(window, cx)),
        )
        .unwrap();
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use super::{Row, RowAction, Status, current_path};

    #[test]
    fn row_actions_use_actual_name_and_reject_missing_targets() {
        let mut row = Row {
            path: r"C:\samples\before.jpg".into(),
            size: 10,
            target: "after.jpg".into(),
            status: Status::Ready,
        };
        assert_eq!(current_path(&row), row.path);
        assert!(!RowAction::Open.enabled(&row, true));
        assert!(!RowAction::CopyPath.enabled(&row, true));
        row.status = Status::Renamed;
        assert_eq!(current_path(&row), row.path.with_file_name("after.jpg"));
        row.status = Status::ReadError;
        row.target.clear();
        assert_eq!(current_path(&row), row.path);
        assert!(RowAction::CopyPath.enabled(&row, false));
        assert!(!RowAction::CopyHash.enabled(&row, false));
        assert!(!RowAction::CopyTarget.enabled(&row, false));
    }
}

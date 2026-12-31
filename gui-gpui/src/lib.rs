//! Read-only discovery and preview. No UI, log files or image decoders on this path.
mod rename;
use crossbeam_channel::{Sender, bounded};
pub use file_renamer_lib::Algorithm;
use file_renamer_lib::hash::hash_reader;
use std::os::windows::fs::OpenOptionsExt;
use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs::{self, File},
    os::windows::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;

// Windows uncached I/O needs aligned buffers and sector-sized requests, even
// for the final partial sector. Stop at the known EOF before another read.
struct DirectFile(File, u64);
impl std::io::Read for DirectFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.1 == 0 {
            return Ok(0);
        }
        let n = self.0.read(buf)?;
        if n == 0 || n as u64 > self.1 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        self.1 -= n as u64;
        Ok(n)
    }
}

pub const IMAGES: &str =
    "jpg,jpeg,png,webp,bmp,gif,tif,tiff,avif,heic,heif,jfif,jxl,dng,raw,cr2,nef,arw";
#[derive(Clone)]
pub struct Settings {
    pub root: PathBuf,
    pub algorithm: Algorithm,
    pub recursive: bool,
    pub extensions: String,
    /// Zero selects adaptive preview concurrency. Positive values are fixed.
    pub threads: usize,
    pub mode: ReadMode,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadMode {
    #[default]
    Auto,
    Steady,
    Cached,
}

impl ReadMode {
    // This estimates a reusable working set. It never reserves or pins memory.
    fn cache_budget(self) -> u64 {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        match self {
            Self::Steady => 0,
            Self::Cached => u64::MAX,
            Self::Auto => {
                let mut status = MEMORYSTATUSEX {
                    dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
                    ..Default::default()
                };
                // SAFETY: status has the required length and is writable for this call.
                if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
                    return 0;
                }
                status.ullAvailPhys / 5 * 4
            }
        }
    }
}

// Assign the cacheable subset before mixing the queue so repeated scans keep
// roughly the same files in the system cache. Small reads stay buffered.
fn use_direct(size: u64, remaining: &mut u64) -> bool {
    if size >= 64 * 1024 && size > *remaining {
        return true;
    }
    *remaining = remaining.saturating_sub(size);
    false
}

#[test]
fn mixed_reads_respect_budget_and_keep_small_files_buffered() {
    let mut remaining = 128 * 1024;
    assert!(use_direct(256 * 1024, &mut remaining));
    assert!(!use_direct(64 * 1024, &mut remaining));
    assert!(!use_direct(64 * 1024, &mut remaining));
    assert!(use_direct(64 * 1024, &mut remaining));
    assert!(!use_direct(63 * 1024, &mut remaining));
    assert_eq!(remaining, 0);
    assert_eq!(ReadMode::Steady.cache_budget(), 0);
    assert_eq!(ReadMode::Cached.cache_budget(), u64::MAX);
}

pub fn auto_threads() -> usize {
    (thread::available_parallelism().map_or(4, usize::from) * 3 / 2).min(32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Same,
    Conflict,
    ReadError,
    Changed,
    WriteError,
    Renamed,
}

#[derive(Clone)]
pub struct Row {
    pub path: PathBuf,
    pub size: u64,
    pub target: OsString,
    pub status: Status,
}

#[derive(Default)]
pub struct Report {
    pub rows: Vec<Row>,
    pub ready: usize,
    pub same: usize,
    pub conflicts: usize,
    pub errors: usize,
    pub renamed: usize,
    pub bytes: u64,
    pub completed: usize,
    pub finished: Option<Duration>,
    pub first: Option<Duration>,
    pub scanned: Option<Duration>,
    pub enumeration_errors: usize,
    pub links: usize,
    pub cancelled: bool,
    pub crashed: bool,
    // Timestamp and cumulative bytes per completion, only for aggregate benchmarks.
    pub samples: Vec<(Duration, u64)>,
}

pub struct Job {
    pub report: Mutex<Report>,
    pub discovered: AtomicUsize,
    pub workers: AtomicUsize,
    pub cancel: AtomicBool,
    pub start: Instant,
    pub applying: bool,
    settings: Settings,
}

impl Job {
    pub fn preview(settings: Settings, measure: bool) -> Arc<Self> {
        let job = Self::new(settings, Report::default(), false, 0);
        job.launch(move |job| job.scan(measure));
        job
    }

    fn new(settings: Settings, report: Report, applying: bool, count: usize) -> Arc<Self> {
        Arc::new(Self {
            settings,
            report: Mutex::new(report),
            discovered: AtomicUsize::new(count),
            workers: AtomicUsize::new(0),
            cancel: AtomicBool::new(false),
            start: Instant::now(),
            applying,
        })
    }

    fn launch(self: &Arc<Self>, work: impl FnOnce(&Self) + Send + 'static) {
        let job = self.clone();
        thread::spawn(move || {
            let crashed =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&job))).is_err();
            let mut report = job.report.lock().unwrap_or_else(|e| e.into_inner());
            report.cancelled = job.cancel.load(Relaxed);
            report.crashed = crashed;
            report.finished = Some(job.start.elapsed());
        });
    }

    fn scan(&self, measure: bool) {
        let (tasks, input) = bounded::<(PathBuf, u64, bool)>(4096);
        let (output, results) = bounded::<Row>(2048);
        thread::scope(|scope| {
            let adaptive = self.settings.threads == 0;
            let limit = if adaptive {
                auto_threads()
            } else {
                self.settings.threads.min(64)
            };
            let initial = if adaptive { limit.min(4) } else { limit };
            let spawn_worker = move || {
                let input = input.clone();
                let output = output.clone();
                scope.spawn(move || {
                    let mut storage = vec![0u8; 1024 * 1024 + 4096];
                    let offset = storage.as_ptr().align_offset(4096);
                    let scratch = &mut storage[offset..offset + 1024 * 1024];
                    while let Ok((path, size, direct)) = input.recv() {
                        if self.cancel.load(Relaxed) {
                            break;
                        }
                        let mut read = |flags| {
                            File::options()
                                .read(true)
                                .share_mode(
                                    windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ,
                                )
                                .custom_flags(flags)
                                .open(&path)
                                .and_then(|file| {
                                    if flags == 0 {
                                        return hash_reader(
                                            file,
                                            self.settings.algorithm,
                                            scratch,
                                            &self.cancel,
                                        );
                                    }
                                    if file.metadata()?.len() != size {
                                        return Err(std::io::ErrorKind::InvalidData.into());
                                    }
                                    hash_reader(
                                        DirectFile(file, size),
                                        self.settings.algorithm,
                                        scratch,
                                        &self.cancel,
                                    )
                                })
                        };
                        let hash = if direct {
                            read(FILE_FLAG_NO_BUFFERING).or_else(|err| {
                                if self.cancel.load(Relaxed) {
                                    Err(err)
                                } else {
                                    read(0)
                                }
                            })
                        } else {
                            read(0)
                        };
                        if self.cancel.load(Relaxed) {
                            break;
                        }
                        let (target, status) = match hash {
                            Ok(hash) => {
                                let mut target = OsString::from(hash);
                                if let Some(extension) = path.extension().filter(|e| !e.is_empty())
                                {
                                    target.push(".");
                                    target.push(extension);
                                }
                                let same = path
                                    .file_name()
                                    .is_some_and(|n| n.eq_ignore_ascii_case(&target));
                                (target, if same { Status::Same } else { Status::Ready })
                            }
                            Err(_) => (OsString::new(), Status::ReadError),
                        };
                        if output
                            .send(Row {
                                path,
                                size,
                                target,
                                status,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            };
            self.workers.store(initial, Relaxed);
            for _ in 0..initial {
                spawn_worker();
            }
            scope.spawn(move || {
                let expand = (initial < limit).then_some(move || {
                    for _ in initial..limit {
                        spawn_worker();
                    }
                    self.workers.store(limit, Relaxed);
                });
                self.enumerate(tasks, expand)
            });
            // Consume in completion order. No per-file string logs or head-of-line wait.
            let mut names = HashMap::new();
            let mut occupied = HashSet::new();
            while let Ok(first) = results.recv() {
                let mut report = self.report.lock().unwrap();
                report.first.get_or_insert_with(|| self.start.elapsed());
                for mut row in std::iter::once(first).chain(results.try_iter().take(127)) {
                    if row.path.file_stem().is_some_and(|s| {
                        matches!(s.len(), 8 | 32 | 40 | 64 | 128)
                            && s.as_encoded_bytes().iter().all(u8::is_ascii_hexdigit)
                    }) {
                        occupied.insert(row.path.as_os_str().to_ascii_lowercase());
                    }
                    if row.status == Status::Ready {
                        let key = row
                            .path
                            .with_file_name(&row.target)
                            .as_os_str()
                            .to_ascii_lowercase();
                        if let Some(&other) = names.get(&key) {
                            let prev: &mut Row = &mut report.rows[other];
                            if prev.status == Status::Ready {
                                prev.status = Status::Conflict;
                                report.ready -= 1;
                                report.conflicts += 1;
                            }
                            row.status = Status::Conflict;
                        } else {
                            names.insert(key, report.rows.len());
                        }
                    }
                    match row.status {
                        Status::ReadError => report.errors += 1,
                        Status::Conflict => report.conflicts += 1,
                        Status::Same => report.same += 1,
                        _ => report.ready += 1,
                    }
                    if row.status != Status::ReadError {
                        report.bytes += row.size;
                    }
                    report.completed += 1;
                    if measure {
                        let bytes = report.bytes;
                        report.samples.push((self.start.elapsed(), bytes));
                    }
                    report.rows.push(row);
                }
            }
            let mut report = self.report.lock().unwrap();
            for key in occupied {
                if let Some(&i) = names.get(&key)
                    && report.rows[i].status == Status::Ready
                {
                    report.rows[i].status = Status::Conflict;
                    report.ready -= 1;
                    report.conflicts += 1;
                }
            }
        });
    }

    fn enumerate(&self, tasks: Sender<(PathBuf, u64, bool)>, mut expand: Option<impl FnOnce()>) {
        let extensions: HashSet<_> = self
            .settings
            .extensions
            .split([',', '，', ' ', ';'])
            .map(|e| e.trim().trim_start_matches('.').to_lowercase())
            .filter(|e| !e.is_empty())
            .collect();
        let mut pending = vec![self.settings.root.clone()];
        let (mut errors, mut links) = (0, 0);
        // Feed workers immediately, then mix bounded windows so that large folders
        // and large files don't pile up at the end of the queue.
        let mut window = Vec::with_capacity(4096);
        let mut remaining = self.settings.mode.cache_budget();
        let mut rng = fastrand::Rng::with_seed(42);
        while let Some(dir) = pending.pop() {
            if self.cancel.load(Relaxed) {
                return;
            }
            let Ok(entries) = fs::read_dir(dir) else {
                errors += 1;
                continue;
            };
            for entry in entries {
                if self.cancel.load(Relaxed) {
                    return;
                }
                let Ok(entry) = entry else {
                    errors += 1;
                    continue;
                };
                // Windows DirEntry already contains size and attributes.
                let Ok(meta) = entry.metadata() else {
                    errors += 1;
                    continue;
                };
                if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    links += 1;
                    continue;
                }
                if meta.is_dir() {
                    if self.settings.recursive {
                        pending.push(entry.path());
                    }
                    continue;
                }
                if !meta.is_file() {
                    continue;
                }
                let path = entry.path();
                if !extensions.is_empty()
                    && !path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| extensions.contains(&e.to_lowercase()))
                {
                    continue;
                }
                self.discovered.fetch_add(1, Relaxed);
                let task = (path, meta.len(), use_direct(meta.len(), &mut remaining));
                if tasks.len() < 256 {
                    if tasks.send(task).is_err() {
                        return;
                    }
                } else {
                    window.push(task);
                    if window.len() == 262144 {
                        // Freeze the pool size before the first blocking drain.
                        // The deferred spawner owns a spare input receiver.
                        drop(expand.take());
                        rng.shuffle(&mut window);
                        for task in window.drain(..131072) {
                            if tasks.send(task).is_err() {
                                return;
                            }
                        }
                    }
                }
                // Small NTFS files can spend more time contending over opens
                // than hashing. Feed the first workers before growing the pool.
                if meta.len() >= 64 * 1024
                    && let Some(start) = expand.take()
                {
                    start();
                }
            }
        }
        {
            let mut report = self.report.lock().unwrap();
            report.scanned = Some(self.start.elapsed());
            report.enumeration_errors = errors;
            report.links = links;
        }
        // Release the spare receiver before a blocking send so a cancelled
        // scan can disconnect the task queue as soon as its workers stop.
        drop(expand);
        rng.shuffle(&mut window);
        for task in window {
            if tasks.send(task).is_err() {
                return;
            }
        }
    }

    /// Consume only an intact, completed preview. All settings are bound to it.
    pub fn apply(&self) -> Option<Arc<Self>> {
        let mut report = self.report.lock().ok()?;
        if self.applying
            || report.finished.is_none()
            || report.cancelled
            || report.crashed
            || report.ready == 0
            || report.enumeration_errors > 0
        {
            return None;
        }
        let n = report.ready;
        let next = Report {
            rows: std::mem::take(&mut report.rows),
            ready: n,
            same: report.same,
            errors: report.errors,
            conflicts: report.conflicts,
            links: report.links,
            ..Report::default()
        };
        report.ready = 0;
        let job = Self::new(self.settings.clone(), next, true, n);
        job.launch(Self::execute);
        Some(job)
    }

    fn execute(&self) {
        let next = AtomicUsize::new(0);
        thread::scope(|scope| {
            let workers = match self.settings.threads {
                0 => auto_threads(),
                n => n.min(32),
            };
            self.workers.store(workers, Relaxed);
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut scratch = vec![0; 256 * 1024];
                    loop {
                        if self.cancel.load(Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Relaxed);
                        let row = {
                            let report = self.report.lock().unwrap();
                            let Some(row) = report.rows.get(i) else { break };
                            if row.status != Status::Ready {
                                continue;
                            }
                            row.clone()
                        };
                        let Some(status) = rename::checked(
                            &row,
                            self.settings.algorithm,
                            &mut scratch,
                            &self.cancel,
                        ) else {
                            break;
                        };
                        let mut report = self.report.lock().unwrap();
                        report.rows[i].status = status;
                        report.ready -= 1;
                        report.completed += 1;
                        if status == Status::Renamed {
                            report.renamed += 1;
                            report.bytes += row.size;
                        } else if status == Status::Conflict {
                            report.conflicts += 1;
                        } else {
                            report.errors += 1;
                        }
                    }
                });
            }
        });
    }
}

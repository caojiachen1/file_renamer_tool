use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::file_ops;
use crate::hash::{self, Algorithm};
use crate::scanner::{self, ScannedFile};
use crate::ProgressReporter;

pub type SharedReporter = Arc<dyn ProgressReporter + Send + Sync>;

#[derive(Clone)]
pub struct FailedRenameInfo {
    pub file_path: PathBuf,
    pub file_name: String,
    pub error_code: String,
    pub error_message: String,
    pub suggestion: String,
    pub file_index: usize,
}

pub struct FailedRenameCollector {
    failures: Mutex<Vec<FailedRenameInfo>>,
}

impl FailedRenameCollector {
    pub fn new() -> Self {
        Self { failures: Mutex::new(Vec::new()) }
    }

    pub fn add(&self, info: FailedRenameInfo) {
        self.failures.lock().unwrap().push(info);
    }

    pub fn get_all(&self) -> Vec<FailedRenameInfo> {
        self.failures.lock().unwrap().clone()
    }

    pub fn count(&self) -> usize {
        self.failures.lock().unwrap().len()
    }
}

pub fn print_usage() {
    println!("File Batch Renamer Tool");
    println!("=========================================");
    println!("Usage: file_renamer <directory> [options]");
    println!();
    println!("Options:");
    println!("  -a, --algorithm <hash>  Hash algorithm (MD5, SHA1, SHA256, SHA512, CRC32, BLAKE2B) [default: MD5]");
    println!("  -r, --recursive         Scan subdirectories recursively");
    println!("  -e, --execute           Execute renaming (default is preview mode)");
    println!("  -x, --extensions <ext>  Only process files with specified extensions");
    println!("  -y, --yes               Auto-confirm without user interaction");
    println!("  -t, --threads <n>       Number of processing threads [default: auto-detect]");
    println!("  -b, --batch <n>         Batch size for processing [default: auto-calculate]");
    println!("  --single-thread         Use single-threaded processing mode");
    println!("  --multi-thread          Use multi-threaded processing mode [default]");
    println!("  --batch-mode            Use batch processing mode");
    println!("  -h, --help              Show this help message");
}

struct WorkerContext {
    files: Vec<ScannedFile>,
    algorithm: Algorithm,
    dry_run: bool,
    next_index: AtomicUsize,
    processed_count: AtomicUsize,
    success_count: AtomicUsize,
    skipped_count: AtomicUsize,
    no_change_count: AtomicUsize,
    failed_renames: FailedRenameCollector,
}

// ── Single-threaded ──────────────────────────────────────────

pub fn process_single_threaded(
    directory: &Path,
    algorithm: Algorithm,
    recursive: bool,
    dry_run: bool,
    allowed_extensions: HashSet<String>,
    reporter: SharedReporter,
    cancel: Arc<AtomicBool>,
) {
    let start = Instant::now();

    if !directory.exists() || !directory.is_dir() {
        reporter.on_output(&format!("Error: Invalid directory path: {}\n", directory.display()));
        return;
    }

    reporter.on_output(&format!("Scanning directory: {}\n", directory.display()));
    reporter.on_output(&format!("Algorithm: {}\n", algorithm));
    reporter.on_output(&format!("Recursive: {}\n", if recursive { "Yes" } else { "No" }));
    reporter.on_output(&format!("Mode: {}\n", if dry_run { "Preview" } else { "Execute" }));
    reporter.on_output("Processing device: CPU\n");

    if !allowed_extensions.is_empty() {
        let exts: Vec<&str> = allowed_extensions.iter().map(|s| s.as_str()).collect();
        reporter.on_output(&format!("Extensions filter: {}\n", exts.join(", ")));
    } else {
        reporter.on_output("Extensions filter: All files\n");
    }

    reporter.on_output("===========================================\n");

    let scan_start = Instant::now();
    let files = scanner::scan_directory(directory, recursive, &allowed_extensions);
    let scan_duration = scan_start.elapsed();
    reporter.on_output(&format!(
        "Found {} files in {}ms.\n\n",
        files.len(),
        scan_duration.as_millis()
    ));

    if files.is_empty() {
        reporter.on_output("No files found to process.\n");
        return;
    }

    let mut processed_count = 0usize;
    let mut success_count = 0usize;
    let skipped_count = 0usize;
    let mut no_change_count = 0usize;
    let failed_renames = FailedRenameCollector::new();

    for (idx, scanned) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            reporter.on_output("\nCancelled by user.\n");
            break;
        }

        let file = &scanned.path;
        let file_name = file.file_name().and_then(|n| n.to_str()).unwrap_or("<Error reading filename>");
        reporter.on_output(&format!(
            "[{}/{}] Processing: \"{}\"\n",
            idx + 1,
            files.len(),
            file_name
        ));

        processed_count += 1;

        // Use pre-fetched size from scan to skip redundant metadata() syscall
        let hash_result = hash::process_single_file_with_size(file, algorithm, Some(scanned.size));
        if !hash_result.success {
            reporter.on_output(&format!("  Error: {}\n\n", hash_result.error));
            continue;
        }

        let extension = file.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        let new_filename = format!("{}.{}", hash_result.hash, extension);
        let new_path = file.parent().unwrap_or(file).join(&new_filename);

        reporter.on_output(&format!("  Hash ({}): {}\n", algorithm, hash_result.hash));
        reporter.on_output(&format!("  New name: {}\n", new_filename));

        if file.file_name() == new_path.file_name() {
            reporter.on_output("  Status: No change needed (filename already matches hash)\n");
            no_change_count += 1;
        } else if !dry_run {
            match file_ops::rename_file(file, &new_path) {
                Ok(()) => {
                    reporter.on_output("  Status: Renamed successfully\n");
                    success_count += 1;
                }
                Err(e) => {
                    reporter.on_output("  Status: Failed to rename\n");
                    failed_renames.add(FailedRenameInfo {
                        file_path: file.clone(),
                        file_name: file_name.to_string(),
                        error_code: e.error_code,
                        error_message: e.error_message,
                        suggestion: e.suggestion,
                        file_index: idx + 1,
                    });
                }
            }
        } else {
            reporter.on_output("  Status: Preview only (will be renamed)\n");
        }
        reporter.on_output("\n");
    }

    reporter.on_output("===========================================\n");

    let total_duration = start.elapsed();

    reporter.on_output("Summary:\n");
    reporter.on_output(&format!("Total files: {}\n", files.len()));
    reporter.on_output(&format!("Processed: {}\n", processed_count));
    reporter.on_output(&format!("Skipped (filter): {}\n", skipped_count));
    reporter.on_output(&format!("No change needed: {}\n", no_change_count));
    if !dry_run {
        reporter.on_output(&format!("Successfully renamed: {}\n", success_count));
        let failed_count = processed_count - success_count - no_change_count;
        reporter.on_output(&format!("Failed: {}\n", failed_count));

        if failed_count > 0 && failed_renames.count() > 0 {
            reporter.on_output("\n============================================\n");
            reporter.on_output(&format!("FAILED RENAMES ({} files):\n", failed_renames.count()));
            reporter.on_output("============================================\n");

            for fail in failed_renames.get_all() {
                reporter.on_output(&format!("\n[{}] File: {}\n", fail.file_index, fail.file_name));
                reporter.on_output(&format!("    Path: {}\n", fail.file_path.display()));
                reporter.on_output(&format!("    Error: {}\n", fail.error_code));
                reporter.on_output(&format!("    Message: {}\n", fail.error_message));
                if !fail.suggestion.is_empty() {
                    reporter.on_output(&format!("    Hint: {}\n", fail.suggestion));
                }
            }
            reporter.on_output("\n============================================\n");
        }
    }

    reporter.on_output(&format!(
        "Total execution time: {}ms\n",
        total_duration.as_millis()
    ));

    if processed_count > 0 {
        let avg = total_duration.as_millis() as f64 / processed_count as f64;
        reporter.on_output(&format!("Average time per file: {:.2}ms\n", avg));
        let throughput = processed_count as f64 * 1000.0 / total_duration.as_millis() as f64;
        reporter.on_output(&format!("Throughput: {:.2} files/second\n", throughput));
    }
}

// ── Multi-threaded ───────────────────────────────────────────

pub fn process_multi_threaded(
    directory: &Path,
    algorithm: Algorithm,
    recursive: bool,
    dry_run: bool,
    allowed_extensions: HashSet<String>,
    num_threads: usize,
    reporter: SharedReporter,
    cancel: Arc<AtomicBool>,
) {
    let start = Instant::now();

    if !directory.exists() || !directory.is_dir() {
        reporter.on_output(&format!("Error: Invalid directory path: {}\n", directory.display()));
        return;
    }

    reporter.on_output(&format!("Scanning directory: {}\n", directory.display()));
    reporter.on_output(&format!("Algorithm: {}\n", algorithm));
    reporter.on_output(&format!("Recursive: {}\n", if recursive { "Yes" } else { "No" }));
    reporter.on_output(&format!("Mode: {}\n", if dry_run { "Preview" } else { "Execute" }));
    reporter.on_output(&format!("Threads: {}\n", num_threads));
    reporter.on_output("Processing device: CPU\n");

    if !allowed_extensions.is_empty() {
        let exts: Vec<&str> = allowed_extensions.iter().map(|s| s.as_str()).collect();
        reporter.on_output(&format!("Extensions filter: {}\n", exts.join(", ")));
    } else {
        reporter.on_output("Extensions filter: All files\n");
    }

    reporter.on_output("===========================================\n");

    let scan_start = Instant::now();
    let files = scanner::scan_directory(directory, recursive, &allowed_extensions);
    let scan_duration = scan_start.elapsed();
    reporter.on_output(&format!(
        "Found {} files in {}ms.\n\n",
        files.len(),
        scan_duration.as_millis()
    ));

    if files.is_empty() {
        reporter.on_output("No files found to process.\n");
        return;
    }

    let total_files = files.len();

    let ctx = Arc::new(WorkerContext {
        files,
        algorithm,
        dry_run,
        next_index: AtomicUsize::new(0),
        processed_count: AtomicUsize::new(0),
        success_count: AtomicUsize::new(0),
        skipped_count: AtomicUsize::new(0),
        no_change_count: AtomicUsize::new(0),
        failed_renames: FailedRenameCollector::new(),
    });

    // Per-entry mutex array: each worker only locks its own slot.
    // No global HashMap lock, no Condvar contention.
    let output_slots: Arc<Vec<Mutex<Option<String>>>> =
        Arc::new((0..total_files).map(|_| Mutex::new(None)).collect());
    let done_count = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(num_threads);
    for _ in 0..num_threads {
        let ctx_clone = Arc::clone(&ctx);
        let slots_clone = Arc::clone(&output_slots);
        let done_clone = Arc::clone(&done_count);
        let cancel_clone = Arc::clone(&cancel);
        handles.push(thread::spawn(move || {
            worker_fn(ctx_clone, slots_clone, done_clone, cancel_clone);
        }));
    }

    let out_slots = Arc::clone(&output_slots);
    let out_reporter = Arc::clone(&reporter);
    let output_handle = thread::spawn(move || {
        output_worker_fn(out_slots, total_files, out_reporter);
    });

    for h in handles {
        let _ = h.join();
    }

    // Wake output thread in case it's sleeping on the last entries
    let _ = output_handle.join();

    if cancel.load(Ordering::Relaxed) {
        reporter.on_output("\nCancelled by user.\n");
    }

    reporter.on_output("===========================================\n");

    let total_duration = start.elapsed();

    reporter.on_output("Summary:\n");
    reporter.on_output(&format!("Total files: {}\n", total_files));
    reporter.on_output(&format!("Processed: {}\n", ctx.processed_count.load(Ordering::Relaxed)));
    reporter.on_output(&format!("Skipped (filter): {}\n", ctx.skipped_count.load(Ordering::Relaxed)));
    reporter.on_output(&format!("No change needed: {}\n", ctx.no_change_count.load(Ordering::Relaxed)));
    if !dry_run {
        reporter.on_output(&format!("Successfully renamed: {}\n", ctx.success_count.load(Ordering::Relaxed)));
        let failed_count = ctx.processed_count.load(Ordering::Relaxed)
            - ctx.success_count.load(Ordering::Relaxed)
            - ctx.no_change_count.load(Ordering::Relaxed);
        reporter.on_output(&format!("Failed: {}\n", failed_count));

        if failed_count > 0 && ctx.failed_renames.count() > 0 {
            reporter.on_output("\n============================================\n");
            reporter.on_output(&format!("FAILED RENAMES ({} files):\n", ctx.failed_renames.count()));
            reporter.on_output("============================================\n");

            for fail in ctx.failed_renames.get_all() {
                reporter.on_output(&format!("\n[{}] File: {}\n", fail.file_index, fail.file_name));
                reporter.on_output(&format!("    Path: {}\n", fail.file_path.display()));
                reporter.on_output(&format!("    Error: {}\n", fail.error_code));
                reporter.on_output(&format!("    Message: {}\n", fail.error_message));
                if !fail.suggestion.is_empty() {
                    reporter.on_output(&format!("    Hint: {}\n", fail.suggestion));
                }
            }
            reporter.on_output("\n============================================\n");
        }
    }

    reporter.on_output(&format!("Total execution time: {}ms\n", total_duration.as_millis()));

    if ctx.processed_count.load(Ordering::Relaxed) > 0 {
        let pc = ctx.processed_count.load(Ordering::Relaxed);
        let avg = total_duration.as_millis() as f64 / pc as f64;
        reporter.on_output(&format!("Average time per file: {:.2}ms\n", avg));
        let throughput = pc as f64 * 1000.0 / total_duration.as_millis() as f64;
        reporter.on_output(&format!("Throughput: {:.2} files/second\n", throughput));
    }

    reporter.on_output(&format!("Performance: {} threads utilized with per-entry lock output\n", num_threads));
}

/// Worker thread: grabs file indices atomically, hashes, renames, stores output
/// into its own per-entry mutex slot (no global lock contention).
fn worker_fn(
    ctx: Arc<WorkerContext>,
    output_slots: Arc<Vec<Mutex<Option<String>>>>,
    done_count: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
) {
    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }

        let file_idx = ctx.next_index.fetch_add(1, Ordering::Relaxed);
        if file_idx >= ctx.files.len() {
            break;
        }

        let scanned = &ctx.files[file_idx];
        let file = &scanned.path;
        let mut buffer = String::new();

        match file.file_name().and_then(|n| n.to_str()) {
            Some(file_name) => {
                buffer.push_str(&format!(
                    "[{}/{}] Processing: \"{}\"\n",
                    file_idx + 1,
                    ctx.files.len(),
                    file_name
                ));
            }
            None => {
                buffer.push_str(&format!(
                    "[{}/{}] Processing: <Error reading filename>\n",
                    file_idx + 1,
                    ctx.files.len()
                ));
                ctx.skipped_count.fetch_add(1, Ordering::Relaxed);
                // Store output and signal done
                *output_slots[file_idx].lock().unwrap() = Some(buffer);
                done_count.fetch_add(1, Ordering::Release);
                continue;
            }
        }

        ctx.processed_count.fetch_add(1, Ordering::Relaxed);

        // Use pre-fetched size from scan to skip redundant metadata() syscall
        let hash_result = hash::process_single_file_with_size(file, ctx.algorithm, Some(scanned.size));
        if !hash_result.success {
            buffer.push_str(&format!("  Error: {}\n\n", hash_result.error));
            *output_slots[file_idx].lock().unwrap() = Some(buffer);
            done_count.fetch_add(1, Ordering::Release);
            continue;
        }

        let extension = file.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        let new_filename = format!("{}.{}", hash_result.hash, extension);
        let new_path = file.parent().unwrap_or(file).join(&new_filename);

        buffer.push_str(&format!("  Hash ({}): {}\n", ctx.algorithm, hash_result.hash));
        buffer.push_str(&format!("  New name: {}\n", new_filename));

        if file.file_name() == new_path.file_name() {
            buffer.push_str("  Status: No change needed (filename already matches hash)\n\n");
            ctx.no_change_count.fetch_add(1, Ordering::Relaxed);
        } else if !ctx.dry_run {
            match file_ops::rename_file(file, &new_path) {
                Ok(()) => {
                    buffer.push_str("  Status: Renamed successfully\n\n");
                    ctx.success_count.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    buffer.push_str("  Status: Failed to rename\n\n");
                    ctx.failed_renames.add(FailedRenameInfo {
                        file_path: file.clone(),
                        file_name: file.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
                        error_code: e.error_code,
                        error_message: e.error_message,
                        suggestion: e.suggestion,
                        file_index: file_idx + 1,
                    });
                }
            }
        } else {
            buffer.push_str("  Status: Preview only (will be renamed)\n\n");
        }

        // Store output into per-entry slot — only this index's mutex is locked
        *output_slots[file_idx].lock().unwrap() = Some(buffer);
        done_count.fetch_add(1, Ordering::Release);
    }
}

/// Output thread: reads per-entry slots sequentially, no global lock.
/// Sleeps 1ms when the next entry isn't ready yet — negligible overhead
/// since the output thread is never on the critical path for throughput.
fn output_worker_fn(
    slots: Arc<Vec<Mutex<Option<String>>>>,
    total_files: usize,
    reporter: SharedReporter,
) {
    for idx in 0..total_files {
        // Spin-wait with 1ms sleep until this entry is ready
        loop {
            {
                let slot = slots[idx].lock().unwrap();
                if slot.is_some() {
                    let content = slot.as_ref().unwrap();
                    if !content.is_empty() {
                        reporter.on_output(content);
                    }
                    break;
                }
            }
            thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

// ── Batch mode ───────────────────────────────────────────────

pub fn process_batch_mode(
    directory: &Path,
    algorithm: Algorithm,
    recursive: bool,
    dry_run: bool,
    allowed_extensions: HashSet<String>,
    num_threads: usize,
    batch_size: usize,
    reporter: SharedReporter,
    cancel: Arc<AtomicBool>,
) {
    let start = Instant::now();

    if !directory.exists() || !directory.is_dir() {
        reporter.on_output(&format!("Error: Invalid directory path: {}\n", directory.display()));
        return;
    }

    reporter.on_output(&format!("Scanning directory: {}\n", directory.display()));
    reporter.on_output(&format!("Algorithm: {}\n", algorithm));
    reporter.on_output(&format!("Recursive: {}\n", if recursive { "Yes" } else { "No" }));
    reporter.on_output(&format!("Mode: {}\n", if dry_run { "Preview" } else { "Execute" }));
    reporter.on_output(&format!("Threads: {}\n", num_threads));
    reporter.on_output(&format!("Batch size: {}\n", batch_size));
    reporter.on_output("Processing device: CPU\n");

    if !allowed_extensions.is_empty() {
        let exts: Vec<&str> = allowed_extensions.iter().map(|s| s.as_str()).collect();
        reporter.on_output(&format!("Extensions filter: {}\n", exts.join(", ")));
    } else {
        reporter.on_output("Extensions filter: All files\n");
    }

    reporter.on_output("===========================================\n");

    let scan_start = Instant::now();
    let mut files = scanner::scan_directory(directory, recursive, &allowed_extensions);
    let scan_duration = scan_start.elapsed();
    reporter.on_output(&format!(
        "Found {} files in {}ms.\n\n",
        files.len(),
        scan_duration.as_millis()
    ));

    if files.is_empty() {
        reporter.on_output("No files found to process.\n");
        return;
    }

    let total_files = files.len();

    files.sort_by(|a, b| b.size.cmp(&a.size));

    let batches: Vec<Vec<ScannedFile>> = files
        .chunks(batch_size)
        .map(|chunk| chunk.to_vec())
        .collect();

    reporter.on_output(&format!(
        "Created {} batches for processing.\n\n",
        batches.len()
    ));

    let ctx = Arc::new(WorkerContext {
        files,
        algorithm,
        dry_run,
        next_index: AtomicUsize::new(0),
        processed_count: AtomicUsize::new(0),
        success_count: AtomicUsize::new(0),
        skipped_count: AtomicUsize::new(0),
        no_change_count: AtomicUsize::new(0),
        failed_renames: FailedRenameCollector::new(),
    });

    let mut handles = Vec::with_capacity(num_threads);
    for _ in 0..num_threads {
        let ctx_clone = Arc::clone(&ctx);
        let batches_clone = batches.clone();
        let reporter_clone = Arc::clone(&reporter);
        let cancel_clone = Arc::clone(&cancel);
        handles.push(thread::spawn(move || {
            batch_worker_fn(ctx_clone, batches_clone, reporter_clone, cancel_clone);
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    if cancel.load(Ordering::Relaxed) {
        reporter.on_output("\nCancelled by user.\n");
    }

    reporter.on_output("===========================================\n");

    let total_duration = start.elapsed();

    reporter.on_output("Summary:\n");
    reporter.on_output(&format!("Total files: {}\n", total_files));
    reporter.on_output(&format!("Processed: {}\n", ctx.processed_count.load(Ordering::Relaxed)));
    reporter.on_output(&format!("Skipped (filter): {}\n", ctx.skipped_count.load(Ordering::Relaxed)));
    reporter.on_output(&format!("No change needed: {}\n", ctx.no_change_count.load(Ordering::Relaxed)));
    if !dry_run {
        reporter.on_output(&format!("Successfully renamed: {}\n", ctx.success_count.load(Ordering::Relaxed)));
        let failed_count = ctx.processed_count.load(Ordering::Relaxed)
            - ctx.success_count.load(Ordering::Relaxed)
            - ctx.no_change_count.load(Ordering::Relaxed);
        reporter.on_output(&format!("Failed: {}\n", failed_count));

        if failed_count > 0 && ctx.failed_renames.count() > 0 {
            reporter.on_output("\n============================================\n");
            reporter.on_output(&format!("FAILED RENAMES ({} files):\n", ctx.failed_renames.count()));
            reporter.on_output("============================================\n");

            for fail in ctx.failed_renames.get_all() {
                reporter.on_output(&format!("\n[{}] File: {}\n", fail.file_index, fail.file_name));
                reporter.on_output(&format!("    Path: {}\n", fail.file_path.display()));
                reporter.on_output(&format!("    Error: {}\n", fail.error_code));
                reporter.on_output(&format!("    Message: {}\n", fail.error_message));
                if !fail.suggestion.is_empty() {
                    reporter.on_output(&format!("    Hint: {}\n", fail.suggestion));
                }
            }
            reporter.on_output("\n============================================\n");
        }
    }

    reporter.on_output(&format!("Total execution time: {}ms\n", total_duration.as_millis()));

    if ctx.processed_count.load(Ordering::Relaxed) > 0 {
        let pc = ctx.processed_count.load(Ordering::Relaxed);
        let avg = total_duration.as_millis() as f64 / pc as f64;
        reporter.on_output(&format!("Average time per file: {:.2}ms\n", avg));
        let throughput = pc as f64 * 1000.0 / total_duration.as_millis() as f64;
        reporter.on_output(&format!("Throughput: {:.2} files/second\n", throughput));
    }

    reporter.on_output(&format!(
        "Performance: {} threads, {} batches utilized\n",
        num_threads,
        batches.len()
    ));
}

/// Batch worker: processes files in batch chunks, uses reporter directly
/// (no stdout print — that would deadlock in Tauri where nobody reads stdout).
fn batch_worker_fn(
    ctx: Arc<WorkerContext>,
    batches: Vec<Vec<ScannedFile>>,
    reporter: SharedReporter,
    cancel: Arc<AtomicBool>,
) {
    let batch_size = match batches.first() {
        Some(first) => first.len(),
        None => return,
    };

    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }

        let batch_idx = ctx.next_index.fetch_add(1, Ordering::Relaxed);
        if batch_idx >= batches.len() {
            break;
        }

        let batch = &batches[batch_idx];

        for (file_idx, scanned) in batch.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return;
            }

            let file = &scanned.path;
            let global_index = batch_idx * batch_size + file_idx;

            let mut out = String::new();
            let file_name_str = file.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");

            if file_name_str.is_empty() {
                out.push_str(&format!(
                    "[{}/{}] Processing: <Error reading filename>\n",
                    global_index + 1,
                    ctx.files.len()
                ));
                ctx.skipped_count.fetch_add(1, Ordering::Relaxed);
                reporter.on_output(&out);
                continue;
            }

            out.push_str(&format!(
                "[{}/{}] Batch {}/{} Processing: \"{}\"\n",
                global_index + 1,
                ctx.files.len(),
                batch_idx + 1,
                batches.len(),
                file_name_str
            ));

            // Use pre-fetched size from scan to skip redundant metadata() syscall
            let hash_result = hash::process_single_file_with_size(file, ctx.algorithm, Some(scanned.size));
            if !hash_result.success {
                out.push_str(&format!("  Error: {}\n\n", hash_result.error));
                reporter.on_output(&out);
                continue;
            }

            let extension = file.extension()
                .and_then(|e| e.to_str())
                .unwrap_or("");
            let new_filename = format!("{}.{}", hash_result.hash, extension);
            let new_path = file.parent().unwrap_or(file).join(&new_filename);

            out.push_str(&format!("  Hash ({}): {}\n", ctx.algorithm, hash_result.hash));
            out.push_str(&format!("  New name: {}\n", new_filename));

            if file.file_name() == new_path.file_name() {
                out.push_str("  Status: No change needed (filename already matches hash)\n\n");
                ctx.no_change_count.fetch_add(1, Ordering::Relaxed);
            } else if !ctx.dry_run {
                match file_ops::rename_file(file, &new_path) {
                    Ok(()) => {
                        out.push_str("  Status: Renamed successfully\n\n");
                        ctx.success_count.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => {
                        out.push_str("  Status: Failed to rename\n\n");
                        ctx.failed_renames.add(FailedRenameInfo {
                            file_path: file.clone(),
                            file_name: file_name_str.to_string(),
                            error_code: e.error_code,
                            error_message: e.error_message,
                            suggestion: e.suggestion,
                            file_index: global_index + 1,
                        });
                    }
                }
            } else {
                out.push_str("  Status: Preview only (will be renamed)\n\n");
            }

            ctx.processed_count.fetch_add(1, Ordering::Relaxed);

            // Use reporter instead of print! — works in both CLI and Tauri
            reporter.on_output(&out);
        }
    }
}

//! Aggregate-only MD5 preview benchmark. Never executes renames or persists results.
use file_renamer_gpui::*;
use std::{thread, time::Duration};
fn main() {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().expect("expected directory").into();
    let threads = args
        .next()
        .map_or(0, |a| a.to_str().unwrap().parse().unwrap());
    let mode = match args.next().as_deref().and_then(|v| v.to_str()) {
        None | Some("auto") => ReadMode::Auto,
        Some("steady") => ReadMode::Steady,
        Some("cached") => ReadMode::Cached,
        _ => panic!("expected auto, steady or cached"),
    };
    let job = Job::preview(
        Settings {
            root,
            algorithm: Algorithm::Md5,
            recursive: true,
            extensions: IMAGES.into(),
            threads,
            mode,
        },
        true,
    );
    loop {
        {
            let r = job.report.lock().unwrap();
            if let Some(elapsed) = r.finished {
                let threads = job.workers.load(std::sync::atomic::Ordering::Relaxed);
                let n = r.completed;
                println!(
                    "mode={mode:?} threads={threads} count={n} bytes={} errors={} scan_ms={:.1} first_ms={:.1} ms={:.1} files/s={:.0} MiB/s={:.1}",
                    r.bytes,
                    r.errors + r.enumeration_errors,
                    r.scanned.unwrap_or_default().as_secs_f64() * 1000.,
                    r.first.unwrap_or_default().as_secs_f64() * 1000.,
                    elapsed.as_secs_f64() * 1000.,
                    n as f64 / elapsed.as_secs_f64(),
                    r.bytes as f64 / 1048576. / elapsed.as_secs_f64()
                );
                let (mut start, mut offset, mut old) = (Duration::ZERO, 0, 0);
                if n >= 5 {
                    for k in 1..=5 {
                        let i = n * k / 5;
                        // Include final conflict checks and worker shutdown in the last group.
                        let (end, bytes) = if i == n {
                            (elapsed, r.bytes)
                        } else {
                            r.samples[i - 1]
                        };
                        let dt = (end - start).as_secs_f64();
                        println!(
                            "part={k} ms={:.1} files/s={:.0} MiB/s={:.1}",
                            dt * 1000.,
                            (i - old) as f64 / dt,
                            (bytes - offset) as f64 / 1048576. / dt
                        );
                        (start, offset, old) = (end, bytes, i);
                    }
                }
                if r.crashed || r.cancelled || r.errors + r.enumeration_errors > 0 {
                    std::process::exit(1)
                }
                break;
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
}

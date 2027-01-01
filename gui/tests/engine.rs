use file_renamer_gpui::*;
use std::{
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};
use tempfile::tempdir;

fn options(root: &Path) -> Settings {
    Settings {
        root: root.into(),
        algorithm: Algorithm::Md5,
        threads: 4,
        recursive: true,
        extensions: IMAGES.to_string(),
        mode: ReadMode::Steady,
    }
}
fn wait(job: Arc<Job>) -> Arc<Job> {
    let start = Instant::now();
    loop {
        let r = job.report.lock().unwrap();
        if r.finished.is_some() {
            assert!(!r.crashed);
            break;
        }
        drop(r);
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "worker did not exit"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    job
}

#[test]
fn preview_only_then_apply_and_repeat() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("照片.JPG");
    fs::write(&path, b"abc").unwrap();
    let j = wait(Job::preview(options(dir.path()), false));
    assert_eq!(j.report.lock().unwrap().ready, 1);
    assert!(path.exists());
    let applied = wait(j.apply().unwrap());
    assert_eq!(applied.report.lock().unwrap().renamed, 1);
    assert!(j.apply().is_none());
    assert!(applied.apply().is_none());
    assert!(!path.exists());
    assert_eq!(
        fs::read(dir.path().join("900150983cd24fb0d6963f7d28e17f72.JPG")).unwrap(),
        b"abc"
    );
    let repeated = wait(Job::preview(options(dir.path()), false));
    assert_eq!(repeated.report.lock().unwrap().same, 1);
    assert!(repeated.apply().is_none());
}

#[test]
fn collision_and_same_length_edit_cannot_overwrite() {
    let d = tempdir().unwrap();
    let a = d.path().join("one.png");
    let b = d.path().join("two.jpg");
    let dest = d.path().join("900150983cd24fb0d6963f7d28e17f72.png");
    fs::write(&a, b"abc").unwrap();
    fs::write(&b, b"123").unwrap();
    let j = wait(Job::preview(options(d.path()), false));
    fs::write(&dest, b"protected").unwrap();
    fs::write(&b, b"321").unwrap();
    let applied = wait(j.apply().unwrap());
    let r = applied.report.lock().unwrap();
    assert_eq!((r.renamed, r.errors, r.conflicts), (0, 1, 1));
    assert!(r.rows.iter().any(|v| v.status == Status::Changed));
    assert_eq!(fs::read(dest).unwrap(), b"protected");
    assert_eq!(fs::read(b).unwrap(), b"321");
    assert_eq!(fs::read(a).unwrap(), b"abc");
}

#[test]
fn duplicate_targets_are_all_skipped_but_other_directories_are_independent() {
    let d = tempdir().unwrap();
    let sub = d.path().join("sub");
    fs::create_dir(&sub).unwrap();
    for name in ["a.jpg", "b.JPG", "c.jpg", "sub/a.jpg", "x.txt"] {
        fs::write(d.path().join(name), b"abc").unwrap();
    }
    let mut o = options(d.path());
    let j = wait(Job::preview(o.clone(), false));
    let r = j.report.lock().unwrap();
    assert_eq!((r.completed, r.ready, r.conflicts), (4, 1, 3));
    drop(r);
    o.recursive = false;
    let j = wait(Job::preview(o, false));
    assert_eq!(j.report.lock().unwrap().completed, 3);
    assert!(j.apply().is_none());
}

#[test]
fn existing_digest_name_and_extensionless_files() {
    let d = tempdir().unwrap();
    fs::write(d.path().join("a.jpg"), b"abc").unwrap();
    fs::write(
        d.path().join("900150983CD24FB0D6963F7D28E17F72.jpg"),
        b"abc",
    )
    .unwrap();
    fs::write(d.path().join("empty"), []).unwrap();
    let mut o = options(d.path());
    o.extensions.clear();
    let j = wait(Job::preview(o, false));
    let r = j.report.lock().unwrap();
    assert_eq!((r.completed, r.ready, r.same, r.conflicts), (3, 1, 1, 1));
    drop(r);
    wait(j.apply().unwrap());
    assert!(d.path().join("d41d8cd98f00b204e9800998ecf8427e").exists());
}

#[test]
fn all_digests_and_unaligned_tail_match_reference() {
    let d = tempdir().unwrap();
    for size in [0usize, 65535, 65536, 65537, 1048576, 1048576 + 179] {
        fs::write(d.path().join(format!("{size}.Png")), vec![0x37; size]).unwrap();
    }
    for algorithm in [
        Algorithm::Md5,
        Algorithm::Sha1,
        Algorithm::Sha256,
        Algorithm::Sha512,
        Algorithm::Crc32,
        Algorithm::Blake2b,
    ] {
        for mode in [ReadMode::Auto, ReadMode::Steady, ReadMode::Cached] {
            let mut o = options(d.path());
            o.algorithm = algorithm;
            o.mode = mode;
            o.extensions = ".png".into();
            let j = wait(Job::preview(o, true));
            let r = j.report.lock().unwrap();
            assert_eq!(r.ready, 6);
            for row in &r.rows {
                let data = fs::read(&row.path).unwrap();
                let hash = file_renamer_lib::hash::hash_bytes(&data, algorithm).unwrap();
                assert_eq!(row.target.to_str(), Some(format!("{hash}.Png").as_str()));
            }
        }
    }
}

#[test]
fn cancellation_joins_workers_and_blocks_execution() {
    let d = tempdir().unwrap();
    for i in 0..32 {
        fs::write(
            d.path().join(format!("{i}.jpg")),
            vec![i as u8; 1024 * 1024],
        )
        .unwrap();
    }
    let mut o = options(d.path());
    o.threads = 1;
    let j = Job::preview(o, false);
    while j.discovered.load(Ordering::Relaxed) == 0 && j.start.elapsed() < Duration::from_secs(1) {
        std::thread::yield_now()
    }
    j.cancel.store(true, Ordering::Relaxed);
    let j = wait(j);
    assert!(j.report.lock().unwrap().cancelled);
    assert!(j.apply().is_none());
    assert_eq!(fs::read_dir(d.path()).unwrap().count(), 32);
}

#[test]
fn automatic_pool_expands_only_for_matching_large_files_and_preserves_manual_limit() {
    let d = tempdir().unwrap();
    fs::write(d.path().join("small.jpg"), vec![0; 65535]).unwrap();
    fs::write(d.path().join("ignored.txt"), vec![1; 65536]).unwrap();
    let mut o = options(d.path());
    o.threads = 0;
    let small = wait(Job::preview(o.clone(), false));
    assert_eq!(small.workers.load(Ordering::Relaxed), auto_threads().min(4));
    assert_eq!(small.report.lock().unwrap().completed, 1);
    fs::write(d.path().join("large.jpg"), vec![2; 65536]).unwrap();
    let mixed = wait(Job::preview(o.clone(), false));
    assert_eq!(mixed.workers.load(Ordering::Relaxed), auto_threads());
    assert_eq!(mixed.report.lock().unwrap().ready, 2);
    o.threads = 2;
    let fixed = wait(Job::preview(o, false));
    assert_eq!(fixed.workers.load(Ordering::Relaxed), 2);
    let applied = wait(mixed.apply().unwrap());
    assert_eq!(applied.workers.load(Ordering::Relaxed), auto_threads());
    assert_eq!(applied.report.lock().unwrap().renamed, 2);
}

#[test]
fn automatic_pool_cancels_without_expanding() {
    let d = tempdir().unwrap();
    for i in 0..256 {
        fs::write(d.path().join(format!("{i}.png")), [0; 512]).unwrap();
    }
    let mut o = options(d.path());
    o.threads = 0;
    let j = Job::preview(o, false);
    j.cancel.store(true, Ordering::Relaxed);
    let j = wait(j);
    assert!(j.report.lock().unwrap().cancelled);
    assert!(j.apply().is_none());
}

#[test]
fn invalid_directory_reports_error() {
    let dir = tempdir().unwrap();
    let j = wait(Job::preview(options(&dir.path().join("missing")), false));
    assert_eq!(j.report.lock().unwrap().enumeration_errors, 1);
    assert!(j.apply().is_none());
}

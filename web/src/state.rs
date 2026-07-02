use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use tokio::sync::{mpsc as tokio_mpsc, Mutex};

pub struct AppState {
    pub cancel_flag: Arc<AtomicBool>,
    /// Raw text sender (sync, used by FastReporter from blocking thread)
    pub raw_tx: mpsc::Sender<String>,
    /// Bridge to tokio (protected by Mutex because only one SSE client at a time)
    pub tokio_rx: Mutex<Option<tokio_mpsc::Receiver<String>>>,
}

impl AppState {
    pub fn new() -> Arc<Self> {
        let (raw_tx, raw_rx) = mpsc::channel();
        let (tokio_tx, tokio_rx) = tokio_mpsc::channel(256);

        // Bridge thread: sync mpsc → tokio mpsc
        std::thread::spawn(move || {
            while let Ok(msg) = raw_rx.recv() {
                if tokio_tx.blocking_send(msg).is_err() {
                    break;
                }
            }
        });

        Arc::new(Self {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            raw_tx,
            tokio_rx: Mutex::new(Some(tokio_rx)),
        })
    }

    pub fn reset(&self) {
        self.cancel_flag.store(false, Ordering::Relaxed);
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }
}

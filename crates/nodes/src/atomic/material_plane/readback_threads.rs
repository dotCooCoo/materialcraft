use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// The threads that read results or memory use from the graphics device. An app waits for them before it exits, so a
/// graphics driver is not unloaded under a read that still uses it.
pub static READBACKS: ReadbackThreads = ReadbackThreads::new();

/// Counts running readback threads.
pub struct ReadbackThreads {
    running: Mutex<usize>,
    ended: Condvar,
}

/// One running readback; dropping it reports the end.
struct Running(&'static ReadbackThreads);

impl ReadbackThreads {
    const fn new() -> Self {
        Self { running: Mutex::new(0), ended: Condvar::new() }
    }

    /// Runs `work` on a new thread called `name` that [`ReadbackThreads::wait`] waits for.
    pub fn spawn(&'static self, name: &'static str, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        *self.running.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        let running = Running(self);
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let _running = running;
                work();
            })
            .map(drop)
    }

    /// Whether every readback ended within `limit`.
    pub fn wait(&self, limit: Duration) -> bool {
        let running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        let (running, _) = self.ended.wait_timeout_while(running, limit, |running| *running > 0).unwrap_or_else(PoisonError::into_inner);
        *running == 0
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        *self.0.running.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        self.0.ended.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn waiting_ends_with_the_last_readback() {
        static THREADS: ReadbackThreads = ReadbackThreads::new();
        const HANG_LIMIT: Duration = Duration::from_secs(60);

        let (release, held) = mpsc::channel::<()>();
        let read = move || {
            let _ = held.recv();
        };
        THREADS.spawn("held", read).unwrap();
        assert!(!THREADS.wait(Duration::ZERO));

        drop(release);
        assert!(THREADS.wait(HANG_LIMIT));
    }
}

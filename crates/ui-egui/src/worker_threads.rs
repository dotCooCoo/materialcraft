//! The app's background threads that may use the graphics device. The app waits for them for a limited time when it
//! exits.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

/// How long leaving the app waits for running workers. A graphics driver call that hangs must not keep the app open.
const EXIT_WAIT: Duration = Duration::from_secs(3);

/// Cancels the work of `app` that uses the graphics device and waits up to [`EXIT_WAIT`] for its threads to end. A
/// thread that takes longer keeps running.
pub(crate) fn finish_graphics_work(app: &mut crate::MaterialCraftApp) {
    let start = Instant::now();
    app.cooker.stop();
    app.view3d.cancel_frame();
    app.workers.finish();
    if !materialcraft_engine::nodes::atomic::READBACKS.wait(EXIT_WAIT.saturating_sub(start.elapsed())) {
        log::warn!("a graphics device read is still running at exit");
    }
}

/// Running worker threads. Dropping it waits for them as [`WorkerThreads::finish`] does, so a graphics driver is not
/// unloaded under a worker that still uses it, unless the worker outlasts [`EXIT_WAIT`].
#[derive(Default)]
pub(crate) struct WorkerThreads {
    running: Mutex<Vec<JoinHandle<()>>>,
    closing: Arc<AtomicBool>,
}

impl WorkerThreads {
    /// Runs `work` on a new thread called `name` and keeps its handle until it ends.
    pub(crate) fn spawn(&self, name: &str, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        let worker = Builder::new().name(name.into()).spawn(work)?;
        let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        running.retain(|worker| !worker.is_finished());
        running.push(worker);
        Ok(())
    }

    /// Set once the app waits for its workers, for work without a cancel flag of its own.
    pub(crate) fn closing(&self) -> Arc<AtomicBool> {
        self.closing.clone()
    }

    /// Waits for the running workers to end, up to [`EXIT_WAIT`] in all. Cancel their work first.
    pub(crate) fn finish(&self) {
        self.closing.store(true, Ordering::Relaxed);
        self.finish_within(EXIT_WAIT);
    }

    /// Whether every worker ended within `limit`. The others keep running unattended.
    fn finish_within(&self, limit: Duration) -> bool {
        const POLL_INTERVAL: Duration = Duration::from_millis(1);

        let workers = std::mem::take(&mut *self.running.lock().unwrap_or_else(PoisonError::into_inner));
        let start = Instant::now();
        for worker in workers {
            while !worker.is_finished() {
                if start.elapsed() >= limit {
                    log::warn!("the worker `{}` is still running at exit", worker.thread().name().unwrap_or_default());
                    return false;
                }

                std::thread::sleep(POLL_INTERVAL);
            }

            // A panic in a worker was reported when its result channel closed
            let _ = worker.join();
        }
        true
    }
}

impl Drop for WorkerThreads {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn dropping_the_workers_tells_a_running_one_and_waits_for_it() {
        let workers = WorkerThreads::default();
        let (closing, ended) = (workers.closing(), Arc::new(AtomicBool::new(false)));
        let flag = ended.clone();
        let work = move || {
            while !closing.load(Ordering::Relaxed) {
                std::thread::yield_now();
            }
            flag.store(true, Ordering::Relaxed);
        };
        workers.spawn("held", work).unwrap();

        drop(workers);
        assert!(ended.load(Ordering::Relaxed));
    }

    #[test]
    fn a_worker_that_hangs_does_not_hold_the_exit() {
        let workers = WorkerThreads::default();
        let (release, held) = mpsc::channel::<()>();
        let hung = move || {
            let _ = held.recv();
        };
        workers.spawn("hung", hung).unwrap();

        assert!(!workers.finish_within(Duration::ZERO));
        drop(release);
    }
}

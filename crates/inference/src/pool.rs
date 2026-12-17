//! Lightweight pure-`std` persistent thread pool for CPU data-parallel inference.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct ActiveTask {
    total: usize,
    chunk: usize,
    next: AtomicUsize,
    remaining_workers: AtomicUsize,
    data: *const (),
    call: unsafe fn(*const (), usize, usize),
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

// Safety: `ActiveTask` lives on the caller stack only until all `remaining_workers` hit 0
// under `TaskWaitGuard::drop`, and the referenced closure is `Sync`.
unsafe impl Sync for ActiveTask {}
unsafe impl Send for ActiveTask {}

struct SharedState {
    epoch: usize,
    task: usize, // `*const ActiveTask` cast to usize when active
}

struct PoolInner {
    n_threads: usize,
    n_workers: usize,
    dispatch_mu: Mutex<()>,
    state_mu: Mutex<SharedState>,
    wake_cv: Condvar,
}

unsafe fn call_closure<F: Fn(usize, usize) + Sync>(ptr: *const (), start: usize, end: usize) {
    let f = &*(ptr as *const F);
    f(start, end);
}

struct WorkerDropGuard<'a> {
    task: &'a ActiveTask,
}

impl Drop for WorkerDropGuard<'_> {
    fn drop(&mut self) {
        if self.task.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.task.done_mu.lock().unwrap();
            *done = true;
            self.task.done_cv.notify_one();
        }
    }
}

struct TaskWaitGuard<'a> {
    inner: &'a PoolInner,
    task: &'a ActiveTask,
}

impl Drop for TaskWaitGuard<'_> {
    fn drop(&mut self) {
        {
            let mut done = self.task.done_mu.lock().unwrap();
            while !*done && self.task.remaining_workers.load(Ordering::Acquire) > 0 {
                done = self.task.done_cv.wait(done).unwrap();
            }
        }
        let mut st = self.inner.state_mu.lock().unwrap();
        st.task = 0;
    }
}

#[inline]
fn run_chunks(task: &ActiveTask) {
    loop {
        let start = task.next.fetch_add(task.chunk, Ordering::Relaxed);
        if start >= task.total {
            break;
        }
        let end = (start + task.chunk).min(task.total);
        // Safety: `task.data` stays alive until `TaskWaitGuard` completes after all workers exit.
        unsafe { (task.call)(task.data, start, end) };
    }
}

fn configured_thread_count() -> usize {
    if let Ok(raw) = std::env::var("ALLSTATS_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(32);
            }
        }
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 16)
}

static GLOBAL_POOL: OnceLock<&'static PoolInner> = OnceLock::new();

fn global_pool() -> &'static PoolInner {
    GLOBAL_POOL.get_or_init(|| {
        let n_threads = configured_thread_count();
        let n_workers = n_threads.saturating_sub(1);
        let inner: &'static PoolInner = Box::leak(Box::new(PoolInner {
            n_threads,
            n_workers,
            dispatch_mu: Mutex::new(()),
            state_mu: Mutex::new(SharedState { epoch: 0, task: 0 }),
            wake_cv: Condvar::new(),
        }));

        for worker_idx in 0..n_workers {
            let _ = std::thread::Builder::new()
                .name(format!("allstats-cpu-{worker_idx}"))
                .spawn(move || {
                    let mut seen_epoch = 0usize;
                    loop {
                        let task_addr = {
                            let mut st = inner.state_mu.lock().unwrap();
                            while st.epoch == seen_epoch || st.task == 0 {
                                st = inner.wake_cv.wait(st).unwrap();
                            }
                            seen_epoch = st.epoch;
                            st.task
                        };
                        // Safety: caller keeps `ActiveTask` alive via `TaskWaitGuard` until all workers finish.
                        let task = unsafe { &*(task_addr as *const ActiveTask) };
                        let _guard = WorkerDropGuard { task };
                        run_chunks(task);
                    }
                });
        }
        inner
    })
}

/// Returns active worker thread count (`ALLSTATS_THREADS` or host parallelism).
pub fn cpu_thread_count() -> usize {
    global_pool().n_threads
}

/// Executes `f(start, end)` across `[0, total)` in parallel chunks, falling back inline when tiny or contended.
pub fn parallel_for<F>(total: usize, min_chunk: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let min_c = min_chunk.max(1);
    let pool = global_pool();
    if pool.n_workers == 0 || total <= min_c {
        f(0, total);
        return;
    }

    let Ok(_dispatch_guard) = pool.dispatch_mu.try_lock() else {
        // Concurrent request path: execute inline to prevent pool contention/deadlocks.
        f(0, total);
        return;
    };

    let chunk = total.div_ceil(pool.n_threads * 4).max(min_c).min(total);
    let task = ActiveTask {
        total,
        chunk,
        next: AtomicUsize::new(0),
        remaining_workers: AtomicUsize::new(pool.n_workers),
        data: (&f as *const F) as *const (),
        call: call_closure::<F>,
        done_mu: Mutex::new(false),
        done_cv: Condvar::new(),
    };
    let task_addr = (&task as *const ActiveTask) as usize;

    {
        let mut st = pool.state_mu.lock().unwrap();
        st.task = task_addr;
        st.epoch = st.epoch.wrapping_add(1);
        pool.wake_cv.notify_all();
    }

    let _wait_guard = TaskWaitGuard {
        inner: pool,
        task: &task,
    };
    run_chunks(&task);
}

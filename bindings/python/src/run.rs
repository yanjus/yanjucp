// YAnJu CP Solver (Yet ANother JUstified) - yanju-py
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Running a search on a worker thread while the GIL is released, polling for
//! Python signals (Ctrl-C) between short waits.

use crate::errors::to_py;
use pyo3::prelude::*;
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use yanju_bridges::{BridgeError, NativeBackend};

/// How long the calling thread waits for the worker before checking signals.
const POLL: Duration = Duration::from_millis(50);

fn panic_error(p: Box<dyn Any + Send>) -> BridgeError {
    let msg = p
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into());
    BridgeError::FfiPanic(msg)
}

/// Run `f`, turning a panic into `BridgeError::FfiPanic`.
pub fn caught<T>(f: impl FnOnce() -> Result<T, BridgeError>) -> Result<T, BridgeError> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| Err(panic_error(p)))
}

/// Raises the cancel flag when dropped.
struct CancelOnDrop<'a>(&'a AtomicBool);

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Run `job` on `backend` in a scoped worker thread with the GIL released.
///
/// `flag` must be the cancel flag installed on `backend`. If a signal handler
/// raises while waiting, the flag is raised, the worker is joined (the search
/// stops within one propagator revision) and that exception is returned.
pub fn run_search<T: Send>(
    py: Python<'_>,
    mut backend: NativeBackend,
    flag: &Arc<AtomicBool>,
    job: impl FnOnce(&mut NativeBackend) -> Result<T, BridgeError> + Send,
) -> PyResult<T> {
    std::thread::scope(|s| {
        // Any exit from the wait loop (error or unwind, e.g. a signal handler
        // raising a PanicException that `check_signals` resumes) cancels the
        // worker before the scope joins it.
        let _cancel = CancelOnDrop(flag);
        let (tx, rx) = mpsc::channel();
        let worker = s.spawn(move || {
            // A closed channel means the caller gave up: nothing to report.
            let _ = tx.send(caught(|| job(&mut backend)));
        });
        let rx = Mutex::new(rx);
        loop {
            let got = py.detach(|| {
                rx.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .recv_timeout(POLL)
            });
            match got {
                Ok(r) => return r.map_err(|e| to_py(py, e)),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(e) = py.check_signals() {
                        flag.store(true, Ordering::Relaxed);
                        // Wait for the worker (it stops within one propagator
                        // revision) with the GIL released.
                        py.detach(|| worker.join().ok());
                        return Err(e);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(to_py(
                        py,
                        BridgeError::FfiPanic("worker thread vanished".into()),
                    ))
                }
            }
        }
    })
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Interrupting long fix-points (time limit / cancellation).
//!
//! The search checks its limits between nodes, but a single fix-point can
//! run for a very long time (e.g. two constraints ping-ponging over wide
//! domains). [`Solver`](crate::Solver) therefore hands every consistency
//! algorithm an [`Interrupt`] (its cancel flag and the time-limit deadline)
//! through [`ConsistencyAlgorithm::set_interrupt`](crate::ConsistencyAlgorithm::set_interrupt)
//! before each search call. Algorithms poll it cheaply with an
//! [`InterruptPoll`] — the cancel flag read on every revision
//! (one `Relaxed` load) and the clock at an adaptive interval (≤ [`InterruptPoll::PERIOD`] revisions, ~1 ms) — and stop the
//! fix-point when it fires (see
//! [`ConsistencyAlgorithm::interrupted`](crate::ConsistencyAlgorithm::interrupted)).

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

/// Why a fix-point was interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptReason {
    /// The cancel flag was set ([`Solver::set_cancel_flag`](crate::Solver::set_cancel_flag)).
    Cancelled,
    /// The deadline (the search's time limit) passed.
    Deadline,
}

/// Stop request a fix-point may poll: an optional shared cancel flag and an
/// optional deadline. Cloning is cheap (one `Arc` refcount at most). The
/// default value never fires.
#[derive(Debug, Clone, Default)]
pub struct Interrupt {
    cancel: Option<Arc<AtomicBool>>,
    deadline: Option<Instant>,
}

impl Interrupt {
    /// An interrupt firing when `cancel` is `true` or `deadline` has passed.
    pub fn new(cancel: Option<Arc<AtomicBool>>, deadline: Option<Instant>) -> Self {
        Interrupt { cancel, deadline }
    }

    /// An interrupt that never fires.
    pub fn none() -> Self {
        Interrupt::default()
    }

    /// The deadline, if any.
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// True if the cancel flag is set (one `Relaxed` load; no clock read).
    #[inline]
    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// Check now (one `Relaxed` load and, with a deadline, one clock read).
    /// Cancellation takes precedence over the deadline.
    pub fn check(&self) -> Option<InterruptReason> {
        if let Some(flag) = &self.cancel {
            if flag.load(Ordering::Relaxed) {
                return Some(InterruptReason::Cancelled);
            }
        }
        match self.deadline {
            Some(d) if Instant::now() >= d => Some(InterruptReason::Deadline),
            _ => None,
        }
    }
}

/// Helper for consistency algorithms: holds the installed [`Interrupt`],
/// a revision counter and the reason the current fix-point was interrupted.
///
/// Usage: [`InterruptPoll::set`] from `set_interrupt`, [`InterruptPoll::begin`]
/// at the start of every `fix_point`, [`InterruptPoll::tick`] before every
/// revision (stop the fix-point when it returns `true`), and
/// [`InterruptPoll::fired`] from `interrupted`. Allocation-free.
///
/// The clock-check interval adapts to revision cost: it doubles (up to
/// [`InterruptPoll::PERIOD`]) while the ticks between two clock reads take
/// less than [`InterruptPoll::TARGET`], and halves (down to 1) when they take
/// longer. Fast models therefore read the clock rarely, while a model whose
/// single revisions are slow checks after every revision, so a deadline is
/// overshot by about one revision rather than `PERIOD` of them.
#[derive(Debug, Clone, Default)]
pub struct InterruptPoll {
    interrupt: Interrupt,
    count: u32,
    /// Current ticks between clock reads; 0 = not started (acts as 1).
    period: u32,
    last_check: Option<Instant>,
    fired: Option<InterruptReason>,
}

impl InterruptPoll {
    /// Maximum number of ticks between two clock reads (a power of two).
    pub const PERIOD: u32 = 1024;

    /// Wall-clock time the interval between clock reads aims for.
    pub const TARGET: Duration = Duration::from_millis(1);

    /// Install `interrupt` (replacing the previous one).
    pub fn set(&mut self, interrupt: Interrupt) {
        self.interrupt = interrupt;
        self.fired = None;
        self.count = 0;
        self.period = 0;
        self.last_check = None;
    }

    /// Start of a fix-point: forget a previous interruption. The tick
    /// counter is kept, so many short fix-points also get polled.
    #[inline]
    pub fn begin(&mut self) {
        self.fired = None;
    }

    /// Count one revision. The cancel flag (one `Relaxed` load) is read on
    /// every tick, so a flag raised by another thread — e.g. a watchdog timer
    /// armed at the time limit — stops the fix-point within one revision even
    /// when single revisions are slow. The clock is read every `period` ticks
    /// (adaptive, see the type docs; only when a deadline is set). Returns
    /// `true` (and records the reason) when it fired.
    #[inline]
    pub fn tick(&mut self) -> bool {
        if self.interrupt.cancelled() {
            self.fired = Some(InterruptReason::Cancelled);
            return true;
        }
        if self.interrupt.deadline.is_none() {
            return false;
        }
        self.count += 1;
        if self.count < self.period.max(1) {
            return false;
        }
        self.check_clock()
    }

    #[cold]
    #[inline(never)]
    fn check_clock(&mut self) -> bool {
        self.count = 0;
        let now = Instant::now();
        let p = self.period.max(1);
        self.period = match self.last_check {
            Some(prev) if now.duration_since(prev) < Self::TARGET => (p * 2).min(Self::PERIOD),
            Some(_) => (p / 2).max(1),
            None => 1,
        };
        self.last_check = Some(now);
        match self.interrupt.deadline {
            Some(d) if now >= d => {
                self.fired = Some(InterruptReason::Deadline);
                true
            }
            _ => false,
        }
    }

    /// Why the current (last) fix-point was interrupted, if it was.
    #[inline]
    pub fn fired(&self) -> Option<InterruptReason> {
        self.fired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interrupt_none_never_fires() {
        let mut p = InterruptPoll::default();
        for _ in 0..10 * InterruptPoll::PERIOD {
            assert!(!p.tick());
        }
        assert_eq!(p.fired(), None);
    }

    #[test]
    fn test_interrupt_cancel_and_deadline() {
        let flag = Arc::new(AtomicBool::new(false));
        let mut p = InterruptPoll::default();
        p.set(Interrupt::new(Some(Arc::clone(&flag)), None));
        assert!((0..InterruptPoll::PERIOD).all(|_| !p.tick()));
        flag.store(true, Ordering::Relaxed);
        // The cancel flag is read on every tick.
        assert!(p.tick());
        assert_eq!(p.fired(), Some(InterruptReason::Cancelled));
        p.begin();
        assert_eq!(p.fired(), None);

        let past = Instant::now() - Duration::from_millis(1);
        p.set(Interrupt::new(None, Some(past)));
        // A fresh poll reads the clock on the first tick.
        assert!(p.tick());
        assert_eq!(p.fired(), Some(InterruptReason::Deadline));
        // Cancellation wins over the deadline.
        let i = Interrupt::new(Some(flag), Some(past));
        assert_eq!(i.check(), Some(InterruptReason::Cancelled));
    }

    #[test]
    fn test_clock_interval_adapts_to_revision_cost() {
        let far = Instant::now() + Duration::from_secs(3600);
        // Fast ticks: the interval grows to PERIOD.
        let mut p = InterruptPoll::default();
        p.set(Interrupt::new(None, Some(far)));
        for _ in 0..20 * InterruptPoll::PERIOD {
            assert!(!p.tick());
        }
        assert_eq!(p.period, InterruptPoll::PERIOD);
        // Slow ticks (> TARGET each): the interval shrinks back to 1.
        for _ in 0..12 {
            std::thread::sleep(InterruptPoll::TARGET + Duration::from_millis(1));
            for _ in 0..p.period.max(1) {
                assert!(!p.tick());
            }
        }
        assert_eq!(p.period, 1);
        // Now a passed deadline is seen on the very next slow tick.
        let mut q = p.clone();
        q.interrupt = Interrupt::new(None, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        assert!(q.tick());
    }
}

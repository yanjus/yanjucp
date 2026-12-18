// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The prefix / frontier / termination state shared by the prefix-extension
//! pattern variables ([`SequencePatternVar`](super::SequencePatternVar),
//! [`ItemsetSequencePatternVar`](super::ItemsetSequencePatternVar)): a
//! committed prefix of refinement codes, one frontier of admissible next
//! codes per depth with their extension supports, and a [`Status`].
//!
//! Per-depth frontiers: appending a code *rewrites* the frontier (and the
//! extension supports) of the next depth; refuting swaps a code past a
//! reversible size. Rewriting needs no trail because the solver restores
//! states in LIFO order: when an append reaches a depth, every deeper state
//! is dead. The occurrence kernel and the projection stay in each variable.

use super::Status;
use yanju_core::counters::{bump, Counter};
use yanju_core::events::{EventCounts, COVER, FIX, FRONTIER, KERNEL, REMOVAL, SUPPORT};
use yanju_core::state::ReversiblePrimitive;
use yanju_core::{PropagResult, StateManager};

pub(crate) struct PrefixFrontier<S: StateManager> {
    /// Number of refinement codes (the length of each `pos_of[d]`).
    n_codes: usize,
    /// `prefix[..prefix_len]` is the committed prefix.
    prefix: Vec<u32>,
    prefix_len: S::ReversibleUsize,
    status: S::ReversibleUsize,
    /// Per depth `d`: the codes written by the last refill (the frontier is
    /// the first `n_frontier[d]` of them, the refuted ones follow), their
    /// extension supports (same positions) and the position of each code
    /// (valid when it points at the code, within `frontier[d].len()`).
    frontier: Vec<Vec<u32>>,
    ext: Vec<Vec<u32>>,
    pos_of: Vec<Vec<u32>>,
    n_frontier: Vec<S::ReversibleUsize>,
    /// Per depth: the support of the prefix of that length (written with the
    /// frontier, same LIFO argument).
    sup: Vec<usize>,
    pub(crate) changes: u64,
    /// Events raised, per kind (monotone, never restored), for the
    /// event-driven fix-point.
    pub(crate) ev: EventCounts,
}

/// The arrays of one depth being rewritten ([`PrefixFrontier::open_depth`]).
pub(crate) struct Slots<'a> {
    f: &'a mut Vec<u32>,
    e: &'a mut Vec<u32>,
    pos: &'a mut [u32],
}

impl Slots<'_> {
    /// Add code `c` with extension support `n` to the frontier.
    #[inline]
    pub(crate) fn push(&mut self, c: u32, n: u32) {
        self.pos[c as usize] = self.f.len() as u32;
        self.f.push(c);
        self.e.push(n);
    }
}

impl<S: StateManager> PrefixFrontier<S> {
    /// The empty prefix, status [`Status::Possible`], frontiers for the
    /// depths `0..=max_len` (allocated on first use).
    pub(crate) fn new(n_codes: usize, max_len: usize, sm: &mut S) -> Self {
        PrefixFrontier {
            n_codes,
            prefix: Vec::with_capacity(max_len),
            prefix_len: sm.make_reversible_usize(0),
            status: sm.make_reversible_usize(Status::Possible.code()),
            frontier: Vec::new(),
            ext: Vec::new(),
            pos_of: Vec::new(),
            n_frontier: (0..=max_len).map(|_| sm.make_reversible_usize(0)).collect(),
            sup: Vec::new(),
            changes: 0,
            ev: Default::default(),
        }
    }

    /// The prefix length.
    #[inline]
    pub(crate) fn depth(&self) -> usize {
        self.prefix_len.get()
    }

    /// The committed prefix.
    #[inline]
    pub(crate) fn prefix(&self) -> &[u32] {
        &self.prefix[..self.prefix_len.get()]
    }

    #[inline]
    pub(crate) fn status(&self) -> Status {
        Status::of(self.status.get())
    }

    /// Support of the prefix of length `d`.
    #[inline]
    pub(crate) fn sup(&self, d: usize) -> usize {
        self.sup[d]
    }

    /// Size of the frontier of depth `d`.
    #[inline]
    pub(crate) fn n_frontier(&self, d: usize) -> usize {
        self.n_frontier[d].get()
    }

    /// The admissible next codes.
    #[inline]
    pub(crate) fn frontier(&self) -> &[u32] {
        let d = self.prefix_len.get();
        match self.frontier.get(d) {
            Some(f) => &f[..self.n_frontier[d].get()],
            None => &[],
        }
    }

    /// The codes written by the last refill of depth `d` (the frontier,
    /// then the refuted ones).
    #[inline]
    pub(crate) fn written(&self, d: usize) -> &[u32] {
        &self.frontier[d]
    }

    /// Position of `c` in the arrays of depth `d`, if it was written by the
    /// last refill.
    #[inline]
    pub(crate) fn slot(&self, d: usize, c: u32) -> Option<usize> {
        let p = *self.pos_of.get(d)?.get(c as usize)? as usize;
        (p < self.frontier[d].len() && self.frontier[d][p] == c).then_some(p)
    }

    /// Extension support at position `p` of depth `d`.
    #[inline]
    pub(crate) fn ext_at(&self, d: usize, p: usize) -> u32 {
        self.ext[d][p]
    }

    /// Support of the prefix refined by `c` (0 if `c` was not written by the
    /// last refill of the current depth).
    #[inline]
    pub(crate) fn ext_support(&self, c: u32) -> usize {
        let d = self.prefix_len.get();
        match self.slot(d, c) {
            Some(p) => self.ext[d][p] as usize,
            None => 0,
        }
    }

    #[inline]
    pub(crate) fn is_candidate(&self, c: u32) -> bool {
        let d = self.prefix_len.get();
        matches!(self.slot(d, c), Some(p) if p < self.n_frontier[d].get())
    }

    /// Start rewriting depth `d` with support `sup`: allocates its arrays
    /// the first time, clears them. Add the codes with
    /// [`Slots::push`], then call [`close_depth`](Self::close_depth).
    pub(crate) fn open_depth(&mut self, d: usize, sup: usize) -> Slots<'_> {
        while self.frontier.len() <= d {
            self.frontier.push(Vec::new());
            self.ext.push(Vec::new());
            self.pos_of.push(vec![0; self.n_codes]);
            self.sup.push(0);
        }
        self.sup[d] = sup;
        let (f, e) = (&mut self.frontier[d], &mut self.ext[d]);
        f.clear();
        e.clear();
        Slots {
            f,
            e,
            pos: &mut self.pos_of[d],
        }
    }

    /// The frontier of depth `d` is every code written since
    /// [`open_depth`](Self::open_depth).
    #[inline]
    pub(crate) fn close_depth(&mut self, d: usize, sm: &mut S) {
        self.n_frontier[d].set(self.frontier[d].len(), sm);
    }

    /// Write `c` after the prefix and grow it; returns the old length. The
    /// caller then projects its kernel and calls
    /// [`committed`](Self::committed).
    #[inline]
    pub(crate) fn push_prefix(&mut self, c: u32, sm: &mut S) -> usize {
        let d = self.prefix_len.get();
        if d == self.prefix.len() {
            self.prefix.push(c);
        } else {
            self.prefix[d] = c;
        }
        self.prefix_len.set(d + 1, sm);
        d
    }

    /// Bookkeeping of an append that reached depth `d + 1`: the status is
    /// reset, the events raised, and the variable terminates by itself when
    /// the new frontier is empty (`may_end`: the new prefix may be a final
    /// pattern).
    pub(crate) fn committed(&mut self, d: usize, may_end: bool, sm: &mut S) -> PropagResult {
        self.status.set(Status::Possible.code(), sm);
        self.changes += 1;
        self.ev.raise(KERNEL | COVER | SUPPORT | FRONTIER);
        bump(Counter::RefinementsCommitted, 1);
        if self.n_frontier[d + 1].get() == 0 {
            return self.auto_terminate(may_end, sm);
        }
        PropagResult::Changed
    }

    /// Remove `c` from the frontier (`NoChange` if it is not a candidate).
    /// `swap(d, p, last)` swaps positions `p` and `last` of the caller's
    /// own per-slot arrays of depth `d`. Terminates the variable when the
    /// frontier empties (`may_end`: the prefix may be a final pattern), or
    /// fails if termination is forbidden.
    #[inline]
    pub(crate) fn exclude(
        &mut self,
        c: u32,
        may_end: bool,
        sm: &mut S,
        swap: impl FnOnce(usize, usize, usize),
    ) -> PropagResult {
        let d = self.prefix_len.get();
        let n = self.n_frontier[d].get();
        let p = match self.slot(d, c) {
            Some(p) if p < n => p,
            _ => return PropagResult::NoChange,
        };
        let last = n - 1;
        let b = self.frontier[d][last];
        self.frontier[d].swap(p, last);
        self.ext[d].swap(p, last);
        swap(d, p, last);
        self.pos_of[d][b as usize] = p as u32;
        self.pos_of[d][c as usize] = last as u32;
        self.n_frontier[d].set(last, sm);
        self.removed();
        bump(Counter::RefinementsRemoved, 1);
        if last == 0 {
            return self.auto_terminate(may_end, sm);
        }
        PropagResult::Changed
    }

    /// Record a removal (a frontier or alphabet shrank).
    #[inline]
    pub(crate) fn removed(&mut self) {
        self.changes += 1;
        self.ev.raise(REMOVAL | FRONTIER);
    }

    /// The frontier emptied: the pattern is the prefix. `Failure` if
    /// termination is forbidden or the prefix may not end (`!may_end`).
    fn auto_terminate(&mut self, may_end: bool, sm: &mut S) -> PropagResult {
        if self.status() == Status::Forbidden || !may_end {
            return PropagResult::Failure;
        }
        self.status.set(Status::Terminated.code(), sm);
        self.ev.raise(FIX);
        PropagResult::Changed
    }

    /// Only the empty pattern is a value (no code at the root): terminated
    /// from the start. Call at creation.
    pub(crate) fn terminate_at_root(&mut self, sm: &mut S) {
        self.status.set(Status::Terminated.code(), sm);
    }

    /// True if the pattern may still be exactly the current prefix
    /// (not terminated, termination allowed and `may_end`); also true once
    /// terminated.
    #[inline]
    pub(crate) fn may_terminate(&self, may_end: bool) -> bool {
        match self.status() {
            Status::Terminated => true,
            Status::Forbidden => false,
            Status::Possible => may_end,
        }
    }

    /// A terminate / forbid-terminate decision is open.
    #[inline]
    pub(crate) fn termination_open(&self, may_end: bool) -> bool {
        self.status() == Status::Possible && may_end && !self.frontier().is_empty()
    }

    /// The pattern is exactly the current prefix (empties the frontier):
    /// `Failure` if termination is forbidden or the prefix may not end.
    pub(crate) fn terminate(&mut self, may_end: bool, sm: &mut S) -> PropagResult {
        match self.status() {
            Status::Forbidden => PropagResult::Failure,
            Status::Possible if !may_end => PropagResult::Failure,
            Status::Terminated => PropagResult::NoChange,
            Status::Possible => {
                self.status.set(Status::Terminated.code(), sm);
                self.n_frontier[self.prefix_len.get()].set(0, sm);
                self.changes += 1;
                self.ev.raise(FIX | FRONTIER);
                PropagResult::Changed
            }
        }
    }

    /// The pattern must strictly extend the current prefix: `Failure` if it
    /// is terminated (or has no candidate).
    pub(crate) fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        match self.status() {
            Status::Terminated => PropagResult::Failure,
            Status::Forbidden => PropagResult::NoChange,
            Status::Possible => {
                if self.frontier().is_empty() {
                    return PropagResult::Failure;
                }
                self.status.set(Status::Forbidden.code(), sm);
                self.changes += 1;
                self.ev.raise(FRONTIER);
                PropagResult::Changed
            }
        }
    }
}

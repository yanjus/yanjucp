// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The default fix-point: a propagation queue with per-variable watch
//! lists, modelled on MiniCP / MaxiCP (`scheduleAll(onDomain)`) and OscaR
//! (`WatcherListL2`): a propagator is revised only when a variable of its
//! scope was written since its last revision. MiniCP: L. Michel,
//! P. Schaus, P. Van Hentenryck, "MiniCP: a lightweight solver for
//! constraint programming", Mathematical Programming Computation 13(1),
//! 2021, <https://doi.org/10.1007/s12532-020-00190-7>; MaxiCP:
//! <https://github.com/aia-uclouvain/maxicp>; OscaR:
//! <https://bitbucket.org/oscarlib/oscar>.
//!
//! [`SimpleFixPoint`](crate::SimpleFixPoint) marks every propagator dirty
//! at the start of a fix-point and after any change, so its cost per node
//! grows with the number of propagators; models with many small
//! constraints (decompositions, channelling) pay for it on every node
//! (`docs/dev/design/fixpoint-investigation.md`).
//! This one pays per written variable.
//!
//! The watch lists follow MiniCP / MaxiCP / OscaR. Original technique of
//! J. O. R. Aoga (YAnJu); no published reference: the counter-filtered
//! write log and the record of trusted frames by frame token (below).
//!
//! Change detection. The store's write log
//! (`VariableStore::enable_write_log`): every mutable access to an
//! integer or structured variable appends its id. It is filtered by the
//! variable's modification counter ([`VarStamp`] for integers,
//! [`StructVar::changes`](crate::StructVar::changes) for structured
//! variables), so an access that wrote nothing queues nobody. A split
//! borrow of the integer variables (`struct_and_ints_mut`) is not logged
//! per variable: it triggers a comparison of every watched counter
//! (known cost: O(#variables) per revision that uses it; the same scan
//! runs after a mutable access to a set or sequence variable). The log
//! is drained at the start of a fix-point (the decision) and after every
//! revision; the propagator just revised is not re-queued by its own writes
//! when it is idempotent. Since every write is logged wherever it happens,
//! a propagator writing outside its declared scope is still seen.
//!
//! Backtracking. A `pop` restores the state of an ancestor that ended a
//! complete fix-point, the propagators' reversible state included, so the
//! restored variables need no revision (the argument of
//! [`EventFixPoint`](crate::events::EventFixPoint)); only what is written
//! after it (the next decision) is logged.
//!
//! Full revisions. A fix-point revises every propagator once (then
//! propagates from the queue), exactly like `SimpleFixPoint`'s first pass,
//! whenever that argument does not hold for the current state:
//! * the first fix-point (log just turned on, or sweep mode until now);
//! * no complete fix-point was reached at an open frame at or below the
//!   current level: the queue records the lowest frame (level and
//!   [`StateManager::frame_token`]) where one was, and every frame above it
//!   saved a fix-point state when it was pushed. Popping below that frame
//!   (e.g. back to level 0 after `solve_with_fixed`, or a manual
//!   `push_node` / `propagate` / `pop_node` over an unpropagated root)
//!   lands on a state no fix-point covered;
//! * the last fix-point at a still-open frame failed or was interrupted
//!   (its queue and log were dropped, its domains are partly propagated)
//!   and the caller propagates again without popping that frame;
//! * a level was pushed over writes made since the last fix-point
//!   (`Solver::apply` / `store_mut` at a node, then `push_node`): the
//!   saved state is not a fix-point, so the lowest trusted frame is
//!   dropped.
//!
//! A search touches none of these after its root fix-point, so this costs
//! at most one full revision per search call. With a state manager whose
//! `frame_token` is `None`, every fix-point is a full revision.
//!
//! Event subscriptions ([`Propagator::subscriptions`]): by default every
//! watcher of a changed structured variable is revised (the
//! pattern-variable propagators test their own events in O(1)).
//! [`QueueFixPoint::with_event_skip`] skips a propagator woken only by
//! structured variables when the subscribed event counts of its structured
//! variables are those of its last revision (same soundness argument as
//! `EventFixPoint`); a propagator woken by an integer variable is always
//! revised.
//!
//! Propagators with an empty scope are revised at the start of every
//! fix-point and after every change. Set and
//! sequence variable ids share the integer id space, so a mutable access to
//! one ([`WriteLogExtra::opaque`](crate::variables::WriteLogExtra)) revises
//! every propagator: models with set or sequence variables propagate as
//! with `SimpleFixPoint`.
//!
//! Same answers as `SimpleFixPoint`, and the same fix-point (so the same
//! search tree) for monotone propagators; only the revision order differs.

use crate::counters::{bump, Counter};
use crate::interrupt::{Interrupt, InterruptPoll, InterruptReason};
use crate::variables::{PropId, VarId, VarStamp, VariableStore};
use crate::{ConsistencyAlgorithm, PropagResult, Propagator, StateManager};
use std::collections::VecDeque;

struct Entry<S: StateManager> {
    p: Box<dyn Propagator<S>>,
    /// Structured variables of the scope and their subscribed event counts
    /// at the last revision (`sig`), for the skip test.
    structs: Vec<VarId>,
    mask: u32,
    sig: Vec<u64>,
    seen: bool,
    queued: bool,
    /// Queued for a reason other than a structured event (an integer
    /// variable, first revision, empty scope, own change): never skipped.
    must: bool,
}

/// See the module docs.
pub struct QueueFixPoint<S: StateManager> {
    entries: Vec<Entry<S>>,
    /// `watchers[v]`: entries with integer variable `v` in their scope.
    watchers: Vec<Vec<u32>>,
    /// `struct_watchers[k]`: entries with structured variable `k`.
    struct_watchers: Vec<Vec<u32>>,
    /// Entries with an empty scope, revised after every change.
    watch_all: Vec<u32>,
    /// Last stamp seen per integer variable.
    seen_stamp: Vec<Option<VarStamp>>,
    /// Last change count seen per structured variable.
    seen_changes: Vec<Option<u64>>,
    queue: VecDeque<u32>,
    log: Vec<u32>,
    now: Vec<u64>,
    last_failure: Option<PropId>,
    interrupt: InterruptPoll,
    /// Sweep mode was used by the last fix-point (the write log is off and
    /// the counters are stale: the next queue-mode call starts with a full
    /// comparison).
    swept: bool,
    /// Sweep instead of queueing when there are at most this many
    /// propagators ([`SWEEP_MAX_PROPAGATORS`] by default).
    sweep_max: usize,
    /// Skip a propagator woken only by structured variables when none of
    /// its subscribed events happened (off by default: the pattern-variable
    /// propagators test their own events in O(1), and the signature costs
    /// more than it saves; see `with_event_skip`).
    use_sig: bool,
    /// `(level, frame token)` of the lowest open frame where a complete
    /// fix-point was reached, every frame above it having been pushed from
    /// a fix-point state; `None`: the next fix-point is a full revision.
    trusted: Option<(usize, u64)>,
    /// `(level, frame token)` of the last fix-point that failed or was
    /// interrupted (see the module docs, "Full revisions").
    broken: Option<(usize, u64)>,
    /// A queue-mode fix-point is running (still set at the next call: the
    /// last one unwound by a panic).
    running: bool,
}

impl<S: StateManager> Default for QueueFixPoint<S> {
    fn default() -> Self {
        QueueFixPoint {
            entries: Vec::new(),
            watchers: Vec::new(),
            struct_watchers: Vec::new(),
            watch_all: Vec::new(),
            seen_stamp: Vec::new(),
            seen_changes: Vec::new(),
            queue: VecDeque::new(),
            log: Vec::new(),
            now: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
            use_sig: false,
            swept: false,
            sweep_max: SWEEP_MAX_PROPAGATORS,
            trusted: None,
            broken: None,
            running: false,
        }
    }
}

/// Models with at most this many propagators are propagated by a plain
/// sweep (as `SimpleFixPoint`): with so few propagators the queue's
/// bookkeeping (write log, counters, watch lists) costs more than the idle
/// revisions it saves.
pub const SWEEP_MAX_PROPAGATORS: usize = 8;

/// `(level, token)` of the current frame, if the manager has tokens.
#[inline]
fn current_frame<S: StateManager>(sm: &S) -> Option<(usize, u64)> {
    let l = sm.level();
    sm.frame_token(l).map(|t| (l, t))
}

/// True while frame `f` is open (at or below the current level).
#[inline]
fn is_open<S: StateManager>(sm: &S, f: Option<(usize, u64)>) -> bool {
    f.is_some_and(|(l, t)| l <= sm.level() && sm.frame_token(l) == Some(t))
}

fn struct_sig<S: StateManager>(
    structs: &[VarId],
    mask: u32,
    store: &VariableStore<S>,
    out: &mut Vec<u64>,
) {
    out.clear();
    for &v in structs {
        if v.struct_index() < store.num_struct_vars() {
            out.push(store.struct_var_dyn(v).event_count(mask));
        }
    }
}

impl<S: StateManager> QueueFixPoint<S> {
    pub fn new() -> Self {
        Self::default()
    }

    /// The queue whatever the number of propagators (no sweep mode).
    pub fn always_queue() -> Self {
        QueueFixPoint {
            sweep_max: 0,
            ..Self::default()
        }
    }

    /// With the subscription-signature skip (see the module docs).
    pub fn with_event_skip() -> Self {
        QueueFixPoint {
            use_sig: true,
            ..Self::default()
        }
    }

    #[inline]
    fn push(&mut self, i: u32, must: bool) {
        let e = &mut self.entries[i as usize];
        e.must |= must;
        if !e.queued {
            e.queued = true;
            self.queue.push_back(i);
        }
    }

    /// Queue the watchers of raw id `v` if it changed (all but `except`).
    #[inline]
    fn note(&mut self, store: &VariableStore<S>, v: u32, except: Option<u32>) -> bool {
        let id = VarId(v);
        if id.is_structured() {
            let k = id.struct_index();
            if k >= store.num_struct_vars() {
                return false;
            }
            if k >= self.struct_watchers.len() {
                // Unwatched by scoped propagators, but its change still
                // wakes the empty-scope ones (the caller's return value).
                self.struct_watchers.resize_with(k + 1, Vec::new);
                self.seen_changes.resize(k + 1, None);
            }
            let c = store.struct_changes(id);
            if self.seen_changes[k] == Some(c) {
                return false;
            }
            self.seen_changes[k] = Some(c);
            for j in 0..self.struct_watchers[k].len() {
                let w = self.struct_watchers[k][j];
                if Some(w) != except {
                    self.push(w, false);
                }
            }
        } else {
            let k = v as usize;
            if k >= store.num_int_vars() {
                return false;
            }
            if k >= self.watchers.len() {
                self.watchers.resize_with(k + 1, Vec::new);
                self.seen_stamp.resize(k + 1, None);
            }
            let st = store.var_stamp(id);
            if self.seen_stamp[k] == Some(st) {
                return false;
            }
            self.seen_stamp[k] = Some(st);
            for j in 0..self.watchers[k].len() {
                let w = self.watchers[k][j];
                if Some(w) != except {
                    self.push(w, true);
                }
            }
        }
        true
    }

    /// Compare every watched variable's counter; queue the watchers of the
    /// changed ones.
    fn scan_all(&mut self, store: &VariableStore<S>, except: Option<u32>) -> bool {
        let mut any = false;
        for v in 0..store.num_int_vars() {
            any |= self.note(store, v as u32, except);
        }
        for k in 0..store.num_struct_vars() {
            any |= self.note(store, VarId::structured(k as u32).0, except);
        }
        any
    }

    /// Queue the watchers of the variables written since the last call.
    fn drain(&mut self, store: &mut VariableStore<S>, except: Option<u32>) -> bool {
        let mut log = std::mem::take(&mut self.log);
        let extra = store.take_write_log(&mut log);
        let mut any = false;
        for &v in &log {
            any |= self.note(store, v, except);
        }
        self.log = log;
        if extra.unlogged_ints {
            any |= self.scan_all(store, except);
        }
        if extra.opaque {
            // A set / sequence variable: its watchers cannot be told apart
            // from those of the integer variable with the same index.
            self.scan_all(store, except);
            for i in 0..self.entries.len() as u32 {
                if Some(i) != except {
                    self.push(i, true);
                }
            }
            any = true;
        }
        any
    }

    fn push_watch_all(&mut self) {
        for k in 0..self.watch_all.len() {
            let i = self.watch_all[k];
            self.push(i, true);
        }
    }

    fn clear_queue(&mut self) {
        while let Some(i) = self.queue.pop_front() {
            let e = &mut self.entries[i as usize];
            e.queued = false;
            e.must = false;
        }
    }

    /// `SimpleFixPoint`'s loop over the entries (small models): every
    /// propagator is revised in the first pass; later passes revise an
    /// idempotent propagator only if another one changed something since.
    fn sweep(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.swept = true;
        store.disable_write_log();
        self.last_failure = None;
        self.interrupt.begin();
        let n = self.entries.len();
        let mut dirty: u64 = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut overall = PropagResult::NoChange;
        loop {
            let mut changed = false;
            for i in 0..n {
                let e = &mut self.entries[i];
                if dirty & (1 << i) == 0 && e.p.is_idempotent() {
                    continue;
                }
                if self.interrupt.tick() {
                    return PropagResult::Failure;
                }
                dirty &= !(1 << i);
                bump(Counter::PropagatorCalls, 1);
                match e.p.propagate(sm, store) {
                    PropagResult::NoChange => bump(Counter::PropagatorIdle, 1),
                    PropagResult::Failure => {
                        self.last_failure = Some(e.p.id());
                        return PropagResult::Failure;
                    }
                    PropagResult::Changed => {
                        changed = true;
                        dirty = !(1u64 << i);
                    }
                }
                e.seen = true;
            }
            if !changed {
                return overall;
            }
            overall = PropagResult::Changed;
        }
    }

    /// A failed or interrupted fix-point: drop the queue and the log, and
    /// remember the frame (see the module docs, "Full revisions").
    fn abandon(&mut self, sm: &S, store: &mut VariableStore<S>) {
        self.clear_queue();
        self.discard_log(store);
        self.broken = current_frame(sm);
        self.running = false;
    }

    fn discard_log(&mut self, store: &mut VariableStore<S>) {
        let mut log = std::mem::take(&mut self.log);
        store.take_write_log(&mut log);
        log.clear();
        self.log = log;
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for QueueFixPoint<S> {
    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        // The trusted frame's saved state is not a fix-point of the new
        // propagator: if it is first revised inside a pushed level, the pop
        // would undo its pruning while `trusted` still covers this level.
        self.trusted = None;
        let scope = p.scope().to_vec();
        let mask = p.subscriptions();
        let i = self.entries.len() as u32;
        let structs: Vec<VarId> = scope
            .iter()
            .copied()
            .filter(|v| v.is_structured())
            .collect();
        if scope.is_empty() {
            self.watch_all.push(i);
        } else {
            for &v in &scope {
                let (lists, k) = if v.is_structured() {
                    (&mut self.struct_watchers, v.struct_index())
                } else {
                    (&mut self.watchers, v.0 as usize)
                };
                if lists.len() <= k {
                    lists.resize_with(k + 1, Vec::new);
                }
                // `i` is the newest entry: a repeated scope variable can
                // only have pushed it last (a `contains` scan is quadratic
                // when thousands of propagators share a variable).
                if lists[k].last() != Some(&i) {
                    lists[k].push(i);
                }
            }
            self.seen_stamp.resize(self.watchers.len(), None);
            self.seen_changes.resize(self.struct_watchers.len(), None);
        }
        self.entries.push(Entry {
            p,
            structs,
            mask,
            sig: Vec::new(),
            seen: false,
            queued: false,
            must: false,
        });
    }

    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> {
        self.clear_queue();
        self.watchers.clear();
        self.struct_watchers.clear();
        self.watch_all.clear();
        self.seen_stamp.clear();
        self.seen_changes.clear();
        self.queue.clear();
        Some(
            std::mem::take(&mut self.entries)
                .into_iter()
                .map(|e| e.p)
                .collect(),
        )
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.entries.len() <= self.sweep_max {
            return self.sweep(sm, store);
        }
        let mut overall = PropagResult::NoChange;
        self.last_failure = None;
        self.interrupt.begin();
        // See the module docs, "Full revisions".
        let level = sm.level();
        let pushed_pending = store.take_pushed_pending();
        if std::mem::replace(&mut self.running, true) {
            // The last fix-point panicked midway (the solver's unwind guard
            // popped what it could): its queue is stale.
            self.clear_queue();
            self.trusted = None;
        }
        if pushed_pending || !is_open(sm, self.trusted) {
            self.trusted = None;
        }
        let broken = is_open(sm, self.broken);
        if broken && self.broken.is_some_and(|(l, _)| l < level) {
            // A level was pushed over a failed state: it saved no fix-point.
            self.trusted = None;
        }
        self.broken = None;
        let stale = !store.write_log_enabled() || std::mem::take(&mut self.swept);
        let first = stale || broken || self.trusted.is_none();
        if first {
            // Counters are stale (log just turned on, or sweep mode until
            // now), or the state is not covered by a complete fix-point:
            // revise everyone once.
            for e in &mut self.entries {
                e.seen = false;
            }
        }
        store.enable_write_log();
        // Never revised: queue. Written since the last fix-point (the
        // decision): queue the watchers. On the first call nothing was
        // logged yet: compare every counter.
        for i in 0..self.entries.len() as u32 {
            if !self.entries[i as usize].seen {
                self.push(i, true);
            }
        }
        if first {
            self.discard_log(store);
            self.scan_all(store, None);
        } else {
            self.drain(store, None);
        }
        // Empty-scope propagators: at least once per fix-point.
        self.push_watch_all();
        while let Some(i) = self.queue.pop_front() {
            let e = &mut self.entries[i as usize];
            e.queued = false;
            let must = std::mem::take(&mut e.must);
            if self.use_sig && !must && e.seen && !e.structs.is_empty() {
                struct_sig(&e.structs, e.mask, store, &mut self.now);
                if self.now == e.sig {
                    bump(Counter::PropagatorSkips, 1);
                    continue;
                }
            }
            if self.interrupt.tick() {
                self.abandon(sm, store);
                return PropagResult::Failure;
            }
            bump(Counter::PropagatorCalls, 1);
            if self.use_sig && !e.structs.is_empty() && !e.p.is_idempotent() {
                // Its own events must wake it again: record the signature
                // from before the revision.
                struct_sig(&e.structs, e.mask, store, &mut e.sig);
            }
            let r = e.p.propagate(sm, store);
            let idem = e.p.is_idempotent();
            match r {
                PropagResult::Failure => {
                    self.last_failure = Some(e.p.id());
                    e.seen = false;
                    self.abandon(sm, store);
                    return PropagResult::Failure;
                }
                PropagResult::NoChange => bump(Counter::PropagatorIdle, 1),
                PropagResult::Changed => overall = PropagResult::Changed,
            }
            e.seen = true;
            if self.use_sig && !e.structs.is_empty() && idem {
                struct_sig(&e.structs, e.mask, store, &mut e.sig);
            }
            let wrote = self.drain(store, idem.then_some(i));
            if wrote || r == PropagResult::Changed {
                if !idem {
                    self.push(i, true);
                }
                self.push_watch_all();
            }
        }
        if self.trusted.is_none() {
            self.trusted = current_frame(sm);
        }
        self.running = false;
        overall
    }

    fn last_failure(&self) -> Option<PropId> {
        self.last_failure
    }

    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.interrupt.set(interrupt);
    }

    fn interrupted(&self) -> Option<InterruptReason> {
        self.interrupt.fired()
    }
}

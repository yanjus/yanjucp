// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `ArcNetwork` engine: a FIFO queue of **arcs** `(c, side)` of the binary
//! constraints that opt in through [`Propagator::arcs`] (the textbook AC-3
//! queue), with the other propagators scheduled as by [`crate::PropFifo`]
//! in the same queue. See specs.md § Feature 2, "Arc-oriented engine
//! `ArcNetwork`" (issue #48).
//! Integration tests: `tests/arc_network.rs`.

use crate::sched::{revise, Watches};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use yanju_core::{
    counters::{bump, Counter},
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    ConsistencyAlgorithm, Interrupt, InterruptPoll, InterruptReason, Propagator,
};

#[derive(Debug, Default)]
struct ArcCells {
    revisions: AtomicU64,
    enqueues: AtomicU64,
    dequeues: AtomicU64,
}

/// Work counters of an [`ArcNetwork`]: arc revisions, enqueues (the
/// initial queue included) and dequeues. Only arcs are counted (the opaque
/// propagators interleaved in the queue are not). A cloneable handle (`Arc`
/// of `AtomicU64`, `Relaxed`) like [`crate::binary::AcCounters`]: clones
/// share the counts. Without [`ArcNetwork::with_counters`] nothing is
/// counted.
#[derive(Clone, Debug, Default)]
pub struct ArcCounters(Arc<ArcCells>);

impl ArcCounters {
    /// A handle with every count at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Calls to [`ArcRevise::revise`](yanju_core::ArcRevise::revise).
    pub fn revisions(&self) -> u64 {
        self.0.revisions.load(Relaxed)
    }

    /// Arcs pushed into the queue (an arc already in the queue is not
    /// pushed again), the initial queue included.
    pub fn enqueues(&self) -> u64 {
        self.0.enqueues.load(Relaxed)
    }

    /// Arcs taken out of the queue.
    pub fn dequeues(&self) -> u64 {
        self.0.dequeues.load(Relaxed)
    }

    /// Set every count to zero.
    pub fn reset(&self) {
        self.0.revisions.store(0, Relaxed);
        self.0.enqueues.store(0, Relaxed);
        self.0.dequeues.store(0, Relaxed);
    }
}

/// Queue items: an arc id `2k + side` (constraint `k` of the arc
/// constraints), or an opaque propagator index tagged with this bit.
const OPAQUE: u32 = 1 << 31;

/// `ArcNetwork`: AC-3's queue of arcs (Mackworth 1977) over the binary
/// constraints that implement [`Propagator::arcs`] (e.g.
/// [`crate::binary::BinaryAc`]), with the opaque propagators interleaved
/// in the same FIFO as by [`crate::PropFifo`].
///
/// * Queue: FIFO with an in-queue flag per arc and per opaque propagator.
///   Every `fix_point` starts from every arc, in posting order, side 0 then
///   side 1, then every opaque propagator in posting order.
/// * When `revise(c, side)` removes values from `v`, the arcs `(c', side')`
///   revising the other variable of a constraint `c' != c` on `v` are
///   enqueued (AC-3: `(x_k, x_i)` for `k != j`), then the opaque
///   propagators watching `v` (and those with an empty scope).
/// * When an opaque propagator changes variables (size snapshots of its
///   scope, as in `PropFifo`), every arc supported by a changed variable
///   and its watchers are enqueued (itself only if not idempotent); a change
///   that cannot be located wakes everyone.
/// * `revise` uses the constraint's own `AcAlgo`: with `Ac3` everywhere
///   this is arc-oriented AC-3, with `Ac2001` AC-2001 with its arc queue.
///
/// The skip of unchanged stateless propagators of the other engines is not
/// done (every arc is revised at every fix-point). Nothing allocates in
/// `fix_point` (the queue is sized by `add_propagator`), except the trace
/// when it is on.
///
/// A. K. Mackworth, "Consistency in networks of relations", Artificial
/// Intelligence 8(1):99–118, 1977,
/// <https://doi.org/10.1016/0004-3702(77)90007-8>.
pub struct ArcNetwork<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    /// Arc constraint `k` → its propagator index.
    arc_prop: Vec<u32>,
    /// Arc constraint `k` → its variables (side 0, side 1).
    arc_vars: Vec<[VarId; 2]>,
    /// `var_arcs[v]`: the arcs supported by `v` (they revise the other
    /// variable of a constraint on `v`).
    var_arcs: Vec<Vec<u32>>,
    /// Opaque propagator `j` → its propagator index.
    opaque_prop: Vec<u32>,
    /// Scopes and change detection of the opaque propagators only.
    watches: Watches,
    queue: VecDeque<u32>,
    arc_in_q: Vec<bool>,
    opaque_in_q: Vec<bool>,
    last_failure: Option<PropId>,
    interrupt: InterruptPoll,
    counters: Option<ArcCounters>,
    trace_on: bool,
    trace: Vec<(PropId, usize, usize)>,
}

impl<S: StateManager> Default for ArcNetwork<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> ArcNetwork<S> {
    /// An empty network; no counters, trace off.
    pub fn new() -> Self {
        ArcNetwork {
            propagators: Vec::new(),
            arc_prop: Vec::new(),
            arc_vars: Vec::new(),
            var_arcs: Vec::new(),
            opaque_prop: Vec::new(),
            watches: Watches::default(),
            queue: VecDeque::new(),
            arc_in_q: Vec::new(),
            opaque_in_q: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
            counters: None,
            trace_on: false,
            trace: Vec::new(),
        }
    }

    /// Count revisions, enqueues and dequeues of arcs in `counters`.
    pub fn with_counters(mut self, counters: ArcCounters) -> Self {
        self.counters = Some(counters);
        self
    }

    /// Record the revised arcs of each fix-point (see [`Self::last_trace`]).
    /// Off by default.
    pub fn with_trace(mut self, on: bool) -> Self {
        self.trace_on = on;
        self
    }

    /// The arcs revised by the last `fix_point`, in order:
    /// `(constraint, side, number of values removed)`. Empty when the trace
    /// is off.
    pub fn last_trace(&self) -> &[(PropId, usize, usize)] {
        &self.trace
    }

    /// The textbook algorithm this engine follows: `"AC-3"`.
    pub fn inspired_by(&self) -> &'static str {
        "AC-3"
    }

    #[inline]
    fn push_arc(&mut self, a: u32) {
        let k = a as usize;
        if !self.arc_in_q[k] {
            self.arc_in_q[k] = true;
            self.queue.push_back(a);
            if let Some(c) = &self.counters {
                c.0.enqueues.fetch_add(1, Relaxed);
            }
        }
    }

    #[inline]
    fn push_opaque(&mut self, j: u32) {
        if !self.opaque_in_q[j as usize] {
            self.opaque_in_q[j as usize] = true;
            self.queue.push_back(j | OPAQUE);
        }
    }

    fn clear_queue(&mut self) {
        while let Some(it) = self.queue.pop_front() {
            if it & OPAQUE != 0 {
                self.opaque_in_q[(it & !OPAQUE) as usize] = false;
            } else {
                self.arc_in_q[it as usize] = false;
            }
        }
    }

    /// Wake the opaque watchers of integer variable `v` (and the
    /// empty-scope ones), except `skip`.
    fn wake_opaque_of(&mut self, v: u32, skip: Option<u32>) {
        let id = VarId(v);
        let known = if id.is_structured() {
            id.struct_index() < self.watches.num_struct_vars()
        } else {
            (v as usize) < self.watches.num_vars()
        };
        if !known {
            return;
        }
        for n in 0..self.watches.watchers(v).len() {
            let j = self.watches.watchers(v)[n];
            if Some(j) != skip {
                self.push_opaque(j);
            }
        }
    }

    fn wake_globals(&mut self, skip: Option<u32>) {
        for n in 0..self.watches.globals().len() {
            let j = self.watches.globals()[n];
            if Some(j) != skip {
                self.push_opaque(j);
            }
        }
    }

    /// Arc `(k, side)` removed values from `v`.
    fn wake_after_arc(&mut self, k: u32, v: VarId) {
        let vi = v.0 as usize;
        if vi < self.var_arcs.len() {
            for n in 0..self.var_arcs[vi].len() {
                let a = self.var_arcs[vi][n];
                if a / 2 != k {
                    self.push_arc(a);
                }
            }
        }
        self.wake_opaque_of(v.0, None);
        self.wake_globals(None);
    }

    /// Opaque propagator `j` reported `Changed`.
    fn wake_after_opaque(&mut self, j: u32, store: &VariableStore<S>) {
        let p = self.opaque_prop[j as usize] as usize;
        let skip = if self.propagators[p].is_idempotent() {
            Some(j)
        } else {
            None
        };
        if self.watches.diff(j as usize, store) {
            for n in 0..self.watches.changed.len() {
                let v = self.watches.changed[n];
                let vi = v as usize;
                if !VarId(v).is_structured() && vi < self.var_arcs.len() {
                    for m in 0..self.var_arcs[vi].len() {
                        let a = self.var_arcs[vi][m];
                        self.push_arc(a);
                    }
                }
                self.wake_opaque_of(v, skip);
            }
            self.wake_globals(skip);
        } else {
            for a in 0..2 * self.arc_prop.len() as u32 {
                self.push_arc(a);
            }
            for o in 0..self.opaque_prop.len() as u32 {
                if Some(o) != skip {
                    self.push_opaque(o);
                }
            }
        }
    }

    /// Revise arc `a`; `Failure` records the constraint.
    fn revise_arc(&mut self, a: u32, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (k, side) = (a / 2, (a % 2) as usize);
        let p = self.arc_prop[k as usize] as usize;
        let v = self.arc_vars[k as usize][side];
        let before = store.get_int_var(v).domain().size();
        if let Some(c) = &self.counters {
            c.0.revisions.fetch_add(1, Relaxed);
        }
        bump(Counter::PropagatorCalls, 1);
        let prop = &mut self.propagators[p];
        let r = match prop.arcs() {
            Some(arcs) => arcs.revise(side, sm, store),
            // `arcs()` answered at `add_propagator` time; a propagator that
            // changed its mind is revised whole.
            None => prop.propagate(sm, store),
        };
        if self.trace_on {
            let after = store.get_int_var(v).domain().size();
            let id = self.propagators[p].id();
            self.trace.push((id, side, before.saturating_sub(after)));
        }
        match r {
            PropagResult::Failure => {
                self.last_failure = Some(self.propagators[p].id());
            }
            PropagResult::Changed => self.wake_after_arc(k, v),
            PropagResult::NoChange => bump(Counter::PropagatorIdle, 1),
        }
        r
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for ArcNetwork<S> {
    fn add_propagator(&mut self, mut p: Box<dyn Propagator<S>>) {
        let idx = u32::try_from(self.propagators.len()).expect("more than u32::MAX propagators");
        let arcs = p.arcs().map(|a| a.arc_vars());
        match arcs {
            Some(vars) => {
                let k = u32::try_from(self.arc_prop.len())
                    .ok()
                    .filter(|&k| k < OPAQUE / 2)
                    .expect("too many arc constraints");
                self.arc_prop.push(idx);
                self.arc_vars.push(vars);
                // A change of `vars[s]` wakes the arc revising the other side.
                for (s, v) in vars.iter().enumerate() {
                    let vi = v.0 as usize;
                    if self.var_arcs.len() <= vi {
                        self.var_arcs.resize_with(vi + 1, Vec::new);
                    }
                    self.var_arcs[vi].push(2 * k + (1 - s as u32));
                }
                self.arc_in_q.push(false);
                self.arc_in_q.push(false);
            }
            None => {
                let j = self.opaque_prop.len();
                self.watches.add(j, p.scope(), p.is_stateless());
                self.opaque_prop.push(idx);
                self.opaque_in_q.push(false);
            }
        }
        self.propagators.push(p);
        // Each item is queued at most once: the fix-point never reallocates.
        let cap = self.arc_in_q.len() + self.opaque_in_q.len();
        if self.queue.capacity() < cap {
            self.queue.reserve(cap - self.queue.len());
        }
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.last_failure = None;
        self.interrupt.begin();
        self.trace.clear();
        self.clear_queue();
        for a in 0..self.arc_in_q.len() as u32 {
            self.push_arc(a);
        }
        for j in 0..self.opaque_in_q.len() as u32 {
            self.push_opaque(j);
        }
        let mut overall = PropagResult::NoChange;
        while let Some(it) = self.queue.pop_front() {
            if it & OPAQUE != 0 {
                let j = it & !OPAQUE;
                self.opaque_in_q[j as usize] = false;
                if self.interrupt.tick() {
                    self.clear_queue();
                    return PropagResult::Failure;
                }
                let p = self.opaque_prop[j as usize] as usize;
                self.watches.snapshot(j as usize, store);
                match revise(&mut *self.propagators[p], sm, store) {
                    PropagResult::Failure => {
                        self.last_failure = Some(self.propagators[p].id());
                        self.clear_queue();
                        return PropagResult::Failure;
                    }
                    PropagResult::Changed => {
                        overall = PropagResult::Changed;
                        self.wake_after_opaque(j, store);
                    }
                    PropagResult::NoChange => {}
                }
            } else {
                self.arc_in_q[it as usize] = false;
                if let Some(c) = &self.counters {
                    c.0.dequeues.fetch_add(1, Relaxed);
                }
                if self.interrupt.tick() {
                    self.clear_queue();
                    return PropagResult::Failure;
                }
                match self.revise_arc(it, sm, store) {
                    PropagResult::Failure => {
                        self.clear_queue();
                        return PropagResult::Failure;
                    }
                    PropagResult::Changed => overall = PropagResult::Changed,
                    PropagResult::NoChange => {}
                }
            }
        }
        overall
    }

    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> {
        let props = std::mem::take(&mut self.propagators);
        let (counters, trace_on, interrupt) = (
            self.counters.take(),
            self.trace_on,
            std::mem::take(&mut self.interrupt),
        );
        *self = ArcNetwork::new();
        self.counters = counters;
        self.trace_on = trace_on;
        self.interrupt = interrupt;
        Some(props)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{AcAlgo, BinaryAc, PredOp, Predicate};
    use crate::NotEqual;
    use yanju_core::{domain::Domain, state::TrailingStateManager};

    type SM = TrailingStateManager;

    /// An opaque propagator between two arc constraints carries the change:
    /// `x < y` (arcs), `y != z` (opaque, z = 2), `y < w` (arcs).
    #[test]
    fn test_opaque_change_wakes_arcs() {
        let mut sm = SM::new();
        let mut st = VariableStore::<SM>::new();
        let x = st.add_int_var(Domain::from_range(0, 3));
        let y = st.add_int_var(Domain::from_range(1, 2));
        let z = st.add_int_var(Domain::from_values(&[2]));
        let w = st.add_int_var(Domain::from_range(0, 3));
        let mut algo = ArcNetwork::<SM>::new();
        for (id, a, b) in [(0, x, y), (2, y, w)] {
            algo.add_propagator(Box::new(BinaryAc::new(
                PropId(id),
                Predicate::new(a, b, PredOp::Lt, 0),
                AcAlgo::Ac4,
                &mut sm,
            )));
        }
        algo.add_propagator(Box::new(NotEqual::new(PropId(1), y, z, 0)));
        assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
        let d = |v: VarId| st.get_int_var(v).domain().iter().collect::<Vec<_>>();
        assert_eq!(d(y), [1]);
        assert_eq!(d(x), [0]);
        assert_eq!(d(w), [2, 3]);
    }
}

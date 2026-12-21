// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `VarFifoStamped` engine: a FIFO queue of variables plus per-propagator
//! change stamps. Inspired by AC-2001/3.1 (Bessière, Régin, Yap, Zhang 2005);
//! not the textbook algorithm (for that, see [`crate::binary`]).
//! See specs.md § Feature 2.
//! Unit tests: #[cfg(test)] at bottom.

use crate::sched::{self, fixpoint_common, Watches};
use crate::util::op;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    {ConsistencyAlgorithm, InterruptPoll, Propagator},
};

/// `VarFifoStamped`: a FIFO queue of variables plus per-propagator change
/// stamps (a stale-stamp check replaces the residue check).
///
/// Inspired by AC-2001, C. Bessière, J.-C. Régin, R. H. C. Yap, Y. Zhang
/// 2005; not the textbook algorithm, and its complexity figures do not apply.
/// In the textbook algorithm, each (variable, value, constraint) stores the
/// last-known witness (residue), checked before a full scan.
///
/// Propagators are opaque (no per-value support query), so residues are
/// change stamps: a global stamp is bumped for every domain change, each
/// variable records the stamp of its last change (`var_stamps`), and each
/// propagator records the stamp up to which it is known to be at its own
/// fix-point (`residues`). Like AC-2001/AC-3.1, the worklist is a FIFO
/// queue of *variables* (indexed through [`Propagator::scope`]): popping a
/// changed variable `x` revises each propagator `c` watching `x` only if its
/// residue is stale (`residues[c] < var_stamps[x]`) — a residue check in
/// O(1) that skips propagators already revised after `x`'s last change.
/// Propagators with an empty scope watch every variable; a change that
/// cannot be located (see `sched`) triggers a sweep over all stale residues.
///
/// AC-2001/3.1 of C. Bessière, J.-C. Régin, R. H. C. Yap, Y. Zhang, "An
/// optimal coarse-grained arc consistency algorithm", Artificial
/// Intelligence 165(2):165–185, 2005,
/// <https://doi.org/10.1016/j.artint.2005.02.004>. Original technique of
/// J. O. R. Aoga (YAnJu); no published reference: the change-stamp form
/// of the residues, needed for opaque propagators.
pub struct VarFifoStamped<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    watches: Watches,
    /// residues[propagator_idx] = stamp up to which it has seen every change.
    residues: Vec<u64>,
    /// var_stamps[var] = stamp of the variable's last domain change.
    var_stamps: Vec<u64>,
    /// FIFO queue of changed variables.
    var_queue: std::collections::VecDeque<u32>,
    /// `in_var_queue[v]`: variable `v` is currently in `var_queue`.
    in_var_queue: Vec<bool>,
    /// `var_stamps` / `in_var_queue` of the structured variables, by index
    /// (`var_queue` holds raw ids, tagged for structured variables).
    struct_stamps: Vec<u64>,
    in_struct_queue: Vec<bool>,
    /// Pending sweep: revise every propagator whose residue is below it.
    sweep: Option<u64>,
    /// Global change stamp.
    stamp: u64,
    /// Propagator whose revision made the last `fix_point` fail.
    last_failure: Option<PropId>,
    /// Time limit / cancellation, polled before every revision.
    interrupt: InterruptPoll,
}

impl<S: StateManager> VarFifoStamped<S> {
    /// The textbook algorithm this engine is inspired by: `"AC-2001"`.
    pub fn inspired_by(&self) -> &'static str {
        "AC-2001"
    }

    pub fn new() -> Self {
        VarFifoStamped {
            propagators: Vec::new(),
            watches: Watches::default(),
            residues: Vec::new(),
            var_stamps: Vec::new(),
            var_queue: std::collections::VecDeque::new(),
            in_var_queue: Vec::new(),
            struct_stamps: Vec::new(),
            in_struct_queue: Vec::new(),
            sweep: None,
            stamp: 0,
            last_failure: None,
            interrupt: InterruptPoll::default(),
        }
    }

    /// Advance the stamp; on (practically unreachable) wrap-around, reset all
    /// stamps and schedule a full sweep, so no stale residue can alias a
    /// fresh stamp (conservative: everything is revised again).
    fn bump(&mut self) {
        match self.stamp.checked_add(1) {
            Some(s) => self.stamp = s,
            None => {
                self.stamp = 1;
                self.residues.iter_mut().for_each(|r| *r = 0);
                self.var_stamps.iter_mut().for_each(|r| *r = 0);
                self.struct_stamps.iter_mut().for_each(|r| *r = 0);
                self.sweep = Some(1);
            }
        }
    }

    fn clear_var_queue(&mut self) {
        while let Some(v) = self.var_queue.pop_front() {
            *self.in_queue_mut(v) = false;
        }
    }

    /// `in_var_queue` entry of raw variable id `v`.
    #[inline]
    fn in_queue_mut(&mut self, v: u32) -> &mut bool {
        let id = VarId(v);
        if id.is_structured() {
            &mut self.in_struct_queue[id.struct_index()]
        } else {
            &mut self.in_var_queue[v as usize]
        }
    }

    /// `var_stamps` entry of raw variable id `v`.
    #[inline]
    fn stamp_mut(&mut self, v: u32) -> &mut u64 {
        let id = VarId(v);
        if id.is_structured() {
            &mut self.struct_stamps[id.struct_index()]
        } else {
            &mut self.var_stamps[v as usize]
        }
    }

    /// `var_stamps` entry of raw variable id `v`.
    #[inline]
    fn stamp_of(&self, v: u32) -> u64 {
        let id = VarId(v);
        if id.is_structured() {
            self.struct_stamps[id.struct_index()]
        } else {
            self.var_stamps[v as usize]
        }
    }

    /// Stamp `v` with `s` and queue it (once).
    #[inline]
    fn touch(&mut self, v: u32, s: u64) {
        *self.stamp_mut(v) = s;
        let q = self.in_queue_mut(v);
        if !*q {
            *q = true;
            self.var_queue.push_back(v);
        }
    }

    /// Revise propagator `p` and record the changes it made.
    /// Reports `Failure` (with `interrupted()` set) when the interrupt fires.
    fn revise(&mut self, p: usize, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.interrupt.tick() {
            self.clear_var_queue();
            self.sweep = None;
            return PropagResult::Failure;
        }
        self.watches.snapshot(p, store);
        match sched::revise(&mut *self.propagators[p], sm, store) {
            PropagResult::Failure => {
                self.last_failure = Some(self.propagators[p].id());
                self.clear_var_queue();
                self.sweep = None;
                PropagResult::Failure
            }
            PropagResult::NoChange => {
                self.residues[p] = self.stamp;
                PropagResult::NoChange
            }
            PropagResult::Changed => {
                let before = self.stamp;
                if self.watches.diff(p, store) {
                    for k in 0..self.watches.changed.len() {
                        let v = self.watches.changed[k];
                        self.bump();
                        self.touch(v, self.stamp);
                    }
                } else {
                    self.bump();
                    self.sweep = Some(self.stamp);
                }
                // An idempotent propagator is at its own fix-point after its
                // revision; a non-idempotent one must see its own changes.
                self.residues[p] = if self.propagators[p].is_idempotent() {
                    self.stamp
                } else {
                    before
                };
                PropagResult::Changed
            }
        }
    }
}

impl<S: StateManager> Default for VarFifoStamped<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for VarFifoStamped<S> {
    fixpoint_common!();

    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        self.watches
            .add(self.propagators.len(), p.scope(), p.is_stateless());
        self.propagators.push(p);
        // Stale residue: the first fix-point revises it (post-time check).
        self.residues.push(0);
        let nv = self.watches.num_vars();
        self.var_stamps.resize(nv, 0);
        self.in_var_queue.resize(nv, false);
        let ns = self.watches.num_struct_vars();
        self.struct_stamps.resize(ns, 0);
        self.in_struct_queue.resize(ns, false);
        // Capacity for every variable: the fix-point never reallocates.
        self.var_queue.reserve(nv + ns);
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        // Domains may have changed outside the fix-point. The variables that
        // changed since the last successful fix-point are queued with a fresh
        // stamp (every residue is older), and the propagators that must be
        // revised regardless (new — the post-time check —, stateful or
        // watching everything) are revised first; see
        // `sched::Watches::seed`.
        self.last_failure = None;
        self.interrupt.begin();
        self.clear_var_queue();
        self.sweep = None;
        self.bump();
        let s = self.stamp;
        self.watches.seed(store);
        for k in 0..self.watches.seed_vars.len() {
            let v = self.watches.seed_vars[k];
            self.touch(v, s);
        }
        let n = self.propagators.len();
        let mut overall = PropagResult::NoChange;
        for k in 0..self.watches.seed_props.len() {
            let p = self.watches.seed_props[k] as usize;
            if self.residues[p] < s {
                op!(overall, self.revise(p, sm, store));
            }
        }
        loop {
            if let Some(x) = self.var_queue.pop_front() {
                *self.in_queue_mut(x) = false;
                let mut k = 0;
                while k < self.watches.watchers(x).len() {
                    let p = self.watches.watchers(x)[k] as usize;
                    k += 1;
                    // Residue check: skip `p` if revised after x's last change.
                    if self.residues[p] < self.stamp_of(x) {
                        op!(overall, self.revise(p, sm, store));
                    }
                }
                let mut k = 0;
                while k < self.watches.globals().len() {
                    let p = self.watches.globals()[k] as usize;
                    k += 1;
                    if self.residues[p] < self.stamp_of(x) {
                        op!(overall, self.revise(p, sm, store));
                    }
                }
                continue;
            }
            if let Some(s) = self.sweep.take() {
                for p in 0..n {
                    if self.residues[p] < s {
                        op!(overall, self.revise(p, sm, store));
                    }
                }
                continue;
            }
            self.watches.commit(store);
            return overall;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{state::TrailingStateManager, variables::VariableStore};

    #[test]
    fn test_ac2001_fix_point_on_empty_returns_no_change() {
        let mut ac = VarFifoStamped::<TrailingStateManager>::new();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        assert_eq!(ac.fix_point(&mut sm, &mut store), PropagResult::NoChange);
    }

    #[test]
    fn test_ac2001_achieves_arc_consistency() {
        // x ∈ {1,2}, y ∈ {1,2}, x + y = 3 → x=1,y=2 or x=2,y=1
        // After AC: both domains remain {1,2}
        use crate::Sum;
        use yanju_core::domain::Domain;
        let mut ac = VarFifoStamped::<TrailingStateManager>::new();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let x = store.add_int_var(Domain::from_range(1, 2));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 5]));
        ac.add_propagator(Box::new(Sum::new(PropId(0), vec![x, y], 3)));
        assert_eq!(ac.fix_point(&mut sm, &mut store), PropagResult::Changed);
        for v in [x, y] {
            assert_eq!(
                store.get_int_var(v).domain().iter().collect::<Vec<_>>(),
                [1, 2]
            );
        }
        assert_eq!(ac.fix_point(&mut sm, &mut store), PropagResult::NoChange);
    }

    #[test]
    fn test_ac2001_uses_residue_to_avoid_full_scan() {
        // If the residue is still valid, the propagator should not scan the full support set.
        // Here: `shrink` changes x and y; `watch_xy` (scope x, y) is revised
        // once when x is popped — its residue then covers y's change, so
        // popping y skips it. `watch_z` (scope z) is never woken again.
        use std::sync::{
            atomic::{AtomicU32, Ordering},
            Arc,
        };
        use yanju_core::domain::Domain;
        type SM = TrailingStateManager;
        struct Counting {
            scope: Vec<yanju_core::variables::VarId>,
            calls: Arc<AtomicU32>,
        }
        impl Propagator<SM> for Counting {
            fn propagate(&mut self, _: &mut SM, _: &mut VariableStore<SM>) -> PropagResult {
                self.calls.fetch_add(1, Ordering::Relaxed);
                PropagResult::NoChange
            }
            fn name(&self) -> &'static str {
                "Counting"
            }
            fn id(&self) -> PropId {
                PropId(0)
            }
            fn is_idempotent(&self) -> bool {
                true
            }
            fn scope(&self) -> &[yanju_core::variables::VarId] {
                &self.scope
            }
        }
        struct Shrink([yanju_core::variables::VarId; 2]);
        impl Propagator<SM> for Shrink {
            fn propagate(&mut self, sm: &mut SM, st: &mut VariableStore<SM>) -> PropagResult {
                let a = st.get_int_var_mut(self.0[0]).update_max(1, sm);
                a.combine(st.get_int_var_mut(self.0[1]).update_max(1, sm))
            }
            fn name(&self) -> &'static str {
                "Shrink"
            }
            fn id(&self) -> PropId {
                PropId(1)
            }
            fn is_idempotent(&self) -> bool {
                true
            }
            fn scope(&self) -> &[yanju_core::variables::VarId] {
                &self.0
            }
        }
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 3));
        let y = store.add_int_var(Domain::from_range(0, 3));
        let z = store.add_int_var(Domain::from_range(0, 3));
        let (xy_calls, z_calls) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let mut ac = VarFifoStamped::<SM>::new();
        ac.add_propagator(Box::new(Counting {
            scope: vec![x, y],
            calls: Arc::clone(&xy_calls),
        }));
        ac.add_propagator(Box::new(Counting {
            scope: vec![z],
            calls: Arc::clone(&z_calls),
        }));
        ac.add_propagator(Box::new(Shrink([x, y])));
        let mut sm = SM::new();
        assert_eq!(ac.fix_point(&mut sm, &mut store), PropagResult::Changed);
        // Initial sweep (1) + one revision for the {x, y} change (1).
        assert_eq!(xy_calls.load(Ordering::Relaxed), 2);
        assert_eq!(z_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_ac2001_detects_wipeout() {
        use yanju_core::{variables::PropId, Propagator};
        struct AlwaysFail;
        impl Propagator<TrailingStateManager> for AlwaysFail {
            fn propagate(
                &mut self,
                _: &mut TrailingStateManager,
                _: &mut VariableStore<TrailingStateManager>,
            ) -> PropagResult {
                PropagResult::Failure
            }
            fn name(&self) -> &'static str {
                "F"
            }
            fn id(&self) -> PropId {
                PropId(0)
            }
        }
        let mut ac = VarFifoStamped::<TrailingStateManager>::new();
        ac.add_propagator(Box::new(AlwaysFail));
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        assert_eq!(ac.fix_point(&mut sm, &mut store), PropagResult::Failure);
    }

    #[test]
    fn test_ac2001_gives_same_result_as_ac3_on_all_different_csp() {
        // Property: for any CSP, AC-2001 and AC-3 must produce the same fixed domains.
        use crate::test_util::{root_fix_point, Model};
        use crate::{AllDifferent, PropFifo};
        use yanju_core::domain::Domain;
        // A pigeonhole-flavoured AllDifferent CSP: Hall set {a, b} = {1, 2}.
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let doms: [&[i64]; 4] = [&[1, 2], &[1, 2], &[1, 2, 3], &[2, 3, 4]];
        let vars: Vec<_> = doms
            .iter()
            .map(|d| store.add_int_var(Domain::from_values(d)))
            .collect();
        let model = Model {
            doms: doms.iter().map(|d| d.to_vec()).collect(),
            cons: vec![crate::test_util::Con::AllDiff(vars.clone())],
        };
        assert_eq!(
            root_fix_point(&model, VarFifoStamped::new()),
            root_fix_point(&model, PropFifo::new())
        );
        let mut ac = VarFifoStamped::new();
        ac.add_propagator(Box::new(AllDifferent::new(PropId(0), vars)));
        assert_ne!(ac.fix_point(&mut sm, &mut store), PropagResult::Failure);
        // Random models (AC-3, AC-2001, AC-4, AC-6 and the default fix-point).
        assert!(crate::test_util::cross_check(1_000, 150) > 0);
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `PropCounterLifo` engine: per-propagator lost-change counters and a LIFO
//! worklist. Inspired by AC-4 (Mohr, Henderson 1986); not the textbook
//! algorithm (for that, see [`crate::binary`]). See specs.md § Feature 2.
//! Unit tests: #[cfg(test)] at bottom.

use crate::sched::{fixpoint_common, revise, Watches};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VariableStore},
    {ConsistencyAlgorithm, InterruptPoll, Propagator},
};

/// `PropCounterLifo`: per-propagator lost-change counters, LIFO worklist.
///
/// Inspired by AC-4, R. Mohr, T. C. Henderson 1986; not the textbook
/// algorithm (which keeps explicit support lists per (variable, value,
/// constraint)), and its complexity figures do not apply.
///
/// Propagators are opaque (no per-value support query), so the support
/// bookkeeping is kept per propagator, driven by the variable index built
/// from [`Propagator::scope`]: when a revision removes `k` values from a
/// variable `x`, every propagator watching `x` loses `k` supports and its
/// counter grows by `k`. A propagator is on the worklist (a LIFO stack, as in
/// AC-4's removal list) iff its counter is non-zero; processing it resets the
/// counter and revises it. Propagators with an empty scope count every
/// removal; a change that cannot be located (see `sched`) notifies everyone.
///
/// AC-4 of R. Mohr, T. C. Henderson, "Arc and path consistency revisited",
/// Artificial Intelligence 28(2):225–233, 1986,
/// <https://doi.org/10.1016/0004-3702(86)90083-4>, with support counters
/// kept per propagator instead of per (variable, value, constraint).
pub struct PropCounterLifo<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    watches: Watches,
    /// Lost-support (removed values not yet seen) counter per propagator.
    counters: Vec<u32>,
    /// Propagators with a non-zero counter.
    worklist: Vec<usize>,
    /// Propagator whose revision made the last `fix_point` fail.
    last_failure: Option<PropId>,
    /// Time limit / cancellation, polled before every revision.
    interrupt: InterruptPoll,
}

impl<S: StateManager> PropCounterLifo<S> {
    /// The textbook algorithm this engine is inspired by: `"AC-4"`.
    pub fn inspired_by(&self) -> &'static str {
        "AC-4"
    }

    pub fn new() -> Self {
        PropCounterLifo {
            propagators: Vec::new(),
            watches: Watches::default(),
            counters: Vec::new(),
            worklist: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
        }
    }

    #[inline]
    fn notify(counters: &mut [u32], worklist: &mut Vec<usize>, j: usize, lost: usize) {
        if counters[j] == 0 {
            worklist.push(j);
        }
        let lost = u32::try_from(lost).unwrap_or(u32::MAX).max(1);
        counters[j] = counters[j].saturating_add(lost);
    }

    /// Empty the worklist in O(|worklist|).
    fn reset(&mut self) {
        while let Some(j) = self.worklist.pop() {
            self.counters[j] = 0;
        }
    }

    /// Notify the propagators whose supports the `Changed` revision of `i` removed.
    fn propagate_removals(&mut self, i: usize, store: &VariableStore<S>) {
        let self_too = !self.propagators[i].is_idempotent();
        let (counters, worklist) = (&mut self.counters, &mut self.worklist);
        self.watches.for_each_woken(i, self_too, store, |j, lost| {
            Self::notify(counters, worklist, j, lost)
        });
    }
}

impl<S: StateManager> Default for PropCounterLifo<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for PropCounterLifo<S> {
    fixpoint_common!();

    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        self.watches
            .add(self.propagators.len(), p.scope(), p.is_stateless());
        self.propagators.push(p);
        self.counters.push(0);
        // Capacity for every propagator: the fix-point never reallocates.
        self.worklist.reserve(self.propagators.len());
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        // Initialisation phase: the propagators that may be inconsistent now
        // (see `sched::Watches::seed`; newly added ones always are — their
        // post-time check).
        self.last_failure = None;
        self.interrupt.begin();
        self.reset();
        let (counters, worklist) = (&mut self.counters, &mut self.worklist);
        self.watches
            .for_each_seeded(store, |p| Self::notify(counters, worklist, p, 1));
        // Pop the seeded propagators in posting order.
        self.worklist.sort_unstable_by(|a, b| b.cmp(a));
        let mut overall = PropagResult::NoChange;
        while let Some(i) = self.worklist.pop() {
            self.counters[i] = 0;
            if self.interrupt.tick() {
                self.reset();
                return PropagResult::Failure;
            }
            self.watches.snapshot(i, store);
            match revise(&mut *self.propagators[i], sm, store) {
                PropagResult::Failure => {
                    self.last_failure = Some(self.propagators[i].id());
                    self.reset();
                    return PropagResult::Failure;
                }
                PropagResult::Changed => {
                    overall = PropagResult::Changed;
                    self.propagate_removals(i, store);
                }
                PropagResult::NoChange => {}
            }
        }
        self.watches.commit(store);
        overall
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{state::TrailingStateManager, variables::VariableStore};

    #[test]
    fn test_ac4_fix_point_on_empty_returns_no_change() {
        let mut ac4 = PropCounterLifo::<TrailingStateManager>::new();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let result = ac4.fix_point(&mut sm, &mut store);
        assert_eq!(result, PropagResult::NoChange);
    }

    #[test]
    fn test_ac4_achieves_same_result_as_ac3_on_simple_csp() {
        // For any CSP where both AC-3 and AC-4 terminate, they must achieve the same domains.
        use crate::test_util::{root_fix_point, Con, Model};
        use crate::PropFifo;
        use yanju_core::variables::VarId;
        // x < y (scoped, step-wise: non-idempotent) and y < z (no scope: global).
        let model = Model {
            doms: vec![vec![0, 1, 2, 3], vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
            cons: vec![
                Con::Lt(VarId(0), VarId(1), true, true),
                Con::Lt(VarId(1), VarId(2), false, false),
            ],
        };
        let expected = Some(vec![vec![0, 1], vec![1, 2], vec![2, 3]]);
        assert_eq!(root_fix_point(&model, PropFifo::new()), expected);
        assert_eq!(root_fix_point(&model, PropCounterLifo::new()), expected);
        assert!(crate::test_util::cross_check(2_000, 150) > 0);
    }

    #[test]
    fn test_ac4_detects_domain_wipeout() {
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
                "AlwaysFail"
            }
            fn id(&self) -> PropId {
                PropId(0)
            }
        }
        let mut ac4 = PropCounterLifo::<TrailingStateManager>::new();
        ac4.add_propagator(Box::new(AlwaysFail));
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        assert_eq!(ac4.fix_point(&mut sm, &mut store), PropagResult::Failure);
    }
}

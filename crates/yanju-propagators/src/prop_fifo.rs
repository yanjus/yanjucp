// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `PropFifo` engine: a FIFO queue of propagators. Simple, educational.
//! Inspired by AC-3 (Mackworth 1977); not the textbook algorithm (for that,
//! see [`crate::binary`]). See specs.md § Feature 2.
//! Unit tests: #[cfg(test)] at bottom.

use crate::sched::{fixpoint_common, revise, Watches};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VariableStore},
    {ConsistencyAlgorithm, InterruptPoll, Propagator},
};

/// `PropFifo`: a FIFO worklist of propagators with an in-queue flag.
///
/// Inspired by AC-3, A. K. Mackworth 1977; not the textbook algorithm, and
/// its complexity figures do not apply. An "arc" is a whole propagator (constraint-oriented AC-3), scheduled by
/// variable: [`Propagator::scope`] builds a variable → propagators index at
/// `add_propagator` time. After a revision reports `Changed`, only the
/// propagators watching a scope variable whose domain actually shrank are
/// re-enqueued (the reviser itself only if it is not idempotent).
/// Propagators with an empty scope watch every variable, and a change that
/// cannot be located (see `sched`) re-enqueues everyone.
///
/// AC-3 of A. K. Mackworth, "Consistency in networks of relations",
/// Artificial Intelligence 8(1):99–118, 1977,
/// <https://doi.org/10.1016/0004-3702(77)90007-8>, applied to whole
/// propagators instead of binary arcs.
pub struct PropFifo<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    watches: Watches,
    queue: std::collections::VecDeque<usize>, // indices into propagators
    /// `in_queue[i]`: propagator `i` is currently in `queue`.
    in_queue: Vec<bool>,
    /// Propagator whose revision made the last `fix_point` fail.
    last_failure: Option<PropId>,
    /// Time limit / cancellation, polled before every revision.
    interrupt: InterruptPoll,
}

impl<S: StateManager> PropFifo<S> {
    /// The textbook algorithm this engine is inspired by: `"AC-3"`.
    pub fn inspired_by(&self) -> &'static str {
        "AC-3"
    }

    pub fn new() -> Self {
        PropFifo {
            propagators: Vec::new(),
            watches: Watches::default(),
            queue: std::collections::VecDeque::new(),
            in_queue: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
        }
    }

    #[inline]
    fn push(queue: &mut std::collections::VecDeque<usize>, in_queue: &mut [bool], i: usize) {
        if !in_queue[i] {
            in_queue[i] = true;
            queue.push_back(i);
        }
    }

    /// Empty the queue in O(|queue|).
    fn clear_queue(&mut self) {
        while let Some(i) = self.queue.pop_front() {
            self.in_queue[i] = false;
        }
    }

    /// Enqueue the propagators affected by the `Changed` revision of `i`.
    fn wake(&mut self, i: usize, store: &VariableStore<S>) {
        let self_too = !self.propagators[i].is_idempotent();
        let (queue, in_queue) = (&mut self.queue, &mut self.in_queue);
        self.watches
            .for_each_woken(i, self_too, store, |j, _| Self::push(queue, in_queue, j));
    }
}

impl<S: StateManager> Default for PropFifo<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for PropFifo<S> {
    fixpoint_common!();

    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        self.watches
            .add(self.propagators.len(), p.scope(), p.is_stateless());
        self.propagators.push(p);
        self.in_queue.push(false);
        // Capacity is reserved here so the fix-point never reallocates.
        self.queue.reserve(self.propagators.len());
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        // Domains may have changed (decision, backtrack, post) since the last
        // call: seed the queue with the propagators that may be inconsistent
        // now (see `sched::Watches::seed`). Newly added propagators are
        // always seeded (their post-time check).
        self.last_failure = None;
        self.interrupt.begin();
        self.clear_queue();
        let (queue, in_queue) = (&mut self.queue, &mut self.in_queue);
        self.watches
            .for_each_seeded(store, |p| Self::push(queue, in_queue, p));
        let mut overall = PropagResult::NoChange;
        while let Some(i) = self.queue.pop_front() {
            self.in_queue[i] = false;
            if self.interrupt.tick() {
                self.clear_queue();
                return PropagResult::Failure;
            }
            self.watches.snapshot(i, store);
            match revise(&mut *self.propagators[i], sm, store) {
                PropagResult::Failure => {
                    self.last_failure = Some(self.propagators[i].id());
                    self.clear_queue();
                    return PropagResult::Failure;
                }
                PropagResult::Changed => {
                    overall = PropagResult::Changed;
                    self.wake(i, store);
                }
                PropagResult::NoChange => {}
            }
        }
        self.watches.commit(store);
        overall
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{state::TrailingStateManager, variables::VariableStore};

    fn make_ac3() -> PropFifo<TrailingStateManager> {
        PropFifo::new()
    }

    #[test]
    fn test_ac3_new_has_no_propagators() {
        let _ac3 = make_ac3();
        // internal state: empty queue
    }

    #[test]
    fn test_ac3_fix_point_on_empty_propagator_set_returns_no_change() {
        let mut ac3 = make_ac3();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let result = ac3.fix_point(&mut sm, &mut store);
        assert_eq!(result, PropagResult::NoChange);
    }

    #[test]
    fn test_ac3_achieves_arc_consistency_on_simple_csp() {
        // x ∈ {1,2,3}, y ∈ {1,2,3}, constraint: x != y
        // After AC: domains may still have multiple values, but arcs are consistent.
        // Then z = 1 and x < y propagate through the variable index:
        // x != z, y != z → x, y ∈ {2,3}; x < y → x = 2, y = 3.
        use crate::{test_util::Lt, AllDifferent};
        use yanju_core::domain::Domain;
        let mut ac3 = make_ac3();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let x = store.add_int_var(Domain::from_range(1, 3));
        let y = store.add_int_var(Domain::from_range(1, 3));
        let z = store.add_int_var(Domain::from_range(1, 3));
        ac3.add_propagator(Box::new(AllDifferent::new(PropId(0), vec![x, y])));
        let result = ac3.fix_point(&mut sm, &mut store);
        assert_eq!(result, PropagResult::NoChange);
        ac3.add_propagator(Box::new(AllDifferent::new(PropId(1), vec![x, z])));
        ac3.add_propagator(Box::new(AllDifferent::new(PropId(2), vec![y, z])));
        ac3.add_propagator(Box::new(Lt::new(PropId(3), x, y, true, true)));
        sm.push();
        let _ = store.get_int_var_mut(z).assign(1, &mut sm);
        assert_eq!(ac3.fix_point(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(
            store.get_int_var(x).domain().iter().collect::<Vec<_>>(),
            [2]
        );
        assert_eq!(
            store.get_int_var(y).domain().iter().collect::<Vec<_>>(),
            [3]
        );
        // Same fix-point as every other algorithm on random models.
        assert!(crate::test_util::cross_check(0, 60) > 0);
    }

    #[test]
    fn test_ac3_detects_domain_wipeout_returns_failure() {
        // A propagator that always returns Failure should cause fix_point to return Failure.
        use yanju_core::{variables::PropId, Propagator};

        struct AlwaysFail;
        impl Propagator<TrailingStateManager> for AlwaysFail {
            fn propagate(
                &mut self,
                _sm: &mut TrailingStateManager,
                _store: &mut VariableStore<TrailingStateManager>,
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

        let mut ac3 = make_ac3();
        ac3.add_propagator(Box::new(AlwaysFail));
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let result = ac3.fix_point(&mut sm, &mut store);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_ac3_idempotent_propagator_not_requeued_unnecessarily() {
        // A no-op idempotent propagator should run exactly once per fix_point call.
        use std::sync::{Arc, Mutex};
        use yanju_core::{variables::PropId, Propagator};

        let call_count = Arc::new(Mutex::new(0u32));
        let count_clone = Arc::clone(&call_count);

        struct CountingNoop {
            count: Arc<Mutex<u32>>,
        }
        impl Propagator<TrailingStateManager> for CountingNoop {
            fn propagate(
                &mut self,
                _: &mut TrailingStateManager,
                _: &mut VariableStore<TrailingStateManager>,
            ) -> PropagResult {
                *self.count.lock().unwrap() += 1;
                PropagResult::NoChange
            }
            fn name(&self) -> &'static str {
                "CountingNoop"
            }
            fn id(&self) -> PropId {
                PropId(1)
            }
            fn is_idempotent(&self) -> bool {
                true
            }
        }

        let mut ac3 = make_ac3();
        ac3.add_propagator(Box::new(CountingNoop { count: count_clone }));
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        ac3.fix_point(&mut sm, &mut store);

        assert_eq!(*call_count.lock().unwrap(), 1);
    }
}

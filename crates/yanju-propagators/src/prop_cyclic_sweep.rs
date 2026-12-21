// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `PropCyclicSweep` engine: a cyclic sweep over a bitset of unsupported
//! propagators. Inspired by AC-6 (Bessière 1994); not the textbook algorithm
//! (for that, see [`crate::binary`]). See specs.md § Feature 2.

use crate::sched::{fixpoint_common, revise, PropBits, Watches};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VariableStore},
    {ConsistencyAlgorithm, InterruptPoll, Propagator},
};

/// `PropCyclicSweep`: inspired by AC-6, C. Bessière 1994; not the textbook
/// algorithm, and its complexity figures do not apply. Propagators are revised in a cyclic sweep
/// (posting order, wrapping around) over a bitset of *unsupported*
/// propagators. A propagator stays supported — skipped by the sweep — until
/// a domain in its [`Propagator::scope`] shrinks; the sweep stops when every
/// propagator is supported. Propagators with an empty scope are unsupported
/// by any change; a change that cannot be located (see `sched`) unsupports
/// everyone. One bit per propagator besides the scope index.
///
/// Adapted from AC-6 of C. Bessière, "Arc-consistency and arc-consistency
/// again", Artificial Intelligence 65(1):179–190, 1994,
/// <https://doi.org/10.1016/0004-3702(94)90041-8>: a single support per
/// propagator instead of one support per (variable, value, constraint).
pub struct PropCyclicSweep<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    watches: Watches,
    /// Propagators that must be revised (lost their support).
    unsupported: PropBits,
    /// Propagator whose revision made the last `fix_point` fail.
    last_failure: Option<PropId>,
    /// Time limit / cancellation, polled before every revision.
    interrupt: InterruptPoll,
}

impl<S: StateManager> PropCyclicSweep<S> {
    /// The textbook algorithm this engine is inspired by: `"AC-6"`.
    pub fn inspired_by(&self) -> &'static str {
        "AC-6"
    }

    pub fn new() -> Self {
        PropCyclicSweep {
            propagators: Vec::new(),
            watches: Watches::default(),
            unsupported: PropBits::default(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
        }
    }

    /// Unsupport the propagators affected by the `Changed` revision of `i`.
    fn wake(&mut self, i: usize, store: &VariableStore<S>) {
        let self_too = !self.propagators[i].is_idempotent();
        let unsupported = &mut self.unsupported;
        self.watches
            .for_each_woken(i, self_too, store, |j, _| unsupported.insert(j));
    }
}
impl<S: StateManager> Default for PropCyclicSweep<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for PropCyclicSweep<S> {
    fixpoint_common!();

    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        self.watches
            .add(self.propagators.len(), p.scope(), p.is_stateless());
        self.propagators.push(p);
        self.unsupported.grow(self.propagators.len());
    }
    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.last_failure = None;
        self.interrupt.begin();
        // Unsupport the propagators that may be inconsistent now (see
        // `sched::Watches::seed`; newly added ones always are — their
        // post-time check).
        self.unsupported.clear();
        let unsupported = &mut self.unsupported;
        self.watches
            .for_each_seeded(store, |p| unsupported.insert(p));
        let mut overall = PropagResult::NoChange;
        let mut cursor = 0usize;
        while let Some(i) = self.unsupported.next_cyclic(cursor) {
            self.unsupported.remove(i);
            if self.interrupt.tick() {
                self.unsupported.clear();
                return PropagResult::Failure;
            }
            self.watches.snapshot(i, store);
            match revise(&mut *self.propagators[i], sm, store) {
                PropagResult::Failure => {
                    self.last_failure = Some(self.propagators[i].id());
                    self.unsupported.clear();
                    return PropagResult::Failure;
                }
                PropagResult::Changed => {
                    overall = PropagResult::Changed;
                    self.wake(i, store);
                }
                PropagResult::NoChange => {}
            }
            cursor = i + 1;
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
    fn test_ac6_fix_point_on_empty_returns_no_change() {
        let mut ac6 = PropCyclicSweep::<TrailingStateManager>::new();
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        assert_eq!(ac6.fix_point(&mut sm, &mut store), PropagResult::NoChange);
    }

    #[test]
    fn test_ac6_detects_wipeout() {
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
        let mut ac6 = PropCyclicSweep::<TrailingStateManager>::new();
        ac6.add_propagator(Box::new(AlwaysFail));
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        assert_eq!(ac6.fix_point(&mut sm, &mut store), PropagResult::Failure);
    }
}

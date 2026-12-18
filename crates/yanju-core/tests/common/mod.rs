// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Test helpers shared by the integration tests of this crate.

use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{Variable, VariableStore},
    PropId, Propagator, VarId,
};

/// `a != b`, pruning once either side is fixed.
pub struct NotEq {
    pub id: PropId,
    pub vars: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for NotEq {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut out = PropagResult::NoChange;
        for (a, b) in [(0, 1), (1, 0)] {
            let va = store.get_int_var(self.vars[a]);
            if va.is_fixed() {
                let v = va.min();
                match store.get_int_var_mut(self.vars[b]).remove(v, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => out = PropagResult::Changed,
                    PropagResult::NoChange => {}
                }
            }
        }
        out
    }
    fn name(&self) -> &'static str {
        "NotEq"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
}

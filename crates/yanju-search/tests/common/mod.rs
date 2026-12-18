// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Test helpers shared by the integration tests of this crate.

use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// `a != b`: once one side is fixed, its value is removed from the other side.
pub struct NotEqual {
    pub a: VarId,
    pub b: VarId,
    pub id: PropId,
    pub scope: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for NotEqual {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut result = PropagResult::NoChange;
        for (src, dst) in [(self.a, self.b), (self.b, self.a)] {
            let src_var = store.get_int_var(src);
            if !src_var.is_fixed() {
                continue;
            }
            let val = src_var.min();
            match store.get_int_var_mut(dst).remove(val, sm) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => result = PropagResult::Changed,
                PropagResult::NoChange => {}
            }
        }
        result
    }

    fn name(&self) -> &'static str {
        "NotEqual"
    }

    fn id(&self) -> PropId {
        self.id
    }

    fn scope(&self) -> &[VarId] {
        &self.scope
    }
}

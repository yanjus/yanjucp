// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `UnitAppend`: append the only remaining next symbol of a sequence
//! pattern variable when the pattern may not end at its prefix.

use super::SequencePatternVar;
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// Unit propagation on the variable's own domain: when the prefix cannot be
/// the pattern (termination forbidden, or the prefix has no complete
/// occurrence) and the frontier holds one symbol, every pattern left
/// extends the prefix by that symbol, so it is appended (repeated to a
/// fixpoint).
///
/// The variable does not do this itself: an append inside
/// `exclude_next` would move the prefix under a constraint that is still
/// refuting the candidates of the old depth. As a separate constraint it
/// runs between the others. It removes no pattern; it saves the search the
/// failed refutation of a forced symbol, which the bounded symbol view
/// (`SequencePositions`, a fixed next position appends) and the NV
/// positional models already get from propagation. Not posted by default:
/// a model opts in with [`post_unit_append`](super::post_unit_append).
///
/// Idempotent. Stateless.
///
/// Original technique of J. O. R. Aoga (YAnJu), from the author's report
/// (PatternVar).
pub struct UnitAppend {
    id: PropId,
    scope: [VarId; 1],
}

impl UnitAppend {
    /// `var` must be a [`SequencePatternVar`] when propagating.
    pub fn new(id: PropId, var: VarId) -> Self {
        UnitAppend { id, scope: [var] }
    }
}

impl<S: StateManager> Propagator<S> for UnitAppend {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<SequencePatternVar<S>>(self.scope[0])
            .expect("UnitAppend: not a SequencePatternVar");
        let mut changed = false;
        while !v.is_terminated() && !v.may_terminate() && v.frontier().len() == 1 {
            let a = v.frontier()[0];
            try_prop!(v.append(a, sm), changed);
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("UnitAppend", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::FRONTIER
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `SequenceLength`: the length window of a sequence pattern variable (Java
//! `PatternLengthSeq`).

use super::SequencePatternVar;
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `min_len <= |P| <= max_len` for the sequence pattern variable `var`.
///
/// Filtering: fail if the prefix is longer than `max_len` or `min_len`
/// exceeds the longest sequence; while the prefix is shorter than
/// `min_len`, termination is forbidden (re-established at every call, since
/// an append resets it); at `|prefix| == max_len` the variable is
/// terminated (the outcome of refuting every candidate, in constant time).
/// Length reasoning uses the prefix length, the longest sequence and the
/// termination status, not the frontier size (a frontier symbol can be
/// appended several times).
///
/// Idempotent and stateless.
pub struct SequenceLength {
    id: PropId,
    scope: [VarId; 1],
    min_len: usize,
    max_len: usize,
}

impl SequenceLength {
    /// `var` must be a [`SequencePatternVar`] when propagating.
    pub fn new(id: PropId, var: VarId, min_len: usize, max_len: usize) -> Self {
        SequenceLength {
            id,
            scope: [var],
            min_len,
            max_len,
        }
    }
}

impl<S: StateManager> Propagator<S> for SequenceLength {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<SequencePatternVar<S>>(self.scope[0])
            .expect("SequenceLength: not a SequencePatternVar");
        let len = v.prefix().len();
        if len > self.max_len || self.min_len > self.max_len || self.min_len > v.max_len() {
            return PropagResult::Failure;
        }
        let mut changed = false;
        if len < self.min_len {
            if v.is_terminated() {
                return PropagResult::Failure;
            }
            try_prop!(v.forbid_terminate(sm), changed);
        } else if len == self.max_len && !v.is_terminated() {
            // Same outcome as refuting every candidate (the emptied frontier
            // terminates the variable, or fails), in constant time.
            try_prop!(v.terminate(sm), changed);
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("SequenceLength", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::FIX
    }
}

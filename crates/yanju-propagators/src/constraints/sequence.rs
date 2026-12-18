// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Sequence`: the members of a `SequenceVar` fill a gap-free prefix.

use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// The members of a `SequenceVar` form a gap-free sequence: positions are
/// filled as a contiguous prefix `0, 1, 2, …` (a route's visit order).
///
/// Strength: let `g` be the first position that is neither fixed nor still
/// possible (scanning `0, 1, 2, …` across both fixed and possible positions);
/// every possible position after `g` is removed, and a fixed position after
/// `g` fails. One pass reaches the fix-point (removing positions after `g`
/// cannot create an earlier gap) — idempotent. No allocation: fixed
/// positions are read through `SequenceVar::fixed_positions()`.
pub struct Sequence<S: StateManager> {
    id: PropId,
    seq_var: VarId,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Sequence<S> {
    pub fn new(id: PropId, seq_var: VarId) -> Self {
        Sequence {
            id,
            seq_var,
            _marker: std::marker::PhantomData,
        }
    }
}
impl<S: StateManager> Propagator<S> for Sequence<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let sv = store.get_seq_var(self.seq_var);
        let (fixed, possible) = (sv.fixed_positions(), sv.possible());
        // First gap: positions 0..g are all fixed or still possible. Both
        // domains live in [0, max_size) (≤ 2^24 wide), so g cannot overflow.
        let mut g = 0i64;
        while fixed.contains(g) || possible.contains(g) {
            g += 1;
        }
        if !fixed.is_empty() && fixed.max() > g {
            return PropagResult::Failure;
        }
        if possible.is_empty() || possible.max() < g {
            return PropagResult::NoChange;
        }
        let mut res = PropagResult::NoChange;
        let sv = store.get_seq_var_mut(self.seq_var);
        // Walk the possible positions >= g only (removing `p` leaves the
        // positions above it untouched).
        let mut next = sv.possible().next_value(g);
        while let Some(p) = next {
            // p ∈ [g, max) ⊆ [0, max_size), lossless.
            let r = sv.remove_possible(p as usize, sm);
            res = res.combine(r);
            next = p.checked_add(1).and_then(|q| sv.possible().next_value(q));
        }
        // Emptying `possible` only closes the sequence; never a failure here.
        if res == PropagResult::Failure {
            PropagResult::Changed
        } else {
            res
        }
    }
    fn name(&self) -> &'static str {
        "Sequence"
    }
    fn scope(&self) -> &[VarId] {
        std::slice::from_ref(&self.seq_var)
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn is_idempotent(&self) -> bool {
        true
    }
}

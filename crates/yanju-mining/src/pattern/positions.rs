// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `SequencePositions`: the bounded symbol view of a sequence pattern
//! variable (report §5.10 `q.symbolView(maxLength)`): integer variables
//! `P[0..L)` with `P[j]` the `j`-th symbol of the pattern and 0 (epsilon)
//! past its end, so that native constraints (`Regular`, `Among`, …) can be
//! posted on a pattern variable.

use super::{PatternVar, SequencePatternVar};
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// Channelling between the sequence variable `var` and `P[0..L)`
/// (`P[j] ∈ {0} ∪ symbols`, epsilon tail; the pattern has at most `L`
/// symbols).
///
/// * Prefix: `P[j] = prefix[j]` for `j < |prefix|`; terminated: the rest is 0.
/// * Next position `j = |prefix|`, both ways: `D(P[j]) ⊆ frontier ∪ {0 if
///   the pattern may end here}`; a frontier symbol missing from `D(P[j])`
///   is excluded as next symbol; `0 ∉ D(P[j])` forbids termination; a fixed
///   `P[j]` appends (or terminates). At `|prefix| = L` the pattern
///   terminates.
/// * Epsilon tail on the positions: `P[j] = 0 ⇒ P[j+1] = 0` and
///   `P[j+1] ≠ 0 ⇒ P[j] ≠ 0`.
///
/// The view is lazy: deeper positions are not filtered by the occurrence
/// kernel (the variable has no frontier for them); what native constraints
/// remove there reaches the variable when its prefix gets there. This is
/// the propagation-strength side of the prefix-array-view versus
/// direct-automaton comparison of the report (§10.7; against
/// [`PrefixAutomaton`](super::PrefixAutomaton), which reads the prefix
/// directly).
///
/// Idempotent. Stateless.
pub struct SequencePositions {
    id: PropId,
    /// `[var, P_0, …, P_{L-1}]`.
    scope: Vec<VarId>,
    buf: Vec<i64>,
    syms: Vec<u32>,
}

impl SequencePositions {
    pub fn new(id: PropId, var: VarId, positions: Vec<VarId>) -> Self {
        let mut scope = Vec::with_capacity(positions.len() + 1);
        scope.push(var);
        scope.extend(positions);
        SequencePositions {
            id,
            scope,
            buf: Vec::new(),
            syms: Vec::new(),
        }
    }

    fn positions(&self) -> &[VarId] {
        &self.scope[1..]
    }

    /// Epsilon tail on the positions alone.
    fn tail<S: StateManager>(&self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let ps = self.positions();
        let mut changed = false;
        // Last position that must be a symbol: every earlier one too.
        if let Some(k) = ps.iter().rposition(|&p| !store.get_int_var(p).contains(0)) {
            for &p in &ps[..k] {
                try_prop!(store.get_int_var_mut(p).remove(0, sm), changed);
            }
        }
        // First position that must be epsilon: every later one too.
        if let Some(f) = ps.iter().position(|&p| {
            let x = store.get_int_var(p);
            x.min() == 0 && x.max() == 0
        }) {
            for &p in &ps[f + 1..] {
                try_prop!(store.get_int_var_mut(p).assign(0, sm), changed);
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
}

impl<S: StateManager> Propagator<S> for SequencePositions {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let var = self.scope[0];
        let l = self.scope.len() - 1;
        let mut changed = false;
        loop {
            let mut round = false;
            try_prop!(self.tail(sm, store), round);
            let (v, mut ints) = store
                .struct_and_ints_mut::<SequencePatternVar<S>>(var)
                .expect("SequencePositions: not a SequencePatternVar");
            let len = v.prefix().len();
            if len > l {
                return PropagResult::Failure;
            }
            for (j, &a) in v.prefix().iter().enumerate() {
                try_prop!(ints.get_mut(self.scope[j + 1]).assign(a as i64, sm), round);
            }
            if v.is_terminated() {
                for &p in &self.scope[len + 1..] {
                    try_prop!(ints.get_mut(p).assign(0, sm), round);
                }
                changed |= round;
                if !round {
                    break;
                }
                continue;
            }
            if len == l {
                try_prop!(v.terminate(sm), round);
                changed |= round;
                continue;
            }
            // Next position: variable -> view.
            let p = self.scope[len + 1];
            self.buf.clear();
            self.buf.extend(ints.get_mut(p).domain().iter());
            let may_end = v.may_terminate();
            for &x in &self.buf {
                let keep = if x == 0 {
                    may_end
                } else {
                    x > 0 && x <= u32::MAX as i64 && v.is_candidate(x as u32)
                };
                if !keep {
                    try_prop!(ints.get_mut(p).remove(x, sm), round);
                }
            }
            // View -> variable.
            let px = ints.get_mut(p);
            let (lo, hi) = (px.min(), px.max());
            if !px.contains(0) {
                try_prop!(v.forbid_terminate(sm), round);
            }
            self.syms.clear();
            self.syms.extend(
                v.frontier()
                    .iter()
                    .copied()
                    .filter(|&a| !px.contains(a as i64)),
            );
            for &a in &self.syms {
                try_prop!(v.exclude_next(a, sm), round);
            }
            if lo == hi {
                if lo == 0 {
                    try_prop!(v.terminate(sm), round);
                } else if v.prefix().len() == len && !v.is_terminated() {
                    try_prop!(v.append(lo as u32, sm), round);
                }
            }
            changed |= round;
            if !round {
                break;
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("SequencePositions", scope: scope, idempotent: true);

    /// Not stateless: `propagate` reads the structured sequence variable,
    /// whose changes the per-variable stamps of the integer scope miss.
    fn is_stateless(&self) -> bool {
        false
    }
}

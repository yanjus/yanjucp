// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `MinAverage`: `avg_{i ∈ P} w_i >= v` on an itemset variable (a
//! convertible constraint, neither monotone nor anti-monotone).

use super::{ItemsetPatternVar, PatternVar};
use crate::util::try_prop;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::StructVar;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `Σ_{i∈P} w_i >= v · |P|` (the average weight of a non-empty itemset is
/// at least `v`; the empty itemset satisfies it; weights and `v` scaled to
/// integers). Convertible anti-monotone w.r.t. descending weight (J. Pei,
/// J. Han, L. V. S. Lakshmanan, "Pushing convertible constraints in
/// frequent itemset mining", Data Mining and Knowledge Discovery 8(3),
/// 2004): along that order every added item lowers the average.
///
/// Filtering (extension consistency in any branching order, O(|O|) per
/// call): with `d_i = w_i - v`, refute a possible item `e` when the best
/// completion through `e` — the required items, `e`, and every possible
/// item with `d > 0` — has `Σ d < 0`. Under descending-weight branching
/// no undecided item can raise the average, so the rule reduces
/// to the classical convertible test `avg(M ∪ {e}) < v`; the same bound is
/// what bounds consistency gives on the linear form `Σ_i d_i x_i >= 0` of
/// the native model. The constraint fails at a fixed itemset of average
/// below `v`. When the required items are not empty, an item `e` with
/// `d_e > 0` is required when the best completion without it is below `v`
/// (bounds consistency of the linear form, both directions).
///
/// Runs when the kernel grew or an item was removed. Idempotent: a
/// refutation removes an item below the bound, which raises no other bound.
pub struct MinAverage<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    /// `w[i] - v` (scaled): `avg >= v ⇔ Σ (w_i - v) >= 0`.
    d: Vec<i64>,
    seen: S::ReversibleUsize,
    buf: Vec<u32>,
}

impl<S: StateManager> MinAverage<S> {
    /// `weights[i]` of item `i`, threshold `v` (same scale).
    pub fn new(id: PropId, var: VarId, weights: &[i64], v: i64, sm: &mut S) -> Self {
        let d: Vec<i64> = weights.iter().map(|&w| w - v).collect();
        MinAverage {
            id,
            scope: [var],
            d,
            seen: sm.make_reversible_usize(usize::MAX),
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for MinAverage<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<ItemsetPatternVar<S>>(self.scope[0])
            .expect("MinAverage: not an ItemsetPatternVar");
        let stamp = v.kernel_len() << 32 | v.possible().len();
        if stamp == self.seen.get() {
            return PropagResult::NoChange;
        }
        let mut changed = false;
        loop {
            let base: i64 = v.required().iter().map(|&i| self.d[i as usize]).sum();
            if v.is_fixed() {
                return if v.required().is_empty() || base >= 0 {
                    if changed {
                        PropagResult::Changed
                    } else {
                        PropagResult::NoChange
                    }
                } else {
                    PropagResult::Failure
                };
            }
            // The best completion through e adds every possible item with
            // d > 0: max Σ d = base + d_e + P - max(d_e, 0), with
            // P = Σ_{j ∈ O, d_j > 0} d_j.
            let pos: i64 = v
                .possible()
                .iter()
                .map(|&j| self.d[j as usize].max(0))
                .sum();
            let nonempty = !v.required().is_empty();
            let mut grew = false;
            self.buf.clear();
            self.buf.extend_from_slice(v.possible());
            for &e in &self.buf {
                let de = self.d[e as usize];
                if base + de + pos - de.max(0) < 0 {
                    try_prop!(v.exclude(e, sm), changed);
                } else if nonempty && de > 0 && base + pos - de < 0 {
                    // Every (non-empty) completion without e is below v.
                    try_prop!(v.require(e, sm), changed);
                    grew = true;
                    break;
                }
            }
            if !grew {
                break;
            }
        }
        // The refutations may have fixed the itemset: check it.
        if v.is_fixed() && !v.required().is_empty() {
            let base: i64 = v.required().iter().map(|&i| self.d[i as usize]).sum();
            if base < 0 {
                return PropagResult::Failure;
            }
        }
        self.seen.set(v.kernel_len() << 32 | v.possible().len(), sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("MinAverage", scope: scope, idempotent: true);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

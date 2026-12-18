// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Node-level constraints of the decision-tree model (OscaR
//! `CstSplitPossible`, `CstSplitUseful`, `CstDummy`, `CstDummyEnd`) and the
//! two small built-ins the model needs that `yanju-propagators` lacks
//! (`minimum` of two variables, all-different except 0).

use crate::util::try_prop;
use std::marker::PhantomData;
use yanju_core::state::StateManager;
use yanju_core::variables::{Variable, VariableStore};
use yanju_core::{PropId, PropagResult, Propagator, VarId};

fn result(changed: bool) -> PropagResult {
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

/// `decision` of a node with counts `count_p` / `count_m` / `count_sum`
/// and a minimum leaf size `threshold` (OscaR `CstSplitPossible`):
/// * a pure node (`max(count_p) == 0` or `max(count_m) == 0`) does not
///   split (`decision = 0`);
/// * a node with `max(count_sum) < 2 * threshold` does not split;
/// * a node that splits (`min(decision) > 0`) has `count_sum >= 2 * threshold`.
///
/// Idempotent and stateless (a function of the four domains; OscaR's
/// `deactivate` is only an optimisation).
pub struct SplitPossible<S: StateManager> {
    id: PropId,
    /// `[decision, count_p, count_m, count_sum]`.
    vars: [VarId; 4],
    threshold2: i64,
    _marker: PhantomData<S>,
}

impl<S: StateManager> SplitPossible<S> {
    pub fn new(
        id: PropId,
        decision: VarId,
        count_p: VarId,
        count_m: VarId,
        count_sum: VarId,
        threshold: usize,
    ) -> Self {
        SplitPossible {
            id,
            vars: [decision, count_p, count_m, count_sum],
            threshold2: i64::try_from(threshold)
                .unwrap_or(i64::MAX)
                .saturating_mul(2),
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for SplitPossible<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [d, p, m, s] = self.vars;
        if store.get_int_var(p).max() == 0
            || store.get_int_var(m).max() == 0
            || store.get_int_var(s).max() < self.threshold2
        {
            store.get_int_var_mut(d).assign(0, sm)
        } else if store.get_int_var(d).min() > 0 {
            store.get_int_var_mut(s).update_min(self.threshold2, sm)
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("SplitPossible", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// A split must strictly improve on the node's leaf error (OscaR
/// `CstSplitUseful` with its inner `GrBis`): once `min(decision) > 0`,
/// `mini_sum < min(count_p, count_m)`, enforced on bounds:
/// `max(mini_sum) <= min(max(count_p), max(count_m)) - 1` and
/// `min(count_p), min(count_m) >= min(mini_sum) + 1`.
///
/// OscaR posts `GrBis(miniSumUB, miniSum)` with an auxiliary
/// `miniSumUB = minimum(countP, countM)` when the node splits; here the
/// relation is enforced directly (same pruning on the four variables). The
/// `errorUB` parameter only bounded that auxiliary variable and is dropped.
///
/// Idempotent (one call reaches the bounds fix-point of the relation) and
/// stateless.
pub struct SplitUseful<S: StateManager> {
    id: PropId,
    /// `[decision, mini_sum, count_p, count_m]`.
    vars: [VarId; 4],
    _marker: PhantomData<S>,
}

impl<S: StateManager> SplitUseful<S> {
    pub fn new(
        id: PropId,
        decision: VarId,
        mini_sum: VarId,
        count_p: VarId,
        count_m: VarId,
    ) -> Self {
        SplitUseful {
            id,
            vars: [decision, mini_sum, count_p, count_m],
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for SplitUseful<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [d, ms, p, m] = self.vars;
        if store.get_int_var(d).min() <= 0 {
            return PropagResult::NoChange;
        }
        let mut changed = false;
        let ub = store
            .get_int_var(p)
            .max()
            .min(store.get_int_var(m).max())
            .saturating_sub(1);
        try_prop!(store.get_int_var_mut(ms).update_max(ub, sm), changed);
        let lb = store.get_int_var(ms).min().saturating_add(1);
        try_prop!(store.get_int_var_mut(p).update_min(lb, sm), changed);
        try_prop!(store.get_int_var_mut(m).update_min(lb, sm), changed);
        result(changed)
    }
    crate::util::prop_common!("SplitUseful", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// Link between a decision node and its two decision children (OscaR
/// `CstDummy`): a node that does not split (`max(parent) == 0`) has
/// children that do not split; a node that splits (`min(parent) > 0`) has
/// two non-empty children (`sum_left != 0`, `sum_right != 0`).
///
/// Idempotent and stateless.
pub struct Dummy<S: StateManager> {
    id: PropId,
    /// `[parent, left, right, sum_left, sum_right]`.
    vars: [VarId; 5],
    _marker: PhantomData<S>,
}

impl<S: StateManager> Dummy<S> {
    pub fn new(
        id: PropId,
        parent: VarId,
        left: VarId,
        right: VarId,
        sum_left: VarId,
        sum_right: VarId,
    ) -> Self {
        Dummy {
            id,
            vars: [parent, left, right, sum_left, sum_right],
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for Dummy<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [d, l, r, sl, sr] = self.vars;
        let mut changed = false;
        if store.get_int_var(d).max() == 0 {
            try_prop!(store.get_int_var_mut(l).assign(0, sm), changed);
            try_prop!(store.get_int_var_mut(r).assign(0, sm), changed);
        } else if store.get_int_var(d).min() > 0 {
            try_prop!(store.get_int_var_mut(sr).remove(0, sm), changed);
            try_prop!(store.get_int_var_mut(sl).remove(0, sm), changed);
        }
        result(changed)
    }
    crate::util::prop_common!("Dummy", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// [`Dummy`] for a node whose children are leaves (OscaR `CstDummyEnd`): a
/// node that splits has two non-empty leaves.
///
/// Idempotent and stateless.
pub struct DummyEnd<S: StateManager> {
    id: PropId,
    /// `[parent, sum_left, sum_right]`.
    vars: [VarId; 3],
    _marker: PhantomData<S>,
}

impl<S: StateManager> DummyEnd<S> {
    pub fn new(id: PropId, parent: VarId, sum_left: VarId, sum_right: VarId) -> Self {
        DummyEnd {
            id,
            vars: [parent, sum_left, sum_right],
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for DummyEnd<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [d, sl, sr] = self.vars;
        let mut changed = false;
        if store.get_int_var(d).min() > 0 {
            try_prop!(store.get_int_var_mut(sr).remove(0, sm), changed);
            try_prop!(store.get_int_var_mut(sl).remove(0, sm), changed);
        }
        result(changed)
    }
    crate::util::prop_common!("DummyEnd", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// `z = min(x, y)` (OscaR `minimum(Array(x, y), z)`), bounds consistent,
/// iterated to its own fix-point: idempotent; stateless.
pub struct Minimum2<S: StateManager> {
    id: PropId,
    /// `[x, y, z]`.
    vars: [VarId; 3],
    _marker: PhantomData<S>,
}

impl<S: StateManager> Minimum2<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, z: VarId) -> Self {
        Minimum2 {
            id,
            vars: [x, y, z],
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for Minimum2<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [x, y, z] = self.vars;
        let mut changed = false;
        loop {
            let mut again = false;
            let (xl, xh) = (store.get_int_var(x).min(), store.get_int_var(x).max());
            let (yl, yh) = (store.get_int_var(y).min(), store.get_int_var(y).max());
            try_prop!(store.get_int_var_mut(z).update_min(xl.min(yl), sm), again);
            try_prop!(store.get_int_var_mut(z).update_max(xh.min(yh), sm), again);
            let (zl, zh) = (store.get_int_var(z).min(), store.get_int_var(z).max());
            try_prop!(store.get_int_var_mut(x).update_min(zl, sm), again);
            try_prop!(store.get_int_var_mut(y).update_min(zl, sm), again);
            // The smaller one must reach z: if one side is above max(z),
            // the other one is the minimum.
            if store.get_int_var(y).min() > zh {
                try_prop!(store.get_int_var_mut(x).update_max(zh, sm), again);
            }
            if store.get_int_var(x).min() > zh {
                try_prop!(store.get_int_var_mut(y).update_max(zh, sm), again);
            }
            if !again {
                break;
            }
            changed = true;
        }
        result(changed)
    }
    crate::util::prop_common!("Minimum2", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// The non-zero values of `vars` are pairwise distinct (OscaR's
/// `gcc(vars, 1 until nbItem, 0, 1)` on the decisions of a root-to-leaf
/// path). Forward checking: a variable fixed to `v != 0` removes `v` from
/// the others, iterated until no new variable gets fixed. Idempotent;
/// stateless.
pub struct AllDiffExcept0<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    _marker: PhantomData<S>,
}

impl<S: StateManager> AllDiffExcept0<S> {
    pub fn new(id: PropId, vars: Vec<VarId>) -> Self {
        AllDiffExcept0 {
            id,
            vars,
            _marker: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for AllDiffExcept0<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        loop {
            let mut new_fixed = false;
            for (i, &xi) in self.vars.iter().enumerate() {
                let x = store.get_int_var(xi);
                if !x.is_fixed() || x.min() == 0 {
                    continue;
                }
                let v = x.min();
                for (j, &yj) in self.vars.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let y = store.get_int_var_mut(yj);
                    match y.remove(v, sm) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => {
                            changed = true;
                            new_fixed |= y.is_fixed();
                        }
                        PropagResult::NoChange => {}
                    }
                }
            }
            if !new_fixed {
                break;
            }
        }
        result(changed)
    }
    crate::util::prop_common!("AllDiffExcept0", scope: vars, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

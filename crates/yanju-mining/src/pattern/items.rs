// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Item constraints on an itemset variable: weighted counts (cost, size of a
//! category, item requirements) and membership views (report §5.9, §6.4).

use super::ItemsetPatternVar;
use crate::util::try_prop;
use std::sync::Arc;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `total = Σ_{i ∈ X} w_i` for the itemset variable `var` and non-negative
/// weights `w` (indexed by item id; missing ids weigh 0).
///
/// With 0/1 weights `total` counts the items of a category (at least one
/// mandatory item of a category: `total >= 1`; a forbidden category:
/// `total <= 0`); with costs it is the cost of the itemset.
///
/// Filtering (bounds consistency, the strength of a linear sum over 0/1
/// item variables): with `m = Σ_M w` and `o = Σ_O w`, `m <= total <= m + o`;
/// a possible item `i` with `m + w_i > max(total)` is excluded, one with
/// `m + o − w_i < min(total)` is required; repeated until stable.
///
/// Idempotent. Not stateless.
pub struct ItemsetWeight {
    id: PropId,
    /// `[var, total]`.
    scope: [VarId; 2],
    weights: Arc<[u64]>,
    buf: Vec<u32>,
}

impl ItemsetWeight {
    /// `var` must be an [`ItemsetPatternVar`] when propagating.
    pub fn new(id: PropId, var: VarId, total: VarId, weights: Arc<[u64]>) -> Self {
        ItemsetWeight {
            id,
            scope: [var, total],
            weights,
            buf: Vec::new(),
        }
    }

    #[inline]
    fn w(&self, i: u32) -> u64 {
        self.weights.get(i as usize).copied().unwrap_or(0)
    }
}

impl<S: StateManager> Propagator<S> for ItemsetWeight {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [var, total] = self.scope;
        let mut changed = false;
        loop {
            let v = or_fail!(store.struct_var::<ItemsetPatternVar<S>>(var));
            let m: u64 = v.required().iter().map(|&i| self.w(i)).sum();
            let o: u64 = v.possible().iter().map(|&i| self.w(i)).sum();
            let x = store.get_int_var_mut(total);
            try_prop!(x.update_min(m as i64, sm), changed);
            try_prop!(x.update_max((m + o) as i64, sm), changed);
            let (lo, hi) = (x.min(), x.max());
            let v = or_fail!(store.struct_var_mut::<ItemsetPatternVar<S>>(var));
            self.buf.clear();
            self.buf.extend_from_slice(v.possible());
            let mut again = false;
            for &i in &self.buf {
                let wi = self.weights.get(i as usize).copied().unwrap_or(0);
                if wi == 0 {
                    continue;
                }
                if (m + wi) as i64 > hi {
                    try_prop!(v.exclude(i, sm), changed);
                    again = true;
                } else if ((m + o - wi) as i64) < lo {
                    try_prop!(v.require(i, sm), changed);
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("ItemsetWeight", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

/// Membership views: `b_k = 1 ⇔ items[k] ∈ X` for the itemset variable
/// `var` (one propagator for a set of views, domain consistent both ways).
/// Created on demand for the items a model refers to (lazy views), or for
/// every item (eager views, the lazy-versus-eager-views ablation).
///
/// Idempotent: one pass is a fix-point when the items and the views are
/// distinct; with a repeated item or view (detected at construction) the
/// passes are repeated until nothing changes. Not stateless.
pub struct ItemMembership {
    id: PropId,
    /// `[var, b_0, b_1, ..]`.
    scope: Vec<VarId>,
    items: Vec<u32>,
    /// Some item or view occurs twice.
    repeats: bool,
}

impl ItemMembership {
    /// `views[k]` is the 0/1 variable of `items[k]`.
    pub fn new(id: PropId, var: VarId, items: Vec<u32>, views: Vec<VarId>) -> Self {
        assert_eq!(
            items.len(),
            views.len(),
            "ItemMembership: one view per item"
        );
        let mut scope = Vec::with_capacity(views.len() + 1);
        scope.push(var);
        scope.extend(views);
        let mut it = items.clone();
        it.sort_unstable();
        let mut vs: Vec<u32> = scope[1..].iter().map(|v| v.0).collect();
        vs.sort_unstable();
        let repeats = it.windows(2).any(|w| w[0] == w[1]) || vs.windows(2).any(|w| w[0] == w[1]);
        ItemMembership {
            id,
            scope,
            items,
            repeats,
        }
    }

    /// One pass over the views.
    fn pass<S: StateManager>(&self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let var = self.scope[0];
        let mut changed = false;
        for (k, &i) in self.items.iter().enumerate() {
            let b = self.scope[k + 1];
            let (lo, hi) = {
                let x = store.get_int_var(b);
                (x.min(), x.max())
            };
            let v = or_fail!(store.struct_var_mut::<ItemsetPatternVar<S>>(var));
            if lo == hi {
                if lo == 1 {
                    try_prop!(v.require(i, sm), changed);
                } else {
                    try_prop!(v.exclude(i, sm), changed);
                }
            } else if v.is_required(i) {
                try_prop!(store.get_int_var_mut(b).assign(1, sm), changed);
            } else if v.is_excluded(i) {
                try_prop!(store.get_int_var_mut(b).assign(0, sm), changed);
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
}

impl<S: StateManager> Propagator<S> for ItemMembership {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        loop {
            match self.pass(sm, store) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed if self.repeats => changed = true,
                PropagResult::Changed => return PropagResult::Changed,
                PropagResult::NoChange => break,
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("ItemMembership", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

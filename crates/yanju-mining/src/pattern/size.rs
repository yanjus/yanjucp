// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ItemsetSize`: the number of items of an itemset variable as an integer
//! variable (Java `ItemsetCard`, the size view of `CPItemsetVar`).

use super::ItemsetPatternVar;
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `size = |X|` for the itemset variable `var`.
///
/// Filtering: `|M| <= size <= |M| + |O|`; when `min(size) == |M| + |O|`
/// every possible item is required, when `max(size) == |M|` every possible
/// item is excluded (both fix the variable and `size`).
///
/// Idempotent. Not stateless.
pub struct ItemsetSize {
    id: PropId,
    /// `[var, size]`.
    scope: [VarId; 2],
}

impl ItemsetSize {
    /// `var` must be an [`ItemsetPatternVar`] when propagating.
    pub fn new(id: PropId, var: VarId, size: VarId) -> Self {
        ItemsetSize {
            id,
            scope: [var, size],
        }
    }

    /// The size variable.
    pub fn size(&self) -> VarId {
        self.scope[1]
    }
}

impl<S: StateManager> Propagator<S> for ItemsetSize {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [var, size] = self.scope;
        let mut changed = false;
        let (m, mo) = {
            let v = store
                .struct_var::<ItemsetPatternVar<S>>(var)
                .expect("ItemsetSize: not an ItemsetPatternVar");
            let m = v.required().len();
            (m, m + v.possible().len())
        };
        let x = store.get_int_var_mut(size);
        try_prop!(x.update_min(m as i64, sm), changed);
        try_prop!(x.update_max(mo as i64, sm), changed);
        let (lo, hi) = (x.min(), x.max());
        if lo == hi && m == mo {
            return result(changed);
        }
        let v = store
            .struct_var_mut::<ItemsetPatternVar<S>>(var)
            .expect("ItemsetSize: not an ItemsetPatternVar");
        if lo == mo as i64 {
            try_prop!(v.require_all(sm), changed);
            try_prop!(store.get_int_var_mut(size).update_max(lo, sm), changed);
        } else if hi == m as i64 {
            try_prop!(v.exclude_all(sm), changed);
            try_prop!(store.get_int_var_mut(size).update_min(hi, sm), changed);
        }
        result(changed)
    }

    crate::util::prop_common!("ItemsetSize", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

#[inline]
fn result(changed: bool) -> PropagResult {
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

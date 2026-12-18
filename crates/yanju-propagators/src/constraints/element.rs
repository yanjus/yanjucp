// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Element`: `array[index] == value`.

use crate::util::{intersects, next, op, prop_common};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// `vars[index] == value`
///
/// Strength: domain consistency on `index` and `value`, and on
/// `array[index]` once `index` is fixed (the classic element filtering);
/// iterated to its own fix-point — idempotent.
pub struct Element<S: StateManager> {
    id: PropId,
    array: Vec<VarId>,
    index: VarId,
    value: VarId,
    /// `array ++ [index, value]`, reported by `scope()`.
    scope: Vec<VarId>,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Element<S> {
    pub fn new(id: PropId, array: Vec<VarId>, index: VarId, value: VarId) -> Self {
        let mut scope = array.clone();
        scope.extend([index, value]);
        Element {
            id,
            array,
            index,
            value,
            scope,
            _marker: std::marker::PhantomData,
        }
    }

    /// Array position `i` (an index value) if it is in range.
    fn slot(&self, i: i64) -> Option<VarId> {
        usize::try_from(i)
            .ok()
            .and_then(|i| self.array.get(i).copied())
    }
}

impl<S: StateManager> Propagator<S> for Element<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        let Some(last) = i64::try_from(self.array.len())
            .ok()
            .and_then(|n| n.checked_sub(1))
        else {
            return PropagResult::Failure; // empty array: no valid index
        };
        if store.get_int_var(self.value).domain().is_empty() {
            return PropagResult::Failure;
        }
        loop {
            let mut changed = false;
            let idx = store.get_int_var_mut(self.index);
            let (rmin, rmax) = (idx.update_min(0, sm), idx.update_max(last, sm));
            op!(res, changed, rmin);
            op!(res, changed, rmax);
            // index: keep i iff D(array[i]) ∩ D(value) ≠ ∅.
            let mut cur = next(store, self.index, None);
            while let Some(i) = cur {
                if let Some(ai) = self.slot(i) {
                    if !intersects(store, ai, self.value) {
                        op!(res, store.get_int_var_mut(self.index).remove(i, sm));
                        changed = true;
                    }
                }
                cur = next(store, self.index, Some(i));
            }
            // value: keep v iff some array[i], i ∈ D(index), contains v.
            let mut cur = next(store, self.value, None);
            while let Some(v) = cur {
                let mut supported = false;
                let mut ni = next(store, self.index, None);
                while let Some(i) = ni {
                    if self
                        .slot(i)
                        .is_some_and(|ai| store.get_int_var(ai).contains(v))
                    {
                        supported = true;
                        break;
                    }
                    ni = next(store, self.index, Some(i));
                }
                if !supported {
                    op!(res, store.get_int_var_mut(self.value).remove(v, sm));
                    changed = true;
                }
                cur = next(store, self.value, Some(v));
            }
            // array[i] for a fixed index: D(array[i]) ⊆ D(value).
            if store.get_int_var(self.index).is_fixed() {
                if let Some(ai) = self.slot(store.get_int_var(self.index).min()) {
                    let mut cur = next(store, ai, None);
                    while let Some(v) = cur {
                        if !store.get_int_var(self.value).contains(v) {
                            op!(res, store.get_int_var_mut(ai).remove(v, sm));
                            changed = true;
                        }
                        cur = next(store, ai, Some(v));
                    }
                }
            }
            if !changed {
                return res;
            }
        }
    }
    prop_common!("Element", idempotent: true, stateless: true);
}

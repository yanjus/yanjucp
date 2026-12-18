// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Counting constraints: `Among` and `Gcc`.

use crate::util::{next, op, prop_common};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// `count == |{ i : vars[i] ∈ values }|`.
///
/// Strength: `count` is bounded by the number of variables surely in /
/// possibly in `values`; when a bound is tight, undecided variables are
/// forced in (resp. out). Iterated to its own fix-point — idempotent.
/// `values` is sorted and deduplicated at construction.
pub struct Among<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    values: Vec<i64>,
    count: VarId,
    /// `vars ++ [count]`, reported by `scope()`.
    scope: Vec<VarId>,
    _marker: std::marker::PhantomData<S>,
}
impl<S: StateManager> Among<S> {
    pub fn new(id: PropId, vars: Vec<VarId>, values: Vec<i64>, count: VarId) -> Self {
        let mut values = values;
        values.sort_unstable();
        values.dedup();
        let mut scope = vars.clone();
        scope.push(count);
        Among {
            id,
            vars,
            values,
            count,
            scope,
            _marker: std::marker::PhantomData,
        }
    }

    fn in_set(&self, v: i64) -> bool {
        self.values.binary_search(&v).is_ok()
    }

    /// (some value in `values`, all values in `values`) for variable `x`.
    fn status(&self, store: &VariableStore<S>, x: VarId) -> (bool, bool) {
        let (mut any, mut all) = (false, true);
        for v in store.get_int_var(x).domain().iter() {
            if self.in_set(v) {
                any = true;
            } else {
                all = false;
            }
            if any && !all {
                break;
            }
        }
        (any, all)
    }
}
impl<S: StateManager> Propagator<S> for Among<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        for &x in &self.vars {
            if store.get_int_var(x).domain().is_empty() {
                return PropagResult::Failure;
            }
        }
        loop {
            let mut changed = false;
            let (mut sure, mut maybe) = (0i64, 0i64);
            for &x in &self.vars {
                let (any, all) = self.status(store, x);
                if all {
                    sure += 1;
                }
                if any {
                    maybe += 1;
                }
            }
            let c = store.get_int_var_mut(self.count);
            let (rmin, rmax) = (c.update_min(sure, sm), c.update_max(maybe, sm));
            op!(res, changed, rmin);
            op!(res, changed, rmax);
            let (cmin, cmax) = (c.min(), c.max());
            let force_in = cmin == maybe && sure < maybe;
            let force_out = cmax == sure && sure < maybe;
            if force_in || force_out {
                for &x in &self.vars {
                    let (any, all) = self.status(store, x);
                    if !any || all {
                        continue; // decided
                    }
                    if force_in {
                        let mut cur = next(store, x, None);
                        while let Some(v) = cur {
                            if !self.in_set(v) {
                                op!(res, changed, store.get_int_var_mut(x).remove(v, sm));
                            }
                            cur = next(store, x, Some(v));
                        }
                    } else {
                        for &v in &self.values {
                            op!(res, changed, store.get_int_var_mut(x).remove(v, sm));
                        }
                    }
                }
            }
            if !changed {
                return res;
            }
        }
    }
    prop_common!("Among", idempotent: true, stateless: true);
}

// ---- GCC (Global Cardinality Constraint) --------------------------------

/// For each `(v, lo)` in `lower`, at least `lo` variables take `v`; for each
/// `(v, hi)` in `upper`, at most `hi` do. Values not listed are unconstrained.
///
/// Strength: per-value counting — `fixed(v) > hi` or `possible(v) < lo`
/// fails; `fixed(v) == hi` removes `v` from the other variables;
/// `possible(v) == lo` assigns `v` to every variable that can take it; plus a
/// global `Σ lo ≤ n` check. Iterated to its own fix-point — idempotent.
/// Weaker than the flow-based domain consistency of J.-C. Régin,
/// "Generalized arc consistency for global cardinality constraint",
/// AAAI-96, pp. 209–215, 1996,
/// <https://cdn.aaai.org/AAAI/1996/AAAI96-031.pdf>.
pub struct Gcc<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    lower: Vec<(i64, usize)>, // (value, min_count)
    upper: Vec<(i64, usize)>, // (value, max_count)
    /// Σ over distinct values of their largest lower bound (`None` on
    /// overflow); computed once at construction.
    need: Option<usize>,
    _marker: std::marker::PhantomData<S>,
}
impl<S: StateManager> Gcc<S> {
    pub fn new(
        id: PropId,
        vars: Vec<VarId>,
        lower: Vec<(i64, usize)>,
        upper: Vec<(i64, usize)>,
    ) -> Self {
        // Lower bounds of distinct values need distinct variables. A value
        // listed twice counts with its largest lower bound.
        let mut need = Some(0usize);
        for (k, &(v, lo)) in lower.iter().enumerate() {
            if lower[..k].iter().any(|&(w, _)| w == v) {
                continue;
            }
            let lo = lower
                .iter()
                .filter(|&&(w, _)| w == v)
                .map(|&(_, l)| l)
                .max()
                .unwrap_or(lo);
            need = need.and_then(|s| s.checked_add(lo));
        }
        Gcc {
            id,
            vars,
            lower,
            upper,
            need,
            _marker: std::marker::PhantomData,
        }
    }

    /// (#variables fixed to `v`, #variables whose domain contains `v`).
    fn counts(&self, store: &VariableStore<S>, v: i64) -> (usize, usize) {
        let (mut fixed, mut possible) = (0, 0);
        for &x in &self.vars {
            let xv = store.get_int_var(x);
            if xv.contains(v) {
                possible += 1;
                if xv.is_fixed() {
                    fixed += 1;
                }
            }
        }
        (fixed, possible)
    }
}
impl<S: StateManager> Propagator<S> for Gcc<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        for &x in &self.vars {
            if store.get_int_var(x).domain().is_empty() {
                return PropagResult::Failure;
            }
        }
        if self.need.is_none_or(|need| need > self.vars.len()) {
            return PropagResult::Failure;
        }
        let mut res = PropagResult::NoChange;
        loop {
            let mut changed = false;
            for &(v, hi) in &self.upper {
                let (fixed, possible) = self.counts(store, v);
                if fixed > hi {
                    return PropagResult::Failure;
                }
                if fixed == hi && possible > fixed {
                    for &x in &self.vars {
                        let xv = store.get_int_var_mut(x);
                        if !xv.is_fixed() {
                            op!(res, changed, xv.remove(v, sm));
                        }
                    }
                }
            }
            for &(v, lo) in &self.lower {
                let (fixed, possible) = self.counts(store, v);
                if possible < lo {
                    return PropagResult::Failure;
                }
                if possible == lo && fixed < lo {
                    for &x in &self.vars {
                        let xv = store.get_int_var_mut(x);
                        if xv.contains(v) {
                            op!(res, changed, xv.assign(v, sm));
                        }
                    }
                }
            }
            if !changed {
                return res;
            }
        }
    }
    prop_common!("GCC", scope: vars, idempotent: true, stateless: true);
}

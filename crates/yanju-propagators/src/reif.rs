// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic reified constraints for decomposed models.
//!
//! These propagators know nothing about any application: they are the
//! textbook building blocks of declarative decompositions (e.g. the CP4IM
//! itemset models of T. Guns, S. Nijssen, L. De Raedt, "Itemset mining: a
//! constraint programming perspective", Artificial Intelligence
//! 175(12–13):1951–1983, 2011,
//! <https://doi.org/10.1016/j.artint.2011.05.002>), written so that the
//! cost per call is one scan of the scope with an early exit.
//!
//! * [`BoolSumReif`]: `b ⇔ (Σ xs ≥ k)` or `b ⇒ (Σ xs ≥ k)` over 0/1
//!   variables, with an optionally negated `b` (`¬b ⇔ …`, which encodes
//!   `b ⇔ Σ xs ≤ k − 1`).
//! * [`ImplyEq`]: `x = a ⇒ y = b`.

use crate::util::{op, prop_common};
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// How the truth of a [`BoolSumReif`] is tied to the sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reif {
    /// `t ⇔ Σ xs ≥ k` (full reification).
    Equiv,
    /// `t ⇒ Σ xs ≥ k` (half reification).
    Implies,
}

/// `t ◇ (Σ xs ≥ k)` where `t = b` (or `t = 1 − b` when `negated`), `◇` is
/// [`Reif::Equiv`] or [`Reif::Implies`], and every `x` and `b` is a 0/1
/// integer variable.
///
/// Filtering, with `lo` = number of `x` fixed to 1 and `hi` = `lo` + number
/// of unfixed `x`: `t := 1` when `lo ≥ k` (Equiv); `t := 0` when `hi < k`;
/// with `t = 1`, all unfixed `x := 1` when `hi == k`; with `t = 0` (Equiv),
/// all unfixed `x := 0` when `lo == k − 1`. This is domain consistent for
/// the single constraint when `b` and the `xs` are distinct variables. One
/// scan of `xs` per call, stopping early once `lo ≥ k`.
///
/// A constant `b` (domain `{1}`) gives the plain `Σ xs ≥ k`.
///
/// Precondition: every `x` and `b` has a domain within `{0, 1}` (the
/// constructor cannot see the domains). A violation is a programming error:
/// `debug_assert!` in dev; in release the call prunes nothing (sound, no
/// filtering) instead of reading `{0, 2}` as `{0, 1}`. That release check
/// scans every variable's bounds on every call; [`BoolSumReif::checked`]
/// does it once when the constraint is posted instead.
pub struct BoolSumReif<S: StateManager> {
    id: PropId,
    b: VarId,
    negated: bool,
    xs: Vec<VarId>,
    k: i64,
    reif: Reif,
    scope: Vec<VarId>,
    /// The 0/1 precondition was verified at posting ([`Self::checked`]).
    checked: bool,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> BoolSumReif<S> {
    pub fn new(id: PropId, b: VarId, negated: bool, xs: Vec<VarId>, k: i64, reif: Reif) -> Self {
        let mut scope = xs.clone();
        scope.push(b);
        BoolSumReif {
            id,
            b,
            negated,
            xs,
            k,
            reif,
            scope,
            checked: false,
            _marker: std::marker::PhantomData,
        }
    }

    /// Verify the 0/1 precondition once, on the domains at posting time, so
    /// that `propagate` skips the per-call check. Constraints are posted at
    /// depth 0 ([`yanju_core::Solver::add_constraint`]) and domains only
    /// shrink, so the domains at posting contain every later one. If a
    /// domain is not within `{0, 1}`, the per-call check is kept (and
    /// `debug_assert!` fires in dev).
    pub fn checked(mut self, store: &VariableStore<S>) -> Self {
        self.checked = Self::all_01(&self.scope, store);
        debug_assert!(self.checked, "BoolSumReif: not a 0/1 variable at posting");
        self
    }

    fn all_01(vars: &[VarId], store: &VariableStore<S>) -> bool {
        vars.iter().all(|&x| {
            let v = store.get_int_var(x);
            v.min() >= 0 && v.max() <= 1
        })
    }

    /// Truth value of `t` if fixed.
    fn truth(&self, store: &VariableStore<S>) -> Option<bool> {
        let x = store.get_int_var(self.b);
        if x.min() != x.max() {
            return None;
        }
        Some((x.min() == 1) != self.negated)
    }

    fn set_truth(&self, t: bool, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = i64::from(t != self.negated);
        store.get_int_var_mut(self.b).assign(v, sm)
    }

    /// Fix every unfixed `x` to `v`.
    fn fix_unfixed(&self, v: i64, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        for &x in &self.xs {
            let var = store.get_int_var_mut(x);
            if var.min() != var.max() {
                op!(res, var.assign(v, sm));
            }
        }
        res
    }
}

impl<S: StateManager> Propagator<S> for BoolSumReif<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut lo = 0i64;
        let mut unfixed = 0i64;
        if !self.checked && !Self::all_01(&self.scope, store) {
            debug_assert!(false, "BoolSumReif: not a 0/1 variable");
            return PropagResult::NoChange;
        }
        for &x in &self.xs {
            let v = store.get_int_var(x);
            debug_assert!(
                v.min() >= 0 && v.max() <= 1,
                "BoolSumReif: {x:?} is not a 0/1 variable"
            );
            if v.min() == 1 {
                lo += 1;
                if lo >= self.k {
                    break;
                }
            } else if v.max() == 1 {
                unfixed += 1;
            }
        }
        let entailed = lo >= self.k;
        let hi = lo + unfixed; // exact unless `entailed` (early exit)
        match self.truth(store) {
            None => {
                if entailed {
                    if self.reif == Reif::Equiv {
                        return self.set_truth(true, sm, store);
                    }
                    PropagResult::NoChange
                } else if hi < self.k {
                    self.set_truth(false, sm, store)
                } else {
                    PropagResult::NoChange
                }
            }
            Some(true) => {
                if entailed {
                    PropagResult::NoChange
                } else if hi < self.k {
                    PropagResult::Failure
                } else if hi == self.k {
                    self.fix_unfixed(1, sm, store)
                } else {
                    PropagResult::NoChange
                }
            }
            Some(false) => {
                if self.reif == Reif::Implies {
                    PropagResult::NoChange
                } else if entailed {
                    PropagResult::Failure
                } else if lo == self.k - 1 {
                    self.fix_unfixed(0, sm, store)
                } else {
                    PropagResult::NoChange
                }
            }
        }
    }
    fn name(&self) -> &'static str {
        "BoolSumReif"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
    fn is_idempotent(&self) -> bool {
        // Fixing `t` can enable fixing the `x` on the next call (and fixing
        // the `x` entails `t`, already fixed): let the fix-point re-run it.
        false
    }
    fn is_stateless(&self) -> bool {
        true
    }
}

/// `x = a ⇒ y = b`: when `x` is fixed to `a`, `y := b`; when `y` cannot
/// take `b`, `a` is removed from `x`. Domain consistent when `x` and `y`
/// are distinct variables (with `x == y` and `a != b`, `a` stays while `x`
/// can still take `b`, and fixing `x = a` fails).
pub struct ImplyEq<S: StateManager> {
    id: PropId,
    x: VarId,
    a: i64,
    y: VarId,
    b: i64,
    scope: [VarId; 2],
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> ImplyEq<S> {
    pub fn new(id: PropId, x: VarId, a: i64, y: VarId, b: i64) -> Self {
        ImplyEq {
            id,
            x,
            a,
            y,
            b,
            scope: [x, y],
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for ImplyEq<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let xv = store.get_int_var(self.x);
        if xv.min() == self.a && xv.max() == self.a {
            return store.get_int_var_mut(self.y).assign(self.b, sm);
        }
        if !store.get_int_var(self.y).contains(self.b) {
            return store.get_int_var_mut(self.x).remove(self.a, sm);
        }
        PropagResult::NoChange
    }
    prop_common!("ImplyEq", idempotent: true, stateless: true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};

    type S = TrailingStateManager;

    /// All solutions of `t ◇ Σ xs ≥ k` over n booleans, against the
    /// definition.
    fn check(n: usize, k: i64, negated: bool, reif: Reif) {
        let mut s = Solver::<S>::new();
        let xs: Vec<VarId> = (0..n).map(|_| s.add_bool_var()).collect();
        let b = s.add_bool_var();
        s.add_constraint(BoolSumReif::new(PropId(0), b, negated, xs.clone(), k, reif));
        let mut got = Vec::new();
        s.solve_all_with(|st| {
            let v: Vec<i64> = xs
                .iter()
                .chain([&b])
                .map(|&x| st.get_int_var(x).min())
                .collect();
            got.push(v);
            SearchControl::Continue
        });
        got.sort();
        let mut want = Vec::new();
        for mask in 0..(1u32 << (n + 1)) {
            let v: Vec<i64> = (0..=n).map(|i| i64::from(mask >> i & 1)).collect();
            let sum: i64 = v[..n].iter().sum();
            let t = (v[n] == 1) != negated;
            let c = sum >= k;
            let ok = match reif {
                Reif::Equiv => t == c,
                Reif::Implies => !t || c,
            };
            if ok {
                want.push(v);
            }
        }
        want.sort();
        assert_eq!(got, want, "n={n} k={k} neg={negated} {reif:?}");
    }

    #[test]
    fn bool_sum_reif_matches_definition() {
        for n in 0..5 {
            for k in -1..=(n as i64 + 1) {
                for negated in [false, true] {
                    for reif in [Reif::Equiv, Reif::Implies] {
                        check(n, k, negated, reif);
                    }
                }
            }
        }
    }

    #[test]
    fn imply_eq_matches_definition() {
        let mut s = Solver::<S>::new();
        let x = s.add_int_var(Domain::from_range(0, 2));
        let y = s.add_int_var(Domain::from_range(0, 2));
        s.add_constraint(ImplyEq::new(PropId(0), x, 0, y, 0));
        let mut got = Vec::new();
        s.solve_all_with(|st| {
            got.push((st.get_int_var(x).min(), st.get_int_var(y).min()));
            SearchControl::Continue
        });
        got.sort();
        let want: Vec<(i64, i64)> = (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .filter(|&(a, b)| a != 0 || b == 0)
            .collect();
        assert_eq!(got, want);
    }
}

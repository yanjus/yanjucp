// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Ordering and channelling: `xs <=lex ys` (MaxiCP's `LexLe`, OscaR's
//! `LexLeq`) and `f[i] = j ⇔ g[j] = i` (MaxiCP's `InversePerm`, OscaR's
//! `Inverse`); MaxiCP: <https://github.com/aia-uclouvain/maxicp>, OscaR:
//! <https://bitbucket.org/oscarlib/oscar>.

use crate::util::{next, op, prop_common};
use std::marker::PhantomData;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

// ---- lexicographic order ---------------------------------------------------

/// `xs <=lex ys` (lengths must be equal).
///
/// Strength: domain consistency when the variables are distinct (the
/// algorithm of A. M. Frisch, B. Hnich, Z. Kiziltan, I. Miguel, T. Walsh,
/// "Global constraints for lexicographic orderings", CP 2002, LNCS 2470,
/// pp. 93–108, <https://doi.org/10.1007/3-540-46135-3_7>, in its
/// non-incremental form): skip the prefix where `x_i = y_i` is fixed, then
/// at the first other index `a` enforce `x_a <= y_a`, strictly when the
/// suffix after `a` cannot be lexicographically `<=` even with the smallest
/// `xs` and largest `ys`. Sound with repeated variables. Iterated to its own
/// fix-point, idempotent, stateless. Different lengths fail.
pub struct LexLeq<S: StateManager> {
    id: PropId,
    xs: Vec<VarId>,
    ys: Vec<VarId>,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> LexLeq<S> {
    pub fn new(id: PropId, xs: Vec<VarId>, ys: Vec<VarId>) -> Self {
        let mut scope = xs.clone();
        scope.extend_from_slice(&ys);
        LexLeq {
            id,
            xs,
            ys,
            scope,
            _m: PhantomData,
        }
    }

    /// Can `xs[from..] <=lex ys[from..]` hold with the smallest `xs` and
    /// the largest `ys`?
    fn suffix_can_leq(&self, store: &VariableStore<S>, from: usize) -> bool {
        for k in from..self.xs.len() {
            let (a, b) = (
                store.get_int_var(self.xs[k]).min(),
                store.get_int_var(self.ys[k]).max(),
            );
            if a != b {
                return a < b;
            }
        }
        true
    }
}

impl<S: StateManager> Propagator<S> for LexLeq<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.xs.len() != self.ys.len() {
            return PropagResult::Failure;
        }
        let n = self.xs.len();
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            // First index where x_a = y_a is not already fixed.
            let mut a = 0;
            while a < n {
                let (x, y) = (store.get_int_var(self.xs[a]), store.get_int_var(self.ys[a]));
                if !(x.is_fixed() && y.is_fixed() && x.min() == y.min()) {
                    break;
                }
                a += 1;
            }
            if a == n {
                return res; // equal
            }
            let (x, y) = (self.xs[a], self.ys[a]);
            // Strict when the suffix cannot be <=.
            let strict = i64::from(!self.suffix_can_leq(store, a + 1));
            let ymax = store.get_int_var(y).max();
            match ymax.checked_sub(strict) {
                Some(m) => op!(res, ch, store.get_int_var_mut(x).update_max(m, sm)),
                None => return PropagResult::Failure,
            }
            let xmin = store.get_int_var(x).min();
            match xmin.checked_add(strict) {
                Some(m) => op!(res, ch, store.get_int_var_mut(y).update_min(m, sm)),
                None => return PropagResult::Failure,
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("LexLeq", idempotent: true, stateless: true);
}

// ---- inverse ---------------------------------------------------------------

/// `f[i] = j ⇔ g[j] = i` for all `i, j` in `0..n` (both of length `n`;
/// `f` and `g` are then inverse permutations).
///
/// Strength: domain consistency of the channelling (`j ∈ D(f[i])` iff
/// `i ∈ D(g[j])`, values outside `0..n` removed); it implies that `f` and
/// `g` are permutations once fixed, but does not reason like
/// `AllDifferent` before that. Idempotent, stateless. Different lengths
/// fail.
pub struct Inverse<S: StateManager> {
    id: PropId,
    f: Vec<VarId>,
    g: Vec<VarId>,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> Inverse<S> {
    pub fn new(id: PropId, f: Vec<VarId>, g: Vec<VarId>) -> Self {
        let mut scope = f.clone();
        scope.extend_from_slice(&g);
        Inverse {
            id,
            f,
            g,
            scope,
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for Inverse<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.f.len();
        if self.g.len() != n {
            return PropagResult::Failure;
        }
        let top = n as i64 - 1;
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            for (a, b) in [(&self.f, &self.g), (&self.g, &self.f)] {
                for (i, &x) in a.iter().enumerate() {
                    let xv = store.get_int_var_mut(x);
                    op!(res, ch, xv.update_min(0, sm));
                    op!(res, ch, xv.update_max(top, sm));
                    let mut cur = next(store, x, None);
                    while let Some(j) = cur {
                        if !store.get_int_var(b[j as usize]).contains(i as i64) {
                            op!(res, ch, store.get_int_var_mut(x).remove(j, sm));
                        }
                        cur = next(store, x, Some(j));
                    }
                }
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("Inverse", idempotent: true, stateless: true);
}

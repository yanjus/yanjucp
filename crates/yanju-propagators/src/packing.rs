// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `BinPacking`: items of fixed sizes placed in bins whose loads are
//! variables (as MaxiCP's `BinPacking`, <https://github.com/aia-uclouvain/maxicp>;
//! see also OscaR's `BinPacking` / `BinPackingFlow`,
//! <https://bitbucket.org/oscarlib/oscar>).

use crate::util::{next, op, prop_common, sat};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// Item `i` goes to bin `items[i]` (in `0..loads.len()`), and
/// `loads[b] = Σ { sizes[i] : items[i] = b }`.
///
/// Strength: the rules below, repeated until nothing changes (idempotent).
/// With `R_b` the sizes of the items fixed to `b` and `P_b` those of the
/// items that may go to `b`:
/// * load bounds: `R_b ≤ loads[b] ≤ P_b`;
/// * total load: every load lies within `S − Σ_{c≠b} loads[c]`, where `S`
///   is the sum of all sizes;
/// * elimination: an item of size `s` leaves the domain of bin `b` when
///   `R_b + s > max(loads[b])`;
/// * commitment: an item is fixed to `b` when `P_b − s < min(loads[b])`.
///
/// The same as MaxiCP (its decomposition plus its load and total rules) and
/// weaker than OscaR's flow-based version on the loads. A negative size
/// makes the constraint unsatisfiable (`Failure`). O(n · m) per round, no
/// allocation.
///
/// The rules are those of P. Shaw, "A constraint for bin packing", CP 2004,
/// LNCS 3258, pp. 648–662, <https://doi.org/10.1007/978-3-540-30201-8_47>,
/// without its knapsack reasoning and lower bounds.
pub struct BinPacking<S: StateManager> {
    id: PropId,
    items: Vec<VarId>,
    sizes: Vec<i64>,
    loads: Vec<VarId>,
    scope: Vec<VarId>,
    total: i128,
    /// Per bin: `R_b`, `P_b`.
    req: Vec<i128>,
    pos: Vec<i128>,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> BinPacking<S> {
    /// Panics if `sizes.len() != items.len()`.
    pub fn new(id: PropId, items: Vec<VarId>, sizes: Vec<i64>, loads: Vec<VarId>) -> Self {
        assert_eq!(items.len(), sizes.len(), "one size per item");
        let m = loads.len();
        BinPacking {
            id,
            scope: items.iter().chain(&loads).copied().collect(),
            total: sizes.iter().map(|&s| i128::from(s)).sum(),
            items,
            sizes,
            loads,
            req: vec![0; m],
            pos: vec![0; m],
            _marker: std::marker::PhantomData,
        }
    }

    /// One round of every rule; `changed` is set when a domain shrank.
    fn round(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        changed: &mut bool,
    ) -> PropagResult {
        let mut res = PropagResult::NoChange;
        let mut ch = false;
        let m = self.loads.len();
        self.req.fill(0);
        self.pos.fill(0);
        for (i, &x) in self.items.iter().enumerate() {
            let s = i128::from(self.sizes[i]);
            let v = store.get_int_var(x);
            if v.is_fixed() {
                let b = v.min() as usize; // in 0..m after the first round
                self.req[b] += s;
                self.pos[b] += s;
            } else {
                let mut cur = next(store, x, None);
                while let Some(b) = cur {
                    self.pos[b as usize] += s;
                    cur = next(store, x, Some(b));
                }
            }
        }
        // Load bounds.
        for b in 0..m {
            let l = store.get_int_var_mut(self.loads[b]);
            op!(res, ch, l.update_min(sat(self.req[b]), sm));
            let l = store.get_int_var_mut(self.loads[b]);
            op!(res, ch, l.update_max(sat(self.pos[b]), sm));
        }
        // Total load.
        let (mut smin, mut smax) = (0i128, 0i128);
        for &l in &self.loads {
            let v = store.get_int_var(l);
            smin += i128::from(v.min());
            smax += i128::from(v.max());
        }
        if smin > self.total || smax < self.total {
            return PropagResult::Failure;
        }
        for &l in &self.loads {
            let v = store.get_int_var(l);
            let (lo, hi) = (i128::from(v.min()), i128::from(v.max()));
            let new_lo = self.total - (smax - hi);
            let new_hi = self.total - (smin - lo);
            let v = store.get_int_var_mut(l);
            op!(res, ch, v.update_min(sat(new_lo), sm));
            let v = store.get_int_var_mut(l);
            op!(res, ch, v.update_max(sat(new_hi), sm));
        }
        // Elimination and commitment, on the bounds read now. R and P are
        // from the start of the round: still valid bounds (items only get
        // fixed), so the rules stay sound; the next round sharpens them.
        for (i, &x) in self.items.iter().enumerate() {
            if store.get_int_var(x).is_fixed() {
                continue;
            }
            let s = i128::from(self.sizes[i]);
            let mut cur = next(store, x, None);
            while let Some(b) = cur {
                let bu = b as usize;
                let l = store.get_int_var(self.loads[bu]);
                let (lo, hi) = (i128::from(l.min()), i128::from(l.max()));
                if self.req[bu] + s > hi {
                    op!(res, ch, store.get_int_var_mut(x).remove(b, sm));
                } else if self.pos[bu] - s < lo {
                    op!(res, ch, store.get_int_var_mut(x).assign(b, sm));
                    break;
                }
                cur = next(store, x, Some(b));
            }
        }
        *changed = ch;
        res
    }
}

impl<S: StateManager> Propagator<S> for BinPacking<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.sizes.iter().any(|&s| s < 0) {
            return PropagResult::Failure;
        }
        let m = self.loads.len() as i64;
        let mut res = PropagResult::NoChange;
        let mut changed = false;
        for &x in &self.items {
            let v = store.get_int_var_mut(x);
            op!(res, changed, v.update_min(0, sm));
            let v = store.get_int_var_mut(x);
            op!(res, changed, v.update_max(m - 1, sm));
        }
        let _ = changed;
        loop {
            changed = false;
            let r = self.round(sm, store, &mut changed);
            if r == PropagResult::Failure {
                return r;
            }
            res = res.combine(r);
            if !changed {
                return res;
            }
        }
    }

    prop_common!("BinPacking", idempotent: true, stateless: true);
}

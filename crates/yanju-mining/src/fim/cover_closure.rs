// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `CoverClosure`: closed itemsets with the support as an integer variable
//! (OscaR `CoverClosure`).

use super::cover::Cover;
use crate::data::TransactionDb;
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// `sup = |cover(P)|` **and** `P = {i : items[i] = 1}` is closed (no item
/// outside `P` occurs in every transaction of its cover). Port of OscaR's
/// `CoverClosure` (with `delta = 0`, the only value OscaR uses).
///
/// `items[i]` is the 0/1 variable of item id `i` (`items.len() ==
/// db.n_items()`; epsilon, `items[0]`, is ignored).
///
/// Filtering: the bounds of `sup` as in [`CoverSize`](super::CoverSize);
/// an unbound item whose addition leaves fewer than `min(sup)` transactions
/// is fixed to 0, one containing the whole cover is fixed to 1 (closure);
/// failure if an item fixed to 0 contains the cover; and an unbound item `u`
/// is fixed to 0 when some item `o` fixed to 0 satisfies
/// `cover ∩ col(u) ⊆ col(o)` (adding `u` would put `o` in the closure).
///
/// Not idempotent. Not stateless.
///
/// From the author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a
/// global constraint for frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>; the reversible cover
/// follows Compact-Table (J. Demeulenaere et al., CP 2016,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>). Ported from OscaR-ML
/// `CoverClosure` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and P. Schaus).
/// Closed itemsets: N. Pasquier, Y. Bastide, R. Taouil, L. Lakhal,
/// "Discovering frequent closed itemsets for association rules", ICDT 1999,
/// <https://doi.org/10.1007/3-540-49257-7_25>.
pub struct CoverClosure<S: StateManager> {
    id: PropId,
    cover: Cover<S>,
    sup: VarId,
    /// `items` followed by `sup`.
    scope: Vec<VarId>,
    /// Scratch: unbound items of the current call (OscaR `nonBound`).
    non_bound: Box<[u32]>,
    /// Scratch: `(position, item)` of the items to fix to 0 in the last
    /// pass (OscaR `itemToBeRemoved` / `idxToBeRemoved`).
    to_remove: Box<[(u32, u32)]>,
}

impl<S: StateManager> CoverClosure<S> {
    /// Errors if `items.len() != db.n_items()`.
    pub fn new(
        id: PropId,
        items: Vec<VarId>,
        sup: VarId,
        db: &TransactionDb,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        let mut scope = items.clone();
        scope.push(sup);
        let n = items.len();
        Ok(CoverClosure {
            id,
            cover: Cover::new(items, db, sm)?,
            sup,
            scope,
            non_bound: vec![0; n].into_boxed_slice(),
            to_remove: vec![(0, 0); n].into_boxed_slice(),
        })
    }

    /// The support variable.
    pub fn sup(&self) -> VarId {
        self.sup
    }
}

impl<S: StateManager> Propagator<S> for CoverClosure<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let c = &mut self.cover;
        let mut changed = false;
        let mut nu = c.n_unbound();
        let mut n_non_bound = 0;
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            let (lo, hi) = c.bounds(store, idx);
            if lo == 1 {
                c.coverage.intersect_with(&c.columns[idx as usize], sm);
                nu = c.remove_at(i, nu);
            } else if lo < hi {
                self.non_bound[n_non_bound] = idx;
                n_non_bound += 1;
            }
        }
        let sup_ub = c.coverage.count();
        try_prop!(
            store
                .get_int_var_mut(self.sup)
                .update_max(sup_ub as i64, sm),
            changed
        );
        let sup_lb = c
            .coverage
            .intersect_count_all(&c.columns, &self.non_bound[..n_non_bound]);
        try_prop!(
            store
                .get_int_var_mut(self.sup)
                .update_min(sup_lb as i64, sm),
            changed
        );
        // min(sup) <= max(sup) <= sup_ub here (the domain is not empty).
        let sup_min = c.clamp_sup(store.get_int_var(self.sup).min());
        let card = sup_ub;

        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            // Exact when >= sup_min; otherwise < sup_min <= card.
            let card_idx = c
                .coverage
                .intersect_count_bounded(&c.columns[idx as usize], sup_min);
            let (lo, hi) = c.bounds(store, idx);
            if hi == 0 {
                if card_idx == card {
                    return PropagResult::Failure;
                } else if card_idx < sup_min {
                    nu = c.remove_at(i, nu);
                }
            } else if lo < hi {
                if card_idx < sup_min {
                    nu = c.remove_at(i, nu);
                    try_prop!(c.fix(sm, store, idx, 0), changed);
                } else if card_idx == card {
                    nu = c.remove_at(i, nu);
                    try_prop!(c.fix(sm, store, idx, 1), changed);
                }
            }
        }

        // An unbound item u whose addition would put a 0-item in the closure.
        let mut n_remove = 0;
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let u = c.list[i];
            let (lo, hi) = c.bounds(store, u);
            if lo == hi {
                continue;
            }
            let col_u = &c.columns[u as usize];
            let mut j = nu;
            while j > 0 {
                j -= 1;
                let o = c.list[j];
                if c.bounds(store, o).1 == 0
                    && c.coverage
                        .intersection_is_subset_of(col_u, &c.columns[o as usize])
                {
                    // Positions fit in u32: there are at most n_items items.
                    self.to_remove[n_remove] = (i as u32, u);
                    n_remove += 1;
                    break;
                }
            }
        }
        // Positions were recorded in decreasing order: removing them in that
        // order never moves a position still to be removed.
        for k in 0..n_remove {
            let (pos, u) = self.to_remove[k];
            try_prop!(c.fix(sm, store, u, 0), changed);
            nu = c.remove_at(pos as usize, nu);
        }
        c.n_u.set(nu, sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("CoverClosure", scope: scope, idempotent: false);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `CoverSize`: the support of an itemset as an integer variable (OscaR
//! `CoverSize`).

use super::cover::Cover;
use crate::data::TransactionDb;
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// `sup = |cover({i : items[i] = 1})|`: `sup` is the number of transactions
/// of `db` containing every selected item. Port of OscaR's `CoverSize`;
/// frequency is expressed on `sup` (its domain, or any other constraint on
/// it), and the same item variables can be shared by several `CoverSize`
/// over different databases (e.g. the positive and negative parts of a
/// labelled database for discriminative mining with [`Zdc`](super::Zdc)).
///
/// `items[i]` is the 0/1 variable of item id `i` (`items.len() ==
/// db.n_items()`; epsilon, `items[0]`, is ignored).
///
/// Filtering:
/// * an unbound item whose addition leaves fewer than `min(sup)`
///   transactions is fixed to 0;
/// * `max(sup) <= |cover|`, `min(sup) >=` the cover with every unbound item
///   added;
/// * when `|cover| == min(sup)`, every unbound item not containing the whole
///   cover is fixed to 0.
///
/// Not idempotent (fixing items to 0 can raise the lower bound of `sup`).
/// Not stateless.
///
/// From the author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a
/// global constraint for frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>; the reversible cover
/// follows Compact-Table (J. Demeulenaere et al., CP 2016,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>). Ported from OscaR-ML
/// `CoverSize` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and P. Schaus).
pub struct CoverSize<S: StateManager> {
    id: PropId,
    cover: Cover<S>,
    sup: VarId,
    /// `items` followed by `sup`.
    scope: Vec<VarId>,
}

impl<S: StateManager> CoverSize<S> {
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
        Ok(CoverSize {
            id,
            cover: Cover::new(items, db, sm)?,
            sup,
            scope,
        })
    }

    /// The support variable.
    pub fn sup(&self) -> VarId {
        self.sup
    }
}

impl<S: StateManager> Propagator<S> for CoverSize<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let c = &mut self.cover;
        let mut changed = false;
        let mut nu = c.n_unbound();
        // Update the cover with the newly bound items.
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            let (lo, hi) = c.bounds(store, idx);
            if lo == hi {
                nu = c.remove_at(i, nu);
                if lo == 1 {
                    c.coverage.intersect_with(&c.columns[idx as usize], sm);
                }
            }
        }
        // Items whose addition makes the cover too small.
        let sup_min = c.clamp_sup(store.get_int_var(self.sup).min());
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            let col = &c.columns[idx as usize];
            if c.coverage.intersect_count_bounded(col, sup_min) < sup_min {
                nu = c.remove_at(i, nu);
                try_prop!(c.fix(sm, store, idx, 0), changed);
            }
        }
        // Bounds of the support.
        let sup_ub = c.coverage.count();
        try_prop!(
            store
                .get_int_var_mut(self.sup)
                .update_max(sup_ub as i64, sm),
            changed
        );
        let sup_lb = c.coverage.intersect_count_all(&c.columns, &c.list[..nu]);
        try_prop!(
            store
                .get_int_var_mut(self.sup)
                .update_min(sup_lb as i64, sm),
            changed
        );
        // At |cover| == min(sup) any item reducing the cover is excluded.
        if sup_ub as i64 == store.get_int_var(self.sup).min() {
            let mut i = nu;
            while i > 0 {
                i -= 1;
                let idx = c.list[i];
                if !c.coverage.is_subset_of(&c.columns[idx as usize]) {
                    nu = c.remove_at(i, nu);
                    try_prop!(c.fix(sm, store, idx, 0), changed);
                }
            }
        }
        c.n_u.set(nu, sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("CoverSize", scope: scope, idempotent: false);
}

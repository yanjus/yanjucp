// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `Fim`: frequent itemsets (OscaR `FIM`).

use super::cover::Cover;
use crate::data::TransactionDb;
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// The itemset `{i : items[i] = 1}` is frequent: its cover (the
/// transactions of `db` containing all of its items) has at least `minsup`
/// transactions. Port of OscaR's `FIM` (CoverSize with a constant
/// threshold).
///
/// `items[i]` is the 0/1 variable of item id `i` (`items.len() ==
/// db.n_items()`, `items[0]` is epsilon's variable).
///
/// Filtering (CoverSize rules): the cover is intersected with the
/// column of every item fixed to 1; the constraint fails if it has fewer
/// than `minsup` transactions; every unbound item whose addition would make
/// the cover infrequent is fixed to 0; items whose column contains the cover
/// (the closure) are no longer examined in the subtree. Pruning only runs
/// when the cover shrank (and on the first call): fixing items to 0 can never
/// make a frequent itemset infrequent.
///
/// Idempotent (a second call at the same fix-point finds no new item fixed
/// to 1 and the same cover). Not stateless (reversible cover).
///
/// From the author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a
/// global constraint for frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>; the reversible cover
/// follows Compact-Table (J. Demeulenaere et al., CP 2016,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>). Ported from OscaR-ML
/// `FIM` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and P. Schaus).
pub struct Fim<S: StateManager> {
    id: PropId,
    minsup: usize,
    cover: Cover<S>,
    /// `false` until the first (unconditional) pruning; reversible so that a
    /// first call inside a search node is redone after backtracking.
    initialized: S::ReversibleBool,
}

impl<S: StateManager> Fim<S> {
    /// Errors if `items.len() != db.n_items()`.
    pub fn new(
        id: PropId,
        items: Vec<VarId>,
        minsup: usize,
        db: &TransactionDb,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        Ok(Fim {
            id,
            minsup,
            cover: Cover::new(items, db, sm)?,
            initialized: sm.make_reversible_bool(false),
        })
    }

    /// The minimum support.
    pub fn minsup(&self) -> usize {
        self.minsup
    }
}

impl<S: StateManager> Propagator<S> for Fim<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let c = &mut self.cover;
        let mut changed = false;
        let mut cover_changed = false;
        let mut nu = c.n_unbound();
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            let (lo, hi) = c.bounds(store, idx);
            if lo == hi {
                nu = c.remove_at(i, nu);
                if lo == 1 {
                    cover_changed |= c.coverage.intersect_with(&c.columns[idx as usize], sm);
                }
            }
        }
        if cover_changed || !self.initialized.get() {
            self.initialized.set(true, sm);
            let card = c.coverage.count();
            if card < self.minsup {
                return PropagResult::Failure;
            }
            let mut i = nu;
            while i > 0 {
                i -= 1;
                let idx = c.list[i];
                let col = &c.columns[idx as usize];
                if card == self.minsup {
                    // OscaR pruneIfSupEqFreq: any item not containing the
                    // whole cover would drop below minsup.
                    let in_closure = c.coverage.is_subset_of(col);
                    nu = c.remove_at(i, nu);
                    if !in_closure {
                        try_prop!(c.fix(sm, store, idx, 0), changed);
                    }
                } else {
                    let card_idx = c.coverage.intersect_count_bounded(col, self.minsup);
                    if card_idx < self.minsup {
                        nu = c.remove_at(i, nu);
                        try_prop!(c.fix(sm, store, idx, 0), changed);
                    } else if card_idx == card {
                        nu = c.remove_at(i, nu);
                    }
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
    crate::util::prop_common!("Fim", scope: cover.items, idempotent: true);
}

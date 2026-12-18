// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `Closure`: closedness alone on native 0/1 item variables (mirrors the Java
//! `ClosedNv` of the `patternvar` branch of MaxiCP,
//! <https://github.com/aia-uclouvain/maxicp>).

use super::cover::Cover;
use crate::data::TransactionDb;
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// The itemset `{i : items[i] = 1}` is closed in `db`: no item outside it
/// occurs in every transaction of its cover. No frequency reasoning: pair it
/// with [`CoverSize`](super::CoverSize) or [`Fim`](super::Fim).
///
/// This is the "duplicated kernel" baseline of the pattern-variable study:
/// it keeps a private copy of the cover, while
/// [`ClosedFim`](super::ClosedFim) fuses frequency and closure in one
/// propagator and [`ClosedItemset`](crate::pattern::ClosedItemset) reads the
/// cover of an itemset variable.
///
/// Filtering: an unbound item whose column contains the cover is fixed to
/// 1; the constraint fails if an item fixed to 0 has a column containing the
/// cover.
///
/// Idempotent (the items it fixes leave the cover unchanged). Not stateless.
pub struct Closure<S: StateManager> {
    id: PropId,
    cover: Cover<S>,
}

impl<S: StateManager> Closure<S> {
    /// Errors if `items.len() != db.n_items()` or an item variable repeats.
    pub fn new(
        id: PropId,
        items: Vec<VarId>,
        db: &TransactionDb,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        Ok(Closure {
            id,
            cover: Cover::new(items, db, sm)?,
        })
    }
}

impl<S: StateManager> Propagator<S> for Closure<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let c = &mut self.cover;
        let mut changed = false;
        // The list holds the items not yet fixed to 1.
        let mut nu = c.n_unbound();
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            if c.bounds(store, idx).0 == 1 {
                c.coverage.intersect_with(&c.columns[idx as usize], sm);
                nu = c.remove_at(i, nu);
            }
        }
        c.n_u.set(nu, sm);
        for i in 0..nu {
            let idx = c.list[i];
            if c.coverage.is_subset_of(&c.columns[idx as usize]) {
                if c.bounds(store, idx).1 == 0 {
                    return PropagResult::Failure;
                }
                // The cover is unchanged: the next call drops it from the list.
                try_prop!(c.fix(sm, store, idx, 1), changed);
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("Closure", scope: cover.items, idempotent: true);
}

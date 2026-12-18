// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! State shared by the cover-based itemset globals: the reversible cover of
//! the current itemset, the static cover (column) of every item, and the
//! reversible list of "unbound, not in the closure" items.

use crate::data::TransactionDb;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropagResult, VarId};
use yanju_propagators::bitset::{BitSet, ReversibleSparseBitSet};

/// Check that `items` has one variable per item id of `db`.
pub(crate) fn check_items(items: &[VarId], db: &TransactionDb) -> Result<(), MiningError> {
    if items.len() != db.n_items() {
        return Err(MiningError::InvalidParameter(format!(
            "{} item variables for a database with n_items = {} (one variable per item id, \
             index 0 = epsilon)",
            items.len(),
            db.n_items()
        )));
    }
    // A variable shared by two items breaks the cover reasoning (closure and
    // idempotency assume one item per variable): reject it.
    let mut sorted = items.to_vec();
    sorted.sort_unstable_by_key(|v| v.0);
    if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
        return Err(MiningError::InvalidParameter(format!(
            "item variable {:?} is used for more than one item",
            w[0]
        )));
    }
    Ok(())
}

/// The cover machinery of OscaR's FIM-family constraints.
///
/// * `coverage`: transactions containing every item fixed to 1 so far.
/// * `columns[i]`: transactions containing item `i` (indexed by item id).
/// * `list[..n_u]`: the items (ids `>= 1`; epsilon is ignored) still to look at (OscaR
///   `unboundNotInClosureIndices` / `revUnboundNotInClosure`). Removing an
///   item swaps it past the prefix; the permutation is not trailed, only
///   `n_u` is (the restored prefix holds the same items as a set).
pub(crate) struct Cover<S: StateManager> {
    pub(crate) items: Vec<VarId>,
    pub(crate) coverage: ReversibleSparseBitSet<S>,
    pub(crate) columns: Vec<BitSet>,
    pub(crate) list: Box<[u32]>,
    pub(crate) n_u: S::ReversibleUsize,
}

impl<S: StateManager> Cover<S> {
    pub(crate) fn new(
        items: Vec<VarId>,
        db: &TransactionDb,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        check_items(&items, db)?;
        let n_trans = db.n_trans();
        let columns: Vec<BitSet> = db
            .vertical_bitsets()
            .into_iter()
            .map(|w| BitSet::from_words(n_trans, w))
            .collect();
        let n = items.len();
        // Item 0 (epsilon) is never part of an itemset: it is not examined.
        // `n == db.n_items() <= MAX_ITEM_ID + 1`, which fits in a `u32`.
        let list: Box<[u32]> = (1..n as u32).collect();
        Ok(Cover {
            items,
            coverage: ReversibleSparseBitSet::full(n_trans, sm),
            columns,
            n_u: sm.make_reversible_usize(list.len()),
            list,
        })
    }

    /// Remove the item at position `i` of the prefix of length `nu`;
    /// returns the new prefix length (OscaR `removeItem`).
    #[inline]
    pub(crate) fn remove_at(&mut self, i: usize, nu: usize) -> usize {
        let last = nu - 1;
        self.list.swap(i, last);
        last
    }

    /// `(min, max)` of the variable of item `idx`.
    #[inline]
    pub(crate) fn bounds(&self, store: &VariableStore<S>, idx: u32) -> (i64, i64) {
        let x = store.get_int_var(self.items[idx as usize]);
        (x.min(), x.max())
    }

    /// Fix the variable of item `idx` to `v`.
    #[inline]
    pub(crate) fn fix(
        &self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        idx: u32,
        v: i64,
    ) -> PropagResult {
        store
            .get_int_var_mut(self.items[idx as usize])
            .assign(v, sm)
    }

    /// Clamp a support-variable bound to `0..=n_trans + 1` and convert it.
    #[inline]
    pub(crate) fn clamp_sup(&self, v: i64) -> usize {
        let hi = self.coverage.universe() as i64 + 1;
        v.clamp(0, hi) as usize
    }

    /// Current prefix length.
    #[inline]
    pub(crate) fn n_unbound(&self) -> usize {
        self.n_u.get()
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `CoverSizeSR`: the number of transactions reaching a decision-tree node
//! (OscaR `classificationtree.Constraints.CoverSizeSR`).

use crate::data::LabeledBinaryDb;
use crate::util::try_prop;
use crate::MiningError;
use std::sync::Arc;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::{Variable, VariableStore};
use yanju_core::{PropId, PropagResult, Propagator, VarId};
use yanju_propagators::bitset::{BitSet, ReversibleSparseBitSet};

/// Per-item covers of the transactions of class `label` of `db`, in the
/// form [`CoverSizeSR`] expects: entry `i` is the set of class-`label`
/// transactions containing item `i` (bit `k` = the k-th transaction of
/// that class); entry 0 (epsilon, "no split") is always empty.
pub fn class_columns(db: &LabeledBinaryDb, label: u8) -> Arc<[BitSet]> {
    let n = db.labels().iter().filter(|&&l| l == label).count();
    db.class_cover_bitsets(label)
        .into_iter()
        .enumerate()
        .map(|(i, w)| {
            if i == 0 {
                BitSet::new(n)
            } else {
                BitSet::from_words(n, w)
            }
        })
        .collect()
}

/// `sup = |{t : t contains every item of take, and no item of reject}|`
/// where `take` / `reject` are decision variables whose value is an item id
/// in `0..columns.len()`. Port of OscaR's `CoverSizeSR` (`I` = `take`, the
/// decisions whose "feature present" branch leads to the node; `I2` =
/// `reject`, the "feature absent" branches).
///
/// Value 0 is epsilon, OscaR's "no split" decision, whose column is empty:
/// taking 0 empties the cover, rejecting 0 keeps it (so the left child of a
/// node that does not split is empty and its right child gets everything).
///
/// Filtering (as OscaR):
/// * the cover of the fixed decisions bounds `sup` from above, and fixes it
///   once every decision is fixed;
/// * an item whose addition leaves fewer than `min(sup)` transactions is
///   removed from the unfixed `take` variables; an item whose rejection
///   leaves fewer than `min(sup)` is removed from the unfixed `reject`
///   variables;
/// * when some decision got fixed in this call, `min(sup) >=` the cover
///   with every value of every unfixed decision applied (skipped when a
///   value is both in a `take` and a `reject` domain: the bound would be 0);
/// * when `|cover| == min(sup)`, every item not containing the whole cover
///   is removed from the unfixed `take` variables and every item meeting
///   the cover from the unfixed `reject` variables.
///
/// Every decision domain is also restricted to `0..columns.len()`.
///
/// Not idempotent (its own removals can fix decisions); not stateless (the
/// cover and the item lists are reversible state).
///
/// From Verhaeghe, Nijssen, Pesant, Quimper, Schaus, "Learning optimal
/// decision trees using constraint programming", Constraints 2020,
/// <https://doi.org/10.1007/s10601-020-09312-3>, extending the CoverSize
/// constraint of the author's paper (P. Schaus, J. O. R. Aoga, T. Guns, CP
/// 2017, <https://doi.org/10.1007/978-3-319-66158-2_34>) with rejected items.
pub struct CoverSizeSR<S: StateManager> {
    id: PropId,
    take: Box<[VarId]>,
    reject: Box<[VarId]>,
    sup: VarId,
    /// `take`, `reject`, then `sup`.
    scope: Vec<VarId>,
    coverage: ReversibleSparseBitSet<S>,
    columns: Arc<[BitSet]>,
    /// Indices into `take`; `take_list[..n_take]` are the unfixed ones.
    take_list: Box<[u32]>,
    n_take: S::ReversibleUsize,
    reject_list: Box<[u32]>,
    n_reject: S::ReversibleUsize,
    /// Items still worth examining (`unused[..n_unused]`; OscaR `unusedItem`).
    unused: Box<[u32]>,
    n_unused: S::ReversibleUsize,
    /// Scratch for the lower bound: +1 in a `take` domain, -1 in a `reject` one.
    mark: Box<[i8]>,
}

impl<S: StateManager> CoverSizeSR<S> {
    /// `columns[i]`: transactions containing item `i` (all over the same
    /// universe; see [`class_columns`]). Errors if `columns` is empty, the
    /// universes differ, or `columns[0]` (epsilon) is not empty.
    pub fn new(
        id: PropId,
        take: Vec<VarId>,
        reject: Vec<VarId>,
        sup: VarId,
        columns: Arc<[BitSet]>,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        let Some(first) = columns.first() else {
            return Err(MiningError::InvalidParameter(
                "CoverSizeSR needs at least the epsilon column".into(),
            ));
        };
        let n_trans = first.universe();
        if columns.iter().any(|c| c.universe() != n_trans) {
            return Err(MiningError::InvalidParameter(
                "CoverSizeSR columns over different universes".into(),
            ));
        }
        if !first.is_empty() {
            return Err(MiningError::InvalidParameter(
                "CoverSizeSR column 0 (epsilon) must be empty".into(),
            ));
        }
        if columns.len() > u32::MAX as usize || take.len() > u32::MAX as usize {
            return Err(MiningError::InvalidParameter(
                "CoverSizeSR too large".into(),
            ));
        }
        let mut scope = take.clone();
        scope.extend_from_slice(&reject);
        scope.push(sup);
        let take_list: Box<[u32]> = (0..take.len() as u32).collect();
        let reject_list: Box<[u32]> = (0..reject.len() as u32).collect();
        let unused: Box<[u32]> = (0..columns.len() as u32).collect();
        Ok(CoverSizeSR {
            id,
            n_take: sm.make_reversible_usize(take.len()),
            n_reject: sm.make_reversible_usize(reject.len()),
            n_unused: sm.make_reversible_usize(unused.len()),
            mark: vec![0; columns.len()].into_boxed_slice(),
            take: take.into_boxed_slice(),
            reject: reject.into_boxed_slice(),
            sup,
            scope,
            coverage: ReversibleSparseBitSet::full(n_trans, sm),
            columns,
            take_list,
            reject_list,
            unused,
        })
    }

    /// The count variable.
    pub fn sup(&self) -> VarId {
        self.sup
    }

    /// Remove `item` from the first `n` variables of `list` (indices into `vars`).
    fn remove_from(
        vars: &[VarId],
        list: &[u32],
        n: usize,
        item: i64,
        sm: &mut S,
        store: &mut VariableStore<S>,
    ) -> PropagResult {
        let mut changed = false;
        for &k in &list[..n] {
            try_prop!(
                store.get_int_var_mut(vars[k as usize]).remove(item, sm),
                changed
            );
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    /// Lower bound of the cover over every completion of the unfixed
    /// decisions (`None` when it is trivially 0).
    fn lower_bound(&mut self, store: &VariableStore<S>, nt: usize, nr: usize) -> Option<usize> {
        self.mark.fill(0);
        for &k in &self.take_list[..nt] {
            for v in store.get_int_var(self.take[k as usize]).domain().iter() {
                self.mark[v as usize] = 1;
            }
        }
        for &k in &self.reject_list[..nr] {
            for v in store.get_int_var(self.reject[k as usize]).domain().iter() {
                let m = &mut self.mark[v as usize];
                if *m > 0 {
                    return None;
                }
                *m = -1;
            }
        }
        self.coverage.reset_sparse_collect();
        for item in (0..self.columns.len()).rev() {
            let left = match self.mark[item] {
                1 => self.coverage.sparse_intersect_collect(&self.columns[item]),
                -1 => self.coverage.sparse_remove_collect(&self.columns[item]),
                _ => continue,
            };
            if left == 0 {
                return None;
            }
        }
        Some(self.coverage.count_collected())
    }
}

impl<S: StateManager> Propagator<S> for CoverSizeSR<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        let top = self.columns.len() as i64 - 1;
        for &x in self.take.iter().chain(self.reject.iter()) {
            let v = store.get_int_var_mut(x);
            try_prop!(v.update_min(0, sm), changed);
            try_prop!(v.update_max(top, sm), changed);
        }
        let mut nt = self.n_take.get();
        let mut nr = self.n_reject.get();
        let before = nt + nr;
        // Apply the newly fixed decisions to the cover.
        let mut i = nr;
        while i > 0 {
            i -= 1;
            let x = store.get_int_var(self.reject[self.reject_list[i] as usize]);
            if x.is_fixed() {
                let item = x.min() as usize;
                nr -= 1;
                self.reject_list.swap(i, nr);
                self.coverage.remove_all(&self.columns[item], sm);
            }
        }
        let mut i = nt;
        while i > 0 {
            i -= 1;
            let x = store.get_int_var(self.take[self.take_list[i] as usize]);
            if x.is_fixed() {
                let item = x.min() as usize;
                nt -= 1;
                self.take_list.swap(i, nt);
                self.coverage.intersect_with(&self.columns[item], sm);
            }
        }
        let newly_fixed = before != nt + nr;
        let sup_ub = self.coverage.count() as i64;
        try_prop!(
            store.get_int_var_mut(self.sup).update_max(sup_ub, sm),
            changed
        );
        if nt == 0 && nr == 0 {
            try_prop!(
                store.get_int_var_mut(self.sup).update_min(sup_ub, sm),
                changed
            );
        } else {
            let sup_min = store.get_int_var(self.sup).min();
            let slack = sup_ub - sup_min;
            let mut nu = self.n_unused.get();
            let mut i = nu;
            while i > 0 {
                i -= 1;
                let item = self.unused[i];
                let count = self.coverage.intersect_count(&self.columns[item as usize]) as i64;
                let item_v = item as i64;
                if count < sup_min {
                    try_prop!(
                        Self::remove_from(&self.take, &self.take_list, nt, item_v, sm, store),
                        changed
                    );
                }
                if slack < count {
                    try_prop!(
                        Self::remove_from(&self.reject, &self.reject_list, nr, item_v, sm, store),
                        changed
                    );
                    if count < sup_min {
                        // Neither branch can ever use it again below this node.
                        nu -= 1;
                        self.unused.swap(i, nu);
                    }
                }
            }
            self.n_unused.set(nu, sm);
            if newly_fixed {
                if let Some(lb) = self.lower_bound(store, nt, nr) {
                    try_prop!(
                        store.get_int_var_mut(self.sup).update_min(lb as i64, sm),
                        changed
                    );
                }
            }
            if sup_ub == store.get_int_var(self.sup).min() {
                for &item in &self.unused[..nu] {
                    let col = &self.columns[item as usize];
                    let not_superset = !self.coverage.is_subset_of(col);
                    let meets = self.coverage.intersects(col);
                    if not_superset {
                        try_prop!(
                            Self::remove_from(
                                &self.take,
                                &self.take_list,
                                nt,
                                item as i64,
                                sm,
                                store
                            ),
                            changed
                        );
                    }
                    if meets {
                        try_prop!(
                            Self::remove_from(
                                &self.reject,
                                &self.reject_list,
                                nr,
                                item as i64,
                                sm,
                                store
                            ),
                            changed
                        );
                    }
                }
            }
        }
        self.n_take.set(nt, sm);
        self.n_reject.set(nr, sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("CoverSizeSR", scope: scope, idempotent: false);
}

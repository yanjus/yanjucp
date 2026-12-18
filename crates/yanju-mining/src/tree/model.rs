// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The decision-tree CP model (OscaR `DTree` / `DNode` / `DEndNode` /
//! `DLeaf`) and its value-ordering heuristics.

use super::cover_size_sr::{class_columns, CoverSizeSR};
use super::split::{AllDiffExcept0, Dummy, DummyEnd, Minimum2, SplitPossible, SplitUseful};
use crate::data::LabeledBinaryDb;
use crate::MiningError;
use std::sync::Arc;
use yanju_core::state::StateManager;
use yanju_core::{Domain, PropagResult, Solver, VarId};
use yanju_propagators::bitset::BitSet;
use yanju_propagators::constraints::{AllDifferent, WeightedSum};

/// Deepest model [`DTree::new`] builds (`2^(depth+1) - 1` nodes of 4
/// variables each).
pub const MAX_DEPTH: usize = 16;

/// Static order in which every decision node tries the features (after
/// value 0, "no split").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ValueOrdering {
    /// Item ids ascending (OscaR heuristic 0, `computeValueOrderingLexico`).
    Lexico,
    /// Information gain of the split at the root, descending, ties by item
    /// id (OscaR heuristic 1, `computeValueOrderingEntropy`; the one used
    /// by OscaR's `solveDecisionTree` app).
    #[default]
    Entropy,
    /// Error of the depth-1 tree splitting the root on the feature
    /// (`min(take+, take-) + min(drop+, drop-)`) ascending, then the
    /// imbalance `|take - drop|` ascending, then item id (OscaR heuristic 2,
    /// `computeValueOrdering`).
    MinError,
}

/// The CP model of a binary decision tree of a given depth, with OscaR's
/// breadth-first node numbering: node `k` has children `2k + 1` (the
/// "feature present" branch, OscaR's left child) and `2k + 2` ("feature
/// absent", right child); decision nodes are `0..n_decisions()`, leaves
/// the rest.
///
/// Variables (as in OscaR):
/// * per node: `count_p` / `count_m` (rows of class 1 / 0 reaching it),
///   `count_sum`, and `mini_sum` (the error of its subtree);
/// * per decision node: `decision` in `0..n_items`, the item id it splits
///   on, `0` meaning "no split" (everything goes to the absent branch and
///   the subtree collapses to a leaf).
///
/// [`DTree::new`] only creates the variables; the `cst_*` methods post the
/// constraints of OscaR's `DTree` (they must be called at depth 0) and
/// [`DTree::post_default`] posts the set of OscaR's `RunTreeANDOR`.
pub struct DTree {
    depth: usize,
    n_items: usize,
    n_pos: usize,
    n_neg: usize,
    error_ub: usize,
    cols_p: Arc<[BitSet]>,
    cols_m: Arc<[BitSet]>,
    count_p: Vec<VarId>,
    count_m: Vec<VarId>,
    count_sum: Vec<VarId>,
    mini_sum: Vec<VarId>,
    decision: Vec<VarId>,
    /// Per node: decisions of the ancestors whose present branch leads to
    /// it (OscaR `decisionTake`), and whose absent branch does
    /// (`decisionReject`).
    take: Vec<Vec<VarId>>,
    reject: Vec<Vec<VarId>>,
    value_ordering: Vec<u32>,
}

impl DTree {
    /// Create the variables of a tree of `depth` split levels (`1..=MAX_DEPTH`)
    /// over `db`. The value ordering starts as [`ValueOrdering::Lexico`].
    pub fn new<S: StateManager>(
        solver: &mut Solver<S>,
        db: &LabeledBinaryDb,
        depth: usize,
    ) -> Result<Self, MiningError> {
        if !(1..=MAX_DEPTH).contains(&depth) {
            return Err(MiningError::InvalidParameter(format!(
                "decision tree depth must be in 1..={MAX_DEPTH}, got {depth}"
            )));
        }
        let n_nodes = (1usize << (depth + 1)) - 1;
        let n_dec = (1usize << depth) - 1;
        let (n_pos, n_neg) = (db.n_pos(), db.n_neg());
        let n = db.n_trans() as i64;
        let error_ub = db.error_ub();
        let mut count_p = Vec::with_capacity(n_nodes);
        let mut count_m = Vec::with_capacity(n_nodes);
        let mut count_sum = Vec::with_capacity(n_nodes);
        let mut mini_sum = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            count_p.push(solver.add_int_var(Domain::from_range(0, n_pos as i64)));
            count_m.push(solver.add_int_var(Domain::from_range(0, n_neg as i64)));
            count_sum.push(solver.add_int_var(Domain::from_range(0, n)));
            mini_sum.push(solver.add_int_var(Domain::from_range(0, error_ub as i64)));
        }
        let top = db.n_items() as i64 - 1;
        let decision: Vec<VarId> = (0..n_dec)
            .map(|_| solver.add_int_var(Domain::from_range(0, top)))
            .collect();
        let mut take = vec![Vec::new(); n_nodes];
        let mut reject = vec![Vec::new(); n_nodes];
        for k in 1..n_nodes {
            let parent = (k - 1) / 2;
            let (mut t, mut r) = (take[parent].clone(), reject[parent].clone());
            if k % 2 == 1 {
                t.push(decision[parent]);
            } else {
                r.push(decision[parent]);
            }
            take[k] = t;
            reject[k] = r;
        }
        Ok(DTree {
            depth,
            n_items: db.n_items(),
            n_pos,
            n_neg,
            error_ub,
            cols_p: class_columns(db, 1),
            cols_m: class_columns(db, 0),
            count_p,
            count_m,
            count_sum,
            mini_sum,
            decision,
            take,
            reject,
            value_ordering: (1..db.n_items() as u32).collect(),
        })
    }

    /// Split levels.
    pub fn depth(&self) -> usize {
        self.depth
    }
    /// Item ids are `0..n_items()` (0 = no split).
    pub fn n_items(&self) -> usize {
        self.n_items
    }
    /// Number of nodes (decision nodes and leaves).
    pub fn n_nodes(&self) -> usize {
        self.count_p.len()
    }
    /// Number of decision nodes (`2^depth - 1`).
    pub fn n_decisions(&self) -> usize {
        self.decision.len()
    }
    /// `min(n_pos, n_neg)` of the database (domain bound of `mini_sum`).
    pub fn error_ub(&self) -> usize {
        self.error_ub
    }
    pub fn count_p(&self, node: usize) -> VarId {
        self.count_p[node]
    }
    pub fn count_m(&self, node: usize) -> VarId {
        self.count_m[node]
    }
    pub fn count_sum(&self, node: usize) -> VarId {
        self.count_sum[node]
    }
    pub fn mini_sum(&self, node: usize) -> VarId {
        self.mini_sum[node]
    }
    /// Decision variable of decision node `node` (`< n_decisions()`).
    pub fn decision(&self, node: usize) -> VarId {
        self.decision[node]
    }
    /// Decisions whose present branch leads to `node` (root first).
    pub fn take_path(&self, node: usize) -> &[VarId] {
        &self.take[node]
    }
    /// Decisions whose absent branch leads to `node` (root first).
    pub fn reject_path(&self, node: usize) -> &[VarId] {
        &self.reject[node]
    }
    /// Features in the order every decision node tries them.
    pub fn value_ordering(&self) -> &[u32] {
        &self.value_ordering
    }

    fn is_leaf(&self, node: usize) -> bool {
        node >= self.decision.len()
    }

    fn post_ws<S: StateManager>(solver: &mut Solver<S>, a: VarId, b: VarId, total: VarId) {
        let id = solver.next_prop_id();
        solver.add_constraint(WeightedSum::new(id, vec![a, b, total], vec![1, 1, -1], 0));
    }

    /// Remove `value` from `var` at the root.
    fn remove_root<S: StateManager>(
        solver: &mut Solver<S>,
        var: VarId,
        value: i64,
    ) -> PropagResult {
        let (sm, store) = solver.parts_mut();
        store.get_int_var_mut(var).remove(value, sm)
    }

    /// Fix the root counts to the class sizes of the database (OscaR's
    /// runner: `tree.countP.assign(nbTransP)`, `tree.countM.assign(nbTransM)`).
    pub fn assign_root_counts<S: StateManager>(&self, solver: &mut Solver<S>) -> PropagResult {
        let (sm, store) = solver.parts_mut();
        let mut acc = PropagResult::NoChange;
        acc = acc.combine(
            store
                .get_int_var_mut(self.count_p[0])
                .assign(self.n_pos as i64, sm),
        );
        acc = acc.combine(
            store
                .get_int_var_mut(self.count_m[0])
                .assign(self.n_neg as i64, sm),
        );
        acc
    }

    /// `count_p + count_m = count_sum` at every node (`cstCountSum`).
    pub fn cst_count_sum<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in 0..self.n_nodes() {
            Self::post_ws(solver, self.count_p[k], self.count_m[k], self.count_sum[k]);
        }
    }

    /// `mini_sum = mini_sum(left) + mini_sum(right)` at decision nodes,
    /// `mini_sum = min(count_p, count_m)` at leaves (`cstSumMini`).
    pub fn cst_sum_mini<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in 0..self.n_nodes() {
            if self.is_leaf(k) {
                let id = solver.next_prop_id();
                solver.add_constraint(Minimum2::new(
                    id,
                    self.count_p[k],
                    self.count_m[k],
                    self.mini_sum[k],
                ));
            } else {
                Self::post_ws(
                    solver,
                    self.mini_sum[2 * k + 1],
                    self.mini_sum[2 * k + 2],
                    self.mini_sum[k],
                );
            }
        }
    }

    /// The right-most leaf (all-absent path, where the rows of collapsed
    /// subtrees go) is non-empty (`cstLeftMostCountSum`, despite its name).
    pub fn cst_left_most_count_sum<S: StateManager>(&self, solver: &mut Solver<S>) -> PropagResult {
        let last = self.n_nodes() - 1;
        Self::remove_root(solver, self.count_sum[last], 0)
    }

    /// Every node is non-empty (`cstNoEmptyLeaves`; not posted by OscaR's
    /// runner, incompatible with nodes that do not split).
    pub fn cst_no_empty_leaves<S: StateManager>(&self, solver: &mut Solver<S>) -> PropagResult {
        let mut acc = PropagResult::NoChange;
        for &v in self.count_sum.iter().take(self.n_nodes()) {
            acc = acc.combine(Self::remove_root(solver, v, 0));
        }
        acc
    }

    /// `count_sum` is 0 or `>= threshold` at every node (`cstLeafThreshold`).
    pub fn cst_leaf_threshold<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
        threshold: usize,
    ) -> PropagResult {
        let mut acc = PropagResult::NoChange;
        if threshold <= 1 {
            return acc;
        }
        let (sm, store) = solver.parts_mut();
        for &cs in &self.count_sum {
            let x = store.get_int_var_mut(cs);
            let hi = (threshold as i64 - 1).min(x.max());
            for v in 1..=hi {
                acc = acc.combine(x.remove(v, sm));
            }
        }
        acc
    }

    /// Redundant `count(k) = count(left) + count(right)` for the three
    /// counts of every decision node (`cstRedundantSums`).
    pub fn cst_redundant_sums<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in 0..self.n_decisions() {
            for c in [&self.count_sum, &self.count_p, &self.count_m] {
                Self::post_ws(solver, c[2 * k + 1], c[2 * k + 2], c[k]);
            }
        }
    }

    /// The non-zero decisions of every root-to-leaf path are distinct
    /// (`cstAllDiffExcept0Path`).
    pub fn cst_all_diff_except0_path<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in self.n_decisions()..self.n_nodes() {
            let mut vars = self.take[k].clone();
            vars.extend_from_slice(&self.reject[k]);
            let id = solver.next_prop_id();
            solver.add_constraint(AllDiffExcept0::new(id, vars));
        }
    }

    /// The decisions of every root-to-leaf path are distinct, 0 included
    /// (`cstAllDiffPath`; only meaningful for complete trees).
    pub fn cst_all_diff_path<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in self.n_decisions()..self.n_nodes() {
            let mut vars = self.take[k].clone();
            vars.extend_from_slice(&self.reject[k]);
            let id = solver.next_prop_id();
            solver.add_constraint(AllDifferent::new(id, vars));
        }
    }

    /// The counts of every node (`cstCoverSize`): two [`CoverSizeSR`]
    /// (classes 1 and 0) at the root and at every absent-branch child;
    /// `count(left) = count(parent) - count(right sibling)` at present-branch
    /// children. Required by the AND/OR search (it reads fixed counts).
    pub fn cst_cover_size<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
    ) -> Result<(), MiningError> {
        for k in 0..self.n_nodes() {
            if k % 2 == 1 {
                let (parent, sibling) = ((k - 1) / 2, k + 1);
                Self::post_ws(
                    solver,
                    self.count_m[k],
                    self.count_m[sibling],
                    self.count_m[parent],
                );
                Self::post_ws(
                    solver,
                    self.count_p[k],
                    self.count_p[sibling],
                    self.count_p[parent],
                );
            } else {
                for (cols, count) in [(&self.cols_p, &self.count_p), (&self.cols_m, &self.count_m)]
                {
                    let id = solver.next_prop_id();
                    let p = CoverSizeSR::new(
                        id,
                        self.take[k].clone(),
                        self.reject[k].clone(),
                        count[k],
                        cols.clone(),
                        solver.state_manager_mut(),
                    )?;
                    solver.add_constraint(p);
                }
            }
        }
        Ok(())
    }

    /// Remove `value` from every decision (`cstRemoveDecision`; value 0
    /// gives complete trees).
    pub fn cst_remove_decision<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
        value: u32,
    ) -> PropagResult {
        let mut acc = PropagResult::NoChange;
        for &d in &self.decision {
            acc = acc.combine(Self::remove_root(solver, d, value as i64));
        }
        acc
    }

    /// [`SplitPossible`] at every decision node (`cstSplitPossible`).
    pub fn cst_split_possible<S: StateManager>(&self, solver: &mut Solver<S>, threshold: usize) {
        for k in 0..self.n_decisions() {
            let id = solver.next_prop_id();
            solver.add_constraint(SplitPossible::new(
                id,
                self.decision[k],
                self.count_p[k],
                self.count_m[k],
                self.count_sum[k],
                threshold,
            ));
        }
    }

    /// [`Dummy`] / [`DummyEnd`] at every decision node (`cstDummy`).
    pub fn cst_dummy<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in 0..self.n_decisions() {
            let (l, r) = (2 * k + 1, 2 * k + 2);
            let id = solver.next_prop_id();
            if self.is_leaf(l) {
                solver.add_constraint(DummyEnd::new(
                    id,
                    self.decision[k],
                    self.count_sum[l],
                    self.count_sum[r],
                ));
            } else {
                solver.add_constraint(Dummy::new(
                    id,
                    self.decision[k],
                    self.decision[l],
                    self.decision[r],
                    self.count_sum[l],
                    self.count_sum[r],
                ));
            }
        }
    }

    /// [`SplitUseful`] at every decision node (`cstSplitUseful`).
    pub fn cst_split_useful<S: StateManager>(&self, solver: &mut Solver<S>) {
        for k in 0..self.n_decisions() {
            let id = solver.next_prop_id();
            solver.add_constraint(SplitUseful::new(
                id,
                self.decision[k],
                self.mini_sum[k],
                self.count_p[k],
                self.count_m[k],
            ));
        }
    }

    /// `(take+, drop+, take-, drop-)`: rows of class 1 / 0 with and without
    /// `item` in the whole database (OscaR `countPartition` at the root).
    fn root_partition(&self, item: usize) -> (usize, usize, usize, usize) {
        let tp = self.cols_p[item].count();
        let tm = self.cols_m[item].count();
        (tp, self.n_pos - tp, tm, self.n_neg - tm)
    }

    /// Remove from every decision the features that send fewer than
    /// `max(threshold, 1)` rows of the database to one side
    /// (`cstRemoveUseless`).
    pub fn cst_remove_useless<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
        threshold: usize,
    ) -> PropagResult {
        let mut acc = PropagResult::NoChange;
        for i in 1..self.n_items {
            let (tp, dp, tm, dm) = self.root_partition(i);
            let (take, drop) = (tp + tm, dp + dm);
            if take == 0 || drop == 0 || take < threshold || drop < threshold {
                acc = acc.combine(self.cst_remove_decision(solver, i as u32));
            }
        }
        acc
    }

    /// Features ordered by `heuristic` (computed on the whole database).
    pub fn compute_value_ordering(&self, heuristic: ValueOrdering) -> Vec<u32> {
        let items = 1..self.n_items as u32;
        match heuristic {
            ValueOrdering::Lexico => items.collect(),
            ValueOrdering::Entropy => {
                let mut v: Vec<(u32, f64)> = items
                    .map(|i| {
                        let (tp, dp, tm, dm) = self.root_partition(i as usize);
                        let (st, sd) = (tp + tm, dp + dm);
                        let tot = (st + sd) as f64;
                        let gain = entropy(tp + dp, tm + dm)
                            - (st as f64 / tot) * entropy(tp, tm)
                            - (sd as f64 / tot) * entropy(dp, dm);
                        (i, gain)
                    })
                    .collect();
                v.sort_by(|a, b| (-a.1).total_cmp(&(-b.1)));
                v.into_iter().map(|x| x.0).collect()
            }
            ValueOrdering::MinError => {
                let mut v: Vec<(u32, usize, usize)> = items
                    .map(|i| {
                        let (tp, dp, tm, dm) = self.root_partition(i as usize);
                        (i, tp.min(tm) + dp.min(dm), (tp + tm).abs_diff(dp + dm))
                    })
                    .collect();
                v.sort_by_key(|x| (x.1, x.2));
                v.into_iter().map(|x| x.0).collect()
            }
        }
    }

    /// Set the feature order of every decision node (`addValueOrdering`).
    /// Features missing from `order` are never tried by the search.
    pub fn set_value_ordering(&mut self, order: Vec<u32>) {
        self.value_ordering = order;
    }

    /// Post the model of OscaR's `RunTreeANDOR.run`: root counts, no value 0
    /// if `complete`, `cstCountSum`, `cstSumMini`, `cstLeftMostCountSum`,
    /// `cstLeafThreshold` + `cstSplitPossible` (if `threshold > 0`),
    /// `cstDummy`, `cstCoverSize`, `cstAllDiffExcept0Path`,
    /// `cstSplitUseful`, `cstRemoveUseless`, then the value ordering.
    /// Returns `Ok(Failure)` if a root-level domain operation already
    /// proves the model infeasible.
    pub fn post_default<S: StateManager>(
        &mut self,
        solver: &mut Solver<S>,
        threshold: usize,
        complete: bool,
        heuristic: ValueOrdering,
    ) -> Result<PropagResult, MiningError> {
        let mut acc = self.assign_root_counts(solver);
        if complete {
            acc = acc.combine(self.cst_remove_decision(solver, 0));
        }
        self.cst_count_sum(solver);
        self.cst_sum_mini(solver);
        acc = acc.combine(self.cst_left_most_count_sum(solver));
        if threshold > 0 {
            acc = acc.combine(self.cst_leaf_threshold(solver, threshold));
            self.cst_split_possible(solver, threshold);
        }
        self.cst_dummy(solver);
        self.cst_cover_size(solver)?;
        self.cst_all_diff_except0_path(solver);
        self.cst_split_useful(solver);
        acc = acc.combine(self.cst_remove_useless(solver, threshold));
        let order = self.compute_value_ordering(heuristic);
        self.set_value_ordering(order);
        Ok(acc)
    }
}

fn entropy_part(nb: usize, total: usize) -> f64 {
    if nb > 0 {
        let r = nb as f64 / total as f64;
        -r * r.ln()
    } else {
        0.0
    }
}

fn entropy(pos: usize, neg: usize) -> f64 {
    let s = pos + neg;
    entropy_part(pos, s) + entropy_part(neg, s)
}

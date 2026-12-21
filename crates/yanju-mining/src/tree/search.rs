// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! AND/OR search over the [`DTree`] model (OscaR `ANDORSearch`) and the
//! one-call learner.

use super::decision_tree::DecisionTree;
use super::model::{DTree, ValueOrdering, MAX_DEPTH};
use crate::data::LabeledBinaryDb;
use std::time::{Duration, Instant};
use yanju_core::state::StateManager;
use yanju_core::variables::Variable;
use yanju_core::{PropagResult, Solver, TrailingStateManager, VarId};
use yanju_propagators::prop_fifo::PropFifo;
use yanju_search::{and_or_search, AndOrConfig, AndOrProblem, AndOrResult, AndOrStats, Expansion};

/// The [`AndOrProblem`] of a posted [`DTree`] (OscaR `ANDORSearch.ORnode` /
/// `ANDnode`).
///
/// * OR node = a decision node (BFS index); it tries value 0 ("no split",
///   a leaf) first, then the model's value ordering.
/// * Value 0 is a leaf of cost `min(count_p, count_m)`. A split of a node
///   whose children are leaves is a depth-1 tree of cost the sum of the
///   leaves' errors. Any other split is an AND node over the two children
///   (present branch first).
/// * Cache key: the sorted item ids of the take path and of the reject
///   path (OscaR `getHash`); with the all-different-except-0 path
///   constraint they determine the rows reaching the node and the depth
///   left, hence its optimal subtree.
/// * Bound: `mini_sum < ub` (OscaR `solver.smaller(problem.miniSum, cost_best)`).
///
/// Requires the model's counts to be fixed once the path decisions are
/// (always true after [`DTree::cst_cover_size`]).
pub struct TreeProblem<'a> {
    tree: &'a DTree,
}

impl<'a> TreeProblem<'a> {
    pub fn new(tree: &'a DTree) -> Self {
        TreeProblem { tree }
    }

    fn fixed<S: StateManager>(solver: &Solver<S>, v: VarId) -> usize {
        let x = solver.store().get_int_var(v);
        debug_assert!(x.is_fixed(), "tree count not fixed at a search node");
        x.min().max(0) as usize
    }

    fn leaf_of<S: StateManager>(&self, solver: &Solver<S>, node: usize) -> DecisionTree {
        DecisionTree::leaf(
            Self::fixed(solver, self.tree.count_p(node)),
            Self::fixed(solver, self.tree.count_m(node)),
        )
    }

    fn path_key<S: StateManager>(solver: &Solver<S>, vars: &[VarId]) -> Box<[u32]> {
        let mut v: Vec<u32> = vars
            .iter()
            .map(|&x| solver.store().get_int_var(x).min() as u32)
            .collect();
        v.sort_unstable();
        v.into_boxed_slice()
    }
}

impl<S: StateManager> AndOrProblem<S> for TreeProblem<'_> {
    type Node = usize;
    type Key = (Box<[u32]>, Box<[u32]>);
    type Solution = DecisionTree;

    fn key(&mut self, solver: &Solver<S>, node: &usize) -> Self::Key {
        (
            Self::path_key(solver, self.tree.take_path(*node)),
            Self::path_key(solver, self.tree.reject_path(*node)),
        )
    }

    fn choice(&mut self, solver: &Solver<S>, node: &usize) -> (VarId, Vec<i64>) {
        let var = self.tree.decision(*node);
        let x = solver.store().get_int_var(var);
        if x.is_fixed() {
            return (var, vec![x.min()]);
        }
        let mut values = Vec::with_capacity(x.size());
        if x.contains(0) {
            values.push(0);
        }
        values.extend(
            self.tree
                .value_ordering()
                .iter()
                .map(|&f| f as i64)
                .filter(|&f| x.contains(f)),
        );
        (var, values)
    }

    fn bound(&mut self, solver: &mut Solver<S>, node: &usize, ub: i64) -> PropagResult {
        let ms = self.tree.mini_sum(*node);
        let (sm, store) = solver.parts_mut();
        store.get_int_var_mut(ms).update_max(ub - 1, sm)
    }

    fn expand(
        &mut self,
        solver: &Solver<S>,
        node: &usize,
        value: i64,
    ) -> Expansion<usize, DecisionTree> {
        let k = *node;
        if value == 0 {
            let leaf = self.leaf_of(solver, k);
            return Expansion::Leaf {
                cost: leaf.error() as i64,
                solution: leaf,
            };
        }
        let (l, r) = (2 * k + 1, 2 * k + 2);
        if l >= self.tree.n_decisions() {
            let (present, absent) = (self.leaf_of(solver, l), self.leaf_of(solver, r));
            let cost = (present.error() + absent.error()) as i64;
            Expansion::Leaf {
                cost,
                solution: DecisionTree::Node {
                    feature: value as u32,
                    present: Box::new(present),
                    absent: Box::new(absent),
                },
            }
        } else {
            Expansion::And {
                cost: 0,
                children: vec![l, r],
            }
        }
    }

    fn combine(
        &mut self,
        _solver: &Solver<S>,
        _node: &usize,
        value: i64,
        children: Vec<DecisionTree>,
    ) -> DecisionTree {
        let mut it = children.into_iter();
        let (Some(present), Some(absent)) = (it.next(), it.next()) else {
            unreachable!("a split has two children");
        };
        DecisionTree::Node {
            feature: value as u32,
            present: Box::new(present),
            absent: Box::new(absent),
        }
    }
}

impl DTree {
    /// Propagate the root and run the AND/OR search from the root node
    /// (the model must be posted, e.g. with [`DTree::post_default`]).
    /// The solver is left at depth 0.
    pub fn search<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
        config: &AndOrConfig,
    ) -> AndOrResult<DecisionTree> {
        if solver.propagate() == PropagResult::Failure {
            return AndOrResult {
                cost: None,
                solution: None,
                stats: AndOrStats {
                    timed_out: solver.interrupted().is_some(),
                    ..AndOrStats::default()
                },
            };
        }
        and_or_search(solver, &mut TreeProblem::new(self), 0, config)
    }
}

/// Minimum number of rows per leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MinLeaf {
    /// At least this many rows (0 and 1 both mean "non-empty").
    Absolute(usize),
    /// At least `n_trans * p / 100` rows (integer division, as OscaR).
    Percent(usize),
}

impl MinLeaf {
    /// The absolute threshold for a database of `n_trans` rows.
    pub fn threshold(self, n_trans: usize) -> usize {
        match self {
            MinLeaf::Absolute(t) => t,
            MinLeaf::Percent(p) => n_trans.saturating_mul(p) / 100,
        }
    }
}

/// Options of [`learn_optimal_tree`] (the parameters of OscaR's
/// `RunTreeANDOR.run`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeConfig {
    /// Maximum number of split levels (`<= MAX_DEPTH`; 0 = a single leaf).
    pub depth: usize,
    /// Every leaf at exactly `depth` (OscaR `isComplete`: value 0 removed
    /// from every decision; every split must still strictly reduce the
    /// error, so this can be infeasible).
    pub complete: bool,
    /// Minimum leaf size (OscaR `lbLeaf` / `lbLeafPercent`).
    pub min_leaf: MinLeaf,
    /// Feature order (OscaR `heuristic` 0 / 1 / 2).
    pub heuristic: ValueOrdering,
    /// Memoise sub-trees (OscaR `isCacheActive`).
    pub cache: bool,
    /// Upper-bound pruning (OscaR `isPrunningMinActive`).
    pub bound: bool,
    /// Wall-clock limit of the search (OscaR `TO`).
    pub time_limit: Option<Duration>,
}

impl Default for TreeConfig {
    /// Depth 3, not complete, leaves of at least 1 row, entropy ordering,
    /// cache and bound on, no time limit.
    fn default() -> Self {
        TreeConfig {
            depth: 3,
            complete: false,
            min_leaf: MinLeaf::Absolute(1),
            heuristic: ValueOrdering::Entropy,
            cache: true,
            bound: true,
            time_limit: None,
        }
    }
}

/// Counters of [`learn_optimal_tree`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeStats {
    /// AND/OR search counters (OR nodes, cache hits / entries, timeout).
    pub search: AndOrStats,
    /// Integer variables of the model.
    pub n_vars: usize,
    /// Constraints posted.
    pub n_constraints: usize,
    /// Model building and search.
    pub elapsed: Duration,
}

/// Result of [`learn_optimal_tree`].
#[derive(Clone, Debug)]
pub struct TreeResult {
    /// The best tree found (`None`: infeasible, e.g. an empty database or
    /// leaves larger than the database, or timed out before any tree).
    pub tree: Option<DecisionTree>,
    /// Its misclassifications on the training database.
    pub error: Option<usize>,
    /// The time limit stopped the search: `tree` may not be optimal. As in
    /// DL8, a better tree only appears once a whole sub-tree under the root
    /// is completed, so an early time-out often returns the root leaf.
    pub timed_out: bool,
    pub stats: TreeStats,
}

/// Learn a minimum-error decision tree of depth `<= config.depth` (exactly
/// `depth` if `complete`) whose leaves hold at least
/// `config.min_leaf` rows (and at least one), with a [`Solver`] on the
/// trailing state manager and AC-3. See [`learn_optimal_tree_with`].
pub fn learn_optimal_tree(db: &LabeledBinaryDb, config: TreeConfig) -> TreeResult {
    learn_optimal_tree_with::<TrailingStateManager>(db, config)
}

/// [`learn_optimal_tree`] on any state manager: builds a [`DTree`], posts
/// OscaR's model ([`DTree::post_default`]) and runs the AND/OR search.
///
/// The depth is clamped to `MAX_DEPTH` and, for non-complete trees, to the
/// number of features (a path never splits twice on a feature). Depth 0
/// (or a database without features) yields the root leaf directly.
pub fn learn_optimal_tree_with<S: StateManager + Default>(
    db: &LabeledBinaryDb,
    config: TreeConfig,
) -> TreeResult {
    let start = Instant::now();
    let threshold = config.min_leaf.threshold(db.n_trans());
    let mut depth = config.depth.min(MAX_DEPTH);
    if !config.complete {
        depth = depth.min(db.n_features());
    }
    let none = |timed_out, stats| TreeResult {
        tree: None,
        error: None,
        timed_out,
        stats,
    };
    if depth == 0 {
        let mut stats = TreeStats::default();
        let feasible = db.n_trans() > 0 && db.n_trans() >= threshold;
        stats.elapsed = start.elapsed();
        if !feasible {
            return none(false, stats);
        }
        let leaf = DecisionTree::leaf(db.n_pos(), db.n_neg());
        return TreeResult {
            error: Some(leaf.error()),
            tree: Some(leaf),
            timed_out: false,
            stats,
        };
    }
    let mut solver = Solver::<S>::new();
    solver.add_property(PropFifo::new());
    let built = DTree::new(&mut solver, db, depth).and_then(|mut t| {
        let r = t.post_default(&mut solver, threshold, config.complete, config.heuristic)?;
        Ok((t, r))
    });
    let mut stats = TreeStats {
        n_vars: solver.store().num_int_vars(),
        n_constraints: solver.constraint_scopes().count(),
        ..TreeStats::default()
    };
    let Ok((tree, posted)) = built else {
        stats.elapsed = start.elapsed();
        return none(false, stats);
    };
    if posted == PropagResult::Failure {
        stats.elapsed = start.elapsed();
        return none(false, stats);
    }
    let cfg = AndOrConfig {
        cache: config.cache,
        bound: config.bound,
        time_limit: config.time_limit,
    };
    let r = tree.search(&mut solver, &cfg);
    stats.search = r.stats;
    stats.elapsed = start.elapsed();
    TreeResult {
        error: r.cost.map(|c| c as usize),
        tree: r.solution,
        timed_out: r.stats.timed_out,
        stats,
    }
}

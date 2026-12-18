// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Optimal classification trees: H. Verhaeghe, S. Nijssen, G. Pesant,
//! C.-G. Quimper, P. Schaus, "Learning optimal decision trees using
//! constraint programming", Constraints 25(3–4), 2020,
//! <https://doi.org/10.1007/s10601-020-09312-3>. Ported from OscaR-ML
//! `classificationtree` (<https://bitbucket.org/oscarlib/oscar>; original
//! Scala code by H. Verhaeghe, see `NOTICE`).
//!
//! A tree of depth `d` over a [`LabeledBinaryDb`](crate::data::LabeledBinaryDb)
//! is modelled by [`DTree`]: one decision variable per internal node (the
//! item id it splits on, 0 = no split) and count / error variables per
//! node, linked by the globals of this module:
//!
//! | Constraint | Meaning |
//! |---|---|
//! | [`CoverSizeSR`] | rows of one class reaching a node, from the decisions of its path |
//! | [`SplitPossible`] | pure or too small nodes do not split; a split needs `2 * minleaf` rows |
//! | [`SplitUseful`] | a split strictly reduces the error of the node |
//! | [`Dummy`] / [`DummyEnd`] | no split ⇒ no split below; split ⇒ non-empty children |
//! | [`Minimum2`], [`AllDiffExcept0`] | `z = min(x, y)`; distinct non-zero decisions per path |
//!
//! [`TreeProblem`] runs yanju-search's AND/OR search over the model (DL8-style
//! memoisation of sub-trees keyed by their path, after S. Nijssen,
//! E. Fromont, "Mining optimal decision trees from itemset lattices", KDD
//! 2007; upper-bound pruning);
//! [`learn_optimal_tree`] does everything in one call and returns a
//! [`DecisionTree`] (OscaR's string format via `Display` / `FromStr`,
//! [`DecisionTree::validate`] = OscaR's `Validation`).
//!
//! Differences from the Scala code:
//! * `SplitUseful` enforces `miniSum < min(countP, countM)` directly
//!   instead of posting `GrBis` over an auxiliary `minimum` variable at
//!   search time (same pruning).
//! * `CoverSizeSR` applies fixed decisions with intersect / remove instead
//!   of collecting complemented columns, and clamps the decision domains to
//!   the item range; the filtering rules are OscaR's.
//! * The search is yanju-search's [`and_or_search`](yanju_search::and_or_search):
//!   only completed (optimal) sub-trees are cached, so cache + bound is
//!   exact (OscaR could return a sub-tree's upper bound as its cost when
//!   nothing beat it); a timed-out search returns the best complete tree
//!   found (OscaR returns `NOSOL`/partial strings).
//! * A [`TIE`] leaf (OscaR class 2) predicts class 0 in
//!   [`DecisionTree::predict`] / [`DecisionTree::error_on`] (so `error_on`
//!   on the training data equals the learned error), while
//!   [`DecisionTree::validate`] keeps OscaR's rule (tie = always correct).
//! * Depth 0 is allowed (the root leaf) and the depth is clamped to the
//!   number of features for non-complete trees.

mod cover_size_sr;
mod decision_tree;
mod model;
mod search;
mod split;

pub use cover_size_sr::{class_columns, CoverSizeSR};
pub use decision_tree::{DecisionTree, ValidationReport, TIE};
pub use model::{DTree, ValueOrdering, MAX_DEPTH};
pub use search::{
    learn_optimal_tree, learn_optimal_tree_with, MinLeaf, TreeConfig, TreeProblem, TreeResult,
    TreeStats,
};
pub use split::{AllDiffExcept0, Dummy, DummyEnd, Minimum2, SplitPossible, SplitUseful};

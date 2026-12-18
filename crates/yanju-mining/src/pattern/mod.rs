// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Pattern variables: a pattern (an itemset, a sequence) as one
//! first-class solver variable whose domain is a set of patterns, whose
//! decisions are pattern refinements, and whose occurrence state (the cover)
//! lives in the variable and is shared by every constraint posted on it.
//!
//! From the author's work: J. O. R. Aoga, "Pattern Variables: A Constraint
//! Programming Computational Domain for Constrained Pattern Mining",
//! research report, 2026 (cited below as "the report"). Design note:
//! `docs/dev/design/patternvar.md`. The variables follow the conventions of
//! the author's Java prototype (`CPItemsetVar`, `CPSeqPatternVar`) on the
//! `patternvar` branch of MaxiCP (<https://github.com/aia-uclouvain/maxicp>).
//!
//! These are **added beside** the native-variable globals of [`fim`](crate::fim)
//! and [`spm`](crate::spm) (one 0/1 or symbol variable per item / position),
//! which stay the baselines of the comparison.
//!
//! * [`PatternVar`]: the contract shared by every pattern language.
//! * [`ItemsetPatternVar`]: mandatory / optional / excluded items and the
//!   cover of the mandatory ones.
//! * [`SequencePatternVar`]: committed prefix, frontier of next symbols and
//!   termination [`Status`], with the PPIC pseudo-projection kernel.
//! * [`ItemsetSequencePatternVar`]: sequences of itemsets (SPADE
//!   language), refinements `s(a)` / `i(a)`, id-list kernel.
//! * [`MinSupport`]: `support >= θ`, generic over the pattern language.
//! * [`PatternSupport`]: the support as an integer variable (support view),
//!   generic over the pattern language.
//! * Itemset constraints: [`ClosedItemset`], [`ItemsetSize`] (size view),
//!   [`ClassSupport`] (support in one class of the transactions, read off
//!   the variable's cover; with [`Zdc`](crate::fim::Zdc) on two of them, a
//!   discriminative model on one variable).
//! * Sequence constraints: [`SequenceLength`], [`PrefixAutomaton`] (with a
//!   [`Dfa`]), [`SymbolCount`]; [`SequencePositions`] (the bounded symbol
//!   view, for native constraints such as `Regular` on a pattern).
//! * [`PatternBranching`]: refinement branching with a [`Selector`];
//!   [`BranchingChain`] tries several branchings in order.
//! * Posting helpers: [`add_itemset_var`], [`post_min_support`],
//!   [`post_closed_itemset`], [`add_support_var`], [`add_size_var`],
//!   [`add_class_support_var`], [`class_mask`], [`itemset_of`];
//!   [`add_sequence_var`], [`add_timed_sequence_var`], [`add_episode_var`],
//!   [`add_timed_episode_var`], [`post_sequence_length`],
//!   [`post_prefix_automaton`], [`post_symbol_count`], [`sequence_of`].
//!
//! Item 0 (epsilon) is never part of an itemset: it is excluded when the
//! variable is created, as the [`fim`](crate::fim) helpers fix its variable
//! to 0.

/// A scope variable of the wrong type (a modelling error): panics in dev,
/// fails in release, so no pattern propagator panics inside `propagate`.
#[cold]
pub(crate) fn wrong_type() -> yanju_core::PropagResult {
    if cfg!(debug_assertions) {
        panic!("pattern propagator: a scope variable has the wrong type");
    }
    yanju_core::PropagResult::Failure
}

/// Unwrap a scope variable or return [`wrong_type`] from `propagate`.
macro_rules! or_fail {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return $crate::pattern::wrong_type(),
        }
    };
}

pub mod ablation;
mod automaton;
mod average;
mod class_support;
mod closed;
mod frontier;
mod items;
mod itemset;
mod itemset_sequence;
mod length;
mod min_support;
mod model;
mod positions;
mod rules;
mod search;
mod seq_class;
mod sequence;
mod sets;
mod size;
mod span;
mod support;
mod symbol_count;
mod unit;

pub use crate::data::ItemsetSeqDb;
pub use ablation::{ablation, set_ablation, Ablation, SupportCache};
pub use automaton::{Dfa, PrefixAutomaton};
pub use average::MinAverage;
pub use class_support::{ClassSupport, ClassSupports};
pub use closed::{ClosedItemset, ClosedOptions};
pub use items::{ItemMembership, ItemsetWeight};
pub use itemset::ItemsetPatternVar;
pub use itemset_sequence::{i_ext, s_ext, ItemsetSequencePatternVar};
pub use length::SequenceLength;
pub use min_support::MinSupport;
pub use model::{
    add_class_support_var, add_class_support_vars, add_episode_var, add_itemset_var,
    add_membership_vars, add_rule_vars, add_seq_class_support_vars, add_sequence_var, add_size_var,
    add_support_var, add_symbol_view, add_timed_episode_var, add_timed_sequence_var,
    add_weight_var, class_mask, itemset_of, post_association_rule, post_closed_itemset,
    post_closed_itemset_with, post_concept_learning, post_min_average, post_min_span_bound,
    post_min_support, post_pattern_set, post_prefix_automaton, post_sequence_length,
    post_symbol_count, post_unit_append, sequence_of,
};
pub use positions::SequencePositions;
pub use rules::{Disjoint, JointMinSupport, MinConfidence, NonEmpty};
pub use search::{BranchingChain, PatternBranching, Selector};
pub use seq_class::SeqClassSupports;
pub use sequence::{SequencePatternVar, Status};
pub use sets::{ConceptError, Coverage, LexLess, MaxOverlap, MinItemOrder};
pub use size::ItemsetSize;
pub use span::MinSpanBound;
pub use support::PatternSupport;
pub use symbol_count::SymbolCount;
pub use unit::UnitAppend;

use yanju_core::{PropagResult, StateManager, StructVar};

/// Decision op code: commit refinement `arg` (itemsets: require item `arg`);
/// its refutation removes the refinement (itemsets: exclude item `arg`).
pub const OP_COMMIT: u32 = 0;

/// Decision op code: terminate the pattern at the current kernel (sequences:
/// the prefix; itemsets: the required items); its refutation forbids
/// termination there.
pub const OP_TERMINATE: u32 = 1;

/// The contract shared by every pattern variable (report §5.6; the Java
/// variables share these conventions). Refinements are `u32` codes (items,
/// symbols); generic code is written over `P: PatternVar<S>` and
/// monomorphised, so these calls are not virtual.
///
/// Every mutator follows the [`StructVar`] contract: it bumps the change
/// counter on an effective reduction, returns `Failure` when the domain
/// would become empty, and never runs a fix-point itself.
pub trait PatternVar<S: StateManager>: StructVar<S> {
    /// The refinements still possible, in unspecified order.
    fn candidates(&self) -> &[u32];

    /// True if `e` is still a possible refinement.
    fn is_candidate(&self, e: u32) -> bool;

    /// Number of committed refinements (itemsets: `|M|`; sequences: the
    /// prefix length). It grows with every commit and only with commits, and
    /// is restored on backtrack, so along one branch an equal value means an
    /// unchanged kernel (and unchanged supports).
    fn kernel_len(&self) -> usize;

    /// True if the current kernel may be a final pattern (termination not
    /// forbidden).
    fn can_terminate(&self) -> bool;

    /// A terminate / forbid-terminate decision is open here: the kernel
    /// may end the pattern and may also be refined. Default: false.
    fn termination_open(&self) -> bool {
        false
    }

    /// Support of the current kernel: an upper bound of the support of every
    /// pattern in the domain (anti-monotonicity).
    fn support(&self) -> usize;

    /// Support of the kernel refined by candidate `e`, counted with early
    /// stop: exact when `>= cap`, otherwise some value `< cap`. `usize::MAX`
    /// asks for the exact count.
    fn support_after(&self, e: u32, cap: usize) -> usize;

    /// A lower bound of the support of every pattern in the domain (the
    /// support of its largest pattern when that is cheap to compute).
    /// Default: 0.
    fn support_lower_bound(&self) -> usize {
        0
    }

    /// Support that a pattern ending at the current kernel would have. Equal
    /// to [`support`](Self::support) except under occurrence policies that
    /// are not anti-monotone (minimum span of the timed sequence kernel).
    fn complete_support(&self) -> usize {
        self.support()
    }

    /// The pattern must strictly refine the current kernel (sequences:
    /// [`SequencePatternVar::forbid_terminate`]). Called by
    /// [`MinSupport`] when the complete support is below the threshold.
    /// Default: `NoChange`, for languages whose complete support equals the
    /// support (it is then never called; doing nothing is sound, a fixed
    /// variable is still checked).
    fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        let _ = sm;
        PropagResult::NoChange
    }

    /// Commit refinement `e`.
    fn commit(&mut self, e: u32, sm: &mut S) -> PropagResult;

    /// Remove refinement `e` from the candidates.
    fn refute(&mut self, e: u32, sm: &mut S) -> PropagResult;

    /// `e` occurs nowhere in the pattern: `Failure` if the kernel contains
    /// it. Itemsets: [`refute`](Self::refute). Sequences: `e` also leaves
    /// the frontiers of every later prefix.
    fn forbid_everywhere(&mut self, e: u32, sm: &mut S) -> PropagResult {
        self.refute(e, sm)
    }

    /// True if the support is anti-monotone under every sub-pattern, so
    /// that the support of the one-element pattern `e` bounds the support of
    /// every pattern containing `e` ([`MinSupport`] then forbids a rare `e`
    /// everywhere at the root). Default: true (itemsets, sequences). False
    /// for episodes, whose occurrences are counted by start: `<A C>` may be
    /// more frequent than `<C>`.
    fn subpattern_anti_monotone(&self) -> bool {
        true
    }
}

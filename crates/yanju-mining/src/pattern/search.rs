// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Refinement branching for pattern variables (report §6.5 and §11.7; the
//! Java prototype's `PatternSearches`).

use super::{PatternVar, OP_COMMIT, OP_TERMINATE};
use std::marker::PhantomData;
use yanju_core::variables::{Variable, VariableStore};
use yanju_core::{BranchingHeuristic, Decision, DecisionKind, StateManager, VarId};

/// How [`PatternBranching`] picks the refinement to branch on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selector {
    /// The smallest candidate code.
    Smallest,
    /// The first candidate in this order (e.g. ascending item support,
    /// [`support_order`](crate::fim::support_order), the order of the
    /// native-variable models); candidates missing from it are taken
    /// smallest first afterwards.
    Static(Vec<u32>),
    /// The candidate with the smallest extension support (fail-first: its
    /// commit branch is the most constrained), ties to the smallest code.
    /// The report's "max cover reduction" is the same choice.
    MinExtensionSupport,
    /// The candidate with the largest extension support, ties to the
    /// smallest code (Java `appendExclude` for sequences).
    MaxExtensionSupport,
}

/// Binary refinement branching on one pattern variable of type `P`: pick a
/// candidate `e` with the [`Selector`]; the two branches are
/// `commit(e)` and `refute(e)` (for itemsets: require / exclude), which
/// partition the domain, so every pattern is enumerated exactly once.
/// `commit_first = false` explores the refute branch first (the
/// native-variable models' "value 0 first").
///
/// Once the pattern variable is fixed, branches on the first unfixed
/// integer variable (smallest value), if any.
pub struct PatternBranching<P> {
    var: VarId,
    selector: Selector,
    commit_first: bool,
    terminate_first: bool,
    _p: PhantomData<fn() -> P>,
}

impl<P> PatternBranching<P> {
    pub fn new(var: VarId, selector: Selector) -> Self {
        PatternBranching {
            var,
            selector,
            commit_first: true,
            terminate_first: false,
            _p: PhantomData,
        }
    }

    /// Explore the refute branch first.
    pub fn refute_first(mut self) -> Self {
        self.commit_first = false;
        self
    }

    /// At a node where the kernel may both end the pattern and be
    /// refined ([`termination_open`](PatternVar::termination_open)), first
    /// branch `terminate` (the pattern is the kernel) / `forbid-terminate`
    /// (it strictly refines the kernel), then on the refinements.
    pub fn terminate_first(mut self) -> Self {
        self.terminate_first = true;
        self
    }
}

impl<P> PatternBranching<P> {
    fn select<S: StateManager>(&self, v: &P) -> Option<u32>
    where
        P: PatternVar<S>,
    {
        let cands = v.candidates();
        match &self.selector {
            Selector::Smallest => cands.iter().copied().min(),
            Selector::Static(order) => order
                .iter()
                .copied()
                .find(|&e| v.is_candidate(e))
                .or_else(|| cands.iter().copied().min()),
            Selector::MinExtensionSupport => cands
                .iter()
                .map(|&e| (v.support_after(e, usize::MAX), e))
                .min()
                .map(|(_, e)| e),
            Selector::MaxExtensionSupport => cands
                .iter()
                .map(|&e| (std::cmp::Reverse(v.support_after(e, usize::MAX)), e))
                .min()
                .map(|(_, e)| e),
        }
    }
}

impl<S: StateManager, P: PatternVar<S>> BranchingHeuristic<S> for PatternBranching<P> {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let v = vars
            .struct_var::<P>(self.var)
            .expect("PatternBranching: the variable has another type");
        if !v.is_fixed() {
            if self.terminate_first && v.termination_open() {
                return Some(Decision {
                    var_id: self.var,
                    value: 0,
                    kind: DecisionKind::Refine(OP_TERMINATE),
                });
            }
            let e = self.select(v)?;
            return Some(Decision {
                var_id: self.var,
                value: i64::from(e),
                kind: if self.commit_first {
                    DecisionKind::Refine(OP_COMMIT)
                } else {
                    DecisionKind::Refute(OP_COMMIT)
                },
            });
        }
        vars.int_vars().find(|x| !x.is_fixed()).map(|x| Decision {
            var_id: x.id(),
            value: x.min(),
            kind: DecisionKind::Assign,
        })
    }
}

/// Several branchings tried in order, for models with more than one
/// pattern variable: the next decision is the first refinement decision
/// (any decision other than an integer `Assign`) of the first part that has
/// one, else the decision of the [`finally`](Self::finally) heuristic, if
/// any. A [`PatternBranching`] whose variable is fixed falls back to
/// assigning integer variables; in a chain that fallback is skipped, so the
/// next pattern variable is branched on first.
///
/// The failure, impact and restart notifications are forwarded to every
/// part.
pub struct BranchingChain<S: StateManager> {
    parts: Vec<Box<dyn BranchingHeuristic<S>>>,
    last: Option<Box<dyn BranchingHeuristic<S>>>,
}

impl<S: StateManager> Default for BranchingChain<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> BranchingChain<S> {
    /// The empty chain (it branches on nothing).
    pub fn new() -> Self {
        BranchingChain {
            parts: Vec::new(),
            last: None,
        }
    }

    /// Append `h`; its integer `Assign` decisions are skipped.
    pub fn then(mut self, h: impl BranchingHeuristic<S> + 'static) -> Self {
        self.parts.push(Box::new(h));
        self
    }

    /// After every part, take any decision of `h` (e.g. a static order on
    /// the remaining integer variables). Replaces a previous `finally`.
    pub fn finally(mut self, h: impl BranchingHeuristic<S> + 'static) -> Self {
        self.last = Some(Box::new(h));
        self
    }

    fn each(&mut self, mut f: impl FnMut(&mut dyn BranchingHeuristic<S>)) {
        for h in self.parts.iter_mut().chain(self.last.as_mut()) {
            f(h.as_mut());
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for BranchingChain<S> {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        self.parts
            .iter_mut()
            .find_map(|h| {
                h.next_decision(vars, sm)
                    .filter(|d| d.kind != DecisionKind::Assign)
            })
            .or_else(|| self.last.as_mut()?.next_decision(vars, sm))
    }

    fn on_failure(&mut self, prop: Option<yanju_core::PropId>, decision: Option<&Decision>) {
        self.each(|h| h.on_failure(prop, decision));
    }

    fn wants_impacts(&self) -> bool {
        self.parts
            .iter()
            .chain(self.last.as_ref())
            .any(|h| h.wants_impacts())
    }

    fn on_decision_impact(&mut self, decision: &Decision, impact: yanju_core::DecisionImpact) {
        self.each(|h| h.on_decision_impact(decision, impact));
    }

    fn on_restart(&mut self) {
        self.each(|h| h.on_restart());
    }
}

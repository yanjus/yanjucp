// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic AND/OR search with caching, branch-and-bound and a deadline, built
//! on the manual node API of [`Solver`] (`push_node` / `apply` / `propagate` /
//! `pop_node`). Modelled on the decision-tree AND/OR search of OscaR
//! (<https://bitbucket.org/oscarlib/oscar>; `search` / `searchNoMin` /
//! `searchNoCache`), but domain-agnostic. The AND/OR search with caching
//! and upper-bound pruning for optimal decision trees is from H. Verhaeghe,
//! S. Nijssen, G. Pesant, C.-G. Quimper, P. Schaus, "Learning optimal
//! decision trees using constraint programming", Constraints 25(3-4), 2020,
//! <https://doi.org/10.1007/s10601-020-09312-3>.
//!
//! * An **OR node** (`P::Node`) is a sub-problem described by the current
//!   solver state. It picks a choice variable ([`AndOrProblem::choice`]) and
//!   tries its values; each value is assigned and propagated in a pushed node.
//! * Each value yields an [`Expansion`]: a leaf cost, or a fixed cost plus
//!   independent **AND children** (OR nodes solved one after the other in the
//!   same solver state) whose optimal costs add up.
//! * The best value (minimum cost) is the node's answer; the solution is
//!   rebuilt with [`AndOrProblem::combine`] from the children's solutions.
//!
//! **Costs must be non-negative** when bound pruning is on. **Upper bounds are
//! exclusive**: a node only looks for a cost `< ub`. The cache stores only
//! completed (optimal) node results, keyed by [`AndOrProblem::key`]; a lookup
//! answers any bound. Results of a timed-out search are never cached.
//!
//! **Recursion**: one native stack frame set per nested OR node, so the depth
//! is bounded by the problem structure (e.g. tree depth), not by the number
//! of values. Keep it modest (a few thousand levels at most).

use std::{
    collections::HashMap,
    hash::Hash,
    time::{Duration, Instant},
};

use crate::util::min_limit;
use yanju_core::{state::StateManager, variables::VarId, Decision, PropagResult, Solver};

/// What a chosen value of an OR node leads to.
#[derive(Debug, Clone)]
pub enum Expansion<N, Sol> {
    /// Terminal: total `cost` and its `solution`.
    Leaf { cost: i64, solution: Sol },
    /// `cost` (paid by this node itself) plus the costs of `children`, each
    /// an independent sub-problem solved optimally.
    And { cost: i64, children: Vec<N> },
}

/// A problem solvable by [`and_or_search`]. `S` is the solver's state manager.
pub trait AndOrProblem<S: StateManager> {
    /// Handle of an OR node (the solver state at the node is what matters).
    type Node;
    /// Cache key: must determine the node's optimal cost and solution.
    type Key: Hash + Eq;
    /// Solution of a node (e.g. a tree), built from children's solutions.
    type Solution: Clone;

    /// Cache key of `node`, computed from the current (propagated) state.
    fn key(&mut self, solver: &Solver<S>, node: &Self::Node) -> Self::Key;

    /// The choice variable of `node` and the values to try, in order.
    /// Values outside the current domain simply fail.
    fn choice(&mut self, solver: &Solver<S>, node: &Self::Node) -> (VarId, Vec<i64>);

    /// Bound pruning hook (OscaR's `smaller(miniSum, cost_best)`): called in
    /// the pushed node before the assignment, only when bounds are enabled,
    /// with the exclusive upper bound `ub` (only if finite). Post any
    /// objective cut here; return `Failure` if the node cannot beat `ub`.
    fn bound(&mut self, _solver: &mut Solver<S>, _node: &Self::Node, _ub: i64) -> PropagResult {
        PropagResult::NoChange
    }

    /// Outcome of `value` once assigned and propagated (the solver is in the
    /// pushed node).
    fn expand(
        &mut self,
        solver: &Solver<S>,
        node: &Self::Node,
        value: i64,
    ) -> Expansion<Self::Node, Self::Solution>;

    /// Solution of `node` for `value` from its children's solutions (same
    /// order as the `And` children; called while still inside the node).
    fn combine(
        &mut self,
        solver: &Solver<S>,
        node: &Self::Node,
        value: i64,
        children: Vec<Self::Solution>,
    ) -> Self::Solution;
}

/// Search options (OscaR variants: default `search`, `searchNoMin` =
/// `bound: false`, `searchNoCache` = `cache: false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AndOrConfig {
    /// Memoise optimal sub-problem results.
    pub cache: bool,
    /// Pass upper bounds down and prune (needs non-negative costs).
    pub bound: bool,
    /// Wall-clock limit for the whole search.
    pub time_limit: Option<Duration>,
}

impl Default for AndOrConfig {
    fn default() -> Self {
        AndOrConfig {
            cache: true,
            bound: true,
            time_limit: None,
        }
    }
}

/// Counters of one search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AndOrStats {
    /// OR nodes visited (cache hits included).
    pub nodes: u64,
    pub cache_hits: u64,
    /// Entries in the cache at the end.
    pub cache_entries: usize,
    /// The deadline (or solver cancel flag) stopped the search: the result is
    /// the best found, not proven optimal.
    pub timed_out: bool,
}

/// Result of [`and_or_search`]. `cost`/`solution` are `None` when no solution
/// was found (infeasible, or timed out before the first one).
#[derive(Debug, Clone)]
pub struct AndOrResult<Sol> {
    pub cost: Option<i64>,
    pub solution: Option<Sol>,
    pub stats: AndOrStats,
}

struct Search<'a, S: StateManager, P: AndOrProblem<S>> {
    solver: &'a mut Solver<S>,
    problem: &'a mut P,
    config: AndOrConfig,
    deadline: Option<Instant>,
    cache: HashMap<P::Key, (i64, P::Solution)>,
    stats: AndOrStats,
}

/// Solve the AND/OR problem rooted at `root` for the minimum cost. The solver
/// must be at the state of `root` (root fix-point already propagated by the
/// caller); it is left at the same depth with every domain restored. When
/// `config.time_limit` is given, the solver's deadline is tightened to it
/// for the search and the caller's deadline is restored afterwards.
pub fn and_or_search<S: StateManager, P: AndOrProblem<S>>(
    solver: &mut Solver<S>,
    problem: &mut P,
    root: P::Node,
    config: &AndOrConfig,
) -> AndOrResult<P::Solution> {
    let outer = solver.deadline();
    // An unrepresentable deadline (e.g. `Duration::MAX`) means no limit.
    let deadline = min_limit(
        config
            .time_limit
            .and_then(|d| Instant::now().checked_add(d)),
        outer,
    );
    if config.time_limit.is_some() {
        solver.set_deadline(deadline);
    }
    let mut s = Search {
        solver,
        problem,
        config: *config,
        deadline,
        cache: HashMap::new(),
        stats: AndOrStats::default(),
    };
    let best = s.or_node(&root, i64::MAX);
    s.stats.cache_entries = s.cache.len();
    let stats = s.stats;
    if config.time_limit.is_some() {
        s.solver.set_deadline(outer);
    }
    let (cost, solution) = best.unzip();
    AndOrResult {
        cost,
        solution,
        stats,
    }
}

impl<S: StateManager, P: AndOrProblem<S>> Search<'_, S, P> {
    fn stop(&mut self) -> bool {
        if !self.stats.timed_out
            && (self.solver.interrupted().is_some()
                || self.deadline.is_some_and(|d| Instant::now() >= d))
        {
            self.stats.timed_out = true;
        }
        self.stats.timed_out
    }

    /// Best `(cost, solution)` of `node` with `cost < ub`, if any.
    fn or_node(&mut self, node: &P::Node, ub: i64) -> Option<(i64, P::Solution)> {
        if self.stop() {
            return None;
        }
        self.stats.nodes += 1;
        let key = if self.config.cache {
            let k = self.problem.key(self.solver, node);
            if let Some((c, sol)) = self.cache.get(&k) {
                self.stats.cache_hits += 1;
                return (*c < ub).then(|| (*c, sol.clone()));
            }
            Some(k)
        } else {
            None
        };
        let (var, values) = self.problem.choice(self.solver, node);
        let mut best_ub = ub;
        let mut best: Option<(i64, P::Solution)> = None;
        for v in values {
            if self.stop() {
                break;
            }
            if let Some(r) = self.try_value(node, var, v, best_ub) {
                best_ub = r.0;
                best = Some(r);
            }
        }
        if let (Some(k), Some(b), false) = (key, &best, self.stats.timed_out) {
            self.cache.insert(k, b.clone());
        }
        best
    }

    /// Assign `var = value` in a pushed node and return its result if
    /// `cost < ub`. Always pops.
    fn try_value(
        &mut self,
        node: &P::Node,
        var: VarId,
        value: i64,
        ub: i64,
    ) -> Option<(i64, P::Solution)> {
        self.solver.push_node();
        let r = self.value_in_node(node, var, value, ub);
        self.solver.pop_node();
        r
    }

    fn value_in_node(
        &mut self,
        node: &P::Node,
        var: VarId,
        value: i64,
        ub: i64,
    ) -> Option<(i64, P::Solution)> {
        let bounded = self.config.bound && ub < i64::MAX;
        if bounded && self.problem.bound(self.solver, node, ub) == PropagResult::Failure {
            return None;
        }
        let d = Decision::assign(var, value);
        if self.solver.apply(&d) == PropagResult::Failure
            || self.solver.propagate() == PropagResult::Failure
        {
            return None;
        }
        match self.problem.expand(self.solver, node, value) {
            Expansion::Leaf { cost, solution } => (cost < ub).then_some((cost, solution)),
            Expansion::And { cost, children } => {
                let mut total = cost;
                let mut sols = Vec::with_capacity(children.len());
                for c in &children {
                    if bounded && total >= ub {
                        return None;
                    }
                    let child_ub = if bounded { ub - total } else { i64::MAX };
                    let (cc, cs) = self.or_node(c, child_ub)?;
                    total = total.saturating_add(cc);
                    sols.push(cs);
                }
                if total >= ub {
                    return None;
                }
                let sol = self.problem.combine(self.solver, node, value, sols);
                Some((total, sol))
            }
        }
    }
}

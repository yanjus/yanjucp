// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Large Neighbourhood Search: neighbourhoods, adaptive scheme, `LnsStrategy`.
//! See specs.md § Feature 3 — Search strategies.
//! Unit tests: #[cfg(test)] at bottom.
//!
//! One LNS iteration keeps part of the incumbent fixed (`Solver::minimize_with_fixed`)
//! and lets the solver search the rest for a strictly better solution. Which
//! variables are released is chosen by a [`Neighbourhood`]; several of them can
//! be combined, the strategy picks one per iteration by roulette wheel over
//! weights learnt from past improvements, and adapts both the neighbourhood
//! size and the repair node limit (see [`LnsStrategy::solve`]).
//!
//! Large Neighbourhood Search is from P. Shaw, "Using constraint
//! programming and local search methods to solve vehicle routing problems",
//! CP 1998, <https://doi.org/10.1007/3-540-49481-2_30>. The roulette-wheel
//! choice among several neighbourhoods with weights learnt from past
//! improvements follows the adaptive LNS of S. Ropke, D. Pisinger, "An
//! adaptive large neighborhood search heuristic for the pickup and delivery
//! problem with time windows", Transportation Science 40(4), 2006. The
//! repair node limits follow the Luby sequence of M. Luby, A. Sinclair,
//! D. Zuckerman, "Optimal speedup of Las Vegas algorithms", Information
//! Processing Letters 47(4), 1993,
//! <https://doi.org/10.1016/0020-0190(93)90029-9>.
//!
//! Original technique of J. O. R. Aoga (YAnJu); no published reference:
//! the neighbourhood-size rule (grow on an exhausted repair, shrink on a
//! node-limited one, see [`LnsStrategy::adaptive`]) and the
//! `ConstraintGraph` and `ValueWindow` neighbourhoods.

use std::{cmp::Reverse, collections::BinaryHeap, fmt, sync::Arc, time::Instant};

use yanju_core::{
    solver::{SolveResult, SolveStats, SolveStatus, Solver},
    state::StateManager,
    variables::{Assignment, VarId, Variable},
};

use crate::heuristics::SplitMix64;
use crate::strategies::{ConfigGuard, RestartStrategy};
use crate::util::{min_limit, time_left};

/// What a [`Neighbourhood`] sees when it chooses the variables to release.
pub struct LnsContext<'a> {
    /// Candidate variables: the ones LNS fixes or releases (see
    /// [`LnsStrategy::decision_vars`]). Every variable *not* chosen by the
    /// neighbourhood is fixed to its incumbent value.
    pub vars: &'a [VarId],
    /// The incumbent (best solution so far); contains every candidate.
    pub incumbent: &'a Assignment,
    /// Objective value of the incumbent.
    pub objective: i64,
    /// Target number of candidates to release, in `1..=vars.len()` (0 only
    /// when there are no candidates). Derived from [`LnsContext::fraction`].
    pub relax: usize,
    /// Current destroy fraction of this neighbourhood, in `(0, 1]`.
    pub fraction: f64,
    /// `pos[v.0]` = index of `v` in `vars`, `u32::MAX` if not a candidate.
    pos: &'a [u32],
    graph: &'a Graph,
}

impl LnsContext<'_> {
    /// Whether `v` is a candidate variable.
    pub fn is_candidate(&self, v: VarId) -> bool {
        self.pos.get(v.0 as usize).is_some_and(|&p| p != u32::MAX)
    }

    /// Build a context over `vars` and run `f` on it, e.g. to unit-test a
    /// custom [`Neighbourhood`] outside a solve; `incumbent` must hold a value
    /// for every candidate. `relax` is derived from
    /// `fraction` exactly as [`LnsStrategy::solve`] does (fraction clamped
    /// into `(0, 1]`). The built-in `ConstraintGraph` neighbourhood sees no
    /// constraints in such a context.
    pub fn scoped<R>(
        vars: &[VarId],
        incumbent: &Assignment,
        objective: i64,
        fraction: f64,
        f: impl FnOnce(&LnsContext<'_>) -> R,
    ) -> R {
        let n_ids = vars.iter().map(|v| v.0 as usize + 1).max().unwrap_or(0);
        let pos = candidate_index(vars, n_ids);
        let fraction = if fraction.is_nan() {
            1.0
        } else {
            fraction.clamp(f64::MIN_POSITIVE, 1.0)
        };
        let graph = Graph::default();
        let ctx = LnsContext {
            vars,
            incumbent,
            objective,
            relax: relax_count(fraction, vars.len()),
            fraction,
            pos: &pos,
            graph: &graph,
        };
        f(&ctx)
    }
}

/// `pos[v.0]` = index of `v` in `vars`, `u32::MAX` for the other ids below
/// `n_ids` (which must exceed every id of `vars`).
fn candidate_index(vars: &[VarId], n_ids: usize) -> Vec<u32> {
    let mut pos = vec![u32::MAX; n_ids];
    for (i, v) in vars.iter().enumerate() {
        pos[v.0 as usize] = i as u32;
    }
    pos
}

/// Roulette wheel: index `k` drawn with probability `weights[k] / Σ weights`
/// (one `rng.unit_f64()` draw; the last index absorbs rounding).
fn roulette(weights: &[f64], rng: &mut SplitMix64) -> usize {
    let mut x = rng.unit_f64() * weights.iter().sum::<f64>();
    for (i, &w) in weights.iter().enumerate() {
        if x < w {
            return i;
        }
        x -= w;
    }
    weights.len() - 1
}

/// Replace the incumbent by the improving solution `sol` of a repair whose
/// result reported `objective_value`.
fn adopt(
    best: &mut Assignment,
    best_obj: &mut Option<i64>,
    obj: VarId,
    objective_value: Option<i64>,
    sol: Assignment,
) {
    *best_obj = objective_value.or_else(|| sol.get(&obj).copied());
    *best = sol;
}

/// Candidates released for `fraction` of `n`: rounded, at least 1 (if any), at most `n`.
fn relax_count(fraction: f64, n: usize) -> usize {
    ((fraction * n as f64).round() as usize).clamp(n.min(1), n)
}

/// A destroy operator: picks the variables to release in one LNS iteration.
///
/// Implementations must be deterministic given the `rng` stream (LNS runs are
/// reproducible for a seed). Pushing non-candidates or duplicates into `out`
/// is harmless (they are ignored); pushing more or fewer than
/// [`LnsContext::relax`] variables is allowed (the size is only a target).
/// Called once per iteration, outside the propagation loop.
pub trait Neighbourhood: Send + Sync {
    /// Short name (reports, debugging).
    fn name(&self) -> &str;
    /// Push the variables to release into `out` (empty on entry).
    fn relax(&self, ctx: &LnsContext<'_>, rng: &mut SplitMix64, out: &mut Vec<VarId>);
}

/// Neighbourhoods available to [`LnsStrategy`].
#[derive(Clone)]
pub enum LnsNeighbourhood {
    /// A uniformly random subset of the candidates.
    Random,
    /// A contiguous block of the candidate order (creation order, or the
    /// order of [`LnsStrategy::decision_vars`]), at a random offset. Models
    /// usually create related variables together (marks, the tasks of a job).
    Block,
    /// Constraint-graph neighbourhood: grow a region from a random candidate
    /// through the constraint scopes, expanding via the smallest constraints
    /// first (ties broken at random), so variables linked by small (tight)
    /// constraints are released together and large global constraints are
    /// crossed last. Restarts from another random candidate when a component
    /// is exhausted.
    ConstraintGraph,
    /// The candidates whose incumbent values form a contiguous window of the
    /// value order (e.g. all tasks starting in a time window of a schedule).
    ValueWindow,
    /// A user-supplied neighbourhood (e.g. problem-specific removal).
    Custom(Arc<dyn Neighbourhood>),
}

impl LnsNeighbourhood {
    /// The default set: `Random`, `Block`, `ConstraintGraph`, `ValueWindow`.
    pub fn defaults() -> Vec<LnsNeighbourhood> {
        vec![
            LnsNeighbourhood::Random,
            LnsNeighbourhood::Block,
            LnsNeighbourhood::ConstraintGraph,
            LnsNeighbourhood::ValueWindow,
        ]
    }

    /// Short name (`"random"`, `"block"`, `"graph"`, `"value"` or the custom name).
    pub fn name(&self) -> &str {
        match self {
            LnsNeighbourhood::Random => "random",
            LnsNeighbourhood::Block => "block",
            LnsNeighbourhood::ConstraintGraph => "graph",
            LnsNeighbourhood::ValueWindow => "value",
            LnsNeighbourhood::Custom(n) => n.name(),
        }
    }

    fn relax(&self, ctx: &LnsContext<'_>, rng: &mut SplitMix64, out: &mut Vec<VarId>) {
        let (vars, r) = (ctx.vars, ctx.relax.min(ctx.vars.len()));
        if r == 0 {
            return;
        }
        match self {
            LnsNeighbourhood::Random => {
                let mut idx: Vec<usize> = (0..vars.len()).collect();
                for i in 0..r {
                    let j = i + rng.below((idx.len() - i) as u64) as usize;
                    idx.swap(i, j);
                    out.push(vars[idx[i]]);
                }
            }
            LnsNeighbourhood::Block => {
                let s = rng.below((vars.len() - r + 1) as u64) as usize;
                out.extend_from_slice(&vars[s..s + r]);
            }
            LnsNeighbourhood::ValueWindow => {
                let mut order: Vec<(i64, u64, u32)> = vars
                    .iter()
                    .map(|&v| (ctx.incumbent[&v], rng.next_u64(), v.0))
                    .collect();
                order.sort_unstable();
                let s = rng.below((vars.len() - r + 1) as u64) as usize;
                out.extend(order[s..s + r].iter().map(|&(_, _, v)| VarId(v)));
            }
            LnsNeighbourhood::ConstraintGraph => ctx.graph.grow(ctx, r, rng, out),
            LnsNeighbourhood::Custom(n) => n.relax(ctx, rng, out),
        }
    }
}

impl fmt::Debug for LnsNeighbourhood {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LnsNeighbourhood::Custom(n) => write!(f, "Custom({:?})", n.name()),
            other => f.write_str(match other {
                LnsNeighbourhood::Random => "Random",
                LnsNeighbourhood::Block => "Block",
                LnsNeighbourhood::ConstraintGraph => "ConstraintGraph",
                _ => "ValueWindow",
            }),
        }
    }
}

/// Variable-constraint incidence, built once per `solve` (only if a
/// `ConstraintGraph` neighbourhood is used).
#[derive(Default)]
struct Graph {
    /// Per variable id: indices of the constraints whose scope contains it.
    var_cons: Vec<Vec<u32>>,
    scopes: Vec<Vec<VarId>>,
}

impl Graph {
    fn new<'s>(scopes: impl Iterator<Item = &'s [VarId]>, n_ids: usize) -> Self {
        let scopes: Vec<Vec<VarId>> = scopes.map(<[VarId]>::to_vec).collect();
        let mut var_cons = vec![Vec::new(); n_ids];
        for (c, sc) in scopes.iter().enumerate() {
            for v in sc {
                if let Some(l) = var_cons.get_mut(v.0 as usize) {
                    if l.last() != Some(&(c as u32)) {
                        l.push(c as u32);
                    }
                }
            }
        }
        Graph { var_cons, scopes }
    }

    /// Prim-like growth: pop the variable reached through the smallest
    /// constraint (random tie-break), release it if it is a candidate, expand
    /// each of its constraints once.
    fn grow(&self, ctx: &LnsContext<'_>, r: usize, rng: &mut SplitMix64, out: &mut Vec<VarId>) {
        let n_ids = self.var_cons.len().max(ctx.pos.len());
        let mut seen = vec![false; n_ids];
        let mut expanded = vec![false; self.scopes.len()];
        let mut heap: BinaryHeap<Reverse<(usize, u64, u32)>> = BinaryHeap::new();
        let mut count = 0;
        while count < r {
            let Some(Reverse((_, _, v))) = heap.pop() else {
                // New seed: a random candidate not yet reached.
                let n = ctx.vars.len();
                let s = rng.below(n as u64) as usize;
                let Some(v) = (0..n)
                    .map(|i| ctx.vars[(s + i) % n])
                    .find(|v| !seen[v.0 as usize])
                else {
                    break;
                };
                heap.push(Reverse((0, 0, v.0)));
                continue;
            };
            if std::mem::replace(&mut seen[v as usize], true) {
                continue;
            }
            if ctx.is_candidate(VarId(v)) {
                out.push(VarId(v));
                count += 1;
            }
            for &c in self.var_cons.get(v as usize).map_or(&[][..], Vec::as_slice) {
                if std::mem::replace(&mut expanded[c as usize], true) {
                    continue;
                }
                let sc = &self.scopes[c as usize];
                for u in sc {
                    if !seen.get(u.0 as usize).copied().unwrap_or(true) {
                        heap.push(Reverse((sc.len(), rng.next_u64(), u.0)));
                    }
                }
            }
        }
    }
}

/// Large Neighbourhood Search: destroy part of a solution, repair with DFS.
///
/// `#[non_exhaustive]`: build it with [`LnsStrategy::new`] and set
/// fields, so new options can be added without breaking callers. The search
/// stops at the solver's node/time limits, after `max_iterations`, when a
/// repair proves the incumbent optimal, or when a repair is interrupted from
/// outside (the solver's cancel flag).
#[non_exhaustive]
pub struct LnsStrategy {
    /// Initial fraction of the candidates released per iteration (each
    /// neighbourhood then adapts its own fraction if [`Self::adaptive`]).
    /// Any value is accepted: NaN and out-of-range values are clamped so at
    /// least one and at most all candidates are released.
    pub destroy_fraction: f64,
    pub max_iterations: u64,
    /// Node limit of one repair search (`None` = only the total budget).
    /// With [`Self::adaptive`] it is the *base* limit, scaled by the Luby
    /// sequence of the number of iterations since the last improvement.
    /// Values below [`Self::MIN_REPAIR_NODES`] are raised to it.
    pub repair_node_limit: Option<u64>,
    /// Seed of the neighbourhood-selection RNG (splitmix64).
    pub seed: u64,
    /// Adapt the neighbourhood sizes and repair limits (default `true`):
    /// a repair that exhausts its neighbourhood without improving grows that
    /// neighbourhood's fraction by [`Self::GROW`], one stopped by its node
    /// limit shrinks it by [`Self::SHRINK`] (bounds: at least one candidate,
    /// at most all of them); repair limits follow `base * luby(k)` where `k-1`
    /// iterations have passed since the last improvement, capped at
    /// [`Self::max_repair_scale`]. `false`: every
    /// iteration uses `destroy_fraction` and `repair_node_limit` unchanged.
    pub adaptive: bool,
    /// Neighbourhoods to use; empty = [`LnsNeighbourhood::defaults`]. One is
    /// picked per iteration by roulette wheel on weights `w <- 0.8 w + 0.2 r`
    /// (`r = 1` on improvement, else 0; floor 0.05), all starting at 1.
    pub neighbourhoods: Vec<LnsNeighbourhood>,
    /// Variables LNS fixes or releases. `None` (default): every integer
    /// variable except the objective whose root domain is not a singleton.
    /// Giving only the decision variables (e.g. successors, start times)
    /// lets the repair recompute auxiliary variables instead of having them
    /// pinned at their incumbent values, which usually makes neighbourhoods
    /// far more effective. Unknown ids and the objective are ignored.
    pub decision_vars: Option<Vec<VarId>>,
    /// Largest Luby factor applied to `repair_node_limit` when adaptive
    /// (default [`Self::DEFAULT_MAX_REPAIR_SCALE`]; 0 is treated as 1 = no
    /// growth). Large values let long repairs finish (and prove a full
    /// neighbourhood exhausted); small ones bound the cost of an iteration.
    pub max_repair_scale: u64,
}

impl LnsStrategy {
    /// Fraction growth factor after a repair that exhausted its neighbourhood.
    pub const GROW: f64 = 1.25;
    /// Fraction shrink factor after a repair stopped by its node limit.
    pub const SHRINK: f64 = 1.1;
    /// Weight floor of the neighbourhood roulette.
    const MIN_WEIGHT: f64 = 0.05;
    /// Share of a neighbourhood weight kept after each of its iterations.
    const WEIGHT_DECAY: f64 = 0.8;
    /// Share given to the latest reward (1 on improvement, else 0).
    const WEIGHT_REWARD: f64 = 0.2;
    /// Smallest repair node limit actually used (see `repair_node_limit`).
    pub const MIN_REPAIR_NODES: u64 = 2;
    /// Default of [`Self::max_repair_scale`].
    pub const DEFAULT_MAX_REPAIR_SCALE: u64 = 16;

    /// Adaptive LNS over the default neighbourhoods and candidate set.
    ///
    /// # Panics
    /// If `destroy_fraction` is not strictly between 0.0 and 1.0 (NaN included).
    pub fn new(destroy_fraction: f64, max_iterations: u64) -> Self {
        assert!(
            destroy_fraction > 0.0 && destroy_fraction < 1.0,
            "LNS destroy_fraction must be in (0, 1), got {destroy_fraction}"
        );
        LnsStrategy {
            destroy_fraction,
            max_iterations,
            repair_node_limit: None,
            seed: 0x5EED,
            adaptive: true,
            neighbourhoods: Vec::new(),
            decision_vars: None,
            max_repair_scale: Self::DEFAULT_MAX_REPAIR_SCALE,
        }
    }

    /// Minimise `obj` by LNS.
    ///
    /// 1. A first solution is found with a plain `solve()` (not `minimize`,
    ///    which would already prove optimality and leave nothing to improve);
    ///    its objective is read from the assignment. If this is not `Sat` its
    ///    result is returned as is (`Unsat` is a proof; `Unknown`/`Timeout`
    ///    mean the budget ran out).
    /// 2. For up to `max_iterations` rounds: pick a neighbourhood (roulette,
    ///    see [`Self::neighbourhoods`]), let it choose about
    ///    `fraction * |candidates|` candidates to release, keep every other
    ///    candidate at its incumbent value and repair with
    ///    `minimize_with_fixed(obj, kept, Some(incumbent))` under the repair
    ///    node limit. A `Sat` repair replaces the incumbent; sizes and limits
    ///    adapt as described in [`Self::adaptive`]. If a repair with *nothing*
    ///    fixed proves `Unsat`, the incumbent is optimal and the loop stops early.
    ///
    /// The solver's node/time limits are a *total* budget over all phases.
    /// Returns `Sat` with the best solution, its `objective_value` and
    /// statistics accumulated over every call. The solver config is restored
    /// afterwards, even on panic. LNS is incomplete: `Sat` does not prove
    /// optimality: `stats.interrupted` is `false` only when the returned
    /// solution is proven optimal (see [`Self::solve_with_proof`]).
    /// Deterministic for a given `seed` (when the time limit does not bind).
    pub fn solve<S: StateManager>(&self, solver: &mut Solver<S>, obj: VarId) -> SolveResult {
        self.solve_with_proof(solver, obj).0
    }

    /// Like [`LnsStrategy::solve`], also telling whether the returned
    /// solution was **proven optimal**: a repair with nothing fixed was
    /// searched exhaustively (not stopped by a limit) and found nothing
    /// better. `false` means "not proven", not "not optimal".
    pub fn solve_with_proof<S: StateManager>(
        &self,
        solver: &mut Solver<S>,
        obj: VarId,
    ) -> (SolveResult, bool) {
        let start = Instant::now();
        let mut proven = false;
        let mut g = ConfigGuard::new(solver);
        let (node_total, time_total) = (g.saved.node_limit, g.saved.time_limit_ms);
        let mut total = SolveStats::default();

        g.set_limits(node_total, time_total);
        let first = g.solve();
        total.merge(&first.stats);
        let mut best = match first {
            SolveResult {
                status: SolveStatus::Sat,
                solution: Some(sol),
                ..
            } => sol,
            other => {
                return (
                    SolveResult {
                        stats: total,
                        ..other
                    },
                    false,
                )
            }
        };
        let mut best_obj = best.get(&obj).copied();

        // ---- candidates and neighbourhoods ----------------------------------
        let vars: Vec<VarId> = match &self.decision_vars {
            Some(d) => {
                let mut seen = std::collections::HashSet::new();
                d.iter()
                    .copied()
                    .filter(|&v| v != obj && best.contains_key(&v) && seen.insert(v))
                    .collect()
            }
            None => g
                .store()
                .int_vars()
                .filter(|v| v.id() != obj && !v.is_fixed() && best.contains_key(&v.id()))
                .map(|v| v.id())
                .collect(),
        };
        let n_ids = g
            .store()
            .int_vars()
            .map(|v| v.id().0 as usize + 1)
            .max()
            .unwrap_or(0)
            .max(vars.iter().map(|v| v.0 as usize + 1).max().unwrap_or(0));
        let pos = candidate_index(&vars, n_ids);
        let hoods = if self.neighbourhoods.is_empty() {
            LnsNeighbourhood::defaults()
        } else {
            self.neighbourhoods.clone()
        };
        let graph = if hoods
            .iter()
            .any(|h| matches!(h, LnsNeighbourhood::ConstraintGraph))
        {
            Graph::new(g.constraint_scopes().map(|(_, s)| s), n_ids)
        } else {
            Graph::default()
        };
        let mut weights = vec![1.0f64; hoods.len()];
        let mut fractions = vec![self.destroy_fraction; hoods.len()];
        let min_fraction = if vars.is_empty() {
            1.0
        } else {
            (0.5 / vars.len() as f64).min(self.destroy_fraction)
        };
        let mut rng = SplitMix64::new(self.seed);
        let mut stamp = vec![u64::MAX; vars.len()];
        let mut relaxed = Vec::new();
        let mut fixed: Vec<(VarId, i64)> = Vec::with_capacity(vars.len());
        let mut since_improvement: u32 = 0;

        // No candidate to relax: every iteration would repeat the same full
        // search. Run it once with the remaining budget instead.
        if vars.is_empty() && self.max_iterations > 0 {
            if let Some(bo) = best_obj {
                let nodes_left = node_total.map(|l| l.saturating_sub(total.nodes));
                g.set_limits(nodes_left, time_left(start, time_total));
                let res = g.minimize_with_fixed(obj, &[], Some(bo));
                total.merge(&res.stats);
                match (res.status, res.solution) {
                    (SolveStatus::Sat, Some(sol)) => {
                        adopt(&mut best, &mut best_obj, obj, res.objective_value, sol);
                        // `minimize_with_fixed` runs to the optimum unless stopped.
                        proven = nodes_left.is_none_or(|l| res.stats.nodes < l)
                            && time_left(start, time_total) != Some(0);
                    }
                    (SolveStatus::Unsat, _) => proven = true,
                    _ => {}
                }
            }
        }

        for it in 0..self.max_iterations {
            if vars.is_empty() {
                break;
            }
            let Some(bo) = best_obj else { break };
            let nodes_left = node_total.map(|l| l.saturating_sub(total.nodes));
            let t_left = time_left(start, time_total);
            if nodes_left == Some(0) || t_left == Some(0) {
                break;
            }

            let k = roulette(&weights, &mut rng);
            let fraction = if self.adaptive {
                fractions[k]
            } else {
                self.destroy_fraction
            };
            let relax = relax_count(fraction, vars.len());
            let ctx = LnsContext {
                vars: &vars,
                incumbent: &best,
                objective: bo,
                relax,
                fraction,
                pos: &pos,
                graph: &graph,
            };
            relaxed.clear();
            hoods[k].relax(&ctx, &mut rng, &mut relaxed);
            for v in &relaxed {
                if let Some(&p) = pos.get(v.0 as usize).filter(|&&p| p != u32::MAX) {
                    stamp[p as usize] = it;
                }
            }
            fixed.clear();
            fixed.extend(
                vars.iter()
                    .zip(&stamp)
                    .filter(|&(_, &s)| s != it)
                    .map(|(&v, _)| (v, best[&v])),
            );

            let node_limit = min_limit(self.repair_budget(since_improvement), nodes_left);
            g.set_limits(node_limit, t_left);
            let res = g.minimize_with_fixed(obj, &fixed, Some(bo));
            total.merge(&res.stats);

            let mut improved = false;
            match (res.status, res.solution) {
                (SolveStatus::Sat, Some(sol)) => {
                    adopt(&mut best, &mut best_obj, obj, res.objective_value, sol);
                    improved = true;
                }
                // Nothing fixed and no improving solution: the incumbent is optimal.
                (SolveStatus::Unsat, _) if fixed.is_empty() => {
                    proven = true;
                    break;
                }
                (SolveStatus::Unsat, _) => {
                    fractions[k] = (fractions[k] * Self::GROW).min(1.0);
                }
                (SolveStatus::Timeout, _) => break,
                // Stopped before its own node budget (or without one): the
                // search was interrupted from outside (cancel flag).
                (SolveStatus::Unknown, _) if node_limit.is_none_or(|l| res.stats.nodes < l) => {
                    break
                }
                _ => {
                    // Stopped by the repair limit (or the total budget).
                    fractions[k] = (fractions[k] / Self::SHRINK).max(min_fraction);
                }
            }
            since_improvement = if improved {
                0
            } else {
                since_improvement.saturating_add(1)
            };
            let r = if improved { 1.0 } else { 0.0 };
            weights[k] =
                (Self::WEIGHT_DECAY * weights[k] + Self::WEIGHT_REWARD * r).max(Self::MIN_WEIGHT);
        }

        total.stamp_wall_time(start);
        // Repairs stop on their node limits by design: the LNS search as a
        // whole is complete only when it proved the incumbent optimal.
        total.interrupted = !proven;
        let res = SolveResult {
            status: SolveStatus::Sat,
            solution: Some(best),
            objective_value: best_obj,
            stats: total,
        };
        (res, proven)
    }

    /// Node limit of the next repair, before the total budget applies, after
    /// `since_improvement` iterations without improvement. At least
    /// [`Self::MIN_REPAIR_NODES`]: a limit of 0 or 1 never gets past the root
    /// and would spin without progress.
    fn repair_budget(&self, since_improvement: u32) -> Option<u64> {
        match self.repair_node_limit {
            Some(b) if self.adaptive => Some(
                b.max(Self::MIN_REPAIR_NODES).saturating_mul(
                    RestartStrategy::luby_sequence(since_improvement.saturating_add(1), 1)
                        .min(self.max_repair_scale.max(1)),
                ),
            ),
            r => r.map(|b| b.max(Self::MIN_REPAIR_NODES)),
        }
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Context over candidates `vars` (ids `0..n_ids`), incumbent `v -> value(v)`.
    fn with_ctx<R>(
        vars: &[VarId],
        n_ids: usize,
        value: impl Fn(VarId) -> i64,
        relax: usize,
        graph: &Graph,
        f: impl FnOnce(&LnsContext<'_>) -> R,
    ) -> R {
        let incumbent: Assignment = (0..n_ids as u32)
            .map(|i| (VarId(i), value(VarId(i))))
            .collect();
        let pos = candidate_index(vars, n_ids);
        let ctx = LnsContext {
            vars,
            incumbent: &incumbent,
            objective: 0,
            relax,
            fraction: relax as f64 / vars.len().max(1) as f64,
            pos: &pos,
            graph,
        };
        f(&ctx)
    }

    fn released(h: &LnsNeighbourhood, ctx: &LnsContext<'_>, seed: u64) -> Vec<VarId> {
        let mut out = Vec::new();
        h.relax(ctx, &mut SplitMix64::new(seed), &mut out);
        out
    }

    #[test]
    fn test_builtin_neighbourhoods_release_exactly_relax_distinct_candidates() {
        // Candidates: even ids of 0..20; a chain of binary constraints over all ids.
        let vars: Vec<VarId> = (0..20).step_by(2).map(VarId).collect();
        let scopes: Vec<Vec<VarId>> = (0..19).map(|i| vec![VarId(i), VarId(i + 1)]).collect();
        let graph = Graph::new(scopes.iter().map(Vec::as_slice), 20);
        for relax in [1, 3, 7, 10] {
            with_ctx(
                &vars,
                20,
                |v| i64::from(v.0 % 7),
                relax,
                &graph,
                |ctx| {
                    for h in LnsNeighbourhood::defaults() {
                        for seed in 0..20 {
                            let out = released(&h, ctx, seed);
                            let set: HashSet<VarId> = out.iter().copied().collect();
                            assert_eq!(out.len(), relax, "{h:?} relax {relax}");
                            assert_eq!(set.len(), relax, "{h:?} duplicates");
                            assert!(out.iter().all(|&v| ctx.is_candidate(v)), "{h:?}");
                        }
                    }
                },
            );
        }
    }

    #[test]
    fn test_block_is_contiguous_and_value_window_is_a_value_range() {
        let vars: Vec<VarId> = (0..12).map(VarId).collect();
        let graph = Graph::default();
        // Values: reverse order of ids.
        with_ctx(
            &vars,
            12,
            |v| 100 - i64::from(v.0),
            4,
            &graph,
            |ctx| {
                for seed in 0..30 {
                    let b = released(&LnsNeighbourhood::Block, ctx, seed);
                    assert!(b.windows(2).all(|w| w[1].0 == w[0].0 + 1), "{b:?}");
                    let mut vals: Vec<i64> = released(&LnsNeighbourhood::ValueWindow, ctx, seed)
                        .iter()
                        .map(|v| ctx.incumbent[v])
                        .collect();
                    vals.sort_unstable();
                    assert!(vals.windows(2).all(|w| w[1] == w[0] + 1), "{vals:?}");
                }
            },
        );
    }

    #[test]
    fn test_graph_neighbourhood_prefers_small_constraints() {
        // Two chains 0-1-2-3 and 4-5-6-7 linked by one big constraint over all
        // eight: growing 4 vars from any seed stays inside the seed's chain.
        let mut scopes: Vec<Vec<VarId>> = vec![(0..8).map(VarId).collect()];
        for c in [0u32, 4] {
            for i in c..c + 3 {
                scopes.push(vec![VarId(i), VarId(i + 1)]);
            }
        }
        let graph = Graph::new(scopes.iter().map(Vec::as_slice), 8);
        let vars: Vec<VarId> = (0..8).map(VarId).collect();
        with_ctx(
            &vars,
            8,
            |_| 0,
            4,
            &graph,
            |ctx| {
                for seed in 0..50 {
                    let out = released(&LnsNeighbourhood::ConstraintGraph, ctx, seed);
                    let chains: HashSet<u32> = out.iter().map(|v| v.0 / 4).collect();
                    assert_eq!(chains.len(), 1, "{out:?}");
                }
            },
        );
        // Asking for more than a component holds continues in another one.
        with_ctx(
            &vars,
            8,
            |_| 0,
            8,
            &graph,
            |ctx| {
                let out = released(&LnsNeighbourhood::ConstraintGraph, ctx, 1);
                assert_eq!(out.iter().copied().collect::<HashSet<_>>().len(), 8);
            },
        );
    }

    #[test]
    fn test_neighbourhoods_are_deterministic_for_a_seed() {
        let vars: Vec<VarId> = (0..30).map(VarId).collect();
        let scopes: Vec<Vec<VarId>> = (0..29).map(|i| vec![VarId(i), VarId(i + 1)]).collect();
        let graph = Graph::new(scopes.iter().map(Vec::as_slice), 30);
        with_ctx(
            &vars,
            30,
            |v| i64::from(v.0 * 7 % 11),
            9,
            &graph,
            |ctx| {
                for h in LnsNeighbourhood::defaults() {
                    assert_eq!(released(&h, ctx, 42), released(&h, ctx, 42), "{h:?}");
                }
            },
        );
    }

    #[test]
    fn test_empty_candidate_set_releases_nothing() {
        let graph = Graph::default();
        with_ctx(
            &[],
            0,
            |_| 0,
            0,
            &graph,
            |ctx| {
                for h in LnsNeighbourhood::defaults() {
                    assert!(released(&h, ctx, 1).is_empty(), "{h:?}");
                }
            },
        );
    }

    #[test]
    fn test_neighbourhood_names_and_debug() {
        let hoods = LnsNeighbourhood::defaults();
        let names: Vec<&str> = hoods.iter().map(LnsNeighbourhood::name).collect();
        assert_eq!(names, ["random", "block", "graph", "value"]);
        assert_eq!(
            format!("{:?}", LnsNeighbourhood::ConstraintGraph),
            "ConstraintGraph"
        );
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Search strategies: DFS, LNS (implemented in [`crate::lns`]), Restart, Portfolio.
//! See specs.md § Feature 3 — Search strategies.
//! Unit tests: #[cfg(test)] at bottom.

use std::{
    any::Any,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use crate::util::{min_limit, time_left};
use yanju_core::{
    solver::{SolveConfig, SolveResult, SolveStats, SolveStatus, Solver},
    state::StateManager,
};

fn is_definitive(status: &SolveStatus) -> bool {
    matches!(status, SolveStatus::Sat | SolveStatus::Unsat)
}

fn empty_result(status: SolveStatus) -> SolveResult {
    SolveResult {
        status,
        solution: None,
        objective_value: None,
        stats: SolveStats::default(),
    }
}

/// RAII guard: restores the solver's `SolveConfig` on drop (also on panic).
/// Derefs to the solver so strategies can keep using it normally.
pub(crate) struct ConfigGuard<'a, S: StateManager> {
    solver: &'a mut Solver<S>,
    pub(crate) saved: SolveConfig,
    /// A cancel flag was installed through the guard: cleared on drop.
    cancel_installed: bool,
}

impl<'a, S: StateManager> ConfigGuard<'a, S> {
    pub(crate) fn new(solver: &'a mut Solver<S>) -> Self {
        let saved = solver.config().clone();
        ConfigGuard {
            solver,
            saved,
            cancel_installed: false,
        }
    }

    /// Install `flag` on the solver; removed when the guard drops (also on
    /// panic). `Solver` has no getter for a flag the caller installed, so it
    /// is replaced for the duration and left cleared afterwards.
    fn install_cancel(&mut self, flag: Arc<AtomicBool>) {
        self.solver.set_cancel_flag(flag);
        self.cancel_installed = true;
    }

    /// Run config: the saved one with the given limits replaced.
    pub(crate) fn set_limits(&mut self, node_limit: Option<u64>, time_limit_ms: Option<u64>) {
        self.solver.set_config(SolveConfig {
            node_limit,
            time_limit_ms,
            ..self.saved.clone()
        });
    }
}

impl<S: StateManager> Deref for ConfigGuard<'_, S> {
    type Target = Solver<S>;
    fn deref(&self) -> &Solver<S> {
        self.solver
    }
}

impl<S: StateManager> DerefMut for ConfigGuard<'_, S> {
    fn deref_mut(&mut self) -> &mut Solver<S> {
        self.solver
    }
}

impl<S: StateManager> Drop for ConfigGuard<'_, S> {
    fn drop(&mut self) {
        if self.cancel_installed {
            self.solver.clear_cancel_flag();
        }
        self.solver.set_config(self.saved.clone());
    }
}

// ---- DFS ----------------------------------------------------------------

/// Plain depth-first search with backtracking.
pub struct DfsStrategy {
    pub node_limit: Option<u64>,
}

impl DfsStrategy {
    pub fn new() -> Self {
        DfsStrategy { node_limit: None }
    }
    pub fn with_node_limit(limit: u64) -> Self {
        DfsStrategy {
            node_limit: Some(limit),
        }
    }

    /// Run the solver's DFS. The strategy's node limit can only tighten the
    /// solver's own limit (the minimum applies). The solver's config is
    /// restored afterwards, even on panic.
    pub fn solve<S: StateManager>(&self, solver: &mut Solver<S>) -> SolveResult {
        let mut g = ConfigGuard::new(solver);
        let limit = min_limit(self.node_limit, g.saved.node_limit);
        let time = g.saved.time_limit_ms;
        g.set_limits(limit, time);
        g.solve()
    }
}

impl Default for DfsStrategy {
    fn default() -> Self {
        Self::new()
    }
}

// ---- LNS ----------------------------------------------------------------

pub use crate::lns::{LnsContext, LnsNeighbourhood, LnsStrategy, Neighbourhood};

// ---- Restart ------------------------------------------------------------

/// Restart strategy with configurable restart sequence.
pub enum RestartSequence {
    /// Geometric: limit multiplies by `factor` each restart (the geometric
    /// restart policy of T. Walsh, "Search in a small world", IJCAI 1999). `initial` is
    /// converted to `f64`, so values above 2^53 lose precision. An `initial`
    /// of 0 is treated as 1.
    Geometric { initial: u64, factor: f64 },
    /// Luby sequence: within a logarithmic factor of the optimal restart
    /// policy for a Las Vegas algorithm whose run-time distribution is
    /// unknown (M. Luby, A. Sinclair, D. Zuckerman, "Optimal speedup of Las
    /// Vegas algorithms", Information Processing Letters 47(4), 1993,
    /// <https://doi.org/10.1016/0020-0190(93)90029-9>). A `unit` of 0 is
    /// treated as 1.
    Luby { unit: u64 },
}

pub struct RestartStrategy {
    pub sequence: RestartSequence,
    pub max_restarts: Option<u32>,
    /// Optional cancellation flag. When `Some`, it is installed on the solver
    /// for the duration of `solve` (replacing any flag already set there, and
    /// clearing it afterwards) and checked between runs: once it is `true` the
    /// strategy returns `Unknown` at once, without the fallback DFS.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl RestartStrategy {
    /// Restart cap used when `max_restarts` is `None`.
    pub const DEFAULT_MAX_RESTARTS: u32 = 10_000;
    /// Smallest per-run node limit (the root node itself counts as a node).
    const MIN_RUN_LIMIT: u64 = 2;

    pub fn geometric(initial: u64, factor: f64) -> Self {
        RestartStrategy {
            sequence: RestartSequence::Geometric { initial, factor },
            max_restarts: None,
            cancel: None,
        }
    }

    pub fn luby(unit: u64) -> Self {
        RestartStrategy {
            sequence: RestartSequence::Luby { unit },
            max_restarts: None,
            cancel: None,
        }
    }

    /// Compute the i-th node limit in the Luby sequence (1-based; `i == 0` is
    /// treated as 1). Saturates at `u64::MAX` instead of overflowing.
    /// luby(1,1,2,1,1,2,4,1,1,2,1,1,2,4,8,...) × unit
    pub fn luby_sequence(i: u32, unit: u64) -> u64 {
        let mut i = u64::from(i.max(1));
        loop {
            // Smallest k with 2^k - 1 >= i.
            let k = u64::BITS - (i + 1).next_power_of_two().leading_zeros() - 1;
            if i + 1 == 1u64 << k {
                return (1u64 << (k - 1)).saturating_mul(unit);
            }
            i -= (1u64 << (k - 1)) - 1;
        }
    }

    /// Node limit of the `restart`-th run (0-based), at least
    /// [`Self::MIN_RUN_LIMIT`], or `None` on overflow.
    fn limit(&self, restart: u32) -> Option<u64> {
        let l = match self.sequence {
            RestartSequence::Luby { unit } => {
                let l = Self::luby_sequence(restart.checked_add(1)?, unit.max(1));
                (l != u64::MAX).then_some(l)?
            }
            RestartSequence::Geometric { initial, factor } => {
                let l = initial.max(1) as f64 * factor.powi(i32::try_from(restart).ok()?);
                // `u64::MAX as f64` rounds up to 2^64, hence `<`.
                (l.is_finite() && l >= 1.0 && l < u64::MAX as f64).then_some(l as u64)?
            }
        };
        Some(l.max(Self::MIN_RUN_LIMIT))
    }

    /// Solve with restarts: run 1, 2, ... each bounded by the sequence's node
    /// limit (run on the solver's *current* heuristic, so restarts only help if
    /// it is randomised/adaptive; `Solver::notify_restart` is called between
    /// runs). Stops at the first definitive answer. After `max_restarts`
    /// (default [`Self::DEFAULT_MAX_RESTARTS`]) runs, when the limit sequence
    /// overflows, or when a run stops without hitting any limit (a heuristic
    /// returning `None` with unfixed variables), falls back to one plain DFS
    /// under the remaining budget. The solver's node and time limits are
    /// *total* budgets across all runs. Statistics are accumulated (each run
    /// exactly once) and the solver config is restored, even on panic.
    /// If [`Self::cancel`] is set and raised, returns `Unknown` immediately
    /// (no fallback DFS), or the definitive result of a run that finished first.
    /// With `cancel` set, a flag the caller installed on the solver with
    /// `set_cancel_flag` is replaced for the duration and the solver has no
    /// flag afterwards (also on panic); the solver offers no getter to restore it.
    pub fn solve<S: StateManager>(&self, solver: &mut Solver<S>) -> SolveResult {
        let start = Instant::now();
        let mut g = ConfigGuard::new(solver);
        let (node_total, time_total) = (g.saved.node_limit, g.saved.time_limit_ms);
        let cap = self.max_restarts.unwrap_or(Self::DEFAULT_MAX_RESTARTS);
        let mut stats = SolveStats::default();
        let mut nodes_left = node_total;
        let mut last_status = SolveStatus::Unknown;
        let mut outcome = None;
        let cancelled = || {
            self.cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire))
        };
        if let Some(c) = &self.cancel {
            g.install_cancel(Arc::clone(c));
        }

        for r in 0..cap {
            if cancelled() {
                break;
            }
            let Some(mut limit) = self.limit(r) else {
                break;
            };
            if let Some(rem) = nodes_left {
                limit = limit.min(rem);
            }
            if nodes_left == Some(0) || time_left(start, time_total) == Some(0) {
                break;
            }
            g.set_limits(Some(limit), time_left(start, time_total));
            let res = g.solve();
            stats.merge(&res.stats);
            if let Some(rem) = nodes_left.as_mut() {
                *rem = rem.saturating_sub(res.stats.nodes);
            }
            // Sat/Unsat, or a time-out of the total wall-clock budget, ends the search.
            if is_definitive(&res.status) || res.status == SolveStatus::Timeout {
                outcome = Some(res);
                break;
            }
            last_status = res.status;
            if cancelled() {
                break;
            }
            // Unknown without reaching the node limit: the run stopped for
            // another reason (no decision / cancel); more restarts won't help.
            let hit_limit = res.stats.nodes >= limit;
            g.notify_restart();
            if !hit_limit {
                break;
            }
        }

        // The search is complete exactly when its last run is (a definitive
        // answer or the fallback DFS); stopping on a budget or a cancel
        // between runs leaves it interrupted.
        let (mut result, interrupted) = match outcome {
            Some(res) => {
                let interrupted = res.stats.interrupted;
                (res, interrupted)
            }
            None if cancelled() => (empty_result(SolveStatus::Unknown), true),
            None if nodes_left == Some(0) => (empty_result(last_status), true),
            None if time_left(start, time_total) == Some(0) => {
                (empty_result(SolveStatus::Timeout), true)
            }
            None => {
                // Cap reached, limit overflow or stalled run: plain DFS.
                g.set_limits(nodes_left, time_left(start, time_total));
                let res = g.solve();
                stats.merge(&res.stats);
                let interrupted = res.stats.interrupted;
                (res, interrupted)
            }
        };
        stats.stamp_wall_time(start);
        stats.interrupted = interrupted;
        result.stats = stats;
        result
    }
}

// ---- Portfolio ----------------------------------------------------------

/// Run multiple solver configurations in parallel; the first definitive
/// (`Sat`/`Unsat`) answer wins and cancels the others.
///
/// ```ignore
/// let result = PortfolioSolver::new(|i, cfg| build_model(i), configs).threads(8).solve();
/// ```
pub struct PortfolioSolver<S, F> {
    build: F,
    pub configs: Vec<SolveConfig>,
    pub threads: usize,
    _state: PhantomData<fn() -> S>,
}

impl<S, F> PortfolioSolver<S, F>
where
    S: StateManager,
    F: Fn(usize, &SolveConfig) -> Solver<S> + Sync,
{
    /// `build(i, &configs[i])` must create a fresh, fully modelled solver for
    /// config `i` (it may also pick a different heuristic per index). It is
    /// called on worker threads, so the solver itself never crosses threads.
    pub fn new(build: F, configs: Vec<SolveConfig>) -> Self {
        PortfolioSolver {
            build,
            configs,
            threads: 4,
            _state: PhantomData,
        }
    }

    pub fn threads(mut self, n: usize) -> Self {
        self.threads = n;
        self
    }

    /// Race one solver per config on `min(threads, configs)` workers (at least
    /// one). Each solver gets its config applied and a shared cancel flag; the
    /// first run to finish `Sat` or `Unsat` wins, sets the flag (running losers
    /// stop at their next node) and configs not yet started are skipped. If no
    /// run is definitive the first result in config order is returned
    /// (`Unknown` with empty statistics if there are no configs).
    ///
    /// A worker that panics (in `build` or in the search) raises the cancel
    /// flag so the other workers stop promptly. If another worker already
    /// produced `Sat`/`Unsat` that definitive result is returned and the panic
    /// is dropped; otherwise the panic payload of the lowest config index is
    /// re-raised with `resume_unwind` (message preserved).
    pub fn solve(&self) -> SolveResult {
        let cancel = Arc::new(AtomicBool::new(false));
        let next = AtomicUsize::new(0);
        let winner: Mutex<Option<SolveResult>> = Mutex::new(None);
        let others: Mutex<Vec<(usize, SolveResult)>> = Mutex::new(Vec::new());
        let panics: Mutex<Vec<(usize, Box<dyn Any + Send>)>> = Mutex::new(Vec::new());
        let workers = self.threads.max(1).min(self.configs.len());

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(cfg) = self.configs.get(i) else {
                        break;
                    };
                    if cancel.load(Ordering::Acquire) {
                        break;
                    }
                    let run = catch_unwind(AssertUnwindSafe(|| {
                        let mut solver = (self.build)(i, cfg);
                        solver.set_config(cfg.clone());
                        solver.set_cancel_flag(Arc::clone(&cancel));
                        solver.solve()
                    }));
                    let res = match run {
                        Ok(res) => res,
                        Err(payload) => {
                            // Stop the others now, keep the payload for later.
                            cancel.store(true, Ordering::Release);
                            panics
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push((i, payload));
                            break;
                        }
                    };
                    if is_definitive(&res.status) {
                        let mut w = winner.lock().unwrap_or_else(|e| e.into_inner());
                        if w.is_none() {
                            *w = Some(res);
                            cancel.store(true, Ordering::Release);
                        }
                    } else {
                        others
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((i, res));
                    }
                });
            }
        });

        if let Some(w) = winner.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return w;
        }
        let mut panicked = panics.into_inner().unwrap_or_else(|e| e.into_inner());
        panicked.sort_by_key(|(i, _)| *i);
        if let Some((_, payload)) = panicked.into_iter().next() {
            resume_unwind(payload);
        }
        let mut rest = others.into_inner().unwrap_or_else(|e| e.into_inner());
        rest.sort_by_key(|(i, _)| *i);
        rest.into_iter()
            .next()
            .map_or_else(|| empty_result(SolveStatus::Unknown), |(_, r)| r)
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{
        domain::Domain,
        state::TrailingStateManager,
        variables::{PropId, VarId, Variable, VariableStore},
        PropagResult, Propagator,
    };

    type TSolver = Solver<TrailingStateManager>;

    /// `a != b` (forward checking once either side is fixed).
    struct NotEq(PropId, [VarId; 2]);

    impl<S: StateManager> Propagator<S> for NotEq {
        fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
            let mut out = PropagResult::NoChange;
            for (a, b) in [(0, 1), (1, 0)] {
                let x = store.get_int_var(self.1[a]);
                if x.is_fixed() {
                    let v = x.min();
                    match store.get_int_var_mut(self.1[b]).remove(v, sm) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => out = PropagResult::Changed,
                        PropagResult::NoChange => {}
                    }
                }
            }
            out
        }
        fn name(&self) -> &'static str {
            "NotEq"
        }
        fn id(&self) -> PropId {
            self.0
        }
        fn scope(&self) -> &[VarId] {
            &self.1
        }
    }

    /// `n` variables over `0..m` that must all differ (pairwise `NotEq`).
    fn all_different(n: usize, m: i64) -> (TSolver, Vec<VarId>) {
        let mut s = TSolver::new();
        let xs: Vec<VarId> = (0..n)
            .map(|_| s.add_int_var(Domain::from_range(0, m - 1)))
            .collect();
        for i in 0..n {
            for j in i + 1..n {
                let id = s.next_prop_id();
                s.add_constraint(NotEq(id, [xs[i], xs[j]]));
            }
        }
        (s, xs)
    }

    /// 9 pigeons, 8 holes: far more than 500 nodes to refute.
    fn pigeonhole_500() -> (TSolver, Vec<VarId>) {
        let (mut s, xs) = all_different(9, 8);
        s.set_config(SolveConfig {
            node_limit: Some(500),
            ..SolveConfig::default()
        });
        (s, xs)
    }

    #[test]
    fn test_dfs_node_limit_reports_interrupted() {
        let (mut s, _) = pigeonhole_500();
        let res = s.solve();
        assert_eq!(res.status, SolveStatus::Unknown);
        assert!(res.stats.interrupted);
    }

    #[test]
    fn test_restart_node_limit_reports_interrupted() {
        let (mut s, _) = pigeonhole_500();
        let res = RestartStrategy::luby(4).solve(&mut s);
        assert_eq!(res.status, SolveStatus::Unknown);
        assert_eq!(res.stats.nodes, 500);
        assert!(res.stats.interrupted, "budget exhausted between restarts");
    }

    #[test]
    fn test_restart_cancelled_reports_interrupted() {
        let (mut s, _) = all_different(9, 8);
        let cancel = Arc::new(AtomicBool::new(true));
        let mut r = RestartStrategy::luby(4);
        r.cancel = Some(cancel);
        let res = r.solve(&mut s);
        assert_eq!(res.status, SolveStatus::Unknown);
        assert!(res.stats.interrupted);
    }

    #[test]
    fn test_restart_definitive_answer_is_not_interrupted() {
        // Early runs stop on their restart limit; the last one is complete.
        let (mut s, _) = all_different(5, 5);
        let res = RestartStrategy::luby(1).solve(&mut s);
        assert_eq!(res.status, SolveStatus::Sat);
        assert!(!res.stats.interrupted);
        let (mut s, _) = all_different(4, 3);
        let res = RestartStrategy::luby(1).solve(&mut s);
        assert_eq!(res.status, SolveStatus::Unsat);
        assert!(!res.stats.interrupted);
    }

    #[test]
    fn test_lns_node_limit_reports_interrupted() {
        let (mut s, xs) = pigeonhole_500();
        let res = LnsStrategy::new(0.3, 10).solve(&mut s, xs[0]);
        assert_eq!(res.status, SolveStatus::Unknown);
        assert!(res.stats.interrupted);
    }

    #[test]
    fn test_lns_interrupted_unless_proven_optimal() {
        // Candidates to relax: LNS stops after its iterations, unproven.
        let (mut s, xs) = all_different(4, 6);
        let (res, proven) = LnsStrategy::new(0.5, 1).solve_with_proof(&mut s, xs[0]);
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.stats.interrupted, !proven);
        // Only the objective: one full repair proves the incumbent optimal.
        let mut s = TSolver::new();
        let x = s.add_int_var(Domain::from_range(2, 5));
        let (res, proven) = LnsStrategy::new(0.5, 5).solve_with_proof(&mut s, x);
        assert!(proven);
        assert_eq!(res.objective_value, Some(2));
        assert!(!res.stats.interrupted);
    }

    #[test]
    fn test_luby_sequence_first_values_are_correct() {
        // Luby sequence (unit=1): 1,1,2,1,1,2,4,1,1,2,1,1,2,4,8,...
        assert_eq!(RestartStrategy::luby_sequence(1, 1), 1);
        assert_eq!(RestartStrategy::luby_sequence(2, 1), 1);
        assert_eq!(RestartStrategy::luby_sequence(3, 1), 2);
        assert_eq!(RestartStrategy::luby_sequence(4, 1), 1);
        assert_eq!(RestartStrategy::luby_sequence(5, 1), 1);
        assert_eq!(RestartStrategy::luby_sequence(6, 1), 2);
        assert_eq!(RestartStrategy::luby_sequence(7, 1), 4);
        assert_eq!(RestartStrategy::luby_sequence(8, 1), 1);
    }

    #[test]
    fn test_luby_sequence_scaled_by_unit() {
        assert_eq!(RestartStrategy::luby_sequence(3, 100), 200); // luby(3)=2, ×100
    }

    #[test]
    fn test_dfs_strategy_new_has_no_node_limit() {
        let dfs = DfsStrategy::new();
        assert!(dfs.node_limit.is_none());
    }

    #[test]
    fn test_dfs_strategy_with_node_limit_sets_limit() {
        let dfs = DfsStrategy::with_node_limit(1000);
        assert_eq!(dfs.node_limit, Some(1000));
    }

    #[test]
    fn test_restart_geometric_sequence() {
        // Geometric(100, 2.0): limits are 100, 200, 400, 800, ...
        let r = RestartStrategy::geometric(100, 2.0);
        // Only the stored configuration is checked here.
        assert!(matches!(
            r.sequence,
            RestartSequence::Geometric { initial: 100, factor } if factor == 2.0
        ));
    }

    #[test]
    fn test_portfolio_solver_configured_with_multiple_configs() {
        let configs = vec![SolveConfig::default(), SolveConfig::default()];
        let p = PortfolioSolver::new(
            |_, _| Solver::<yanju_core::state::TrailingStateManager>::new(),
            configs,
        )
        .threads(4);
        assert_eq!(p.threads, 4);
        assert_eq!(p.configs.len(), 2);
    }
}

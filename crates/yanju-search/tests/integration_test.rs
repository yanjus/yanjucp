// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration tests for yanju-search: heuristics and search strategies driving a
//! real `yanju_core::Solver`.
//! See specs.md § Feature 3 (Pluggable Search) and § Testing Strategy.
//!
//! The constraint used throughout is a tiny pairwise `!=` propagator defined in
//! `tests/common`, so yanju-search does not depend on yanju-propagators. Unsatisfiable
//! models use the pigeonhole principle (n variables over n-1 values).

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveConfig, SolveResult, SolveStatus, Solver},
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, Variable, VariableStore},
    BranchingHeuristic, Decision, DecisionImpact, DecisionKind, Propagator,
};
use yanju_search::{
    heuristics::{ImpactBased, RandomVal, RandomVar},
    strategies::{DfsStrategy, LnsStrategy, PortfolioSolver, RestartSequence, RestartStrategy},
    DomDeg, DomWDeg, FirstFail,
};

mod common;
use common::NotEqual;

// ---- Test model ---------------------------------------------------------

/// All unordered pairs `(i, j)` with `i < j` over `n` variables, numbered by
/// their propagator id (0, 1, 2, ...).
fn pairs(n: u32) -> Vec<(PropId, VarId, VarId)> {
    let mut out = Vec::new();
    let mut k = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            out.push((PropId(k), VarId(i), VarId(j)));
            k += 1;
        }
    }
    out
}

/// `n` integer variables with domain `lo..=hi`, pairwise different.
/// Variable ids are `VarId(0)..VarId(n)`.
fn neq_model<S: StateManager + Default>(n: u32, lo: i64, hi: i64) -> Solver<S> {
    let mut solver = Solver::<S>::new();
    for _ in 0..n {
        solver.add_int_var(Domain::from_range(lo, hi));
    }
    for (id, a, b) in pairs(n) {
        solver.add_constraint(NotEqual {
            a,
            b,
            id,
            scope: [a, b],
        });
    }
    solver
}

/// Pigeonhole: `pigeons` variables over `holes` values, pairwise different.
/// Unsatisfiable whenever `pigeons > holes`.
fn pigeonhole<S: StateManager + Default>(pigeons: u32, holes: i64) -> Solver<S> {
    neq_model(pigeons, 1, holes)
}

/// Solution values ordered by variable id.
fn ordered(a: &Assignment, n: u32) -> Vec<i64> {
    (0..n).map(|i| a[&VarId(i)]).collect()
}

/// Asserts `sol` is a permutation-like assignment: every value in `1..=n`
/// and all values pairwise different.
fn assert_valid_neq_solution(sol: &[i64], n: u32) {
    assert_eq!(sol.len(), n as usize);
    let distinct: HashSet<i64> = sol.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        sol.len(),
        "values not pairwise different: {sol:?}"
    );
    assert!(
        sol.iter().all(|v| (1..=i64::from(n)).contains(v)),
        "value outside 1..={n}: {sol:?}"
    );
}

/// Enumerate all solutions of an `n`-variable `!=` model over `1..=n`.
fn all_solutions<S: StateManager + Default>(solver: &mut Solver<S>, n: u32) -> Vec<Vec<i64>> {
    let mut sols = Vec::new();
    let res = solver.solve_all(|a| sols.push(ordered(a, n)));
    assert_eq!(res.status, SolveStatus::Sat);
    assert_eq!(res.stats.solutions_found as usize, sols.len());
    sols
}

/// Solve a model once and check the solution is valid.
fn first_solution<S: StateManager>(solver: &mut Solver<S>, n: u32) -> (SolveResult, Vec<i64>) {
    let res = solver.solve();
    assert_eq!(res.status, SolveStatus::Sat);
    let sol = ordered(res.solution.as_ref().expect("Sat has a solution"), n);
    assert_valid_neq_solution(&sol, n);
    (res, sol)
}

/// Number of solutions of a 4-variable `!=` model over `1..=4` (4!).
const FOUR_PERMUTATIONS: usize = 24;

// ---- Heuristics ---------------------------------------------------------

#[test]
fn test_first_fail_enumerates_all_permutations() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
    for s in &sols {
        assert_valid_neq_solution(s, 4);
    }
    let distinct: HashSet<Vec<i64>> = sols.into_iter().collect();
    assert_eq!(
        distinct.len(),
        FOUR_PERMUTATIONS,
        "solutions must be distinct"
    );
}

#[test]
fn test_first_fail_first_solution_is_identity_permutation() {
    // All domains have equal size, so ties go to the lowest VarId and the
    // minimum value is always chosen: the first solution is 1,2,3,4.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let (_, sol) = first_solution(&mut solver, 4);
    assert_eq!(sol, vec![1, 2, 3, 4]);
}

#[test]
fn test_dom_deg_enumerates_all_permutations() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    // Every variable takes part in n-1 = 3 constraints.
    let degrees: HashMap<VarId, usize> = (0..4).map(|i| (VarId(i), 3)).collect();
    solver.set_branching(DomDeg::new(degrees));
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_dom_deg_prefers_higher_degree_variable() {
    // Variable 2 has the highest degree, so DomDeg (size / degree) selects it
    // first; with minimum-value assignment the first solution starts with
    // var 2 = 1, and every var still ends up with a valid value.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    let degrees: HashMap<VarId, usize> =
        [(VarId(0), 1), (VarId(1), 1), (VarId(2), 9), (VarId(3), 1)]
            .into_iter()
            .collect();
    solver.set_branching(DomDeg::new(degrees));
    let (_, sol) = first_solution(&mut solver, 4);
    assert_eq!(
        sol[2], 1,
        "highest-degree var should be branched first: {sol:?}"
    );
}

#[test]
fn test_dom_wdeg_enumerates_all_permutations() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    let mut h = DomWDeg::new();
    for (id, a, b) in pairs(4) {
        h.register(id, &[a, b]);
    }
    solver.set_branching(h);
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_dom_wdeg_with_recorded_failures_still_finds_all_solutions() {
    // Weights are bumped by hand before the search. Bumping weights changes
    // the branching order, not the solution set.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    let mut h = DomWDeg::new();
    for (id, a, b) in pairs(4) {
        h.register(id, &[a, b]);
    }
    h.record_failure(PropId(0));
    h.record_failure(PropId(0));
    h.record_failure(PropId(5));
    solver.set_branching(h);
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_random_var_enumerates_all_permutations() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(RandomVar::new(42));
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_random_var_same_seed_gives_same_first_solution() {
    let run = |seed: u64| {
        let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
        solver.set_branching(RandomVar::new(seed));
        first_solution(&mut solver, 4).1
    };
    assert_eq!(run(7), run(7));
    assert_eq!(run(123_456), run(123_456));
}

#[test]
fn test_random_var_different_seeds_explore_different_orders() {
    // Deterministic over the fixed seed range: the seed must actually change
    // which variable is branched on, so several distinct first solutions appear.
    let firsts: HashSet<Vec<i64>> = (0..16u64)
        .map(|seed| {
            let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
            solver.set_branching(RandomVar::new(seed));
            first_solution(&mut solver, 4).1
        })
        .collect();
    assert!(
        firsts.len() > 1,
        "RandomVar ignored its seed: only {firsts:?}"
    );
}

#[test]
fn test_impact_based_enumerates_all_permutations() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(ImpactBased::new());
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_impact_based_with_recorded_impacts_still_finds_all_solutions() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    let mut h = ImpactBased::new();
    h.record_impact(VarId(2), 1, 0.9);
    h.record_impact(VarId(2), 3, 0.5);
    h.record_impact(VarId(0), 4, 2.0); // clamped to 1.0
    h.record_impact(VarId(1), 1, f64::NAN); // treated as 0.0
    solver.set_branching(h);
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
}

#[test]
fn test_heuristics_on_copying_state_manager() {
    // The same heuristic must behave identically under CopyingStateManager.
    let mut solver = neq_model::<CopyingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let sols = all_solutions(&mut solver, 4);
    assert_eq!(sols.len(), FOUR_PERMUTATIONS);
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_heuristic_unsat_model_reports_unsat_for_every_heuristic() {
    // Pigeonhole 4 over 3 values: every heuristic must prove UNSAT.
    let mut a = pigeonhole::<TrailingStateManager>(4, 3);
    a.set_branching(FirstFail);
    assert_eq!(a.solve().status, SolveStatus::Unsat);

    let mut b = pigeonhole::<TrailingStateManager>(4, 3);
    b.set_branching(RandomVar::new(9));
    assert_eq!(b.solve().status, SolveStatus::Unsat);

    let mut c = pigeonhole::<TrailingStateManager>(4, 3);
    c.set_branching(ImpactBased::new());
    assert_eq!(c.solve().status, SolveStatus::Unsat);
}

// ---- DFS strategy -------------------------------------------------------

#[test]
fn test_dfs_strategy_solves_sat_model() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let res = DfsStrategy::new().solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 4), 4);
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_dfs_node_limit_returns_unknown_on_hard_model() {
    // Pigeonhole 6 over 5 values is UNSAT and needs far more than 3 nodes to refute.
    let mut solver = pigeonhole::<TrailingStateManager>(6, 5);
    solver.set_branching(FirstFail);
    let res = DfsStrategy::with_node_limit(3).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unknown);
    assert!(res.solution.is_none());
    assert_eq!(res.stats.solutions_found, 0);
    assert_eq!(solver.state_manager().level(), 0);
    // The solver's own config is restored after the strategy runs.
    assert_eq!(solver.config().node_limit, None);
}

#[test]
fn test_dfs_node_limit_unknown_on_copying_state_manager() {
    let mut solver = pigeonhole::<CopyingStateManager>(6, 5);
    solver.set_branching(FirstFail);
    let res = DfsStrategy::with_node_limit(3).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unknown);
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_dfs_without_limit_proves_pigeonhole_unsat() {
    let mut solver = pigeonhole::<TrailingStateManager>(6, 5);
    solver.set_branching(FirstFail);
    let res = DfsStrategy::new().solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unsat);
    assert!(res.solution.is_none());
    assert!(res.stats.nodes > 3);
}

#[test]
fn test_dfs_strategy_limit_does_not_override_solver_config_permanently() {
    // A limit set on the solver is replaced during DfsStrategy::solve only.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    solver.set_config(SolveConfig {
        node_limit: Some(1_000_000),
        ..SolveConfig::default()
    });
    let res = DfsStrategy::with_node_limit(2).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unknown);
    assert_eq!(solver.config().node_limit, Some(1_000_000));
}

// ---- Restart strategies -------------------------------------------------

#[test]
fn test_restart_luby_solves_sat_model() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let res = RestartStrategy::luby(2).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 4), 4);
    assert!(res.stats.nodes >= 1);
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_restart_geometric_solves_sat_model() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let res = RestartStrategy::geometric(2, 2.0).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 4), 4);
}

#[test]
fn test_restart_luby_proves_pigeonhole_unsat() {
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    solver.set_branching(FirstFail);
    let res = RestartStrategy::luby(1).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unsat);
    assert!(res.solution.is_none());
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_restart_geometric_proves_pigeonhole_unsat() {
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    solver.set_branching(FirstFail);
    let res = RestartStrategy::geometric(2, 2.0).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unsat);
    assert!(res.solution.is_none());
}

#[test]
fn test_restart_on_copying_state_manager_solves_and_refutes() {
    let mut sat = neq_model::<CopyingStateManager>(4, 1, 4);
    sat.set_branching(FirstFail);
    let res = RestartStrategy::luby(1).solve(&mut sat);
    assert_eq!(res.status, SolveStatus::Sat);

    let mut unsat = pigeonhole::<CopyingStateManager>(5, 4);
    unsat.set_branching(FirstFail);
    let res = RestartStrategy::geometric(2, 2.0).solve(&mut unsat);
    assert_eq!(res.status, SolveStatus::Unsat);
}

#[test]
fn test_restart_with_randomised_heuristic_solves_sat_model() {
    // Restarts only help with a randomised heuristic; check it still solves.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(RandomVar::new(2024));
    let res = RestartStrategy::luby(1).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 4), 4);
}

#[test]
fn test_restart_restores_solver_config() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    solver.set_config(SolveConfig {
        node_limit: Some(1_000_000),
        ..SolveConfig::default()
    });
    let res = RestartStrategy::luby(1).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_eq!(solver.config().node_limit, Some(1_000_000));
}

// ---- Restart cap / fallback ---------------------------------------------

#[test]
fn test_restart_cap_zero_falls_back_to_plain_dfs() {
    // With no restarts allowed, the strategy must still answer via one plain DFS.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(FirstFail);
    let strategy = RestartStrategy {
        max_restarts: Some(0),
        ..RestartStrategy::luby(1)
    };
    let res = strategy.solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 4), 4);
    assert!(res.stats.nodes >= 1);
}

#[test]
fn test_restart_cap_zero_proves_unsat_via_plain_dfs() {
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    solver.set_branching(FirstFail);
    let strategy = RestartStrategy {
        max_restarts: Some(0),
        ..RestartStrategy::geometric(2, 2.0)
    };
    assert_eq!(strategy.solve(&mut solver).status, SolveStatus::Unsat);
}

#[test]
fn test_restart_cap_one_falls_back_to_plain_dfs_for_unsat() {
    // One restart with node limit 1 cannot finish a pigeonhole refutation; the
    // fallback plain DFS (unlimited, since the solver has no limit) must prove UNSAT.
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    solver.set_branching(FirstFail);
    let strategy = RestartStrategy {
        max_restarts: Some(1),
        ..RestartStrategy::luby(1)
    };
    let res = strategy.solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unsat);
    // Statistics accumulate the capped run and the fallback DFS.
    assert!(
        res.stats.nodes > 1,
        "nodes not accumulated: {}",
        res.stats.nodes
    );
    assert_eq!(solver.state_manager().level(), 0);
}

#[test]
fn test_restart_cap_zero_respects_solver_node_budget() {
    // The solver's node limit is a total budget: with no restarts the fallback
    // DFS runs under it, so a tiny budget gives UNKNOWN and the config is restored.
    let mut solver = pigeonhole::<TrailingStateManager>(6, 5);
    solver.set_branching(FirstFail);
    solver.set_config(SolveConfig {
        node_limit: Some(2),
        ..SolveConfig::default()
    });
    let strategy = RestartStrategy {
        max_restarts: Some(0),
        ..RestartStrategy::luby(1)
    };
    let res = strategy.solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unknown);
    assert_eq!(solver.config().node_limit, Some(2));
}

#[test]
fn test_restart_default_cap_constant_is_10000() {
    assert_eq!(RestartStrategy::DEFAULT_MAX_RESTARTS, 10_000);
    let s = RestartStrategy::luby(1);
    assert_eq!(s.max_restarts, None);
    assert!(matches!(s.sequence, RestartSequence::Luby { unit: 1 }));
}

// ---- Luby sequence ------------------------------------------------------

#[test]
fn test_luby_sequence_first_fifteen_values() {
    let expected = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8];
    for (i, &want) in expected.iter().enumerate() {
        let got = RestartStrategy::luby_sequence(i as u32 + 1, 1);
        assert_eq!(got, want, "luby({}) mismatch", i + 1);
    }
}

#[test]
fn test_luby_sequence_scales_by_unit() {
    let expected = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8];
    for (i, &want) in expected.iter().enumerate() {
        let got = RestartStrategy::luby_sequence(i as u32 + 1, 10);
        assert_eq!(got, want * 10, "luby({}) × 10 mismatch", i + 1);
    }
}

#[test]
fn test_luby_sequence_index_zero_behaves_as_one() {
    assert_eq!(RestartStrategy::luby_sequence(0, 1), 1);
    assert_eq!(RestartStrategy::luby_sequence(0, 7), 7);
}

// ---- Helpers for hooks / LNS --------------------------------------------

/// Heuristic handle shared with the test so state inside the solver-owned
/// heuristic can be inspected afterwards.
struct Shared<H>(Arc<Mutex<H>>);

impl<H> Shared<H> {
    fn new(h: H) -> (Self, Arc<Mutex<H>>) {
        let a = Arc::new(Mutex::new(h));
        (Shared(Arc::clone(&a)), a)
    }
}

impl<S: StateManager, H: BranchingHeuristic<S>> BranchingHeuristic<S> for Shared<H> {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        self.0.lock().unwrap().next_decision(vars, sm)
    }
    fn on_failure(&mut self, prop: Option<PropId>, decision: Option<&Decision>) {
        self.0.lock().unwrap().on_failure(prop, decision);
    }
    fn wants_impacts(&self) -> bool {
        self.0.lock().unwrap().wants_impacts()
    }
    fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {
        self.0.lock().unwrap().on_decision_impact(decision, impact);
    }
    fn on_restart(&mut self) {
        self.0.lock().unwrap().on_restart();
    }
}

/// First unfixed variable, assigned its *maximum* value (gives LNS a poor
/// first solution to improve on).
struct MaxValFirst;

impl<S: StateManager> BranchingHeuristic<S> for MaxValFirst {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        vars.int_vars().find(|v| !v.is_fixed()).map(|v| Decision {
            var_id: v.id(),
            value: v.max(),
            kind: DecisionKind::Assign,
        })
    }
}

/// `obj >= x` for every `x` in `vars` (bounds propagation both ways).
struct MaxOf {
    vars: Vec<VarId>,
    obj: VarId,
    scope: Vec<VarId>,
}

impl<S: StateManager> Propagator<S> for MaxOf {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut result = PropagResult::NoChange;
        let lo = self
            .vars
            .iter()
            .map(|&v| store.get_int_var(v).min())
            .max()
            .unwrap();
        let hi = store.get_int_var(self.obj).max();
        let mut steps = vec![store.get_int_var_mut(self.obj).update_min(lo, sm)];
        for &v in &self.vars {
            steps.push(store.get_int_var_mut(v).update_max(hi, sm));
        }
        for r in steps {
            match r {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => result = PropagResult::Changed,
                PropagResult::NoChange => {}
            }
        }
        result
    }
    fn name(&self) -> &'static str {
        "MaxOf"
    }
    fn id(&self) -> PropId {
        PropId(10_000)
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
}

/// `n` pairwise-different vars over `1..=10` plus `obj = max(vars)`;
/// optimum is `n`. Variable ids: vars `0..n`, obj `n`.
fn max_model(n: u32) -> (Solver<TrailingStateManager>, VarId) {
    let mut solver = neq_model::<TrailingStateManager>(n, 1, 10);
    let obj = solver.add_int_var(Domain::from_range(1, 10));
    let vars: Vec<VarId> = (0..n).map(VarId).collect();
    let mut scope = vars.clone();
    scope.push(obj);
    solver.add_constraint(MaxOf { vars, obj, scope });
    solver.set_branching(MaxValFirst);
    (solver, obj)
}

// ---- LNS ----------------------------------------------------------------

#[test]
fn test_lns_improves_on_first_solution_and_finds_optimum() {
    let (mut solver, obj) = max_model(6);
    let first = solver.solve();
    assert_eq!(first.objective_value, None);
    assert_eq!(
        first.solution.as_ref().unwrap()[&obj],
        10,
        "poor first solution"
    );

    let (mut solver, obj) = max_model(6);
    solver.set_config(SolveConfig {
        node_limit: Some(1_000_000),
        ..SolveConfig::default()
    });
    let lns = LnsStrategy::new(0.7, 200);
    let res = lns.solve(&mut solver, obj);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_eq!(res.objective_value, Some(6), "optimum is 6");
    let sol = res.solution.as_ref().unwrap();
    let vals: Vec<i64> = (0..6).map(|i| sol[&VarId(i)]).collect();
    let distinct: HashSet<i64> = vals.iter().copied().collect();
    assert_eq!(distinct.len(), 6);
    assert_eq!(vals.iter().copied().max().unwrap(), sol[&obj]);
    assert!(
        res.stats.solutions_found >= 2,
        "initial + at least one improvement"
    );
    assert_eq!(solver.state_manager().level(), 0);
    assert_eq!(
        solver.config().node_limit,
        Some(1_000_000),
        "config restored"
    );
}

#[test]
fn test_lns_is_deterministic_for_a_seed_and_respects_node_budget() {
    let run = |seed: u64, budget: Option<u64>| {
        let (mut solver, obj) = max_model(6);
        solver.set_config(SolveConfig {
            node_limit: budget,
            ..SolveConfig::default()
        });
        let mut lns = LnsStrategy::new(0.5, 50);
        lns.seed = seed;
        lns.repair_node_limit = Some(200);
        lns.solve(&mut solver, obj)
    };
    let (a, b) = (run(7, None), run(7, None));
    assert_eq!(a.objective_value, b.objective_value);
    assert_eq!(a.stats.nodes, b.stats.nodes);
    let tight = run(7, Some(30));
    assert_eq!(tight.status, SolveStatus::Sat);
    assert!(
        tight.stats.nodes <= 30 + 1,
        "budget exceeded: {}",
        tight.stats.nodes
    );
}

#[test]
fn test_lns_unsat_and_zero_iterations() {
    let mut solver = pigeonhole::<TrailingStateManager>(4, 3);
    let obj = solver.add_int_var(Domain::from_range(1, 3));
    let res = LnsStrategy::new(0.5, 10).solve(&mut solver, obj);
    assert_eq!(res.status, SolveStatus::Unsat);

    let (mut solver, obj) = max_model(4);
    let res = LnsStrategy::new(0.5, 0).solve(&mut solver, obj);
    assert_eq!(res.status, SolveStatus::Sat);
    assert_eq!(
        res.objective_value,
        Some(10),
        "no iterations: initial solution"
    );
}

// ---- Portfolio ----------------------------------------------------------

fn three_configs() -> Vec<SolveConfig> {
    vec![SolveConfig::default(); 3]
}

#[test]
fn test_portfolio_returns_sat() {
    let p = PortfolioSolver::new(
        |_, _| {
            let mut s = neq_model::<TrailingStateManager>(5, 1, 5);
            s.set_branching(FirstFail);
            s
        },
        three_configs(),
    )
    .threads(3);
    let res = p.solve();
    assert_eq!(res.status, SolveStatus::Sat);
    assert_valid_neq_solution(&ordered(res.solution.as_ref().unwrap(), 5), 5);
}

#[test]
fn test_portfolio_returns_unsat_even_if_other_configs_give_up() {
    let cfgs = vec![
        SolveConfig {
            node_limit: Some(2),
            ..SolveConfig::default()
        },
        SolveConfig::default(),
        SolveConfig::default(),
    ];
    let p = PortfolioSolver::new(
        |_, _| {
            let mut s = pigeonhole::<TrailingStateManager>(6, 5);
            s.set_branching(FirstFail);
            s
        },
        cfgs,
    )
    .threads(0); // clamped to 1 worker
    assert_eq!(p.solve().status, SolveStatus::Unsat);
}

#[test]
fn test_portfolio_winner_cancels_slow_loser() {
    // Config 0 is a huge pigeonhole (12 over 11: ~10^7+ nodes, minutes);
    // config 1 refutes a tiny one at once. The cancel flag must stop config 0.
    let p = PortfolioSolver::new(
        |i, _| {
            let mut s = if i == 0 {
                pigeonhole::<TrailingStateManager>(12, 11)
            } else {
                pigeonhole::<TrailingStateManager>(3, 2)
            };
            s.set_branching(FirstFail);
            s
        },
        three_configs(),
    )
    .threads(3);
    let t = Instant::now();
    let res = p.solve();
    assert_eq!(res.status, SolveStatus::Unsat);
    assert!(
        t.elapsed().as_secs() < 20,
        "loser not cancelled: {:?}",
        t.elapsed()
    );
}

#[test]
fn test_portfolio_no_definitive_result_and_empty_configs() {
    let build = |_: usize, _: &SolveConfig| {
        let mut s = pigeonhole::<TrailingStateManager>(7, 6);
        s.set_branching(FirstFail);
        s
    };
    let cfgs = vec![
        SolveConfig {
            node_limit: Some(3),
            ..SolveConfig::default()
        };
        2
    ];
    assert_eq!(
        PortfolioSolver::new(build, cfgs).solve().status,
        SolveStatus::Unknown
    );
    assert_eq!(
        PortfolioSolver::new(build, vec![]).solve().status,
        SolveStatus::Unknown
    );
}

// ---- Feedback hooks ------------------------------------------------------

#[test]
fn test_dom_wdeg_learns_weights_from_solver_failures() {
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    let h = DomWDeg::from_scopes(solver.constraint_scopes());
    let (shared, handle) = Shared::new(h);
    solver.set_branching(shared);
    assert_eq!(solver.solve().status, SolveStatus::Unsat);
    let h = handle.lock().unwrap();
    let bumped = pairs(5)
        .iter()
        .filter(|(p, _, _)| h.weight(*p) > 1.0)
        .count();
    assert!(bumped > 0, "no propagator weight was bumped by failures");
}

#[test]
fn test_impact_based_receives_impacts_from_solver() {
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    let (shared, handle) = Shared::new(ImpactBased::new());
    solver.set_branching(shared);
    assert_eq!(solver.solve().status, SolveStatus::Sat);
    let h = handle.lock().unwrap();
    let total: f64 = (0..4)
        .flat_map(|v| (1..=4).map(move |x| (v, x)))
        .map(|(v, x)| h.impact(VarId(v), x))
        .sum();
    assert!(total > 0.0, "ImpactBased recorded no impact");
}

struct RestartCounter(Arc<AtomicUsize>);

impl<S: StateManager> BranchingHeuristic<S> for RestartCounter {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        FirstFail.next_decision(vars, sm)
    }
    fn on_restart(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn test_restart_notifies_heuristic_between_runs() {
    let count = Arc::new(AtomicUsize::new(0));
    let mut solver = pigeonhole::<TrailingStateManager>(5, 4);
    solver.set_branching(RestartCounter(Arc::clone(&count)));
    let res = RestartStrategy::luby(2).solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unsat);
    assert!(count.load(Ordering::Relaxed) > 0);
}

// ---- Restart, DFS and heuristic edge cases ------------------------------

/// A restart run that solves at once reports the nodes of that single run
/// (statistics are counted once, not per restart plus fallback).
#[test]
fn test_s1_restart_stats_not_double_counted() {
    let mut a = neq_model::<TrailingStateManager>(4, 1, 4);
    a.set_branching(FirstFail);
    let direct = a.solve();
    let mut b = neq_model::<TrailingStateManager>(4, 1, 4);
    b.set_branching(FirstFail);
    let r = RestartStrategy::luby(1000).solve(&mut b);
    assert_eq!(r.status, SolveStatus::Sat);
    assert_eq!(r.stats.nodes, direct.stats.nodes);
    assert_eq!(r.stats.solutions_found, 1);
}

/// The solver's time limit bounds all restart runs together, not each run.
#[test]
fn test_s2_restart_time_limit_is_a_total_budget() {
    let mut s = pigeonhole::<TrailingStateManager>(10, 9);
    s.set_branching(FirstFail);
    s.set_config(SolveConfig {
        node_limit: Some(20_000),
        ..SolveConfig::default()
    });
    let t = Instant::now();
    let r0 = s.solve();
    let ms = t.elapsed().as_millis().max(1) as u64;
    let run_nodes = ((r0.stats.nodes / ms) * 30).max(100);

    let mut s = pigeonhole::<TrailingStateManager>(10, 9);
    s.set_branching(FirstFail);
    s.set_config(SolveConfig {
        time_limit_ms: Some(100),
        ..SolveConfig::default()
    });
    let strat = RestartStrategy {
        sequence: RestartSequence::Geometric {
            initial: run_nodes,
            factor: 1.0,
        },
        max_restarts: Some(20),
        cancel: None,
    };
    let t = Instant::now();
    let r = strat.solve(&mut s);
    assert!(t.elapsed().as_millis() <= 400, "{:?}", t.elapsed());
    assert_eq!(r.status, SolveStatus::Timeout);
}

/// A zero Luby unit or geometric initial limit is raised to a usable limit
/// instead of burning restarts on empty runs.
#[test]
fn test_s4_luby_and_geometric_zero_do_not_burn_runs() {
    for strat in [RestartStrategy::luby(0), RestartStrategy::geometric(0, 2.0)] {
        let mut s = pigeonhole::<TrailingStateManager>(5, 4);
        s.set_branching(FirstFail);
        let r = strat.solve(&mut s);
        assert_eq!(r.status, SolveStatus::Unsat);
        assert!(r.stats.nodes < 1000, "ran {} nodes", r.stats.nodes);
    }
}

struct PanicH;

impl<S: StateManager> BranchingHeuristic<S> for PanicH {
    fn next_decision(&mut self, _v: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        panic!("boom")
    }
}

/// A heuristic panic inside a strategy still restores the solver config.
#[test]
fn test_s5_config_restored_on_panic() {
    let new = || {
        let mut s = neq_model::<TrailingStateManager>(3, 1, 3);
        s.set_branching(PanicH);
        s
    };
    let mut s = new();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        DfsStrategy::with_node_limit(7).solve(&mut s)
    }));
    assert!(r.is_err());
    assert_eq!(s.config().node_limit, None);

    let mut s = new();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RestartStrategy::luby(5).solve(&mut s)
    }));
    assert!(r.is_err());
    assert_eq!(s.config().node_limit, None);
}

/// A strategy node limit larger than the solver's own does not loosen it.
#[test]
fn test_s6_dfs_strategy_never_loosens_solver_limit() {
    let mut s = pigeonhole::<TrailingStateManager>(9, 8);
    s.set_branching(FirstFail);
    s.set_config(SolveConfig {
        node_limit: Some(10),
        ..SolveConfig::default()
    });
    let r = DfsStrategy::with_node_limit(5000).solve(&mut s);
    assert!(r.stats.nodes <= 11, "nodes {}", r.stats.nodes);
    assert_eq!(s.config().node_limit, Some(10));
}

/// `ImpactBased` scans only recorded impacts, so its cost does not grow
/// with the width of the domains.
#[test]
fn test_s3_impact_based_cost_independent_of_domain_width() {
    let mut store = VariableStore::<TrailingStateManager>::new();
    let sm = TrailingStateManager::new();
    for _ in 0..20 {
        store.add_int_var(Domain::from_range(0, 1_000_000));
    }
    let mut h = ImpactBased::new();
    h.record_impact(VarId(0), 5, 0.3);
    let t = Instant::now();
    for _ in 0..10 {
        let d = h.next_decision(&store, &sm).unwrap();
        assert_eq!(d.var_id, VarId(0));
        assert_eq!(d.value, 0, "least-impact (unseen) value, smallest first");
    }
    assert!(t.elapsed().as_millis() < 50, "{:?}", t.elapsed());
}

/// `RandomVal` draws only domain values, reproducibly for a seed, covers
/// the whole domain, and stays a complete search.
#[test]
fn test_s7_random_val_picks_domain_values_deterministically() {
    let mut store = VariableStore::<TrailingStateManager>::new();
    let sm = TrailingStateManager::new();
    store.add_int_var(Domain::from_values(&[3, 7, 9, 20]));
    let draw = |seed| {
        let mut h = RandomVal::new(FirstFail, seed);
        (0..200)
            .map(|_| h.next_decision(&store, &sm).unwrap().value)
            .collect::<Vec<_>>()
    };
    let a = draw(1);
    assert_eq!(a, draw(1));
    assert!(a.iter().all(|v| [3, 7, 9, 20].contains(v)));
    let seen: HashSet<i64> = a.into_iter().collect();
    assert_eq!(seen.len(), 4, "all values should appear");

    // Still a complete search procedure.
    let mut solver = neq_model::<TrailingStateManager>(4, 1, 4);
    solver.set_branching(RandomVal::new(FirstFail, 5));
    let (_, sol) = first_solution(&mut solver, 4);
    assert_valid_neq_solution(&sol, 4);
}

// ---- Portfolio panics and restart cancellation ---------------------------

#[test]
fn test_portfolio_panic_resumes_with_payload_and_cancels_others() {
    // Config 0 panics at once; config 1 is a huge pigeonhole that would run
    // for minutes unless the panic raises the cancel flag.
    let p = PortfolioSolver::new(
        |i, _| {
            if i == 0 {
                panic!("boom from worker 0");
            }
            let mut s = pigeonhole::<TrailingStateManager>(12, 11);
            s.set_branching(FirstFail);
            s
        },
        vec![SolveConfig::default(); 2],
    )
    .threads(2);
    let t = Instant::now();
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.solve()))
        .expect_err("panic must propagate");
    let msg = err.downcast_ref::<&str>().copied().unwrap_or("");
    assert_eq!(msg, "boom from worker 0");
    assert!(t.elapsed().as_secs() < 20, "others not cancelled");
}

#[test]
fn test_portfolio_definitive_result_wins_over_panic() {
    // Worker 1 refutes a tiny model at once; worker 0 panics later.
    let p = PortfolioSolver::new(
        |i, _| {
            if i == 0 {
                std::thread::sleep(std::time::Duration::from_millis(200));
                panic!("late panic");
            }
            let mut s = pigeonhole::<TrailingStateManager>(3, 2);
            s.set_branching(FirstFail);
            s
        },
        vec![SolveConfig::default(); 2],
    )
    .threads(2);
    assert_eq!(p.solve().status, SolveStatus::Unsat);
}

#[test]
fn test_restart_cancelled_returns_unknown_without_fallback() {
    let flag = Arc::new(AtomicBool::new(true));
    let mut solver = pigeonhole::<TrailingStateManager>(12, 11);
    solver.set_branching(FirstFail);
    let strategy = RestartStrategy {
        cancel: Some(Arc::clone(&flag)),
        ..RestartStrategy::luby(1)
    };
    let t = Instant::now();
    let res = strategy.solve(&mut solver);
    assert_eq!(res.status, SolveStatus::Unknown);
    assert!(t.elapsed().as_secs() < 5, "fallback DFS ran after cancel");
}

#[test]
fn test_restart_cancel_raised_mid_run_stops() {
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = Arc::clone(&flag);
    let h = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        f2.store(true, std::sync::atomic::Ordering::Release);
    });
    let mut solver = pigeonhole::<TrailingStateManager>(12, 11);
    solver.set_branching(FirstFail);
    let strategy = RestartStrategy {
        cancel: Some(flag),
        max_restarts: Some(1_000_000),
        ..RestartStrategy::luby(1)
    };
    let t = Instant::now();
    let res = strategy.solve(&mut solver);
    h.join().unwrap();
    assert_eq!(res.status, SolveStatus::Unknown);
    assert!(t.elapsed().as_secs() < 10);
}

#[test]
fn test_restart_cancel_flag_removed_on_panic() {
    use std::sync::{atomic::AtomicBool, Arc};
    let flag = Arc::new(AtomicBool::new(false));
    let mut s = neq_model::<TrailingStateManager>(3, 1, 3);
    s.set_branching(PanicH);
    let strat = {
        let mut r = RestartStrategy::luby(5);
        r.cancel = Some(flag.clone());
        r
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| strat.solve(&mut s)));
    assert!(r.is_err());
    // If the strategy's flag were still installed, raising it would cancel
    // this plain solve.
    flag.store(true, std::sync::atomic::Ordering::Release);
    s.set_branching(FirstFail);
    assert_eq!(s.solve().status, SolveStatus::Sat);
}

#[test]
fn test_restart_cancel_flag_removed_after_normal_run() {
    use std::sync::{atomic::AtomicBool, Arc};
    let flag = Arc::new(AtomicBool::new(false));
    let mut s = neq_model::<TrailingStateManager>(3, 1, 3);
    s.set_branching(FirstFail);
    let mut strat = RestartStrategy::luby(5);
    strat.cancel = Some(flag.clone());
    let _ = strat.solve(&mut s);
    flag.store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(s.solve().status, SolveStatus::Sat);
}

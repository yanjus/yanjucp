// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration tests for yanju-core: end-to-end solver behavior.
//! These tests cross module boundaries and test the full solve loop.
//! See specs.md § Testing Strategy — Integration tests.

use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveConfig, SolveStatus, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{Variable, VariableStore},
    PropId, Propagator, VarId,
};

// ---- N-Queens -----------------------------------------------------------
// N-queens requires AllDifferent, which lives in yanju-propagators (a dependent
// crate), so the n-queens solution-count tests live in
// crates/yanju-propagators/tests/integration_test.rs to avoid a circular dev-dep.

// ---- Basic propagation --------------------------------------------------

#[test]
fn test_solver_with_trailing_sm_reaches_fixpoint() {
    let mut solver = Solver::<TrailingStateManager>::new();
    let _x = solver.add_int_var(Domain::from_range(1, 9));
    let _y = solver.add_int_var(Domain::from_range(1, 9));
    // Without constraints, solve() should still find a solution
    let result = solver.solve();
    assert_eq!(result.status, SolveStatus::Sat);
    assert!(result.stats.propagation_calls >= 1); // at least root propagation
    assert_eq!(result.stats.solutions_found, 1);
}

/// Test propagator: fails as soon as `var` is fixed to one of `forbidden`
/// (a pure check: it never prunes, so only the search can avoid the values).
struct FailWhenFixedTo {
    var: VarId,
    forbidden: Vec<i64>,
}

impl<S: StateManager> Propagator<S> for FailWhenFixedTo {
    fn propagate(&mut self, _sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store.get_int_var(self.var);
        if v.is_fixed() && self.forbidden.contains(&v.min()) {
            PropagResult::Failure
        } else {
            PropagResult::NoChange
        }
    }
    fn name(&self) -> &'static str {
        "FailWhenFixedTo"
    }
    fn id(&self) -> PropId {
        PropId(1)
    }
}

#[test]
fn test_solver_backtracks_correctly() {
    // x in {1,2,3}, x = 1 and x = 2 fail only once x is fixed. The default
    // branching tries x = 1 (fails), backtracks to x != 1, tries x = 2
    // (fails), backtracks to x != 2 and reaches the solution x = 3.
    let mut solver = Solver::<TrailingStateManager>::new();
    let x = solver.add_int_var(Domain::from_range(1, 3));
    solver.add_constraint(FailWhenFixedTo {
        var: x,
        forbidden: vec![1, 2],
    });
    let result = solver.solve();
    assert_eq!(result.status, SolveStatus::Sat);
    assert_eq!(result.solution.as_ref().map(|s| s[&x]), Some(3));
    assert_eq!(result.stats.backtracks, 2);
    // Root, x = 1, x != 1, x = 2, x != 2.
    assert_eq!(result.stats.nodes, 5);
    assert_eq!(solver.state_manager().level(), 0); // solver left at root
                                                   // Domains are restored after the search.
    assert_eq!(solver.store().get_int_var(x).domain().size(), 3);
}

#[test]
fn test_solver_time_limit_returns_timeout_or_sat() {
    let mut solver = Solver::<TrailingStateManager>::new();
    for _ in 0..10 {
        solver.add_int_var(Domain::from_range(1, 100));
    }
    // A 0 ms budget is exhausted at the first limit check, but the solver may
    // legitimately finish the (trivial) search before it ever checks — so both
    // documented outcomes are acceptable; anything else is a bug.
    solver.set_config(SolveConfig {
        time_limit_ms: Some(0),
        ..SolveConfig::default()
    });
    assert_eq!(solver.config().time_limit_ms, Some(0));
    let result = solver.solve();
    match result.status {
        SolveStatus::Sat => assert!(result.solution.is_some()),
        SolveStatus::Timeout => assert!(result.solution.is_none()),
        other => panic!("unexpected status {other:?}"),
    }
    assert_eq!(solver.state_manager().level(), 0); // solver left at root
}

#[test]
fn test_solver_node_limit_returns_unknown() {
    // 10 unfixed vars need ≥10 decisions; cap at 1 node → must stop early.
    let mut solver = Solver::<TrailingStateManager>::new();
    for _ in 0..10 {
        solver.add_int_var(Domain::from_range(1, 100));
    }
    solver.set_config(SolveConfig {
        node_limit: Some(1),
        ..SolveConfig::default()
    });
    let result = solver.solve();
    assert_eq!(result.status, SolveStatus::Unknown);
    assert!(result.solution.is_none());
    assert_eq!(result.stats.solutions_found, 0);
    assert!(
        result.stats.nodes <= 1,
        "node limit not honoured: {} nodes",
        result.stats.nodes
    );
    assert_eq!(solver.state_manager().level(), 0); // solver left at root

    // Lifting the limit on the same solver must now reach a solution.
    solver.set_config(SolveConfig::default());
    assert_eq!(solver.solve().status, SolveStatus::Sat);
}

// ---- Propagation failure paths -------------------------------------------

/// Test propagator: empties `var`'s domain by pushing its lower bound above
/// its upper bound, and reports whatever the domain operation returned.
struct EmptyDomainOf {
    var: VarId,
}

impl<S: StateManager> Propagator<S> for EmptyDomainOf {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store.get_int_var_mut(self.var);
        let above_max = v
            .max()
            .checked_add(1)
            .expect("test domain far from i64::MAX");
        v.update_min(above_max, sm)
    }
    fn name(&self) -> &'static str {
        "EmptyDomainOf"
    }
    fn id(&self) -> PropId {
        PropId(0)
    }
}

#[test]
fn test_empty_domain_during_propagation_returns_unsat_without_panic() {
    // AGENT.md Feature 1: "empty domain during propagation → Failure (no panic)".
    let mut solver = Solver::<TrailingStateManager>::new();
    let x = solver.add_int_var(Domain::from_range(1, 5));
    let _y = solver.add_int_var(Domain::from_range(1, 5));
    solver.add_constraint(EmptyDomainOf { var: x });
    let result = solver.solve();
    assert_eq!(result.status, SolveStatus::Unsat);
    assert!(result.solution.is_none());
    assert_eq!(result.stats.solutions_found, 0);
    assert!(result.stats.propagation_calls >= 1);
    assert_eq!(solver.state_manager().level(), 0); // solver left at root
}

// ---- State manager invariants -------------------------------------------

#[test]
fn test_trailing_sm_push_pop_in_solver_restores_domains() {
    let mut sm = TrailingStateManager::new();
    let mut store = VariableStore::<TrailingStateManager>::new();
    let id = store.add_int_var(Domain::from_range(1, 5));

    sm.push();
    store.get_int_var_mut(id).remove(3, &mut sm);
    assert_eq!(store.get_int_var(id).size(), 4);
    sm.pop();
    assert_eq!(store.get_int_var(id).size(), 5); // restored
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Manual node control (`push_node` / `apply` / `propagate` / `pop_node`)
//! and allocation-free enumeration (`solve_all_with`).

use std::collections::BTreeSet;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::Instant;
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SearchControl, SolveStatus, Solver},
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::Assignment,
    Decision, DecisionKind, InterruptReason, PropId, SearchObserver, VarId,
};

mod common;
use common::NotEq;

/// `n` variables over `0..=hi`, pairwise different.
fn all_diff<S: StateManager + Default>(n: usize, hi: i64) -> (Solver<S>, Vec<VarId>) {
    let mut s = Solver::<S>::new();
    let xs: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, hi)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            s.add_constraint(NotEq {
                id: PropId(id),
                vars: [xs[i], xs[j]],
            });
            id += 1;
        }
    }
    (s, xs)
}

fn assign(var_id: VarId, value: i64) -> Decision {
    Decision {
        var_id,
        value,
        kind: DecisionKind::Assign,
    }
}

fn values<S: StateManager>(s: &Solver<S>, x: VarId) -> Vec<i64> {
    s.store().get_int_var(x).domain().iter().collect()
}

fn manual_walk<S: StateManager + Default>() {
    let (mut s, xs) = all_diff::<S>(3, 2);
    assert_eq!(s.depth(), 0);
    assert_eq!(s.propagate(), PropagResult::NoChange); // root fix-point
    s.push_node();
    assert_eq!(s.depth(), 1);
    assert_eq!(s.apply(&assign(xs[0], 0)), PropagResult::Changed);
    assert_eq!(s.propagate(), PropagResult::Changed);
    assert_eq!(values(&s, xs[1]), vec![1, 2]);
    s.push_node();
    assert_ne!(s.apply(&assign(xs[1], 1)), PropagResult::Failure);
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(values(&s, xs[2]), vec![2]);
    assert!(s.store().all_fixed());
    s.pop_node();
    assert_eq!(values(&s, xs[1]), vec![1, 2]);
    assert_eq!(values(&s, xs[2]), vec![1, 2]);
    // A failing node: x1 = 2 then x2 = 2.
    s.push_node();
    let remove = Decision {
        var_id: xs[2],
        value: 1,
        kind: DecisionKind::Remove,
    };
    assert_ne!(s.apply(&remove), PropagResult::Failure);
    assert_ne!(s.apply(&assign(xs[1], 2)), PropagResult::Failure);
    assert_eq!(s.propagate(), PropagResult::Failure);
    assert_eq!(s.interrupted(), None);
    s.pop_node();
    s.pop_node();
    assert_eq!(s.depth(), 0);
    for &x in &xs {
        assert_eq!(values(&s, x), vec![0, 1, 2]);
    }
}

#[test]
fn test_manual_nodes_walk_both_managers() {
    manual_walk::<TrailingStateManager>();
    manual_walk::<CopyingStateManager>();
}

#[test]
fn test_first_propagate_is_the_root_fix_point() {
    // x fixed at creation: the first propagate prunes y and z (permanently,
    // at depth 0), exactly like the root node of `solve`.
    let mut s = Solver::<TrailingStateManager>::new();
    let x = s.add_int_var(Domain::from_values(&[1]));
    let y = s.add_int_var(Domain::from_range(0, 2));
    s.add_constraint(NotEq {
        id: PropId(0),
        vars: [x, y],
    });
    assert_eq!(s.propagate(), PropagResult::Changed);
    assert_eq!(values(&s, y), vec![0, 2]);
    // A constraint posted later (at depth 0) is run by the next propagate.
    let z = s.add_int_var(Domain::from_range(1, 2));
    s.add_constraint(NotEq {
        id: PropId(1),
        vars: [x, z],
    });
    s.push_node();
    assert_eq!(s.propagate(), PropagResult::Changed);
    assert_eq!(values(&s, z), vec![2]);
    s.pop_node();
    assert_eq!(values(&s, z), vec![1, 2]);
}

#[test]
fn test_apply_at_depth_zero_is_permanent() {
    let (mut s, xs) = all_diff::<TrailingStateManager>(2, 3);
    assert_ne!(s.apply(&assign(xs[0], 3)), PropagResult::Failure);
    assert_ne!(s.propagate(), PropagResult::Failure);
    let r = s.solve();
    assert_eq!(r.status, SolveStatus::Sat);
    assert_eq!(values(&s, xs[0]), vec![3]);
    assert_eq!(values(&s, xs[1]), vec![0, 1, 2]);
}

#[test]
fn test_propagate_honours_cancel_flag_and_deadline() {
    let (mut s, xs) = all_diff::<TrailingStateManager>(3, 2);
    let flag = Arc::new(AtomicBool::new(true));
    s.set_cancel_flag(Arc::clone(&flag));
    s.push_node();
    assert_ne!(s.apply(&assign(xs[0], 0)), PropagResult::Failure);
    assert_eq!(s.propagate(), PropagResult::Failure);
    assert_eq!(s.interrupted(), Some(InterruptReason::Cancelled));
    flag.store(false, Ordering::Relaxed);
    s.set_deadline(Some(Instant::now()));
    assert_eq!(s.propagate(), PropagResult::Failure);
    assert_eq!(s.interrupted(), Some(InterruptReason::Deadline));
    s.set_deadline(None);
    assert_eq!(s.propagate(), PropagResult::Changed);
    assert_eq!(s.interrupted(), None);
    assert_eq!(values(&s, xs[1]), vec![1, 2]);
    s.pop_node();
}

#[test]
fn test_solve_inside_manual_node_unwinds_to_that_node() {
    for goal in 0..3 {
        let (mut s, xs) = all_diff::<TrailingStateManager>(3, 3);
        s.push_node();
        assert_ne!(s.apply(&assign(xs[0], 3)), PropagResult::Failure);
        assert_ne!(s.propagate(), PropagResult::Failure);
        s.push_node();
        let r = match goal {
            0 => s.solve(),
            1 => s.solve_all(|_| {}),
            _ => s.minimize(xs[1]),
        };
        assert_eq!(r.status, SolveStatus::Sat);
        let sol = r.solution.expect("Sat");
        assert_eq!(sol[&xs[0]], 3, "the sub-problem keeps the node's decision");
        if goal == 1 {
            assert_eq!(r.stats.solutions_found, 6); // 3 * 2 for x1, x2 in 0..=2
        }
        assert_eq!(s.depth(), 2);
        assert_eq!(values(&s, xs[0]), vec![3]);
        assert_eq!(values(&s, xs[1]), vec![0, 1, 2]);
        s.pop_node();
        s.pop_node();
        assert_eq!(values(&s, xs[0]), vec![0, 1, 2, 3]);
    }
}

/// The root fix-point `solve*` runs inside a manual node is undone too:
/// the node's domains are left exactly as they were (here: unpropagated).
#[test]
fn test_solve_inside_manual_node_undoes_its_root_fix_point() {
    fn check<S: StateManager + Default>() {
        for goal in 0..3 {
            let (mut s, xs) = all_diff::<S>(3, 3);
            s.push_node();
            assert_ne!(s.apply(&assign(xs[0], 3)), PropagResult::Failure);
            let r = match goal {
                0 => s.solve(),
                1 => s.solve_all(|_| {}),
                _ => s.minimize(xs[1]),
            };
            assert_eq!(r.status, SolveStatus::Sat);
            assert_eq!(s.depth(), 1);
            assert_eq!(values(&s, xs[0]), vec![3]);
            assert_eq!(values(&s, xs[1]), vec![0, 1, 2, 3], "goal {goal}");
            s.pop_node();
        }
    }
    check::<TrailingStateManager>();
    check::<CopyingStateManager>();
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "pop_node")]
fn test_pop_node_at_root_debug_asserts() {
    let mut s = Solver::<TrailingStateManager>::new();
    s.pop_node();
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "manual node")]
fn test_add_constraint_inside_manual_node_debug_asserts() {
    let mut s = Solver::<TrailingStateManager>::new();
    let x = s.add_int_var(Domain::from_range(0, 1));
    let y = s.add_int_var(Domain::from_range(0, 1));
    s.push_node();
    s.add_constraint(NotEq {
        id: PropId(0),
        vars: [x, y],
    });
}

// ---- solve_all_with -----------------------------------------------------

fn enumerate_both<S: StateManager + Default>() {
    let (mut s, xs) = all_diff::<S>(3, 3);
    let mut via_assignment = BTreeSet::new();
    let r1 = s.solve_all(|a| {
        via_assignment.insert(xs.iter().map(|x| a[x]).collect::<Vec<i64>>());
    });
    let mut via_store = BTreeSet::new();
    let r2 = s.solve_all_with(|store| {
        assert!(store.all_fixed());
        via_store.insert(
            xs.iter()
                .map(|&x| store.get_int_var(x).min())
                .collect::<Vec<i64>>(),
        );
        SearchControl::Continue
    });
    assert_eq!(via_assignment.len(), 24);
    assert_eq!(via_assignment, via_store);
    assert_eq!(r1.status, SolveStatus::Sat);
    assert_eq!(r2.status, SolveStatus::Sat);
    assert!(r1.solution.is_some());
    assert!(r2.solution.is_none());
    assert_eq!(r1.stats.solutions_found, r2.stats.solutions_found);
    assert_eq!(r1.stats.nodes, r2.stats.nodes);
    assert_eq!(r1.stats.backtracks, r2.stats.backtracks);
    assert_eq!(r1.stats.propagation_calls, r2.stats.propagation_calls);
    assert_eq!(s.depth(), 0);
}

#[test]
fn test_solve_all_with_matches_solve_all_both_managers() {
    enumerate_both::<TrailingStateManager>();
    enumerate_both::<CopyingStateManager>();
}

#[test]
fn test_solve_all_with_stop_early_and_unsat() {
    let (mut s, _) = all_diff::<TrailingStateManager>(3, 3);
    let mut seen = 0;
    let r = s.solve_all_with(|_| {
        seen += 1;
        if seen == 5 {
            SearchControl::Stop
        } else {
            SearchControl::Continue
        }
    });
    assert_eq!(seen, 5);
    assert_eq!(r.stats.solutions_found, 5);
    assert_eq!(r.status, SolveStatus::Sat);
    assert_eq!(s.depth(), 0);
    assert!(!s.store().all_fixed());

    let (mut s, _) = all_diff::<TrailingStateManager>(3, 1); // pigeonhole
    let r = s.solve_all_with(|_| SearchControl::Continue);
    assert_eq!(r.status, SolveStatus::Unsat);
    assert_eq!(r.stats.solutions_found, 0);
}

#[derive(Clone, Default)]
struct Count {
    solutions: Arc<AtomicU64>,
    sizes: Arc<AtomicU64>,
}

impl<S: StateManager> SearchObserver<S> for Count {
    fn on_solution(&mut self, _depth: u32, _objective: Option<i64>, solution: &Assignment) {
        self.solutions.fetch_add(1, Ordering::Relaxed);
        self.sizes
            .fetch_add(solution.len() as u64, Ordering::Relaxed);
    }
}

#[test]
fn test_solve_all_with_still_feeds_the_observer() {
    let (mut s, _) = all_diff::<TrailingStateManager>(3, 2);
    let obs = Count::default();
    s.set_observer(Box::new(obs.clone()));
    let r = s.solve_all_with(|_| SearchControl::Continue);
    assert_eq!(r.stats.solutions_found, 6);
    assert_eq!(obs.solutions.load(Ordering::Relaxed), 6);
    assert_eq!(obs.sizes.load(Ordering::Relaxed), 18);
    assert!(s.has_observer());
}

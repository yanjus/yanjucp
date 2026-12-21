// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for yanju-propagators: full n-queens and arc-consistency checks.

use yanju_core::variables::PropId;
use yanju_core::{
    domain::Domain,
    solver::{SolveStatus, Solver},
    state::TrailingStateManager,
};
use yanju_propagators::{AllDifferent, VarFifoStamped, WeightedSum};

/// Solve n-queens with AllDifferent + AC-2001.
///
/// Model: `q[i]` is the row of the queen in column `i` (1-based, `1..=n`).
/// Columns, rows and both diagonals must be pairwise distinct:
/// - `AllDifferent(q)` for the columns' rows;
/// - auxiliaries `d1[i] = q[i] + i` and `d2[i] = q[i] - i`, each constrained
///   by `AllDifferent` (anti-diagonal and main diagonal respectively).
///   The offset channelling is a two-variable `WeightedSum`:
///   `q[i] - d1[i] = -i` and `q[i] - d2[i] = i`.
///
/// Returns the total number of solutions found by full enumeration.
fn n_queens(n: usize) -> u64 {
    let mut solver = Solver::<TrailingStateManager>::new();
    let n_i = n as i64;

    let queens: Vec<_> = (0..n)
        .map(|_| solver.add_int_var(Domain::from_range(1, n_i)))
        .collect();
    let d1: Vec<_> = (0..n)
        .map(|i| {
            let off = i as i64;
            solver.add_int_var(Domain::from_range(1 + off, n_i + off))
        })
        .collect();
    let d2: Vec<_> = (0..n)
        .map(|i| {
            let off = i as i64;
            solver.add_int_var(Domain::from_range(1 - off, n_i - off))
        })
        .collect();

    // Must precede add_constraint (see Solver::add_property).
    solver.add_property(VarFifoStamped::new());

    let mut next_prop = 0u32;
    let mut post_id = || {
        let id = PropId(next_prop);
        next_prop += 1;
        id
    };

    solver.add_constraint(AllDifferent::new(post_id(), queens.clone()));
    solver.add_constraint(AllDifferent::new(post_id(), d1.clone()));
    solver.add_constraint(AllDifferent::new(post_id(), d2.clone()));

    for (i, ((&q, &a), &b)) in queens.iter().zip(&d1).zip(&d2).enumerate() {
        let off = i as i64;
        // q - d1 = -i  <=>  d1 = q + i
        solver.add_constraint(WeightedSum::new(post_id(), vec![q, a], vec![1, -1], -off));
        // q - d2 = i   <=>  d2 = q - i
        solver.add_constraint(WeightedSum::new(post_id(), vec![q, b], vec![1, -1], off));
    }

    solver.solve_all(|_| {}).stats.solutions_found
}

#[test]
fn test_n_queens_4_has_2_solutions() {
    assert_eq!(n_queens(4), 2);
}

#[test]
fn test_n_queens_8_has_92_solutions() {
    assert_eq!(n_queens(8), 92);
}

#[test]
fn test_n_queens_12_has_14200_solutions() {
    assert_eq!(n_queens(12), 14200);
}

#[test]
fn test_all_different_plus_ac2001_achieves_consistency() {
    // After AC on AllDifferent({1..3}, {1..3}, {1..3}), no domain can wipe out.
    // This is a satisfiable CSP — 3-coloring with 3 colors on 3 nodes.
    let mut solver = Solver::<TrailingStateManager>::new();
    let x = solver.add_int_var(Domain::from_range(1, 3));
    let y = solver.add_int_var(Domain::from_range(1, 3));
    let z = solver.add_int_var(Domain::from_range(1, 3));
    solver.add_property(VarFifoStamped::new());
    solver.add_constraint(AllDifferent::new(PropId(0), vec![x, y, z]));
    let result = solver.solve();
    assert_eq!(result.status, SolveStatus::Sat);
}

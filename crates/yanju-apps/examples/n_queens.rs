// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! N-Queens example using the yanju-core solver with FirstFail + AllDifferent.
//! See specs.md § Examples — N-Queens.
//!
//! Usage:
//!   cargo run --example n_queens          # solves 8-queens
//!   cargo run --example n_queens -- 10    # solves 10-queens

use yanju_core::{
    domain::Domain,
    solver::{SolveStatus, Solver},
    state::TrailingStateManager,
    variables::PropId,
};
use yanju_propagators::{AllDifferent, VarFifoStamped, WeightedSum};
use yanju_search::heuristics::FirstFail;

fn main() {
    // Parse n from first CLI argument, default to 8.
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    println!("Solving {n}-Queens...");
    let n_i = n as i64;

    let mut solver = Solver::<TrailingStateManager>::new();
    // queens[i] = row of the queen in column i
    let queens: Vec<_> = (0..n)
        .map(|_| solver.add_int_var(Domain::from_range(0, n_i - 1)))
        .collect();
    // d1[i] = queens[i] + i, d2[i] = queens[i] - i
    let d1: Vec<_> = (0..n)
        .map(|i| solver.add_int_var(Domain::from_range(i as i64, n_i - 1 + i as i64)))
        .collect();
    let d2: Vec<_> = (0..n)
        .map(|i| solver.add_int_var(Domain::from_range(-(i as i64), n_i - 1 - i as i64)))
        .collect();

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
    for i in 0..n {
        let off = i as i64;
        // q - d1 = -i  <=>  d1 = q + i
        solver.add_constraint(WeightedSum::new(
            post_id(),
            vec![queens[i], d1[i]],
            vec![1, -1],
            -off,
        ));
        // q - d2 = i  <=>  d2 = q - i
        solver.add_constraint(WeightedSum::new(
            post_id(),
            vec![queens[i], d2[i]],
            vec![1, -1],
            off,
        ));
    }

    solver.set_branching(FirstFail);
    let result = solver.solve();

    match (result.status, result.solution) {
        (SolveStatus::Sat, Some(sol)) => {
            println!("Solution found in {} nodes", result.stats.nodes);
            let cols: Vec<i64> = queens.iter().map(|q| sol[q]).collect();
            print_board(n, &cols);
        }
        (SolveStatus::Unsat, _) => println!("No solution exists for {n}-Queens"),
        (other, _) => println!("Search ended with status: {other:?}"),
    }
}

/// Print an ASCII board for a given assignment (`queens[col]` = row).
fn print_board(n: usize, queens: &[i64]) {
    for row in 0..n {
        for q in queens.iter().take(n) {
            print!("{} ", if *q == row as i64 { "Q" } else { "." });
        }
        println!();
    }
    println!();
}

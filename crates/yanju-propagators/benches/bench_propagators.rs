// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Criterion benchmarks for yanju-propagators.
//! See specs.md § Testing Strategy — Benchmarks.
//!
//! Full n-queens model (same as `tests/integration_test.rs`): `AllDifferent`
//! on the rows, on the auxiliary anti-diagonal variables `d1[i] = q[i] + i`
//! and on `d2[i] = q[i] - i`, with the offsets channelled by two-variable
//! `WeightedSum` constraints. One group per workload, one entry per
//! consistency algorithm (AC-3, AC-4, AC-6, AC-2001 and yanju-core's default
//! `QueueFixPoint`, labelled `queue_fixpoint`). Model construction is
//! included in the timed region.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use yanju_core::{
    domain::Domain, solver::Solver, state::TrailingStateManager, variables::PropId,
    ConsistencyAlgorithm,
};
use yanju_propagators::{
    AllDifferent, PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped, WeightedSum,
};

type Setup = Box<dyn FnOnce(&mut Solver<TrailingStateManager>)>;

/// Build the full n-queens model. `algo = None` keeps yanju-core's default
/// `QueueFixPoint`.
fn build(n: usize, algo: Option<Setup>) -> Solver<TrailingStateManager> {
    let mut solver = Solver::<TrailingStateManager>::new();
    let n_i = n as i64;
    let queens: Vec<_> = (0..n)
        .map(|_| solver.add_int_var(Domain::from_range(1, n_i)))
        .collect();
    let d1: Vec<_> = (0..n)
        .map(|i| solver.add_int_var(Domain::from_range(1 + i as i64, n_i + i as i64)))
        .collect();
    let d2: Vec<_> = (0..n)
        .map(|i| solver.add_int_var(Domain::from_range(1 - i as i64, n_i - i as i64)))
        .collect();
    // Must precede add_constraint.
    if let Some(f) = algo {
        f(&mut solver);
    }
    let mut next = 0u32;
    let mut pid = || {
        let id = PropId(next);
        next += 1;
        id
    };
    solver.add_constraint(AllDifferent::new(pid(), queens.clone()));
    solver.add_constraint(AllDifferent::new(pid(), d1.clone()));
    solver.add_constraint(AllDifferent::new(pid(), d2.clone()));
    for (i, ((&q, &a), &b)) in queens.iter().zip(&d1).zip(&d2).enumerate() {
        let off = i as i64;
        solver.add_constraint(WeightedSum::new(pid(), vec![q, a], vec![1, -1], -off));
        solver.add_constraint(WeightedSum::new(pid(), vec![q, b], vec![1, -1], off));
    }
    solver
}

fn setup_of<A: ConsistencyAlgorithm<TrailingStateManager> + 'static>(algo: A) -> Option<Setup> {
    Some(Box::new(move |s| s.add_property(algo)))
}

/// (label, factory of a fresh setup closure)
type Variant = (&'static str, fn() -> Option<Setup>);

fn variants() -> Vec<Variant> {
    vec![
        ("prop_fifo", || setup_of(PropFifo::new())),
        ("prop_counter_lifo", || setup_of(PropCounterLifo::new())),
        ("prop_cyclic_sweep", || setup_of(PropCyclicSweep::new())),
        ("var_fifo_stamped", || setup_of(VarFifoStamped::new())),
        ("queue_fixpoint", || None),
    ]
}

fn bench_first(c: &mut Criterion) {
    let n = 20;
    let mut g = c.benchmark_group("nqueens_first");
    g.sample_size(10);
    for (name, mk) in variants() {
        // Sanity check outside the timed loop.
        assert!(build(n, mk()).solve().solution.is_some());
        g.bench_with_input(BenchmarkId::new(name, format!("n={n}")), &n, |b, &n| {
            b.iter(|| black_box(build(n, mk()).solve()))
        });
    }
    g.finish();
}

fn bench_all(c: &mut Criterion) {
    let n = 10;
    let mut g = c.benchmark_group("nqueens_all");
    g.sample_size(10);
    for (name, mk) in variants() {
        let found = build(n, mk()).solve_all(|_| {}).stats.solutions_found;
        assert_eq!(found, 724, "{name}: wrong solution count");
        g.bench_with_input(BenchmarkId::new(name, format!("n={n}")), &n, |b, &n| {
            b.iter(|| black_box(build(n, mk()).solve_all(|_| {}).stats.solutions_found))
        });
    }
    g.finish();
}

criterion_group!(benches, bench_first, bench_all);
criterion_main!(benches);

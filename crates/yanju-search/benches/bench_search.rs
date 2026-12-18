// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Criterion benchmarks for yanju-search: branching heuristics and restarts on
//! the full n-queens(16) model (AllDifferent on rows and the two diagonals,
//! with WeightedSum channelling), first solution. Model construction is
//! included in the timed region.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yanju_core::{domain::Domain, solver::Solver, state::TrailingStateManager, variables::PropId};
use yanju_propagators::{AllDifferent, WeightedSum};
use yanju_search::{DfsStrategy, DomWDeg, FirstFail, ImpactBased, RandomVar, RestartStrategy};

const N: usize = 16;
/// Safety cap so a poor heuristic cannot stall the benchmark.
const NODE_LIMIT: u64 = 2_000_000;

fn model(n: usize) -> Solver<TrailingStateManager> {
    let mut s = Solver::<TrailingStateManager>::new();
    let n_i = n as i64;
    let q: Vec<_> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(1, n_i)))
        .collect();
    let d1: Vec<_> = (0..n)
        .map(|i| s.add_int_var(Domain::from_range(1 + i as i64, n_i + i as i64)))
        .collect();
    let d2: Vec<_> = (0..n)
        .map(|i| s.add_int_var(Domain::from_range(1 - i as i64, n_i - i as i64)))
        .collect();
    let mut next = 0u32;
    let mut pid = || {
        let id = PropId(next);
        next += 1;
        id
    };
    s.add_constraint(AllDifferent::new(pid(), q.clone()));
    s.add_constraint(AllDifferent::new(pid(), d1.clone()));
    s.add_constraint(AllDifferent::new(pid(), d2.clone()));
    for (i, ((&x, &a), &b)) in q.iter().zip(&d1).zip(&d2).enumerate() {
        let off = i as i64;
        s.add_constraint(WeightedSum::new(pid(), vec![x, a], vec![1, -1], -off));
        s.add_constraint(WeightedSum::new(pid(), vec![x, b], vec![1, -1], off));
    }
    s
}

fn dom_w_deg(s: &Solver<TrailingStateManager>) -> DomWDeg {
    DomWDeg::from_scopes(s.constraint_scopes())
}

/// One-off check (outside the timed loops) that a configuration really finds
/// a solution, and how many nodes it took.
fn check(name: &str, mut s: Solver<TrailingStateManager>, restart: bool) {
    let r = if restart {
        RestartStrategy::luby(50).solve(&mut s)
    } else {
        DfsStrategy::with_node_limit(NODE_LIMIT).solve(&mut s)
    };
    eprintln!("{name}: {:?}, nodes={}", r.status, r.stats.nodes);
    assert!(r.solution.is_some(), "{name}: no solution");
}

fn checks() {
    let mut s = model(N);
    s.set_branching(FirstFail);
    check("first_fail", s, false);
    let mut s = model(N);
    let h = dom_w_deg(&s);
    s.set_branching(h);
    check("dom_w_deg", s, false);
    let mut s = model(N);
    s.set_branching(ImpactBased::new());
    check("impact_based", s, false);
    let mut s = model(N);
    s.set_branching(RandomVar::new(42));
    check("random_var", s, false);
    let mut s = model(N);
    s.set_branching(RandomVar::new(42));
    check("luby_random_var", s, true);
}

fn bench_heuristics(c: &mut Criterion) {
    checks();
    let mut g = c.benchmark_group("heuristic_nqueens16_first");
    g.sample_size(10);
    let dfs = DfsStrategy::with_node_limit(NODE_LIMIT);
    g.bench_function("first_fail", |b| {
        b.iter(|| {
            let mut s = model(N);
            s.set_branching(FirstFail);
            black_box(dfs.solve(&mut s))
        })
    });
    g.bench_function("dom_w_deg", |b| {
        b.iter(|| {
            let mut s = model(N);
            let h = dom_w_deg(&s);
            s.set_branching(h);
            black_box(dfs.solve(&mut s))
        })
    });
    g.bench_function("impact_based", |b| {
        b.iter(|| {
            let mut s = model(N);
            s.set_branching(ImpactBased::new());
            black_box(dfs.solve(&mut s))
        })
    });
    g.bench_function("random_var_seed42", |b| {
        b.iter(|| {
            let mut s = model(N);
            s.set_branching(RandomVar::new(42));
            black_box(dfs.solve(&mut s))
        })
    });
    g.finish();
}

fn bench_restart(c: &mut Criterion) {
    let mut g = c.benchmark_group("restart_nqueens16_first");
    g.sample_size(10);
    let dfs = DfsStrategy::with_node_limit(NODE_LIMIT);
    g.bench_function("dfs_dom_w_deg", |b| {
        b.iter(|| {
            let mut s = model(N);
            let h = dom_w_deg(&s);
            s.set_branching(h);
            black_box(dfs.solve(&mut s))
        })
    });
    g.bench_function("luby50_dom_w_deg", |b| {
        b.iter(|| {
            let mut s = model(N);
            let h = dom_w_deg(&s);
            s.set_branching(h);
            black_box(RestartStrategy::luby(50).solve(&mut s))
        })
    });
    g.bench_function("dfs_random_var_seed42", |b| {
        b.iter(|| {
            let mut s = model(N);
            s.set_branching(RandomVar::new(42));
            black_box(dfs.solve(&mut s))
        })
    });
    g.bench_function("luby50_random_var_seed42", |b| {
        b.iter(|| {
            let mut s = model(N);
            s.set_branching(RandomVar::new(42));
            black_box(RestartStrategy::luby(50).solve(&mut s))
        })
    });
    g.finish();
}

criterion_group!(benches, bench_heuristics, bench_restart);
criterion_main!(benches);

// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Criterion benchmarks on Solomon-like CVRPTW instances: node-limited exact
//! search vs LNS (see `instances/mod.rs`, BENCHMARKS.md "Harder instances").
//! Model construction is included in the timed region.

mod instances;

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use instances::solomon_like;
use yanju_apps::{LnsOptions, VrpSolveOptions};

fn bench_vrptw(c: &mut Criterion) {
    let exact = |nodes| VrpSolveOptions {
        node_limit: Some(nodes),
        time_limit_ms: Some(10_000),
        lns: None,
    };
    let lns = VrpSolveOptions {
        node_limit: None,
        time_limit_ms: Some(10_000),
        lns: Some(LnsOptions {
            destroy_fraction: 0.3,
            iterations: 500,
            repair_node_limit: Some(1_000),
            seed: 0x5EED,
        }),
    };
    let mut g = c.benchmark_group("vrptw");
    g.sample_size(10);
    // (name, customers, vehicles, clustered, tw, seed)
    for (name, n, k, cl, seed) in [("R10", 10, 3, false, 1), ("C10", 10, 3, true, 1)] {
        let mk = move || solomon_like(n, k, cl, 120, seed).model;
        let r = mk().solve_with(&exact(500_000)).expect("feasible");
        eprintln!("vrptw {name} exact: cost={} optimal={}", r.cost, r.optimal);
        g.bench_function(format!("{name}_exact"), |b| {
            b.iter(|| black_box(mk().solve_with(&exact(500_000)).unwrap().cost))
        });
        g.bench_function(format!("{name}_lns"), |b| {
            b.iter(|| black_box(mk().solve_with(&lns).unwrap().cost))
        });
    }
    // 15 customers: exact search is cut off by the node limit (anytime
    // quality), LNS runs its fixed budget.
    let mk = || solomon_like(15, 4, false, 120, 3).model;
    g.bench_function("R15_exact_20k_nodes", |b| {
        b.iter(|| black_box(mk().solve_with(&exact(20_000)).unwrap().cost))
    });
    g.bench_function("R15_lns", |b| {
        b.iter(|| black_box(mk().solve_with(&lns).unwrap().cost))
    });
    g.finish();
}

criterion_group!(benches, bench_vrptw);
criterion_main!(benches);

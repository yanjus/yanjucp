// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Criterion benchmarks on harder, discriminating instances (see
//! `instances/mod.rs` and BENCHMARKS.md, "Harder instances"). Only cases that
//! finish in well under a second are timed; the full heuristic x strategy grid
//! is in `examples/heuristics_report.rs`. Model construction is included.

mod instances;

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use instances::*;

const NODES: u64 = 500_000;
const MS: u64 = 10_000;

/// One-off sanity check outside the timed loops.
fn check(name: &str, mk: &dyn Fn() -> Inst, h: Heur, st: Strat, expect_obj: Option<i64>) {
    let o = run(mk(), h, st, NODES, MS);
    eprintln!(
        "{name}/{}: {:?} nodes={} obj={:?}",
        h.label(),
        o.res.status,
        o.res.stats.nodes,
        o.res.objective_value
    );
    if let Some(e) = expect_obj {
        assert_eq!(o.res.objective_value, Some(e), "{name}");
    }
}

fn group(
    c: &mut Criterion,
    name: &str,
    mk: impl Fn() -> Inst,
    cases: &[(Heur, Strat)],
    expect_obj: Option<i64>,
) {
    let mut g = c.benchmark_group(name);
    g.sample_size(10);
    for &(h, st) in cases {
        check(name, &mk, h, st, expect_obj);
        g.bench_function(format!("{}_{}", h.label(), st.label()), |b| {
            b.iter(|| black_box(run(mk(), h, st, NODES, MS).res.stats.nodes))
        });
    }
    g.finish();
}

const DFS: Strat = Strat::Dfs;

fn bench_all(c: &mut Criterion) {
    group(
        c,
        "rb_n40_d15_t0.26_seed7_sat",
        || rb_csp(40, 15, 0.4, 0.26, 7),
        &[
            (Heur::FirstFail, DFS),
            (Heur::DomWDeg, DFS),
            (Heur::Impact, DFS),
        ],
        None,
    );
    group(
        c,
        "langford_9_unsat",
        || langford(9),
        &[
            (Heur::Input, DFS),
            (Heur::FirstFail, DFS),
            (Heur::DomWDeg, DFS),
        ],
        None,
    );
    group(
        c,
        "queens40_first",
        || queens(40),
        &[
            (Heur::FirstFail, DFS),
            (Heur::DomWDeg, DFS),
            (Heur::Impact, DFS),
            (Heur::RandomVar(42), Strat::Luby(100)),
        ],
        None,
    );
    group(
        c,
        "magic_square5_first",
        || magic_square(5),
        &[(Heur::FirstFail, DFS), (Heur::Impact, DFS)],
        None,
    );
    group(
        c,
        "golomb7_optimal",
        || golomb(7, 30),
        &[(Heur::FirstFail, DFS), (Heur::DomWDeg, DFS)],
        Some(25),
    );
    group(
        c,
        "ft06_optimal",
        ft06,
        &[(Heur::DomWDeg, DFS), (Heur::Impact, DFS)],
        Some(FT06_OPT),
    );
}

criterion_group!(benches, bench_all);
criterion_main!(benches);

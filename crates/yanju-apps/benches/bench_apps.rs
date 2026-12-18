// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Criterion benchmarks for yanju-apps: scheduling (makespan minimisation) and
//! CVRP (exact and LNS). Model construction is included in the timed region.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yanju_apps::{LnsOptions, SchedModel, VrpModel, VrpSolveOptions};

/// 10 tasks, 2 unary-ish resources (capacity 1 and 2), chain/diamond precedences.
fn sched_model() -> SchedModel {
    let durs = [3, 2, 4, 2, 3, 5, 2, 3, 4, 2];
    let mut b = SchedModel::builder().resource(1).resource(2);
    for (i, &d) in durs.iter().enumerate() {
        b = b.task(d, 0, 60);
        b = if i % 2 == 0 {
            b.uses_resource(0, 1)
        } else {
            b.uses_resource(1, 1)
        };
    }
    for (a, c) in [
        (0, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
        (5, 7),
        (6, 8),
        (7, 9),
        (0, 5),
    ] {
        b = b.precedes(a, c);
    }
    b.build()
}

/// Depot 0 + `customers` customers on a deterministic grid, Manhattan distances.
fn vrp_model(customers: usize) -> VrpModel {
    let pts: Vec<(i64, i64)> = (0..=customers as i64)
        .map(|i| ((i * 7) % 11, (i * 5) % 13))
        .collect();
    let dist: Vec<Vec<i64>> = pts
        .iter()
        .map(|a| {
            pts.iter()
                .map(|b| (a.0 - b.0).abs() + (a.1 - b.1).abs())
                .collect()
        })
        .collect();
    let mut b = VrpModel::builder().vehicles(2, 20).distance_matrix(dist);
    for c in 1..=customers {
        b = b.customer_demand(c, 3 + (c as i64 % 3));
    }
    b.build()
}

fn bench_sched(c: &mut Criterion) {
    let m = sched_model();
    let s = m.solve().expect("schedule");
    eprintln!("sched makespan = {}", s.makespan);
    let mut g = c.benchmark_group("scheduling");
    g.sample_size(10);
    g.bench_function("minimize_makespan_10tasks_2res", |b| {
        b.iter(|| black_box(sched_model().solve().unwrap().makespan))
    });
    g.finish();
}

fn bench_vrp(c: &mut Criterion) {
    let exact = vrp_model(7).solve().expect("vrp");
    eprintln!("vrp exact cost = {} optimal={}", exact.cost, exact.optimal);
    let lns_opts = VrpSolveOptions {
        lns: Some(LnsOptions::default()),
        ..VrpSolveOptions::default()
    };
    let mut g = c.benchmark_group("vrp");
    g.sample_size(10);
    g.bench_function("exact_7customers_2vehicles", |b| {
        b.iter(|| black_box(vrp_model(7).solve().unwrap().cost))
    });
    g.bench_function("lns_7customers_2vehicles", |b| {
        b.iter(|| black_box(vrp_model(7).solve_with(&lns_opts).unwrap().cost))
    });
    g.finish();
}

criterion_group!(benches, bench_sched, bench_vrp);
criterion_main!(benches);

// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Criterion benchmarks for yanju-core.
//! See specs.md § Testing Strategy — Benchmarks: domain operation throughput,
//! push/pop cost for both state managers.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yanju_core::{
    domain::Domain,
    state::{StateManager, TrailingStateManager},
    variables::VariableStore,
};

fn bench_domain_ops(c: &mut Criterion) {
    c.bench_function("domain/from_range_256", |b| {
        b.iter(|| Domain::from_range(black_box(0), black_box(255)))
    });
    c.bench_function("domain/remove_sweep_256", |b| {
        b.iter(|| {
            let mut d = Domain::from_range(0, 255);
            for v in (0..256).step_by(2) {
                let _ = d.remove(black_box(v));
            }
            d
        })
    });
    c.bench_function("domain/contains_1024", |b| {
        let d = Domain::from_range(0, 1023);
        b.iter(|| (0..1024).filter(|v| d.contains(black_box(*v))).count())
    });
}

fn bench_trailing_push_pop(c: &mut Criterion) {
    c.bench_function("trailing/push_remove_pop_x100", |b| {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let id = store.add_int_var(Domain::from_range(0, 1000));
        b.iter(|| {
            sm.push();
            for v in 0..100 {
                let _ = store.get_int_var_mut(id).remove(black_box(v), &mut sm);
            }
            sm.pop();
        })
    });
}

/// First touch per level of domains of various widths: the cost of saving a
/// domain on the trail.
fn bench_trailing_first_touch(c: &mut Criterion) {
    for width in [64i64, 256, 1024, 100_000] {
        c.bench_function(&format!("trailing/first_touch_w{width}"), |b| {
            let mut sm = TrailingStateManager::new();
            let mut store = VariableStore::<TrailingStateManager>::new();
            let id = store.add_int_var(Domain::from_range(0, width - 1));
            b.iter(|| {
                sm.push();
                let _ = store.get_int_var_mut(id).remove(black_box(1), &mut sm);
                sm.pop();
            })
        });
    }
    c.bench_function("trailing/deep_dive_16vars_w1024", |b| {
        // 16 levels deep, each level touches every one of 16 variables.
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let ids: Vec<_> = (0..16)
            .map(|_| store.add_int_var(Domain::from_range(0, 1023)))
            .collect();
        b.iter(|| {
            for lvl in 0..16 {
                sm.push();
                for &id in &ids {
                    let _ = store.get_int_var_mut(id).remove(black_box(lvl), &mut sm);
                }
            }
            for _ in 0..16 {
                sm.pop();
            }
        })
    });
}

criterion_group!(
    benches,
    bench_domain_ops,
    bench_trailing_push_pop,
    bench_trailing_first_touch
);
criterion_main!(benches);

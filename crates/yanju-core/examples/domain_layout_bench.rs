// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain layout micro-benchmark: Bitset vs Discrete (and what Auto picks)
//! at fixed cardinality and growing span (stride between values).
//!
//! ```text
//! cargo run --release -p yanju-core --example domain_layout_bench -- [repetitions]
//! ```
//!
//! Prints CSV: per (cardinality, stride, storage) the construction time, a
//! full iteration, one membership probe (half hits, half misses), and one
//! `push` / remove / `pop` round trip under each state manager (ns). A row
//! is `unsupported` when the storage cannot hold the set (Bitset span cap).

use std::hint::black_box;
use std::time::Instant;
use yanju_core::variables::VariableStore;
use yanju_core::{CopyingStateManager, Domain, DomainStorage, StateManager, TrailingStateManager};

/// ns per `push`, `remove(v)`, `pop` on a single variable holding `d`.
fn trail_round_trip<S: StateManager + Default>(d: &Domain, values: &[i64], n: usize) -> u128 {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let id = store.add_int_var(d.clone());
    // Warm-up: size the trail buffers / register the cell.
    sm.push();
    let _ = store.get_int_var_mut(id).remove(values[0], &mut sm);
    sm.pop();
    let start = Instant::now();
    for i in 0..n {
        let v = black_box(values[i % values.len()]);
        sm.push();
        black_box(store.get_int_var_mut(id).remove(v, &mut sm));
        sm.pop();
    }
    let ns = start.elapsed().as_nanos() / n as u128;
    assert!(store
        .get_int_var(id)
        .domain()
        .iter()
        .eq(values.iter().copied()));
    ns
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("repetitions must be an integer"))
        .unwrap_or(1000);
    assert!(
        (1..=1_000_000).contains(&n),
        "repetitions must be in 1..=1_000_000"
    );
    println!(
        "cardinality,width,stride,requested,storage,status,build_ns,iterate_ns,member_ns,\
         trailing_ns,copying_ns"
    );
    for cardinality in [32_i64, 256, 2_048] {
        for stride in [1_i64, 4, 64, 1_024, 1_000_000] {
            let width = (cardinality - 1) * stride + 1;
            let values: Vec<i64> = (0..cardinality).map(|i| i * stride - width / 2).collect();
            let intervals: Vec<(i64, i64)> = values.iter().map(|&v| (v, v)).collect();
            for (name, storage) in [
                ("bitset", DomainStorage::Bitset),
                ("discrete", DomainStorage::Discrete),
                ("auto", DomainStorage::Auto),
            ] {
                let Some(domain) = Domain::try_from_intervals_with_storage(&intervals, storage)
                else {
                    println!("{cardinality},{width},{stride},{name},,unsupported,,,,,");
                    continue;
                };
                assert!(domain.iter().eq(values.iter().copied()));
                let chosen = match domain.storage() {
                    DomainStorage::Bitset => "bitset",
                    _ => "discrete",
                };
                // Fewer builds for the wide Bitsets (up to 2 MiB each).
                let builds = n.min((100_000_000 / width as usize).max(5));
                let start = Instant::now();
                for _ in 0..builds {
                    black_box(
                        Domain::try_from_intervals_with_storage(black_box(&intervals), storage)
                            .unwrap(),
                    );
                }
                let build = start.elapsed().as_nanos() / builds as u128;
                let start = Instant::now();
                for _ in 0..n {
                    for v in black_box(&domain).iter() {
                        black_box(v);
                    }
                }
                let iter = start.elapsed().as_nanos() / n as u128;
                let start = Instant::now();
                for _ in 0..n {
                    for &v in &values {
                        black_box(domain.contains(black_box(v)));
                        black_box(domain.contains(black_box(v + 1)));
                    }
                }
                let member = start.elapsed().as_nanos() / (2 * values.len() as u128 * n as u128);
                let trailing = trail_round_trip::<TrailingStateManager>(&domain, &values, n);
                let copying = trail_round_trip::<CopyingStateManager>(&domain, &values, n);
                println!(
                    "{cardinality},{width},{stride},{name},{chosen},ok,{build},{iter},{member},\
                     {trailing},{copying}"
                );
            }
        }
    }
}

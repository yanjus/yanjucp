// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! VRP LNS (customer-removal neighbourhoods over the successor variables):
//! reaches the exact optimum on small Solomon-like instances within a modest
//! node budget, returns valid routes and is deterministic for a seed.

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::solomon_like;
use yanju_apps::{LnsOptions, VrpSolveOptions};

fn lns(nodes: u64, seed: u64) -> VrpSolveOptions {
    VrpSolveOptions {
        node_limit: Some(nodes),
        time_limit_ms: None,
        lns: Some(LnsOptions {
            seed,
            ..LnsOptions::default()
        }),
    }
}

#[test]
fn test_vrp_lns_matches_exact_optimum_on_small_instances() {
    for (n, k, clustered, iseed) in [(7, 2, false, 1), (7, 2, true, 2), (8, 3, false, 3)] {
        let inst = solomon_like(n, k, clustered, 120, iseed);
        let exact = inst.model.solve().unwrap();
        assert!(exact.optimal);
        for seed in 1..=2 {
            let sol = inst.model.solve_with(&lns(3_000, seed)).unwrap();
            assert_eq!(inst.model.check_solution(&sol.routes), Ok(sol.cost));
            // `optimal` only when LNS proved it, and then it must be right.
            assert!(!sol.optimal || sol.cost == exact.cost);
            assert_eq!(
                sol.cost, exact.cost,
                "{n} customers, instance {iseed}, LNS seed {seed}"
            );
        }
    }
}

#[test]
fn test_vrp_lns_is_deterministic_for_a_seed() {
    let inst = solomon_like(8, 3, true, 120, 5);
    let a = inst.model.solve_with(&lns(1_500, 7)).unwrap();
    let b = inst.model.solve_with(&lns(1_500, 7)).unwrap();
    assert_eq!(a, b);
}

#[test]
fn test_vrp_lns_default_options_are_bounded_and_proofs_reported() {
    // No limits at all: the default total node budget applies.
    // Without that budget, R12 would take 3 s and R15 55 s (release).
    let inst = solomon_like(12, 3, false, 120, 1);
    let t = std::time::Instant::now();
    let sol = inst
        .model
        .solve_with(&VrpSolveOptions {
            lns: Some(LnsOptions::default()),
            ..VrpSolveOptions::default()
        })
        .unwrap();
    assert_eq!(inst.model.check_solution(&sol.routes), Ok(sol.cost));
    // 20k nodes: ~1-3 s in release; debug builds are ~30x slower.
    let bound = if cfg!(debug_assertions) { 240 } else { 15 };
    assert!(
        t.elapsed() < std::time::Duration::from_secs(bound),
        "12 customers with default LNS options took {:?}",
        t.elapsed()
    );
    // A tiny instance is proven optimal by LNS itself.
    let small = solomon_like(4, 2, false, 120, 3);
    let exact = small.model.solve().unwrap();
    let sol = small
        .model
        .solve_with(&VrpSolveOptions {
            lns: Some(LnsOptions::default()),
            ..VrpSolveOptions::default()
        })
        .unwrap();
    assert_eq!(sol.cost, exact.cost);
    assert!(sol.optimal, "LNS proved it: the flag must say so");
}

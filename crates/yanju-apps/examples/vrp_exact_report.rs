// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact CVRPTW solve times and search-tree sizes.
//!
//! ```text
//! cargo run --release -p yanju-apps --example vrp_exact_report -- [--nodes]
//! ```
//! Instances: the 10-customer / 3-vehicle `medium_instance` of
//! `benches/instances/mod.rs` (identical vehicles, capacity 12, service 5, a few
//! time windows), its 7- and 9-customer prefixes, a heterogeneous variant
//! (capacities 12, 12, 9), and the Solomon-like R/C 10- and 12-customer
//! instances of `vrptw_report`. Time = median of 3 runs. `--nodes` also
//! reports the number of search nodes, found by bisecting `node_limit` (the
//! smallest limit that still proves optimality), which needs ~20 extra solves
//! per instance.

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::medium_instance;

use std::time::Instant;
use yanju_apps::{VrpModel, VrpSolveOptions};

/// Smallest node limit under which the exact search still proves optimality.
fn nodes(m: &VrpModel) -> u64 {
    let proves = |limit: u64| {
        m.solve_with(&VrpSolveOptions {
            node_limit: Some(limit),
            ..Default::default()
        })
        .is_ok_and(|s| s.optimal)
    };
    let mut hi = 1u64;
    while !proves(hi) {
        hi *= 2;
    }
    let mut lo = hi / 2; // does not prove (or 0)
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if proves(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    // `optimal` means nodes < limit, so the search used `hi - 1` nodes.
    hi - 1
}

fn main() {
    let with_nodes = std::env::args().any(|a| a == "--nodes");
    let mut cases: Vec<(String, VrpModel)> = vec![
        (
            "medium 7 cust / 3 veh".into(),
            medium_instance(7, vec![12; 3]),
        ),
        (
            "medium 9 cust / 3 veh".into(),
            medium_instance(9, vec![12; 3]),
        ),
        (
            "medium 10 cust / 3 veh".into(),
            medium_instance(10, vec![12; 3]),
        ),
        (
            "medium 10 cust / 3 veh, caps 12,12,9".into(),
            medium_instance(10, vec![12, 12, 9]),
        ),
    ];
    for (n, clustered, seed) in [(10, false, 1), (10, true, 1), (12, false, 2), (12, true, 2)] {
        let name = format!(
            "{} {n} cust / 3 veh, tw 120",
            if clustered { "C" } else { "R" }
        );
        cases.push((
            name,
            instances::solomon_like(n, 3, clustered, 120, seed).model,
        ));
    }
    println!("| instance | cost | optimal | time ms | nodes |");
    println!("|---|---:|---|---:|---:|");
    for (name, m) in &cases {
        let mut times = Vec::new();
        let mut out = None;
        for _ in 0..3 {
            let t = Instant::now();
            let r = m.solve();
            times.push(t.elapsed().as_millis());
            out = Some(r);
        }
        times.sort_unstable();
        let sol = out.expect("ran").expect("solvable");
        let nodes = if with_nodes {
            nodes(m).to_string()
        } else {
            "-".into()
        };
        println!(
            "| {name} | {} | {} | {} | {nodes} |",
            sol.cost,
            if sol.optimal { "yes" } else { "no" },
            times[1]
        );
    }
}

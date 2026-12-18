// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact (node/time limited) vs LNS on Solomon-like CVRPTW instances.
//!
//! ```text
//! cargo run --release -p yanju-apps --example vrptw_report -- [node_limit] [time_ms]
//! ```
//! Defaults: 300000 nodes, 5000 ms for the exact search. LNS runs are
//! seeded and deterministic; time is the median of 3 runs.

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::solomon_like;
use std::time::Instant;
use yanju_apps::{LnsOptions, VrpSolveOptions};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let nodes: u64 = a.first().and_then(|s| s.parse().ok()).unwrap_or(300_000);
    let ms: u64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(5_000);
    println!("Exact limits: {nodes} nodes, {ms} ms. `*` = limit hit, no optimality proof.\n");
    println!("| instance | planted UB | method | cost | optimal | time ms |");
    println!("|---|---:|---|---:|---|---:|");
    let cases = [
        ("R 10 cust / 3 veh, tw 120", 10, 3, false, 120, 1),
        ("C 10 cust / 3 veh, tw 120", 10, 3, true, 120, 1),
        ("R 12 cust / 3 veh, tw 120", 12, 3, false, 120, 2),
        ("C 12 cust / 3 veh, tw 120", 12, 3, true, 120, 2),
        ("R 15 cust / 4 veh, tw 120", 15, 4, false, 120, 3),
        ("C 15 cust / 4 veh, tw 120", 15, 4, true, 120, 3),
    ];
    for (name, n, k, clustered, tw, seed) in cases {
        let inst = solomon_like(n, k, clustered, tw, seed);
        let lns = |iterations, repair, frac| VrpSolveOptions {
            node_limit: Some(nodes),
            time_limit_ms: Some(ms),
            lns: Some(LnsOptions {
                destroy_fraction: frac,
                iterations,
                repair_node_limit: Some(repair),
                seed: 0x5EED,
            }),
        };
        let methods = [
            (
                "exact B&B",
                VrpSolveOptions {
                    node_limit: Some(nodes),
                    time_limit_ms: Some(ms),
                    lns: None,
                },
            ),
            ("LNS 200 it, 0.3, repair 2000", lns(200, 2_000, 0.3)),
            ("LNS 1000 it, 0.3, repair 500", lns(1_000, 500, 0.3)),
            ("LNS 1000 it, 0.5, repair 2000", lns(1_000, 2_000, 0.5)),
        ];
        for (mn, opts) in methods {
            let mut times = Vec::new();
            let mut out = None;
            for _ in 0..3 {
                let t = Instant::now();
                let r = inst.model.solve_with(&opts);
                times.push(t.elapsed().as_millis());
                out = Some(r);
                if times[0] > 1000 {
                    break;
                }
            }
            times.sort_unstable();
            let t = times[times.len() / 2];
            let (cost, opt) = match out.unwrap() {
                Ok(s) => (s.cost.to_string(), if s.optimal { "yes" } else { "no*" }),
                Err(e) => (format!("{e:?}"), "no*"),
            };
            println!(
                "| {name} | {} | {mn} | {cost} | {opt} | {t} |",
                inst.planted_cost
            );
        }
    }
}

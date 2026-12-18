// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LNS quality on the Solomon-like CVRPTW instances: gap to the optimum (or
//! best known cost) over several LNS seeds, against the exact branch and
//! bound under the same node budget. See BENCHMARKS.md, "LNS".
//!
//! ```text
//! cargo run --release -p yanju-apps --example vrptw_lns_report -- [seeds] [filter]
//! ```
//! Default: seeds 1..=5, every instance (`filter`: substring of the name). Every run also has a 5000 ms time limit; runs that
//! stop on their node budget are deterministic for their seed. Time is the
//! mean wall clock per run.

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::solomon_like;
use std::time::Instant;
use yanju_apps::{LnsOptions, VrpSolveOptions};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let seeds: u64 = a.first().and_then(|s| s.parse().ok()).unwrap_or(5);
    let filter = a.get(1).cloned().unwrap_or_default();
    // (name, customers, vehicles, clustered, tw, seed, reference cost, proven optimal).
    // References: exact B&B of `vrptw_report` (R15/C15: best known, not proven).
    let cases = [
        ("R10", 10, 3, false, 120, 1, 470, true),
        ("C10", 10, 3, true, 120, 1, 251, true),
        ("R12", 12, 3, false, 120, 2, 509, true),
        ("C12", 12, 3, true, 120, 2, 271, true),
        ("R15", 15, 4, false, 120, 3, 471, false),
        ("C15", 15, 4, true, 120, 3, 342, false),
    ];
    let lns = |iterations: u64| LnsOptions {
        iterations,
        ..LnsOptions::default()
    };
    // (label, LNS options or exact, node budget).
    let configs: [(&str, Option<LnsOptions>, Option<u64>); 7] = [
        ("exact B&B, 5k nodes", None, Some(5_000)),
        ("LNS, 5k nodes", Some(lns(u64::MAX)), Some(5_000)),
        ("exact B&B, 20k nodes", None, Some(20_000)),
        ("LNS, 20k nodes", Some(lns(u64::MAX)), Some(20_000)),
        ("exact B&B, 100k nodes", None, Some(100_000)),
        ("LNS, 100k nodes", Some(lns(u64::MAX)), Some(100_000)),
        ("LNS, LnsOptions::default()", Some(lns(200)), None),
    ];
    println!(
        "LNS seeds 1..={seeds}; 5000 ms time limit per run. `ref*` = best known, not proven.\n"
    );
    println!(
        "| instance (ref) | method | cost per seed | mean | mean gap % | best gap % | mean ms |"
    );
    println!("|---|---|---|---:|---:|---:|---:|");
    for (name, n, k, clustered, tw, iseed, reference, proven) in cases {
        if !name.contains(&filter) {
            continue;
        }
        let inst = solomon_like(n, k, clustered, tw, iseed);
        for (label, opts, nodes) in &configs {
            let runs = if opts.is_some() { seeds } else { 1 };
            let mut costs = Vec::new();
            let mut tms = 0u128;
            for seed in 1..=runs {
                let o = VrpSolveOptions {
                    node_limit: *nodes,
                    time_limit_ms: Some(5_000),
                    lns: opts.clone().map(|l| LnsOptions { seed, ..l }),
                };
                let t = Instant::now();
                let r = inst.model.solve_with(&o);
                tms += t.elapsed().as_millis();
                costs.push(r.map(|s| s.cost).ok());
            }
            let gap = |c: f64| 100.0 * (c - reference as f64) / reference as f64;
            let found: Vec<i64> = costs.iter().flatten().copied().collect();
            let per: Vec<String> = costs
                .iter()
                .map(|c| c.map_or("-".into(), |v| v.to_string()))
                .collect();
            let (mean, mgap, bgap) = if found.len() == costs.len() {
                let m = found.iter().sum::<i64>() as f64 / found.len() as f64;
                let b = *found.iter().min().unwrap() as f64;
                (
                    format!("{m:.1}"),
                    format!("{:.2}", gap(m)),
                    format!("{:.2}", gap(b)),
                )
            } else {
                ("-".into(), "-".into(), "-".into())
            };
            println!(
                "| {name} ({reference}{}) | {label} | {} | {mean} | {mgap} | {bgap} | {} |",
                if proven { "" } else { "*" },
                per.join(" "),
                tms / u128::from(runs),
            );
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LNS quality report on the optimisation instances of `benches/instances`
//! (Golomb rulers, job shop ft06): best objective reached by `LnsStrategy`
//! within a fixed total node budget, over several LNS seeds and first-solution
//! heuristics. Printed as markdown tables (see BENCHMARKS.md, "LNS").
//!
//! ```text
//! cargo run --release -p yanju-search --example lns_report -- [filter] [node_budget] [time_ms] [seeds]
//! ```
//! Defaults: all instances, 50000 nodes, 10000 ms (total budget of one LNS
//! run), seeds 1..=5. Node counts and objectives are deterministic (seeded);
//! time is wall clock of a single run.

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::*;
use std::time::Instant;
use yanju_core::solver::{SolveConfig, SolveStatus};
use yanju_core::variables::VarId;
use yanju_search::{LnsNeighbourhood, LnsStrategy};

type Build = Box<dyn Fn() -> Inst>;

/// (name, builder, known optimum, decision variables by creation order).
fn instances() -> Vec<(String, Build, i64, Vec<VarId>)> {
    let mut v: Vec<(String, Build, i64, Vec<VarId>)> = Vec::new();
    for (m, h, opt) in [(8, 50, 34), (9, 60, 44), (10, 80, 55)] {
        // Marks are the first `m` variables.
        let dec = (0..m as u32).map(VarId).collect();
        v.push((
            format!("golomb {m}"),
            Box::new(move || golomb(m, h)),
            opt,
            dec,
        ));
    }
    // Start variables are the first 36 variables.
    let dec = (0..36).map(VarId).collect();
    v.push(("ft06".into(), Box::new(ft06), FT06_OPT, dec));
    v
}

const HEURS: [Heur; 4] = [Heur::Input, Heur::FirstFail, Heur::DomWDeg, Heur::Impact];

/// One LNS configuration of the report: label and builder from (seed,
/// decision variables of the instance).
struct Cfg {
    label: &'static str,
    make: fn(u64, &[VarId]) -> LnsStrategy,
}

fn base(seed: u64) -> LnsStrategy {
    let mut l = LnsStrategy::new(0.3, u64::MAX);
    l.repair_node_limit = Some(300);
    l.seed = seed;
    l
}

fn only(seed: u64, h: LnsNeighbourhood) -> LnsStrategy {
    let mut l = base(seed);
    l.neighbourhoods = vec![h];
    l
}

fn configs() -> Vec<Cfg> {
    vec![
        Cfg {
            label: "classic: random, fixed 0.3, repair 300",
            make: |seed, _| {
                let mut l = only(seed, LnsNeighbourhood::Random);
                l.adaptive = false;
                l
            },
        },
        Cfg {
            label: "adaptive random",
            make: |seed, _| only(seed, LnsNeighbourhood::Random),
        },
        Cfg {
            label: "adaptive block",
            make: |seed, _| only(seed, LnsNeighbourhood::Block),
        },
        Cfg {
            label: "adaptive graph",
            make: |seed, _| only(seed, LnsNeighbourhood::ConstraintGraph),
        },
        Cfg {
            label: "adaptive value",
            make: |seed, _| only(seed, LnsNeighbourhood::ValueWindow),
        },
        Cfg {
            label: "adaptive, all 4 (default)",
            make: |seed, _| base(seed),
        },
        Cfg {
            label: "adaptive, all 4, decision vars",
            make: |seed, dec| {
                let mut l = base(seed);
                l.decision_vars = Some(dec.to_vec());
                l
            },
        },
    ]
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let filter = a.first().cloned().unwrap_or_default();
    let nodes: u64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let ms: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let seeds: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    println!("Budget per LNS run: {nodes} nodes, {ms} ms; LNS seeds 1..={seeds}.\n");
    println!("| instance (opt) | heuristic | LNS config | first | best per seed | mean | gap % | mean nodes | mean ms |");
    println!("|---|---|---|---:|---|---:|---:|---:|---:|");
    for (name, build, opt, dec) in instances() {
        if !name.contains(&filter) {
            continue;
        }
        for h in HEURS {
            // First solution of this heuristic (what every LNS run starts from).
            let mut inst = build();
            h.apply(&mut inst.solver);
            inst.solver.set_config(SolveConfig {
                node_limit: Some(nodes),
                ..SolveConfig::default()
            });
            let first = inst.solver.solve();
            let first_obj = match (first.status, first.solution) {
                (SolveStatus::Sat, Some(s)) => s[&inst.obj.unwrap()].to_string(),
                _ => {
                    println!(
                        "| {name} ({opt}) | {} | (no first solution within the budget) | - | - | - | - | - | - |",
                        h.label()
                    );
                    continue;
                }
            };
            // Reference: plain branch and bound under the same budget.
            let mut inst = build();
            h.apply(&mut inst.solver);
            inst.solver.set_config(SolveConfig {
                node_limit: Some(nodes),
                time_limit_ms: Some(ms),
                ..SolveConfig::default()
            });
            let t = Instant::now();
            let bb = inst.solver.minimize(inst.obj.unwrap());
            let bb_obj = bb.objective_value.map_or("-".into(), |v| v.to_string());
            println!(
                "| {name} ({opt}) | {} | DFS branch and bound (reference) | {first_obj} | {bb_obj} | {bb_obj} | {} | {} | {} |",
                h.label(),
                bb.objective_value.map_or("-".into(), |v| format!(
                    "{:.1}",
                    100.0 * (v - opt) as f64 / opt as f64
                )),
                bb.stats.nodes,
                t.elapsed().as_millis(),
            );
            for cfg in configs() {
                let mut bests = Vec::new();
                let (mut tn, mut tms) = (0u64, 0u128);
                for seed in 1..=seeds {
                    let mut inst = build();
                    h.apply(&mut inst.solver);
                    inst.solver.set_config(SolveConfig {
                        node_limit: Some(nodes),
                        time_limit_ms: Some(ms),
                        ..SolveConfig::default()
                    });
                    let lns = (cfg.make)(seed, &dec);
                    let t = Instant::now();
                    let res = lns.solve(&mut inst.solver, inst.obj.unwrap());
                    tms += t.elapsed().as_millis();
                    tn += res.stats.nodes;
                    bests.push(res.objective_value);
                }
                let found: Vec<i64> = bests.iter().flatten().copied().collect();
                let (mean, gap) = if found.len() == bests.len() && !found.is_empty() {
                    let m = found.iter().sum::<i64>() as f64 / found.len() as f64;
                    (
                        format!("{m:.1}"),
                        format!("{:.1}", 100.0 * (m - opt as f64) / opt as f64),
                    )
                } else {
                    ("-".into(), "-".into())
                };
                let per_seed: Vec<String> = bests
                    .iter()
                    .map(|b| b.map_or("-".into(), |v| v.to_string()))
                    .collect();
                println!(
                    "| {name} ({opt}) | {} | {} | {first_obj} | {} | {mean} | {gap} | {} | {} |",
                    h.label(),
                    cfg.label,
                    per_seed.join(" "),
                    tn / seeds,
                    tms / u128::from(seeds),
                );
            }
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Heuristic x strategy x family comparison on the hard instances of
//! `benches/instances`, printed as markdown tables.
//!
//! ```text
//! cargo run --release -p yanju-search --example heuristics_report -- [filter] [node_limit] [time_ms]
//! ```
//! `filter`: substring of the family name (default: all; `ac` = only the
//! consistency-algorithm table). Defaults: 200000 nodes, 3000 ms per run
//! (both are total budgets of one run).

#[path = "../benches/instances/mod.rs"]
mod instances;

use instances::*;
use std::time::Instant;

type Build = Box<dyn Fn() -> Inst>;

fn families() -> Vec<(String, Build)> {
    let mut v: Vec<(String, Build)> = Vec::new();
    for (t, seed) in [
        (0.26, 1),
        (0.26, 4),
        (0.26, 8),
        (0.29, 6),
        (0.29, 7),
        (0.29, 8),
    ] {
        v.push((
            format!("rb n=40 d=15 dens=0.4 t={t} seed={seed}"),
            Box::new(move || rb_csp(40, 15, 0.4, t, seed)),
        ));
    }
    for n in [9, 10, 11] {
        v.push((format!("langford L(2,{n})"), Box::new(move || langford(n))));
    }
    for n in [4, 5] {
        v.push((
            format!("magic square {n}"),
            Box::new(move || magic_square(n)),
        ));
    }
    for (m, h) in [(7, 30), (8, 40), (9, 50)] {
        v.push((format!("golomb {m} marks"), Box::new(move || golomb(m, h))));
    }
    for n in [40, 80] {
        v.push((format!("queens {n}"), Box::new(move || queens(n))));
    }
    v.push(("jobshop ft06".into(), Box::new(ft06)));
    v
}

const HEURS: [Heur; 7] = [
    Heur::Input,
    Heur::FirstFail,
    Heur::DomDeg,
    Heur::DomWDeg,
    Heur::Impact,
    Heur::RandomVar(42),
    Heur::RandomValFF(42),
];

fn status(o: &Outcome, has_obj: bool) -> String {
    let st = format!("{:?}", o.res.status);
    match (o.complete, has_obj) {
        (true, true) if o.res.status == yanju_core::SolveStatus::Sat => "OPT".into(),
        (true, _) => st,
        (false, _) => format!("{st}*"),
    }
}

/// Run `f`; if the first run took under 2 s repeat it twice more and report
/// the median time (counts are deterministic, so the first outcome is kept).
fn timed(mut f: impl FnMut() -> Outcome) -> (Outcome, u128) {
    let t = Instant::now();
    let o = f();
    let mut ts = vec![t.elapsed().as_millis()];
    if ts[0] < 2000 {
        for _ in 0..2 {
            let t = Instant::now();
            f();
            ts.push(t.elapsed().as_millis());
        }
    }
    ts.sort_unstable();
    (o, ts[ts.len() / 2])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let filter = args.first().cloned().unwrap_or_default();
    let nodes: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3_000);
    println!("Limits per run: {nodes} nodes, {ms} ms. `*` = a limit was hit (no proof).\n");

    for (name, build) in families() {
        if filter == "ac" || !name.contains(&filter) {
            continue;
        }
        let has_obj = build().obj.is_some();
        println!("### {name}\n");
        println!("| heuristic | strategy | status | nodes | backtracks | time ms | best obj |");
        println!("|---|---|---|---:|---:|---:|---:|");
        let strats: Vec<Strat> = if has_obj {
            vec![Strat::Dfs, Strat::Lns(0.3, 500, 300)]
        } else {
            vec![Strat::Dfs, Strat::Luby(100)]
        };
        for h in HEURS {
            for st in &strats {
                // Counts are deterministic (seeded); time is the median of 3 runs.
                let (o, t) = timed(|| run(build(), h, *st, nodes, ms));
                let o = &o;
                println!(
                    "| {} | {} | {} | {} | {} | {} | {} |",
                    h.label(),
                    st.label(),
                    status(o, has_obj),
                    o.res.stats.nodes,
                    o.res.stats.backtracks,
                    t,
                    o.res.objective_value.map_or("-".into(), |v| v.to_string()),
                );
            }
        }
        println!();
    }

    if filter.is_empty() || filter == "ac" {
        ac_report(nodes, ms);
    }
}

/// Same search (FirstFail, DFS), different consistency algorithm.
fn ac_report(nodes: u64, ms: u64) {
    println!("### Consistency algorithms (FirstFail, DFS)\n");
    println!("| instance | algorithm | status | nodes | backtracks | time ms |");
    println!("|---|---|---|---:|---:|---:|");
    let cases: Vec<(&str, Build)> = vec![
        (
            "rb n=40 d=15 t=0.26 seed=1",
            Box::new(|| rb_csp(40, 15, 0.4, 0.26, 1)),
        ),
        ("langford L(2,9)", Box::new(|| langford(9))),
        ("queens 40", Box::new(|| queens(40))),
    ];
    let algos = [
        ("SimpleFixPoint", Algo::SimpleFixPoint),
        ("AC-3", Algo::PropFifo),
        ("AC-4", Algo::PropCounterLifo),
        ("AC-6", Algo::PropCyclicSweep),
        ("AC-2001", Algo::VarFifoStamped),
    ];
    for (cn, build) in &cases {
        for (an, algo) in algos {
            set_algo(algo);
            let (o, t) = timed(|| run(build(), Heur::FirstFail, Strat::Dfs, nodes, ms));
            set_algo(Algo::SimpleFixPoint);
            let o = &o;
            println!(
                "| {cn} | {an} | {} | {} | {} | {t} |",
                status(o, false),
                o.res.stats.nodes,
                o.res.stats.backtracks
            );
        }
    }
    println!();
}

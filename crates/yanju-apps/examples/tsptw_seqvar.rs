// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! TSP with time windows on a `SeqVar` (Delecluse, Schaus, Van Hentenryck,
//! CP 2022, <https://doi.org/10.4230/LIPIcs.CP.2022.19>), mirroring MaxiCP's
//! `TSPTWSeqVar` (<https://github.com/aia-uclouvain/maxicp>): a path from
//! the depot to its copy visiting every customer in its window, minimising
//! the travelled distance.
//!
//! ```text
//! cargo run --release -p yanju-apps --example tsptw_seqvar -- FILE [ci|ff|root] [TIME_LIMIT_S]
//! ```
//!
//! FILE: a Dumas instance as distributed with MaxiCP (Y. Dumas, J. Desrosiers,
//! E. Gelinas, M. M. Solomon, "An optimal algorithm for the traveling salesman
//! problem with time windows", Operations Research, 1995; `n`, the `n x n`
//! distance matrix, then `earliest latest` per node). As in MaxiCP the depot
//! is duplicated at the end and the matrix is closed under shortest paths
//! (triangle inequality). Branching: `ci` cheapest insertion (default),
//! `ff` first fail; `root` prints the root fix-point (members, windows,
//! insertion counts) and stops.

use std::time::Instant;
use yanju_core::variables::{PropId, VarId};
use yanju_core::{Domain, SolveConfig, SolveStatus, Solver, TrailingStateManager};
use yanju_propagators::seqvar::{add_seq_var, Distance, TransitionTimes};
use yanju_search::{SeqCheapestInsertion, SeqFirstFail};

struct Instance {
    n: usize,
    dist: Vec<Vec<i64>>,
    tw: Vec<(i64, i64)>,
}

fn read(path: &str) -> Instance {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let mut it = text
        .split_whitespace()
        .map(|t| t.parse::<i64>().expect("integer"));
    let n = it.next().expect("n") as usize;
    let mut dist = vec![vec![0; n + 1]; n + 1];
    for row in dist.iter_mut().take(n) {
        for x in row.iter_mut().take(n) {
            *x = it.next().expect("distance");
        }
    }
    let mut tw: Vec<(i64, i64)> = (0..n)
        .map(|_| (it.next().expect("earliest"), it.next().expect("latest")))
        .collect();
    // The depot's copy closes the path.
    let first = dist[0].clone();
    dist[n] = first;
    dist[n][n] = 0;
    for row in dist.iter_mut().take(n) {
        row[n] = row[0];
    }
    tw.push(tw[0]);
    let n = n + 1;
    // Shortest paths (Floyd-Warshall), as MaxiCP's enforceTriangularInequality.
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let via = dist[i][k] + dist[k][j];
                if via < dist[i][j] {
                    dist[i][j] = via;
                }
            }
        }
    }
    Instance { n, dist, tw }
}

/// Distance of the tour visiting the nodes by time, if the times are a
/// feasible schedule of it (independent check).
fn check(inst: &Instance, times: &[i64]) -> Option<(Vec<usize>, i64)> {
    let mut tour: Vec<usize> = (0..inst.n).collect();
    tour.sort_by_key(|&i| (times[i], i == inst.n - 1, i != 0));
    let (mut t, mut d) = (times[0], 0);
    for w in tour.windows(2) {
        let (a, b) = (w[0], w[1]);
        d += inst.dist[a][b];
        t = (t + inst.dist[a][b]).max(inst.tw[b].0);
        if t > inst.tw[b].1 || t > times[b] {
            return None;
        }
        t = times[b];
    }
    Some((tour, d))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: tsptw_seqvar FILE [ci|ff|root] [TIME_LIMIT_S]");
        std::process::exit(2);
    };
    let branching = args.get(2).map_or("ci", String::as_str);
    let limit: u64 = args.get(3).map_or(60, |s| s.parse().expect("seconds"));
    let inst = read(path);
    let n = inst.n;
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_seq_var(&mut s, n, 0, n as u32 - 1);
    {
        let (sm, store) = s.parts_mut();
        let v = store
            .struct_var_mut::<yanju_core::SeqVar<TrailingStateManager>>(x)
            .expect("SeqVar");
        for i in 0..n as u32 {
            assert_ne!(v.require(i, sm), yanju_core::PropagResult::Failure);
        }
    }
    let time: Vec<VarId> = (0..n)
        .map(|i| {
            let (lo, hi) = if i == 0 { (0, 0) } else { inst.tw[i] };
            s.add_int_var(Domain::from_range(lo, hi))
        })
        .collect();
    let total = s.add_int_var(Domain::from_range(0, 100_000));
    s.add_constraint(TransitionTimes::new(
        PropId(0),
        x,
        time.clone(),
        inst.dist.clone(),
        None,
    ));
    s.add_constraint(Distance::new(PropId(1), x, inst.dist.clone(), total));
    if branching == "root" {
        // Root fix-point: members, then per node its window and insertions.
        s.push_node();
        let r = s.propagate();
        let st = s.store();
        let v = st
            .struct_var::<yanju_core::SeqVar<TrailingStateManager>>(x)
            .expect("SeqVar");
        println!("root {r:?} members {:?}", v.members_ordered());
        for (i, &t) in time.iter().enumerate() {
            let x = st.get_int_var(t);
            println!(
                "{i} [{}, {}] ins {}",
                x.min(),
                x.max(),
                v.n_insert(i as u32)
            );
        }
        return;
    }
    match branching {
        "ff" => s.set_branching(SeqFirstFail::new(vec![x])),
        _ => s.set_branching(SeqCheapestInsertion::new(x, inst.dist.clone())),
    }
    s.set_config(SolveConfig {
        time_limit_ms: Some(limit * 1000),
        ..s.config().clone()
    });
    let t0 = Instant::now();
    let r = s.minimize(total);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "{path}: {} nodes, branching {branching}: status {:?}, distance {:?}, {} nodes, {} fails, {ms:.1} ms",
        n - 1,
        r.status,
        r.objective_value,
        r.stats.nodes,
        r.stats.backtracks
    );
    if let Some(sol) = r.solution.as_ref() {
        let times: Vec<i64> = time.iter().map(|&t| *sol.get(&t).expect("time")).collect();
        match check(&inst, &times) {
            Some((tour, d)) => {
                assert_eq!(Some(d), r.objective_value, "distance of the tour");
                println!("tour (checked): {tour:?}");
            }
            None => {
                eprintln!("the solution's times are not a feasible schedule");
                std::process::exit(1);
            }
        }
    }
    if r.status == SolveStatus::Unsat {
        println!("infeasible");
    }
}

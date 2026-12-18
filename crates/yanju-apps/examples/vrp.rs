// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small CVRPTW: 2 vehicles (capacities 10 and 8), 7 customers, service
//! times and time windows, solved exactly and with LNS.
//!
//!   cargo run -p yanju-apps --example vrp --release

use yanju_apps::{LnsOptions, VrpModel, VrpSolveOptions};

fn main() {
    let pts: [(i64, i64); 8] = [
        (50, 50),
        (20, 80),
        (80, 80),
        (30, 20),
        (70, 20),
        (10, 50),
        (90, 50),
        (50, 90),
    ];
    let dist = pts
        .iter()
        .map(|a| {
            pts.iter()
                .map(|b| {
                    (((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as f64)
                        .sqrt()
                        .round() as i64
                })
                .collect()
        })
        .collect();
    let demands = [0, 3, 2, 2, 3, 2, 2, 1];
    let mut b = VrpModel::builder()
        .vehicle_capacities(vec![10, 8])
        .distance_matrix(dist)
        .time_window(0, 0, 400);
    for (v, &d) in demands.iter().enumerate().skip(1) {
        b = b.customer_demand(v, d).service_time(v, 5);
    }
    let model = b
        .time_window(1, 0, 150)
        .time_window(2, 50, 250)
        .time_window(5, 0, 120)
        .build();

    let exact = model.solve().expect("solvable");
    println!("exact: cost {} (optimal: {})", exact.cost, exact.optimal);
    for (v, r) in exact.routes.iter().enumerate() {
        println!("  vehicle {v}: 0 -> {r:?} -> 0");
    }
    assert_eq!(model.check_solution(&exact.routes), Ok(exact.cost));

    let lns = model
        .solve_with(&VrpSolveOptions {
            lns: Some(LnsOptions::default()),
            ..Default::default()
        })
        .expect("solvable");
    println!("lns:   cost {} (optimal: {})", lns.cost, lns.optimal);
}

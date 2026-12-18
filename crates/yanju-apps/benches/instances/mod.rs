// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CVRPTW instances shared by the benches, examples and tests (pulled in
//! with `#[path]`): the fixed 10-customer `medium_instance` and a
//! Solomon-style generator.
//!
//! Nothing is downloaded: the Solomon-style instances are generated deterministically from a
//! seed in the spirit of Solomon's R (uniform random geometry) and C
//! (clustered geometry) classes (M. M. Solomon, "Algorithms for the vehicle
//! routing and scheduling problems with time window constraints",
//! Operations Research, 1987). Distances are rounded Euclidean distances on a
//! 100 x 100 grid, depot (node 0) at (50, 50). Time windows are built around a
//! *planted* feasible solution (customers sorted by polar angle around the depot
//! and cut into `vehicles` consecutive routes), so every instance is feasible
//! and the planted cost is a known upper bound on the optimum.
#![allow(dead_code)]

use yanju_apps::VrpModel;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

pub struct Instance {
    pub model: VrpModel,
    /// Cost of the planted solution (upper bound on the optimum).
    pub planted_cost: i64,
}

/// `clustered = false`: R-type (uniform), `true`: C-type (3 clusters, radius 8).
/// `tw`: time-window width (C-type) or maximum width (R-type, minimum `tw/3`);
/// wider windows = looser problem = more routing freedom for the search.
pub fn solomon_like(
    customers: usize,
    vehicles: usize,
    clustered: bool,
    tw: i64,
    seed: u64,
) -> Instance {
    let mut rng = Rng::new(seed);
    let mut pts: Vec<(i64, i64)> = vec![(50, 50)];
    let centers = [(20, 25), (80, 30), (45, 85)];
    for i in 0..customers {
        pts.push(if clustered {
            let c = centers[i % 3];
            (c.0 + rng.range(-8, 8), c.1 + rng.range(-8, 8))
        } else {
            (rng.range(0, 100), rng.range(0, 100))
        });
    }
    let dist = |a: usize, b: usize| {
        let (dx, dy) = ((pts[a].0 - pts[b].0) as f64, (pts[a].1 - pts[b].1) as f64);
        (dx * dx + dy * dy).sqrt().round() as i64
    };
    let matrix: Vec<Vec<i64>> = (0..=customers)
        .map(|a| (0..=customers).map(|b| dist(a, b)).collect())
        .collect();
    let demand: Vec<i64> = (0..=customers)
        .map(|i| if i == 0 { 0 } else { rng.range(10, 30) })
        .collect();
    let service = if clustered { 20 } else { 10 };

    // Planted routes: sort by angle, cut into `vehicles` chunks.
    let mut order: Vec<usize> = (1..=customers).collect();
    order.sort_by(|&a, &b| {
        let ang = |i: usize| ((pts[i].1 - 50) as f64).atan2((pts[i].0 - 50) as f64);
        ang(a).total_cmp(&ang(b))
    });
    let chunk = customers.div_ceil(vehicles);
    let routes: Vec<&[usize]> = order.chunks(chunk).collect();
    let capacity = routes
        .iter()
        .map(|r| r.iter().map(|&c| demand[c]).sum::<i64>())
        .max()
        .unwrap_or(0)
        + 10;

    let mut window = vec![(0i64, 0i64); customers + 1];
    let (mut planted_cost, mut back_latest) = (0, 0);
    for r in &routes {
        let (mut t, mut at) = (0i64, 0usize);
        for &c in r.iter() {
            t += dist(at, c);
            planted_cost += dist(at, c);
            let w = if clustered { tw } else { rng.range(tw / 3, tw) };
            let a = rng.range(0, w);
            window[c] = ((t - a).max(0), t + (w - a));
            t = t.max(window[c].0) + service; // leave after service, no waiting in the plan
            at = c;
        }
        planted_cost += dist(at, 0);
        back_latest = back_latest.max(t + dist(at, 0));
    }

    let mut b = VrpModel::builder()
        .vehicles(vehicles, capacity)
        .distance_matrix(matrix)
        .time_window(0, 0, back_latest + 60);
    for c in 1..=customers {
        b = b
            .customer_demand(c, demand[c])
            .time_window(c, window[c].0, window[c].1)
            .service_time(c, service);
    }
    Instance {
        model: b.build(),
        planted_cost,
    }
}

/// ~10 customers, 3 vehicles (capacities `caps`), service 5 and a few time
/// windows: the first `customers` (at most 10) of 11 fixed points.
pub fn medium_instance(customers: usize, caps: Vec<i64>) -> VrpModel {
    let pts: [(i64, i64); 11] = [
        (50, 50),
        (20, 80),
        (80, 80),
        (30, 20),
        (70, 20),
        (10, 50),
        (90, 50),
        (50, 90),
        (50, 10),
        (35, 65),
        (65, 35),
    ];
    let pts = &pts[..=customers];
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
    let mut b = VrpModel::builder()
        .vehicle_capacities(caps)
        .distance_matrix(dist);
    for v in 1..=customers {
        b = b.customer_demand(v, 2 + (v as i64 % 3)).service_time(v, 5);
    }
    for (v, lo, hi) in [
        (0, 0, 400),
        (1, 0, 150),
        (2, 50, 250),
        (5, 0, 120),
        (8, 100, 300),
    ] {
        if v <= customers {
            b = b.time_window(v, lo, hi);
        }
    }
    b.build()
}

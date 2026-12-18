// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-vehicle CVRPTW: solution checker + brute-force cross-check.

mod common;
#[path = "../benches/instances/mod.rs"]
mod instances;

use common::perms;
use instances::medium_instance;
use yanju_apps::{
    LnsOptions, RoutingModel, SolutionViolation, SolveError, VrpModel, VrpSolution, VrpSolveOptions,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// Independent evaluation of fixed routes (plain i64 arithmetic).
fn eval(m: &VrpModel, routes: &[Vec<usize>]) -> Option<i64> {
    let (dlo, dhi) = m.time_windows.first().copied().unwrap_or((0, i64::MAX));
    let tw = |v: usize| m.time_windows.get(v).copied().unwrap_or((0, i64::MAX));
    let svc = |v: usize| m.service_times.get(v).copied().unwrap_or(0);
    let dem = |v: usize| m.demands.get(v).copied().unwrap_or(0);
    let mut cost = 0;
    for (veh, r) in routes.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        let mut t = dlo;
        let mut load = 0;
        let mut cur = 0;
        for &c in r {
            cost += m.distance_matrix[cur][c];
            t += m.distance_matrix[cur][c];
            t = t.max(tw(c).0);
            if t > tw(c).1 {
                return None;
            }
            t += svc(c);
            load += dem(c);
            cur = c;
        }
        if load > m.capacities[veh] {
            return None;
        }
        cost += m.distance_matrix[cur][0];
        if t + m.distance_matrix[cur][0] > dhi {
            return None;
        }
    }
    Some(cost)
}

/// Cheapest feasible plan by exhaustive enumeration.
fn brute(m: &VrpModel) -> Option<i64> {
    let k = m.capacities.len();
    let c = m.distance_matrix.len() - 1;
    let mut best: Option<i64> = None;
    for code in 0..k.pow(c as u32) {
        let mut groups = vec![Vec::new(); k];
        let mut x = code;
        for cust in 1..=c {
            groups[x % k].push(cust);
            x /= k;
        }
        // Best order per vehicle, independently.
        let mut total = 0;
        let mut ok = true;
        for (v, g) in groups.iter().enumerate() {
            let mut bv: Option<i64> = None;
            for p in perms(g) {
                let mut routes = vec![Vec::new(); k];
                routes[v] = p;
                if let Some(cst) = eval(m, &routes) {
                    bv = Some(bv.map_or(cst, |b: i64| b.min(cst)));
                }
            }
            match bv {
                Some(b) => total += b,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            best = Some(best.map_or(total, |b| b.min(total)));
        }
    }
    best
}

fn random_model(rng: &mut Rng) -> VrpModel {
    let c = rng.range(1, 6) as usize;
    // Mostly up to 3 vehicles; sometimes up to 5 (often more than customers).
    let k = if rng.range(0, 4) == 0 {
        rng.range(1, 5)
    } else {
        rng.range(1, 3)
    } as usize;
    let n = c + 1;
    // 0 identical, 1 heterogeneous, 2 large (clamped to total demand, so
    // different raw capacities become identical), 3 mixed incl. capacity 0.
    let mode = rng.range(0, 3);
    let base_cap = rng.range(4, 12);
    let caps: Vec<i64> = (0..k)
        .map(|_| match mode {
            0 => base_cap,
            1 => rng.range(3, 12),
            2 => rng.range(20, 30),
            _ => rng.range(0, 12),
        })
        .collect();
    let dist: Vec<Vec<i64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { 0 } else { rng.range(1, 20) })
                .collect()
        })
        .collect();
    let mut b = VrpModel::builder()
        .vehicle_capacities(caps)
        .distance_matrix(dist);
    let max_cap = 3; // keep individual demands small enough most of the time
    for v in 1..n {
        b = b.customer_demand(v, rng.range(0, max_cap + 1));
        if rng.range(0, 2) > 0 {
            b = b.service_time(v, rng.range(0, 3));
        }
        if rng.range(0, 2) > 0 {
            let lo = rng.range(0, 40);
            b = b.time_window(v, lo, lo + rng.range(0, 30));
        }
    }
    if rng.range(0, 2) == 0 {
        let lo = rng.range(0, 5);
        b = b.time_window(0, lo, lo + rng.range(30, 120));
    }
    b.build()
}

#[test]
fn test_cvrp_matches_brute_force_on_random_tiny_instances() {
    let rounds: u64 = std::env::var("CVRP_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(150);
    let mut rng = Rng(0xC0FFEE);
    let (mut feasible, mut infeasible, mut mismatches) = (0, 0, 0);
    for round in 0..rounds {
        let m = random_model(&mut rng);
        if !m.check_properties().is_empty() {
            continue; // e.g. a demand above every capacity
        }
        let want = brute(&m);
        match (m.solve(), want) {
            (Ok(sol), Some(b)) => {
                feasible += 1;
                assert_eq!(m.check_solution(&sol.routes), Ok(sol.cost));
                assert_eq!(eval(&m, &sol.routes), Some(sol.cost), "round {round}");
                assert!(sol.optimal);
                if sol.cost != b {
                    mismatches += 1;
                    eprintln!("round {round}: solver {} brute {b}", sol.cost);
                }
            }
            (Err(SolveError::Infeasible), None) => infeasible += 1,
            (got, want) => {
                mismatches += 1;
                eprintln!("round {round}: solver {got:?} brute {want:?}\ncaps {:?} dem {:?} tw {:?} svc {:?}\ndist {:?}", m.capacities, m.demands, m.time_windows, m.service_times, m.distance_matrix);
            }
        }
    }
    eprintln!(
        "cvrp brute force: {feasible} feasible, {infeasible} infeasible, {mismatches} mismatches"
    );
    assert_eq!(mismatches, 0);
    assert!(feasible > 20 && infeasible > 5, "weak coverage");
}

fn line_model(demands: &[i64], caps: Vec<i64>) -> VrpModel {
    let n = demands.len() + 1;
    let dist = (0..n)
        .map(|i| (0..n).map(|j| (i as i64 - j as i64).abs() * 3).collect())
        .collect();
    let mut b = VrpModel::builder()
        .vehicle_capacities(caps)
        .distance_matrix(dist);
    for (i, &d) in demands.iter().enumerate() {
        b = b.customer_demand(i + 1, d);
    }
    b.build()
}

#[test]
fn test_cvrp_capacity_splits_routes() {
    // Total demand 8 > one vehicle (5): needs both vehicles.
    let m = line_model(&[2, 3, 2, 1], vec![5, 5]);
    let sol = m.solve().unwrap();
    assert_eq!(sol.routes.iter().filter(|r| !r.is_empty()).count(), 2);
    assert_eq!(m.check_solution(&sol.routes), Ok(sol.cost));
    assert_eq!(Some(sol.cost), brute(&m));
}

#[test]
fn test_cvrp_capacity_infeasible() {
    // Each demand fits a vehicle but the total (9) exceeds the fleet (8).
    let m = line_model(&[3, 3, 3], vec![4, 4]);
    assert_eq!(m.solve(), Err(SolveError::Infeasible));
    // Three customers of 3 with caps 3,3: also infeasible.
    assert_eq!(
        line_model(&[3, 3, 3], vec![3, 3]).solve(),
        Err(SolveError::Infeasible)
    );
}

#[test]
fn test_cvrp_time_window_infeasible() {
    // Customer 2 is too far to reach before its deadline; and another case
    // where both customers' deadlines force two vehicles but only one exists.
    let m = VrpModel::builder()
        .vehicles(1, 100)
        .distance_matrix(vec![vec![0, 10, 10], vec![10, 0, 20], vec![10, 20, 0]])
        .time_window(1, 0, 10)
        .time_window(2, 0, 10)
        .build();
    assert_eq!(m.solve(), Err(SolveError::Infeasible));
    // Two vehicles fix it.
    let m2 = VrpModel::builder()
        .vehicles(2, 100)
        .distance_matrix(vec![vec![0, 10, 10], vec![10, 0, 20], vec![10, 20, 0]])
        .time_window(1, 0, 10)
        .time_window(2, 0, 10)
        .build();
    let sol = m2.solve().unwrap();
    assert_eq!(sol.cost, 40);
    // Depot deadline too tight for the round trip.
    let m3 = VrpModel::builder()
        .vehicles(1, 100)
        .distance_matrix(vec![vec![0, 10], vec![10, 0]])
        .time_window(0, 0, 15)
        .build();
    assert_eq!(m3.solve(), Err(SolveError::Infeasible));
}

#[test]
fn test_cvrp_waiting_service_and_depot_departure() {
    // Depot opens at 100; the customer window opens at 150 -> wait; service 5.
    let m = VrpModel::builder()
        .vehicles(1, 10)
        .distance_matrix(vec![vec![0, 10], vec![10, 0]])
        .time_window(0, 100, 175)
        .time_window(1, 150, 160)
        .service_time(1, 5)
        .build();
    let sol = m.solve().unwrap();
    assert_eq!(sol.cost, 20);
    // Leaves at 150 + 5 service + 10 back = 165 <= 175.
    assert_eq!(m.check_solution(&sol.routes), Ok(20));
    let tight = VrpModel::builder()
        .vehicles(1, 10)
        .distance_matrix(vec![vec![0, 10], vec![10, 0]])
        .time_window(0, 100, 164)
        .time_window(1, 150, 160)
        .service_time(1, 5)
        .build();
    assert_eq!(tight.solve(), Err(SolveError::Infeasible));
}

#[test]
fn test_cvrp_heterogeneous_capacities() {
    // Demands 6 and 5: vehicle 0 (cap 6) takes one, vehicle 1 (cap 5) the other.
    let m = line_model(&[6, 5], vec![6, 5]);
    let sol = m.solve().unwrap();
    assert!(sol.routes[0].len() <= 1 && sol.routes[1].len() <= 1);
    assert_eq!(m.check_solution(&sol.routes), Ok(sol.cost));
    assert_eq!(Some(sol.cost), brute(&m));
}

#[test]
fn test_cvrp_checker_rejects_bad_solutions() {
    let m = line_model(&[2, 2, 2], vec![4, 4]);
    use SolutionViolation as V;
    assert_eq!(
        m.check_solution(&[vec![1, 2], vec![]]),
        Err(V::NotVisited { customer: 3 })
    );
    assert_eq!(
        m.check_solution(&[vec![1, 2, 3], vec![]]),
        Err(V::CapacityExceeded { vehicle: 0 })
    );
    assert_eq!(
        m.check_solution(&[vec![1, 2], vec![2, 3]]),
        Err(V::VisitedTwice { customer: 2 })
    );
    assert_eq!(
        m.check_solution(&[vec![0], vec![]]),
        Err(V::BadNode { node: 0 })
    );
    assert!(matches!(
        m.check_solution(&[vec![], vec![], vec![]]),
        Err(V::TooManyRoutes { .. })
    ));
    assert_eq!(m.check_solution(&[vec![1, 2], vec![3]]), Ok(30));
}

#[test]
fn test_cvrp_trivial_and_invalid() {
    let m = VrpModel::builder()
        .vehicles(2, 5)
        .distance_matrix(vec![vec![0]])
        .build();
    assert_eq!(
        m.solve(),
        Ok(VrpSolution {
            routes: vec![vec![], vec![]],
            cost: 0,
            optimal: true
        })
    );
    let bad = VrpModel::builder()
        .vehicles(0, 5)
        .distance_matrix(vec![vec![0]])
        .build();
    assert!(matches!(bad.solve(), Err(SolveError::Invalid(_))));
}

#[test]
fn test_cvrp_too_large_window() {
    let m = VrpModel::builder()
        .vehicles(1, 5)
        .distance_matrix(vec![vec![0, 1], vec![1, 0]])
        .time_window(0, 0, 100_000_000)
        .build();
    assert_eq!(m.solve(), Err(SolveError::TooLarge));
}

#[test]
fn test_routing_multi_vehicle_non_zero_depot() {
    // Depot is node 2; two vehicles of capacity 4, demands force a split.
    let n = 5;
    let dist: Vec<Vec<i64>> = (0..n)
        .map(|i| (0..n).map(|j| (i as i64 - j as i64).abs() * 2).collect())
        .collect();
    let m = RoutingModel::builder()
        .nodes(n)
        .vehicles(2, 6)
        .depot(2)
        .distance_matrix(dist)
        .node_demand(0, 3)
        .node_demand(1, 3)
        .node_demand(3, 3)
        .node_demand(4, 3)
        .build();
    let sol = m.solve().unwrap();
    let mut seen: Vec<usize> = sol.routes.iter().flatten().copied().collect();
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1, 3, 4]);
    assert!(sol.routes.iter().all(|r| r.len() == 2));
}

fn medium_exact_and_lns(customers: usize) {
    let m = medium_instance(customers, vec![12; 3]);
    let t = std::time::Instant::now();
    let opts = VrpSolveOptions {
        time_limit_ms: Some(60_000),
        ..Default::default()
    };
    let sol = m.solve_with(&opts).unwrap();
    eprintln!(
        "medium exact: cost {} optimal {} in {:?}",
        sol.cost,
        sol.optimal,
        t.elapsed()
    );
    assert_eq!(m.check_solution(&sol.routes), Ok(sol.cost));
    let t = std::time::Instant::now();
    let lns = m
        .solve_with(&VrpSolveOptions {
            lns: Some(LnsOptions::default()),
            time_limit_ms: Some(60_000),
            ..Default::default()
        })
        .unwrap();
    eprintln!("medium lns: cost {} in {:?}", lns.cost, t.elapsed());
    assert_eq!(m.check_solution(&lns.routes), Ok(lns.cost));
    // `optimal` only when LNS itself proved it.
    assert!(!lns.optimal || !sol.optimal || lns.cost == sol.cost);
    if sol.optimal {
        assert!(lns.cost >= sol.cost);
    }
}

#[test]
fn test_cvrp_seven_customers_exact_and_lns() {
    medium_exact_and_lns(7);
}

/// Release-mode benchmark: `cargo test --release -p yanju-apps -- --ignored`.
#[test]
#[ignore]
fn test_cvrp_ten_customers_exact_and_lns() {
    medium_exact_and_lns(10);
}

/// Symmetry breaking: among vehicles with the same capacity, used routes
/// come first and are ordered by first customer. (Optimality under this
/// restriction is covered by the brute-force test above.)
#[test]
fn test_cvrp_identical_vehicles_are_ordered() {
    let mut rng = Rng(0x5133);
    let mut checked = 0;
    for _ in 0..300 {
        let m = random_model(&mut rng);
        if !m.check_properties().is_empty() {
            continue;
        }
        let Ok(sol) = m.solve() else { continue };
        let k = m.capacities.len();
        // Identical = same capacity once clamped to the total demand.
        let total: i64 = m.demands.iter().sum();
        let eff = |c: i64| c.min(total);
        for a in 0..k {
            for b in a + 1..k {
                if eff(m.capacities[a]) != eff(m.capacities[b]) {
                    continue;
                }
                let key = |r: &Vec<usize>| r.first().copied().unwrap_or(usize::MAX);
                assert!(
                    key(&sol.routes[a]) < key(&sol.routes[b]) || sol.routes[b].is_empty(),
                    "vehicles {a}, {b}: {:?}",
                    sol.routes
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "weak coverage: {checked}");
}

/// `random_model` with its distance matrix closed under shortest paths
/// (the triangle inequality `solve_seqvar` assumes).
fn metric_model(rng: &mut Rng) -> VrpModel {
    let mut m = random_model(rng);
    let d = &mut m.distance_matrix;
    let n = d.len();
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
            }
        }
    }
    m
}

#[test]
fn test_seqvar_model_matches_brute_force_and_circuit() {
    let mut rng = Rng(0x5E0_5EED);
    let (mut feasible, mut infeasible, mut multi) = (0, 0, 0);
    for round in 0..200 {
        let m = metric_model(&mut rng);
        if !m.check_properties().is_empty() {
            continue;
        }
        let want = brute(&m);
        match (m.solve_seqvar(None, None), want) {
            (Ok(sol), Some(b)) => {
                feasible += 1;
                multi += usize::from(sol.routes.iter().filter(|r| !r.is_empty()).count() > 1);
                assert_eq!(m.check_solution(&sol.routes), Ok(sol.cost), "round {round}");
                assert_eq!(eval(&m, &sol.routes), Some(sol.cost), "round {round}");
                assert!(sol.optimal);
                assert_eq!(sol.cost, b, "round {round}: seqvar vs brute force");
                assert_eq!(m.solve().map(|s| s.cost), Ok(b), "round {round}: circuit");
            }
            (Err(SolveError::Infeasible), None) => infeasible += 1,
            (got, want) => panic!("round {round}: seqvar {got:?}, brute force {want:?}"),
        }
    }
    eprintln!("seqvar vs brute force: {feasible} feasible ({multi} with several routes), {infeasible} infeasible");
    assert!(
        feasible > 40 && infeasible > 5 && multi > 10,
        "weak coverage"
    );
}

#[test]
fn test_seqvar_model_rejects_a_non_metric_matrix() {
    let m = VrpModel::builder()
        .vehicle_capacities(vec![10])
        .distance_matrix(vec![vec![0, 1, 9], vec![1, 0, 1], vec![9, 1, 0]])
        .customer_demand(1, 1)
        .customer_demand(2, 1)
        .build();
    match m.solve_seqvar(None, None) {
        Err(SolveError::Invalid(v)) => {
            assert!(matches!(
                v[..],
                [yanju_apps::PropertyViolation::TriangleInequality { .. }]
            ))
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn test_seqvar_model_medium_instances_match_circuit() {
    for customers in [7, 9] {
        let mut m2 = medium_instance(customers, vec![12; 3]);
        let d = &mut m2.distance_matrix;
        let n = d.len();
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
                }
            }
        }
        let a = m2.solve().expect("circuit");
        let b = m2.solve_seqvar(None, Some(120_000)).expect("seqvar");
        assert!(
            a.optimal && b.optimal,
            "{customers}: {} {}",
            a.optimal,
            b.optimal
        );
        assert_eq!(a.cost, b.cost, "{customers} customers");
    }
}

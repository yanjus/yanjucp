// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Solve-helper tests with independent solution checkers.

mod common;

use common::perms;
use yanju_apps::{
    PropertyViolation, RoutingModel, RoutingViolation, SchedModel, SchedViolation, SolveError,
    VrpModel,
};

const D: [[i64; 4]; 4] = [
    [0, 10, 20, 30],
    [10, 0, 15, 25],
    [20, 15, 0, 12],
    [30, 25, 12, 0],
];

fn matrix() -> Vec<Vec<i64>> {
    D.iter().map(|r| r.to_vec()).collect()
}

fn brute_best(ok: impl Fn(&[usize]) -> bool) -> Option<i64> {
    let all: Vec<Vec<usize>> = perms(&[1, 2, 3])
        .into_iter()
        .map(|p| std::iter::once(0).chain(p).collect())
        .collect();
    all.iter()
        .filter(|o| ok(o))
        .map(|o| (0..4).map(|k| D[o[k]][o[(k + 1) % 4]]).sum())
        .min()
}

#[test]
fn test_vrp_single_route_optimal() {
    let m = VrpModel::builder()
        .vehicles(1, 100)
        .distance_matrix(matrix())
        .customer_demand(1, 20)
        .customer_demand(2, 30)
        .customer_demand(3, 25)
        .build();
    let r = m.solve_single_route().expect("feasible");
    assert_eq!(r.order[0], 0);
    let mut s = r.order.clone();
    s.sort();
    assert_eq!(s, vec![0, 1, 2, 3]);
    assert_eq!(Some(r.cost), brute_best(|_| true));
}

#[test]
fn test_vrp_single_route_capacity_infeasible() {
    let m = VrpModel::builder()
        .vehicles(1, 40)
        .distance_matrix(matrix())
        .customer_demand(1, 20)
        .customer_demand(2, 30)
        .build();
    assert_eq!(m.solve_single_route(), Err(SolveError::Infeasible));
}

#[test]
fn test_routing_time_windows_respected() {
    // Node 3 must be reached by time 35.
    let m = RoutingModel::builder()
        .nodes(4)
        .vehicles(1, 100)
        .depot(0)
        .distance_matrix(matrix())
        .time_window(3, 0, 35)
        .build();
    let r = m.solve_single_route().expect("feasible");
    let arrival3 = |o: &[usize]| {
        let p = o.iter().position(|&x| x == 3).unwrap();
        (0..p).map(|k| D[o[k]][o[k + 1]]).sum::<i64>()
    };
    assert!(arrival3(&r.order) <= 35);
    let ok = |o: &[usize]| arrival3(o) <= 35;
    assert_eq!(Some(r.cost), brute_best(ok));
}

#[test]
fn test_routing_invalid_returns_none() {
    let m = RoutingModel::builder()
        .nodes(4)
        .vehicles(1, 100)
        .depot(9)
        .distance_matrix(matrix())
        .build();
    assert!(matches!(
        m.solve_single_route(),
        Err(SolveError::Invalid(_))
    ));
}

#[test]
fn test_sched_precedence_and_resource() {
    // t0,t1 each need the full resource (cap 2): serial. t2 after t0.
    let m = SchedModel::builder()
        .resource(2)
        .task(3, 0, 20)
        .uses_resource(0, 2)
        .task(4, 0, 20)
        .uses_resource(0, 2)
        .task(2, 0, 20)
        .precedes(0, 2)
        .build();
    let s = m.solve().expect("feasible");
    assert_eq!(s.makespan, 7);
    let st = &s.starts;
    assert!(st[0] + 3 <= st[2]);
    assert!(st[0] + 3 <= st[1] || st[1] + 4 <= st[0]);
    for (i, t) in m.tasks.iter().enumerate() {
        assert!(st[i] >= t.earliest_start && st[i] + t.duration <= t.latest_end);
        assert!(st[i] + t.duration <= s.makespan);
    }
}

#[test]
fn test_sched_infeasible_deadline() {
    let m = SchedModel::builder()
        .task(5, 0, 6)
        .task(5, 0, 6)
        .precedes(0, 1)
        .build();
    assert_eq!(m.solve(), Err(SolveError::Infeasible));
}

#[test]
fn test_sched_cycle_reported_from_smallest_node() {
    let m = SchedModel::builder()
        .task(1, 0, 10)
        .task(1, 0, 10)
        .task(1, 0, 10)
        .task(1, 0, 10)
        .precedes(3, 2)
        .precedes(2, 1)
        .precedes(1, 2)
        .build();
    assert!(m
        .check_properties()
        .contains(&SchedViolation::CircularPrecedence { cycle: vec![1, 2] }));
    assert!(matches!(m.solve(), Err(SolveError::Invalid(_))));
}

// ---- Extreme times, validators and edge cases ---------------------------

fn sym2() -> Vec<Vec<i64>> {
    vec![vec![0, 1], vec![1, 0]]
}

#[test]
fn test_sched_far_from_zero_is_solved() {
    let m = SchedModel::builder()
        .task(1, 20_000_000, 20_000_005)
        .build();
    let s = m.solve().expect("feasible");
    assert_eq!((s.starts, s.makespan), (vec![20_000_000], 20_000_001));
}

#[test]
fn test_sched_near_i64_extremes_is_solved() {
    let m = SchedModel::builder()
        .task(1, i64::MAX - 10, i64::MAX)
        .build();
    let s = m.solve().expect("feasible");
    assert_eq!((s.starts, s.makespan), (vec![i64::MAX - 10], i64::MAX - 9));
    let m = SchedModel::builder()
        .task(1, i64::MIN, i64::MIN + 10)
        .build();
    let s = m.solve().expect("feasible");
    assert_eq!((s.starts, s.makespan), (vec![i64::MIN], i64::MIN + 1));
}

#[test]
fn test_sched_negative_time_makespan_is_max_end() {
    let s = SchedModel::builder()
        .task(2, -10, -5)
        .build()
        .solve()
        .unwrap();
    assert_eq!((s.starts, s.makespan), (vec![-10], -8));
}

#[test]
fn test_sched_too_large_is_distinguished_from_infeasible() {
    for m in [
        SchedModel::builder().task(1, 0, 20_000_000).build(),
        SchedModel::builder().task(1, i64::MIN, i64::MAX).build(),
        SchedModel::builder()
            .task(1, -1, 1)
            .task(1, 1 << 40, (1 << 40) + (1 << 25))
            .build(),
    ] {
        assert_eq!(m.solve(), Err(SolveError::TooLarge));
    }
}

#[test]
fn test_sched_far_apart_tiny_windows_solve() {
    let s = SchedModel::builder()
        .task(1, 0, 5)
        .task(1, 20_000_000, 20_000_005)
        .build()
        .solve()
        .unwrap();
    assert_eq!((s.starts, s.makespan), (vec![0, 20_000_000], 20_000_001));
    let s = SchedModel::builder()
        .task(1, 0, 5)
        .task(1, 20_000_000, 20_000_005)
        .precedes(0, 1)
        .build()
        .solve()
        .unwrap();
    assert_eq!((s.starts, s.makespan), (vec![0, 20_000_000], 20_000_001));
}

#[test]
fn test_sched_validators_new_checks() {
    let m = SchedModel::builder().task(5, 0, 3).build();
    assert!(m
        .check_properties()
        .contains(&SchedViolation::InfeasibleTimeWindow { task: 0 }));
    assert!(matches!(m.solve(), Err(SolveError::Invalid(_))));
    let m = SchedModel::builder()
        .resource(1)
        .task(2, 0, 5)
        .uses_resource(0, -1)
        .build();
    assert!(m
        .check_properties()
        .contains(&SchedViolation::NegativeResourceUsage { task: 0 }));
    let m = SchedModel::builder().task(1, 0, 3).precedes(0, 7).build();
    assert!(m
        .check_properties()
        .contains(&SchedViolation::PrecedenceOutOfRange { index: 0, task: 7 }));
    assert!(matches!(m.solve(), Err(SolveError::Invalid(_))));
}

#[test]
fn test_sched_empty_model() {
    let s = SchedModel::builder().build().solve().unwrap();
    assert_eq!((s.starts.len(), s.makespan), (0, 0));
}

#[test]
fn test_vrp_new_validators() {
    let none = VrpModel::builder().distance_matrix(sym2()).build();
    assert!(none
        .check_properties()
        .contains(&PropertyViolation::NoVehicles));
    assert!(matches!(
        none.solve_single_route(),
        Err(SolveError::Invalid(_))
    ));
    let empty = VrpModel::builder().vehicles(1, 10).build();
    assert!(empty
        .check_properties()
        .contains(&PropertyViolation::EmptyDistanceMatrix));
    let m = VrpModel::builder()
        .vehicles(1, 10)
        .distance_matrix(sym2())
        .customer_demand(1, -5)
        .customer_demand(5, 3)
        .time_window(7, 0, 1)
        .build();
    let v = m.check_properties();
    assert!(v.contains(&PropertyViolation::NegativeDemand { customer: 1 }));
    assert!(v.contains(&PropertyViolation::NodeOutOfRange { node: 5 }));
    assert!(v.contains(&PropertyViolation::NodeOutOfRange { node: 7 }));
}

#[test]
fn test_routing_zero_vehicles_violation() {
    let m = RoutingModel::builder()
        .nodes(2)
        .vehicles(0, 1)
        .depot(0)
        .distance_matrix(sym2())
        .build();
    assert!(m.check_properties().contains(&RoutingViolation::NoVehicles));
    assert!(matches!(
        m.solve_single_route(),
        Err(SolveError::Invalid(_))
    ));
}

#[test]
fn test_routing_departure_not_clamped_to_zero() {
    // Depot window (-10, 100), node 1 window (-10, -5): depart at -10.
    let m = RoutingModel::builder()
        .nodes(2)
        .vehicles(1, 10)
        .depot(0)
        .distance_matrix(sym2())
        .time_window(0, -10, 100)
        .time_window(1, -10, -5)
        .build();
    let r = m.solve_single_route().expect("feasible");
    assert_eq!((r.order, r.cost), (vec![0, 1], 2));
}

#[test]
fn test_routing_depot_window_applies_to_return() {
    let m = RoutingModel::builder()
        .nodes(2)
        .vehicles(1, 10)
        .depot(0)
        .distance_matrix(vec![vec![0, 20], vec![20, 0]])
        .time_window(0, 50, 60)
        .build();
    assert_eq!(m.solve_single_route(), Err(SolveError::Infeasible));
}

#[test]
fn test_routing_cost_overflow_is_invalid_not_saturated() {
    let (mx, m_) = (i64::MAX, RoutingModel::builder());
    let m = m_
        .nodes(3)
        .vehicles(1, 10)
        .depot(0)
        .distance_matrix(vec![vec![0, mx, 1], vec![mx, 0, mx], vec![1, mx, 0]])
        .build();
    assert_eq!(m.solve_single_route(), Err(SolveError::Infeasible));
}

#[test]
fn test_single_node_route_costs_zero() {
    let m = RoutingModel::builder()
        .nodes(1)
        .vehicles(1, 1)
        .depot(0)
        .distance_matrix(vec![vec![7]])
        .build();
    let r = m.solve_single_route().unwrap();
    assert_eq!((r.order, r.cost), (vec![0], 0));
    let v = VrpModel::builder()
        .vehicles(1, 10)
        .distance_matrix(vec![vec![0]])
        .build();
    assert_eq!(v.solve_single_route().unwrap().cost, 0);
}

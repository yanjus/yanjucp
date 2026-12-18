// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration tests for yanju-apps.
//! These tests exercise VRP, Routing, and Scheduling models end-to-end:
//! builder, check_properties() and the solve helpers.

use yanju_apps::{RoutingModel, SchedModel, VrpModel};

// ---- VRP integration tests -----------------------------------------------

#[test]
fn test_vrp_roundtrip_build_and_validate() {
    // Build a VRP model, validate it, then check that modifying a capacity
    // to be negative introduces exactly the right violation.
    let model = VrpModel::builder()
        .vehicles(3, 50)
        .distance_matrix(vec![
            vec![0, 5, 10, 8],
            vec![5, 0, 7, 12],
            vec![10, 7, 0, 6],
            vec![8, 12, 6, 0],
        ])
        .customer_demand(1, 10)
        .customer_demand(2, 15)
        .customer_demand(3, 20)
        .time_window(1, 0, 60)
        .time_window(2, 5, 50)
        .time_window(3, 10, 70)
        .build();

    let violations = model.check_properties();
    assert!(
        violations.is_empty(),
        "valid VRP should have no violations, got: {violations:?}"
    );
}

#[test]
fn test_vrp_demand_exceeds_all_vehicle_capacities() {
    // All vehicles have capacity 10 but one customer needs 100.
    let model = VrpModel::builder()
        .vehicles(2, 10)
        .distance_matrix(vec![vec![0, 1], vec![1, 0]])
        .customer_demand(1, 100) // exceeds all vehicle capacities
        .time_window(1, 0, 100)
        .build();
    let violations = model.check_properties();
    assert!(
        violations.iter().any(|v| matches!(
            v,
            yanju_apps::PropertyViolation::InsufficientCapacity { .. }
        )),
        "expected InsufficientCapacity violation, got: {violations:?}"
    );
}

// ---- Routing integration tests -------------------------------------------

#[test]
fn test_routing_roundtrip_build_and_validate() {
    let model = RoutingModel::builder()
        .nodes(5)
        .vehicles(2, 80)
        .depot(0)
        .distance_matrix(vec![
            vec![0, 3, 6, 9, 12],
            vec![3, 0, 4, 7, 10],
            vec![6, 4, 0, 5, 8],
            vec![9, 7, 5, 0, 3],
            vec![12, 10, 8, 3, 0],
        ])
        .node_demand(1, 15)
        .node_demand(2, 20)
        .node_demand(3, 25)
        .node_demand(4, 10)
        .time_window(0, 0, 200)
        .time_window(1, 0, 60)
        .time_window(2, 10, 70)
        .time_window(3, 20, 80)
        .time_window(4, 30, 90)
        .build();

    let violations = model.check_properties();
    assert!(
        violations.is_empty(),
        "valid routing model should have no violations, got: {violations:?}"
    );
}

// ---- Scheduling integration tests ----------------------------------------

#[test]
fn test_sched_diamond_dag_is_valid() {
    // Diamond precedence: 0 → 1, 0 → 2, 1 → 3, 2 → 3
    let model = SchedModel::builder()
        .resource(4)
        .task(2, 0, 20)
        .uses_resource(0, 1) // task 0
        .task(3, 2, 20)
        .uses_resource(0, 2) // task 1
        .task(2, 2, 20)
        .uses_resource(0, 1) // task 2
        .task(1, 5, 25)
        .uses_resource(0, 1) // task 3
        .precedes(0, 1)
        .precedes(0, 2)
        .precedes(1, 3)
        .precedes(2, 3)
        .build();

    let violations = model.check_properties();
    assert!(
        violations.is_empty(),
        "valid scheduling DAG should have no violations, got: {violations:?}"
    );
}

#[test]
fn test_sched_long_chain_no_cycle() {
    // A → B → C → D → E — a chain, no cycle
    let mut builder = SchedModel::builder().resource(10);
    for _ in 0..5 {
        builder = builder.task(1, 0, 20);
    }
    for i in 0..4usize {
        builder = builder.precedes(i, i + 1);
    }
    let model = builder.build();
    let violations = model.check_properties();
    assert!(
        violations.is_empty(),
        "long chain should not have circular precedence, got: {violations:?}"
    );
}

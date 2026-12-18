// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Routing model builder and property validator.
//! See specs.md § Feature 5 — Routing.
//! Unit tests: #[cfg(test)] at bottom.

use crate::cvrp::VrpSolution;
use crate::error::SolveError;
use crate::model_util::{set_padded, NO_WINDOW};
use crate::tour::{best_route, Route};
use crate::vrp::VrpModel;
use thiserror::Error;

/// A property violation detected by RoutingModel::check_properties().
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoutingViolation {
    #[error("depot index {depot} is out of bounds (num_nodes = {num_nodes})")]
    DepotOutOfBounds { depot: usize, num_nodes: usize },

    #[error("node {node} has an infeasible time window (earliest > latest)")]
    InfeasibleTimeWindow { node: usize },

    #[error("vehicle {vehicle} has non-positive capacity")]
    NonPositiveCapacity { vehicle: usize },

    #[error("demand of node {node} is negative")]
    NegativeDemand { node: usize },

    #[error("node {node} (demand or time window) is outside the distance matrix")]
    NodeOutOfRange { node: usize },

    #[error("distance matrix has a negative entry at ({from}, {to})")]
    NegativeDistance { from: usize, to: usize },

    #[error("the model has no vehicles")]
    NoVehicles,

    #[error("distance matrix is not square")]
    NonSquareDistanceMatrix,

    #[error("distance matrix size {matrix_size} does not match num_nodes {num_nodes}")]
    MatrixNodeMismatch {
        matrix_size: usize,
        num_nodes: usize,
    },
}

/// Routing model specification (builder pattern).
/// See specs.md § Feature 5.
pub struct RoutingModel {
    pub num_nodes: usize,
    pub num_vehicles: usize,
    pub depot: usize,
    pub capacities: Vec<i64>,
    pub demands: Vec<i64>,
    pub distance_matrix: Vec<Vec<i64>>,
    pub time_windows: Vec<(i64, i64)>, // (earliest, latest) per node
}

pub struct RoutingModelBuilder {
    num_nodes: Option<usize>,
    num_vehicles: usize,
    depot: usize,
    capacities: Vec<i64>,
    demands: Vec<i64>,
    distance_matrix: Vec<Vec<i64>>,
    time_windows: Vec<(i64, i64)>,
}

impl Default for RoutingModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl RoutingModelBuilder {
    pub fn new() -> Self {
        RoutingModelBuilder {
            num_nodes: None,
            num_vehicles: 0,
            depot: 0,
            capacities: Vec::new(),
            demands: Vec::new(),
            distance_matrix: Vec::new(),
            time_windows: Vec::new(),
        }
    }

    pub fn nodes(mut self, n: usize) -> Self {
        self.num_nodes = Some(n);
        self
    }

    pub fn vehicles(mut self, n: usize, capacity: i64) -> Self {
        self.num_vehicles = n;
        self.capacities = vec![capacity; n];
        self
    }

    pub fn depot(mut self, node: usize) -> Self {
        self.depot = node;
        self
    }

    pub fn distance_matrix(mut self, matrix: Vec<Vec<i64>>) -> Self {
        self.distance_matrix = matrix;
        self
    }

    pub fn node_demand(mut self, node: usize, demand: i64) -> Self {
        set_padded(&mut self.demands, node, demand, 0);
        self
    }

    pub fn time_window(mut self, node: usize, earliest: i64, latest: i64) -> Self {
        set_padded(&mut self.time_windows, node, (earliest, latest), NO_WINDOW);
        self
    }

    pub fn build(self) -> RoutingModel {
        RoutingModel {
            num_nodes: self.num_nodes.unwrap_or(self.distance_matrix.len()),
            num_vehicles: self.num_vehicles,
            depot: self.depot,
            capacities: self.capacities,
            demands: self.demands,
            distance_matrix: self.distance_matrix,
            time_windows: self.time_windows,
        }
    }
}

impl RoutingModel {
    pub fn builder() -> RoutingModelBuilder {
        RoutingModelBuilder::new()
    }

    /// Validate all structural properties of the model.
    /// Returns a list of all violations found (not just the first one).
    pub fn check_properties(&self) -> Vec<RoutingViolation> {
        let mut out = Vec::new();
        if self.depot >= self.num_nodes {
            out.push(RoutingViolation::DepotOutOfBounds {
                depot: self.depot,
                num_nodes: self.num_nodes,
            });
        }
        if self.num_vehicles == 0 || self.capacities.is_empty() {
            out.push(RoutingViolation::NoVehicles);
        }
        for (node, &(lo, hi)) in self.time_windows.iter().enumerate() {
            if lo > hi {
                out.push(RoutingViolation::InfeasibleTimeWindow { node });
            }
        }
        for (vehicle, &c) in self.capacities.iter().enumerate() {
            if c <= 0 {
                out.push(RoutingViolation::NonPositiveCapacity { vehicle });
            }
        }
        let size = self.distance_matrix.len();
        if self.distance_matrix.iter().any(|row| row.len() != size) {
            out.push(RoutingViolation::NonSquareDistanceMatrix);
        }
        for (from, row) in self.distance_matrix.iter().enumerate() {
            for (to, &d) in row.iter().enumerate() {
                if d < 0 {
                    out.push(RoutingViolation::NegativeDistance { from, to });
                }
            }
        }
        for (node, &d) in self.demands.iter().enumerate() {
            if d < 0 {
                out.push(RoutingViolation::NegativeDemand { node });
            }
        }
        // Builder padding (demand 0, window (0, MAX)) is not a user-set entry.
        let set = |node: usize| {
            self.demands.get(node).is_some_and(|&d| d != 0)
                || self.time_windows.get(node).is_some_and(|&w| w != NO_WINDOW)
        };
        let limit = self.num_nodes.min(size);
        for node in (limit..self.demands.len().max(self.time_windows.len())).filter(|&v| set(v)) {
            out.push(RoutingViolation::NodeOutOfRange { node });
        }
        if size != self.num_nodes {
            out.push(RoutingViolation::MatrixNodeMismatch {
                matrix_size: size,
                num_nodes: self.num_nodes,
            });
        }
        out
    }

    /// Multi-vehicle solve: all `num_vehicles` vehicles (with their own
    /// capacities) leave the depot, every other node is visited exactly once,
    /// time windows apply per node (the depot window to departure/return).
    /// Delegates to [`VrpModel::solve`] after renumbering the depot to 0;
    /// route nodes are reported in this model's numbering (depot excluded).
    /// `Err(Invalid)` if the model has violations, `Err(Infeasible)` if no
    /// routing exists; a demand above every capacity is reported as
    /// `Infeasible`.
    pub fn solve(&self) -> Result<VrpSolution, SolveError<RoutingViolation>> {
        let violations = self.check_properties();
        if !violations.is_empty() {
            return Err(SolveError::Invalid(violations));
        }
        let n = self.distance_matrix.len();
        // Renumbering swaps node 0 and the depot.
        let swap = |v: usize| {
            if v == 0 {
                self.depot
            } else if v == self.depot {
                0
            } else {
                v
            }
        };
        let mut b = VrpModel::builder()
            .vehicle_capacities(self.capacities.clone())
            .distance_matrix(
                (0..n)
                    .map(|a| {
                        (0..n)
                            .map(|c| self.distance_matrix[swap(a)][swap(c)])
                            .collect()
                    })
                    .collect(),
            );
        for v in 0..n {
            if let Some(&d) = self.demands.get(swap(v)) {
                b = b.customer_demand(v, d);
            }
            if let Some(&(lo, hi)) = self.time_windows.get(swap(v)) {
                b = b.time_window(v, lo, hi);
            }
        }
        let mut sol = b.build().solve().map_err(|e| match e {
            SolveError::Invalid(_) | SolveError::Infeasible => SolveError::Infeasible,
            SolveError::TooLarge => SolveError::TooLarge,
            SolveError::Unknown => SolveError::Unknown,
        })?;
        for r in &mut sol.routes {
            r.iter_mut().for_each(|v| *v = swap(*v));
        }
        Ok(sol)
    }

    /// Solve a single-vehicle tour from the depot visiting every node once,
    /// respecting the largest vehicle capacity and time windows (waiting
    /// allowed; the depot window applies to departure and return), minimising
    /// distance. Enumerates Circuit solutions: intended for small instances.
    /// `Err(Invalid)` if the model has violations, `Err(Infeasible)` if no route exists.
    pub fn solve_single_route(&self) -> Result<Route, SolveError<RoutingViolation>> {
        let violations = self.check_properties();
        if !violations.is_empty() {
            return Err(SolveError::Invalid(violations));
        }
        let cap = self
            .capacities
            .iter()
            .copied()
            .max()
            .ok_or(SolveError::Infeasible)?;
        best_route(
            &self.distance_matrix,
            self.depot,
            &self.demands,
            cap,
            &self.time_windows,
        )
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn small_valid_routing() -> RoutingModel {
        RoutingModel::builder()
            .nodes(4)
            .vehicles(2, 100)
            .depot(0)
            .distance_matrix(vec![
                vec![0, 10, 20, 30],
                vec![10, 0, 15, 25],
                vec![20, 15, 0, 12],
                vec![30, 25, 12, 0],
            ])
            .node_demand(1, 20)
            .node_demand(2, 30)
            .node_demand(3, 25)
            .time_window(0, 0, 200)
            .time_window(1, 0, 100)
            .time_window(2, 10, 80)
            .time_window(3, 20, 90)
            .build()
    }

    #[test]
    fn test_routing_negative_and_out_of_range() {
        let m = RoutingModel::builder()
            .nodes(2)
            .vehicles(1, 5)
            .depot(0)
            .distance_matrix(vec![vec![0, -1], vec![1, 0]])
            .node_demand(1, -3)
            .node_demand(5, 1)
            .time_window(7, 0, 1)
            .build();
        let v = m.check_properties();
        assert!(v.contains(&RoutingViolation::NegativeDistance { from: 0, to: 1 }));
        assert!(v.contains(&RoutingViolation::NegativeDemand { node: 1 }));
        assert!(v.contains(&RoutingViolation::NodeOutOfRange { node: 5 }));
        assert!(v.contains(&RoutingViolation::NodeOutOfRange { node: 7 }));
        assert!(!v.contains(&RoutingViolation::NodeOutOfRange { node: 6 }));
    }

    #[test]
    fn test_routing_valid_model_has_no_violations() {
        let model = small_valid_routing();
        let violations = model.check_properties();
        assert!(
            violations.is_empty(),
            "unexpected violations: {violations:?}"
        );
    }

    #[test]
    fn test_routing_detects_depot_out_of_bounds() {
        let model = RoutingModel::builder()
            .nodes(3)
            .vehicles(1, 100)
            .depot(99) // out of bounds
            .distance_matrix(vec![vec![0, 1, 2], vec![1, 0, 3], vec![2, 3, 0]])
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, RoutingViolation::DepotOutOfBounds { .. })),
            "expected DepotOutOfBounds, got: {violations:?}"
        );
    }

    #[test]
    fn test_routing_detects_infeasible_time_window() {
        let model = RoutingModel::builder()
            .nodes(2)
            .vehicles(1, 100)
            .depot(0)
            .distance_matrix(vec![vec![0, 5], vec![5, 0]])
            .time_window(1, 100, 50) // latest < earliest
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, RoutingViolation::InfeasibleTimeWindow { .. })),
            "expected InfeasibleTimeWindow, got: {violations:?}"
        );
    }

    #[test]
    fn test_routing_detects_non_square_distance_matrix() {
        let model = RoutingModel::builder()
            .nodes(2)
            .vehicles(1, 100)
            .depot(0)
            .distance_matrix(vec![vec![0, 1, 999], vec![1, 0]]) // non-square
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, RoutingViolation::NonSquareDistanceMatrix)),
            "expected NonSquareDistanceMatrix, got: {violations:?}"
        );
    }

    #[test]
    fn test_routing_reports_all_violations() {
        let model = RoutingModel::builder()
            .nodes(2)
            .vehicles(1, -10) // non-positive capacity
            .depot(99) // out of bounds
            .distance_matrix(vec![vec![0, 1], vec![1, 0]])
            .build();
        let violations = model.check_properties();
        assert!(
            violations.len() >= 2,
            "expected at least 2 violations, got {}",
            violations.len()
        );
    }
}

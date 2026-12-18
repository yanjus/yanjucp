// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! VRP (Vehicle Routing Problem) model builder and property validator.
//! See specs.md § Feature 5 — VRP.
//! Unit tests: #[cfg(test)] at bottom.

use crate::error::SolveError;
use crate::model_util::{set_padded, NO_WINDOW};
use crate::tour::{best_route, Route};
use thiserror::Error;

/// A property violation detected by check_properties().
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PropertyViolation {
    #[error("vehicle {vehicle} has negative capacity")]
    NegativeCapacity { vehicle: usize },

    #[error("customer {customer} has an infeasible time window")]
    InfeasibleTimeWindow { customer: usize },

    #[error("num_vehicles is {num_vehicles} but there are {capacities} vehicle capacities")]
    VehicleCountMismatch {
        num_vehicles: usize,
        capacities: usize,
    },

    #[error("the model has no vehicles")]
    NoVehicles,

    #[error("the distance matrix is empty")]
    EmptyDistanceMatrix,

    #[error("customer {customer} has a negative demand")]
    NegativeDemand { customer: usize },

    #[error("node {node} (demand or time window) is outside the distance matrix")]
    NodeOutOfRange { node: usize },

    #[error("distance matrix is not square")]
    NonSquareDistanceMatrix,

    #[error("vehicle {vehicle} capacity is less than customer {customer} demand")]
    InsufficientCapacity { vehicle: usize, customer: usize },

    #[error("customer {customer} has a negative service time")]
    NegativeServiceTime { customer: usize },

    #[error("distance matrix has a negative entry at ({from}, {to})")]
    NegativeDistance { from: usize, to: usize },

    /// Reported by [`VrpModel::solve_seqvar`] only: its constraints assume
    /// `d(i, k) <= d(i, j) + d(j, k)`.
    #[error(
        "distance matrix breaks the triangle inequality: d({i}, {k}) > d({i}, {j}) + d({j}, {k})"
    )]
    TriangleInequality { i: usize, j: usize, k: usize },
}

/// VRP model specification (builder pattern).
/// See specs.md § Feature 5.
pub struct VrpModel {
    pub num_vehicles: usize,
    pub capacities: Vec<i64>,
    pub demands: Vec<i64>,
    pub distance_matrix: Vec<Vec<i64>>,
    pub time_windows: Vec<(i64, i64)>, // (earliest, latest) per customer
    /// Service duration per node (missing entries are 0). Used by
    /// [`VrpModel::solve`] / [`VrpModel::check_solution`] only.
    pub service_times: Vec<i64>,
}

pub struct VrpModelBuilder {
    num_vehicles: Option<usize>,
    capacities: Vec<i64>,
    demands: Vec<i64>,
    distance_matrix: Vec<Vec<i64>>,
    time_windows: Vec<(i64, i64)>,
    service_times: Vec<i64>,
}

impl Default for VrpModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl VrpModelBuilder {
    pub fn new() -> Self {
        VrpModelBuilder {
            num_vehicles: None,
            capacities: Vec::new(),
            demands: Vec::new(),
            distance_matrix: Vec::new(),
            time_windows: Vec::new(),
            service_times: Vec::new(),
        }
    }

    pub fn vehicles(mut self, n: usize, capacity: i64) -> Self {
        self.num_vehicles = Some(n);
        self.capacities = vec![capacity; n];
        self
    }

    pub fn distance_matrix(mut self, matrix: Vec<Vec<i64>>) -> Self {
        self.distance_matrix = matrix;
        self
    }

    pub fn customer_demand(mut self, customer: usize, demand: i64) -> Self {
        set_padded(&mut self.demands, customer, demand, 0);
        self
    }

    pub fn time_window(mut self, customer: usize, earliest: i64, latest: i64) -> Self {
        set_padded(
            &mut self.time_windows,
            customer,
            (earliest, latest),
            NO_WINDOW,
        );
        self
    }

    /// Heterogeneous fleet: one capacity per vehicle (replaces `vehicles`).
    pub fn vehicle_capacities(mut self, capacities: Vec<i64>) -> Self {
        self.num_vehicles = Some(capacities.len());
        self.capacities = capacities;
        self
    }

    /// Service duration of `customer` (the vehicle leaves that long after service starts).
    pub fn service_time(mut self, customer: usize, duration: i64) -> Self {
        set_padded(&mut self.service_times, customer, duration, 0);
        self
    }

    pub fn build(self) -> VrpModel {
        VrpModel {
            num_vehicles: self.num_vehicles.unwrap_or(0),
            capacities: self.capacities,
            demands: self.demands,
            distance_matrix: self.distance_matrix,
            time_windows: self.time_windows,
            service_times: self.service_times,
        }
    }
}

impl VrpModel {
    pub fn builder() -> VrpModelBuilder {
        VrpModelBuilder::new()
    }

    /// Validate all structural properties of the model.
    /// Returns a list of all violations found (not just the first one).
    pub fn check_properties(&self) -> Vec<PropertyViolation> {
        let mut out = Vec::new();
        for (vehicle, &c) in self.capacities.iter().enumerate() {
            if c < 0 {
                out.push(PropertyViolation::NegativeCapacity { vehicle });
            }
        }
        if self.num_vehicles != self.capacities.len() {
            out.push(PropertyViolation::VehicleCountMismatch {
                num_vehicles: self.num_vehicles,
                capacities: self.capacities.len(),
            });
        }
        if self.num_vehicles == 0 || self.capacities.is_empty() {
            out.push(PropertyViolation::NoVehicles);
        }
        let n = self.distance_matrix.len();
        if n == 0 {
            out.push(PropertyViolation::EmptyDistanceMatrix);
        }
        for (customer, &d) in self.demands.iter().enumerate() {
            if d < 0 {
                out.push(PropertyViolation::NegativeDemand { customer });
            }
        }
        // Builder padding (demand 0, window (0, MAX)) is not a user-set entry.
        let set = |node: usize| {
            self.demands.get(node).is_some_and(|&d| d != 0)
                || self.service_times.get(node).is_some_and(|&s| s != 0)
                || self.time_windows.get(node).is_some_and(|&w| w != NO_WINDOW)
        };
        let extent = self
            .demands
            .len()
            .max(self.time_windows.len())
            .max(self.service_times.len());
        for node in (n..extent).filter(|&v| set(v)) {
            out.push(PropertyViolation::NodeOutOfRange { node });
        }
        if self.distance_matrix.iter().any(|row| row.len() != n) {
            out.push(PropertyViolation::NonSquareDistanceMatrix);
        }
        for (customer, &s) in self.service_times.iter().enumerate() {
            if s < 0 {
                out.push(PropertyViolation::NegativeServiceTime { customer });
            }
        }
        for (from, row) in self.distance_matrix.iter().enumerate() {
            for (to, _) in row.iter().enumerate().filter(|&(_, &d)| d < 0) {
                out.push(PropertyViolation::NegativeDistance { from, to });
            }
        }
        for (customer, &(lo, hi)) in self.time_windows.iter().enumerate() {
            if lo > hi {
                out.push(PropertyViolation::InfeasibleTimeWindow { customer });
            }
        }
        // First vehicle with the largest capacity.
        let best =
            self.capacities
                .iter()
                .enumerate()
                .fold(None, |acc: Option<(usize, i64)>, (i, &c)| match acc {
                    Some((_, bc)) if bc >= c => acc,
                    _ => Some((i, c)),
                });
        if let Some((vehicle, cap)) = best {
            for (customer, &d) in self.demands.iter().enumerate() {
                if d > cap {
                    out.push(PropertyViolation::InsufficientCapacity { vehicle, customer });
                }
            }
        }
        out
    }

    /// Solve a single-vehicle route from the depot (node 0) visiting every
    /// customer exactly once, respecting the largest vehicle capacity and
    /// time windows (waiting allowed), minimising distance. Multi-vehicle
    /// splitting is not modelled. Enumerates Circuit solutions: intended for
    /// small instances. `Err(Invalid)` if the model has violations, `Err(Infeasible)` if no route exists.
    pub fn solve_single_route(&self) -> Result<Route, SolveError<PropertyViolation>> {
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
            0,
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

    fn small_valid_vrp() -> VrpModel {
        VrpModel::builder()
            .vehicles(2, 100)
            .distance_matrix(vec![
                vec![0, 10, 20, 30],
                vec![10, 0, 15, 25],
                vec![20, 15, 0, 12],
                vec![30, 25, 12, 0],
            ])
            .customer_demand(1, 20)
            .customer_demand(2, 30)
            .customer_demand(3, 25)
            .time_window(1, 0, 100)
            .time_window(2, 0, 100)
            .time_window(3, 0, 100)
            .build()
    }

    #[test]
    fn test_vrp_valid_model_has_no_violations() {
        let model = small_valid_vrp();
        let violations = model.check_properties();
        assert!(
            violations.is_empty(),
            "unexpected violations: {violations:?}"
        );
    }

    #[test]
    fn test_vrp_check_properties_detects_vehicle_count_mismatch() {
        let mut model = small_valid_vrp();
        let k = model.capacities.len();
        model.num_vehicles = k + 1;
        let violations = model.check_properties();
        assert!(
            violations.contains(&PropertyViolation::VehicleCountMismatch {
                num_vehicles: k + 1,
                capacities: k
            }),
            "got: {violations:?}"
        );
    }

    #[test]
    fn test_vrp_check_properties_detects_negative_capacity() {
        let model = VrpModel::builder()
            .vehicles(2, -10) // negative capacity
            .distance_matrix(vec![vec![0]])
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, PropertyViolation::NegativeCapacity { .. })),
            "expected NegativeCapacity violation, got: {violations:?}"
        );
    }

    #[test]
    fn test_vrp_check_properties_detects_infeasible_time_window() {
        let model = VrpModel::builder()
            .vehicles(1, 100)
            .distance_matrix(vec![vec![0, 5], vec![5, 0]])
            .customer_demand(1, 10)
            .time_window(1, 100, 50) // latest < earliest → infeasible
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, PropertyViolation::InfeasibleTimeWindow { .. })),
            "expected InfeasibleTimeWindow, got: {violations:?}"
        );
    }

    #[test]
    fn test_vrp_check_properties_detects_non_square_distance_matrix() {
        let model = VrpModel::builder()
            .vehicles(1, 100)
            .distance_matrix(vec![vec![0, 1], vec![1, 0, 2]]) // non-square
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, PropertyViolation::NonSquareDistanceMatrix)),
            "expected NonSquareDistanceMatrix, got: {violations:?}"
        );
    }

    #[test]
    fn test_vrp_check_properties_reports_all_violations() {
        // Multiple violations in one model — check_properties returns ALL of them.
        let model = VrpModel::builder()
            .vehicles(1, -5) // negative capacity
            .distance_matrix(vec![vec![0, 5], vec![5, 0]])
            .time_window(1, 100, 50) // infeasible time window
            .build();
        let violations = model.check_properties();
        assert!(
            violations.len() >= 2,
            "expected at least 2 violations, got {}",
            violations.len()
        );
    }
}

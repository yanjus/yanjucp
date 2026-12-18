// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared single-vehicle route search used by the VRP and Routing models.
//! Model: one successor variable per node, `Circuit` over them; solutions are
//! enumerated and filtered by capacity and time windows, keeping the cheapest.

use crate::error::SolveError;
use crate::model_util::NO_WINDOW;
use yanju_core::{domain::Domain, solver::Solver, state::TrailingStateManager, variables::PropId};
use yanju_propagators::constraints::Circuit;

/// A route starting at the depot, visiting each node once, returning to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    /// Visit order, `order[0]` is the depot (the return leg is implicit).
    pub order: Vec<usize>,
    /// Total distance including the return leg (0 for a single-node route).
    pub cost: i64,
}

fn tw(windows: &[(i64, i64)], node: usize) -> (i64, i64) {
    windows.get(node).copied().unwrap_or(NO_WINDOW)
}

/// Capacity and time-window feasibility of a visit order (waiting allowed).
/// The vehicle departs at the lower bound of the depot's window; all
/// arithmetic is in i128.
fn feasible(
    order: &[usize],
    dist: &[Vec<i64>],
    demands: &[i64],
    capacity: i64,
    windows: &[(i64, i64)],
) -> bool {
    let load: i128 = order
        .iter()
        .map(|&v| i128::from(demands.get(v).copied().unwrap_or(0)))
        .sum();
    if load > i128::from(capacity) {
        return false;
    }
    if order.len() < 2 {
        return true;
    }
    let mut t = i128::from(tw(windows, order[0]).0);
    for k in 1..=order.len() {
        let (a, b) = (order[k - 1], order[k % order.len()]);
        t += i128::from(dist[a][b]);
        let (lo, hi) = tw(windows, b);
        t = t.max(i128::from(lo));
        if t > i128::from(hi) {
            return false;
        }
    }
    true
}

/// Cheapest feasible single-vehicle route. `Infeasible` if none (routes whose
/// cost overflows `i64` count as invalid), `TooLarge` if the node count
/// exceeds the domain cap.
pub(crate) fn best_route<V: std::fmt::Debug>(
    dist: &[Vec<i64>],
    depot: usize,
    demands: &[i64],
    capacity: i64,
    windows: &[(i64, i64)],
) -> Result<Route, SolveError<V>> {
    let n = dist.len();
    if n == 0 || depot >= n || dist.iter().any(|r| r.len() != n) {
        return Err(SolveError::Infeasible);
    }
    let dom = Domain::try_from_range(0, n as i64 - 1).ok_or(SolveError::TooLarge)?;
    let mut solver = Solver::<TrailingStateManager>::new();
    let succ: Vec<_> = (0..n).map(|_| solver.add_int_var(dom.clone())).collect();
    solver.add_constraint(Circuit::new(PropId(0), succ.clone()));
    let mut best: Option<Route> = None;
    solver.solve_all(|sol| {
        let mut order = Vec::with_capacity(n);
        let mut cur = depot;
        while order.len() < n {
            order.push(cur);
            cur = sol[&succ[cur]] as usize;
            if cur == depot {
                break;
            }
        }
        if order.len() != n {
            return;
        }
        let cost: i128 = if n == 1 {
            0
        } else {
            (0..n)
                .map(|k| i128::from(dist[order[k]][order[(k + 1) % n]]))
                .sum()
        };
        let Ok(cost) = i64::try_from(cost) else {
            return;
        };
        if best.as_ref().is_some_and(|b| b.cost <= cost) {
            return;
        }
        if feasible(&order, dist, demands, capacity, windows) {
            best = Some(Route { order, cost });
        }
    });
    best.ok_or(SolveError::Infeasible)
}

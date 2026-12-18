// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-vehicle CVRP with time windows on insertion-based sequence
//! variables (`VrpModel::solve_seqvar`; sequence variables of A. Delecluse,
//! P. Schaus, P. Van Hentenryck, "Sequence variables for routing problems",
//! CP 2022, <https://doi.org/10.4230/LIPIcs.CP.2022.19>, as implemented in
//! MaxiCP, <https://github.com/aia-uclouvain/maxicp>), next to the giant-tour `Circuit`
//! model of [`crate::cvrp`]; same model semantics, checked by
//! [`VrpModel::check_solution`].
//!
//! # Model
//!
//! One [`SeqVar`] per vehicle `v` over the `C` customers (sequence nodes
//! `0..C` for customers `1..=C`) and the depot copies: `C + v` starts and
//! `C + K + v` ends route `v`.
//! * [`VisitOnce`] over every node: each customer on one route; the depot
//!   copies of the other vehicles are excluded from a route.
//! * [`Load`]: the demands on route `v` fit `capacities[v]`.
//! * [`Distance`] per route, the objective being their sum.
//! * [`TransitionTimes`] with the service times, when some window or the
//!   depot closes: a start copy leaves at the depot window's lower bound,
//!   an end copy is back by its upper bound, a customer starts service in
//!   its window (waiting allowed).
//!
//! Search: [`SeqRoutingInsertion`] (cheapest insertion over the routes),
//! then the times in route order. No symmetry breaking between identical
//! vehicles. The constraints assume the triangle inequality on the
//! distances (as MaxiCP's): a matrix breaking it is rejected with
//! [`PropertyViolation::TriangleInequality`]. With it the search is exact.

use crate::cvrp::VrpSolution;
use crate::error::SolveError;
use crate::model_util::{dom, status_error, within_limits};
use crate::vrp::{PropertyViolation, VrpModel};
use yanju_core::seqvar::SeqVar;
use yanju_core::{
    solver::{SearchControl, SolveConfig, Solver},
    state::TrailingStateManager,
    variables::VarId,
};
use yanju_propagators::constraints::WeightedSum;
use yanju_propagators::seqvar::{
    add_seq_var, triangle_violation, Distance, Load, TransitionTimes, VisitOnce,
};
use yanju_search::SeqRoutingInsertion;

type E = SolveError<PropertyViolation>;
type T = TrailingStateManager;

impl VrpModel {
    /// Solve on sequence variables (see the module docs), with optional
    /// node / time limits. Same errors as [`VrpModel::solve_with`]; the
    /// solution is optimal when no limit stopped the search.
    pub fn solve_seqvar(
        &self,
        node_limit: Option<u64>,
        time_limit_ms: Option<u64>,
    ) -> Result<VrpSolution, E> {
        let violations = self.check_properties();
        if !violations.is_empty() {
            return Err(SolveError::Invalid(violations));
        }
        let n = self.distance_matrix.len();
        let k = self.capacities.len();
        let c = n - 1;
        if c == 0 {
            return Ok(VrpSolution {
                routes: vec![Vec::new(); k],
                cost: 0,
                optimal: true,
            });
        }
        let nn = c + 2 * k;
        // Sequence node -> node of the distance matrix.
        let orig = |i: usize| if i < c { i + 1 } else { 0 };
        let dist: Vec<Vec<i64>> = (0..nn)
            .map(|i| {
                (0..nn)
                    .map(|j| self.distance_matrix[orig(i)][orig(j)])
                    .collect()
            })
            .collect();
        if let Some((i, j, l)) = triangle_violation(&self.distance_matrix, None) {
            return Err(SolveError::Invalid(vec![
                PropertyViolation::TriangleInequality { i, j, k: l },
            ]));
        }
        let window = |v: usize| self.window_of(v);
        let service = |v: usize| self.service_of(v);
        let demand = |v: usize| self.demand_of(v);

        let mut s = Solver::<T>::new();
        let routes: Vec<VarId> = (0..k)
            .map(|v| add_seq_var(&mut s, nn, (c + v) as u32, (c + k + v) as u32))
            .collect();
        let p = VisitOnce::new(s.next_prop_id(), routes.clone(), (0..nn as u32).collect());
        s.add_constraint(p);
        let weight: Vec<i64> = (0..nn).map(|i| demand(orig(i))).collect();
        let mut lengths = Vec::with_capacity(k);
        let max_len: i128 = (0..nn)
            .map(|i| i128::from(*dist[i].iter().max().unwrap_or(&0)))
            .sum();
        for (v, &r) in routes.iter().enumerate() {
            let p = Load::new(s.next_prop_id(), r, weight.clone(), self.capacities[v]);
            s.add_constraint(p);
            let len = s.add_int_var(dom(0, max_len)?);
            let p = Distance::new(s.next_prop_id(), r, dist.clone(), len);
            s.add_constraint(p);
            lengths.push(len);
        }
        // Times, when some upper limit can bind.
        let (depot_lo, depot_hi) = window(0);
        let timed = depot_hi < i64::MAX || (1..n).any(|v| window(v).1 < i64::MAX);
        let mut times = Vec::new();
        if timed {
            // No earliest schedule ends later than the latest window
            // opening plus every service and the longest arc into each node.
            let horizon: i128 = (0..n)
                .map(|v| i128::from(window(v).0))
                .max()
                .unwrap_or(0)
                .max(i128::from(depot_lo))
                + (0..nn)
                    .map(|i| {
                        i128::from(service(orig(i)))
                            + i128::from((0..nn).map(|j| dist[j][i]).max().unwrap_or(0))
                    })
                    .sum::<i128>();
            for i in 0..nn {
                let (lo, hi) = if i < c {
                    window(i + 1)
                } else if i < c + k {
                    (depot_lo, depot_lo)
                } else {
                    (depot_lo, depot_hi)
                };
                let hi = i128::from(hi).min(horizon);
                times.push(s.add_int_var(dom(i128::from(lo), hi)?));
            }
            let svc: Vec<i64> = (0..nn).map(|i| service(orig(i))).collect();
            for &r in &routes {
                let p = TransitionTimes::new(
                    s.next_prop_id(),
                    r,
                    times.clone(),
                    dist.clone(),
                    Some(svc.clone()),
                );
                s.add_constraint(p);
            }
        }
        let total = s.add_int_var(dom(0, max_len * k as i128)?);
        let mut vars = lengths.clone();
        vars.push(total);
        let mut w = vec![1; k];
        w.push(-1);
        let p = WeightedSum::new(s.next_prop_id(), vars, w, 0);
        s.add_constraint(p);
        s.set_branching(SeqRoutingInsertion::new(
            routes.clone(),
            dist.clone(),
            (0..c as u32).collect(),
            times.clone(),
        ));
        s.set_config(SolveConfig {
            node_limit,
            time_limit_ms,
            ..SolveConfig::default()
        });
        let mut best: Vec<Vec<usize>> = Vec::new();
        let res = s.minimize_with(total, |st| {
            best = routes
                .iter()
                .map(|&x| {
                    let v = st.struct_var::<SeqVar<T>>(x).expect("SeqVar");
                    v.members_ordered()
                        .into_iter()
                        .filter(|&i| (i as usize) < c)
                        .map(|i| orig(i as usize))
                        .collect()
                })
                .collect();
            SearchControl::Continue
        });
        if let Some(e) = status_error(&res) {
            return Err(e);
        }
        let cost = self.check_solution(&best).map_err(|_| E::Unknown)?;
        debug_assert_eq!(Some(cost), res.objective_value);
        let optimal = within_limits(&res, node_limit, time_limit_ms);
        Ok(VrpSolution {
            routes: best,
            cost,
            optimal,
        })
    }
}

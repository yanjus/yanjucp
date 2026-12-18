// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-vehicle CVRP with time windows (`VrpModel::solve`).
//!
//! # Model (giant tour)
//!
//! With `K` vehicles and `C` customers the nodes are `K` depot copies
//! (indices `0..K`) followed by the customers (`K..K+C`). One successor
//! variable per node and a single `Circuit` over all of them: the circuit
//! visits depot copy `0`, its route, then some depot copy `m` (the end of that
//! route *and* the start of vehicle `m`'s route), and so on, so every vehicle
//! gets exactly one (possibly empty) route and every customer is visited
//! exactly once. Arc costs come from `Element(cost row, succ[i])`; the
//! objective is their sum (shifted so the objective domain starts at 0).
//!
//! Resources are accumulated along successors with `Element` on the
//! successor variable plus a linear equality per node:
//! * load: `load[succ] = load[i] + demand[succ]` (depot copies start at 0);
//! * time: `t[succ] = t[i] + service[i] + dist(i, succ) + slack`, `slack >= 0`
//!   (waiting), `t[j]` in `[earliest_j, latest_j]`; the vehicle leaves the
//!   depot at the depot window's lower bound and must be back by its upper
//!   bound;
//! * vehicle (K > 1): a vehicle variable per customer propagated along
//!   successors; with heterogeneous capacities also
//!   `load + slack = capacity[vehicle]`.
//!
//! Symmetry breaking (K > 1): depot copies are visited in index order (the
//! route of vehicle `g` ends at copy `g + 1 mod K`), and vehicles with the
//! same effective capacity are ordered by first customer, unused ones last.
//!
//! Load / time variables and the capacity link are omitted when they cannot
//! matter (no demand pressure, no upper time limits, equal capacities). All domains are
//! shifted to start at the depot departure time / 0 and tightened (arcs that
//! can never be used are removed from the successor domains); a domain that
//! would still exceed yanju-core's width cap yields `SolveError::TooLarge`.

use crate::error::SolveError;
use crate::model_util::{dom, status_error, within_limits, NO_WINDOW};
use crate::vrp::{PropertyViolation, VrpModel};
use crate::vrp_lns::{Removal, RemovalData, VrpRemoval};
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;
use yanju_core::{
    domain::Domain,
    solver::{SolveConfig, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{VarId, Variable, VariableStore},
    BranchingHeuristic, Decision, DecisionKind,
};
use yanju_propagators::constraints::{AllDiffLevel, Circuit, Element, WeightedSum};
use yanju_search::{LnsNeighbourhood, LnsStrategy};

/// Total node budget of an LNS solve when [`VrpSolveOptions`] sets neither
/// `node_limit` nor `time_limit_ms` (~1-2 s on this model; enough for the
/// proven optimum on the 10-12-customer benchmarks).
pub const DEFAULT_LNS_NODE_BUDGET: u64 = 20_000;

/// Giant tours up to this many nodes post `Circuit` at the Régin level
/// (matching-based filtering of J.-C. Régin, "A filtering algorithm for
/// constraints of difference in CSPs", AAAI-94,
/// <https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf>).
const GAC_CIRCUIT_MAX_NODES: usize = 128;

/// Default [`LnsOptions::destroy_fraction`], also used when it is NaN.
const DEFAULT_DESTROY_FRACTION: f64 = 0.3;

/// Range the initial destroy fraction is clamped into.
const DESTROY_FRACTION_RANGE: (f64, f64) = (0.01, 0.99);

/// `LnsStrategy::max_repair_scale` of the VRP LNS (see
/// [`LnsOptions::repair_node_limit`]).
const VRP_MAX_REPAIR_SCALE: u64 = 4;

/// Large-neighbourhood-search settings for [`VrpSolveOptions`].
///
/// The VRP LNS runs `yanju_search::LnsStrategy` on the successor variables only
/// (load, time and cost variables are recomputed by each repair) with four
/// customer-removal neighbourhoods: Shaw (customers related by distance and
/// time-window start), route removal, worst-cost (largest detour) removal and
/// SISR-like string removal, plus random successor release. A removed
/// customer frees its own and its predecessor's successor, and the successors
/// of its 3 nearest customers are freed as re-insertion points. The strategy
/// picks a neighbourhood per iteration by roulette wheel on learnt weights and
/// adapts sizes and repair limits (see `LnsStrategy::adaptive`).
///
/// LNS and related (Shaw) removal: P. Shaw, "Using constraint programming and
/// local search methods to solve vehicle routing problems", CP 1998,
/// <https://doi.org/10.1007/3-540-49481-2_30>. Worst and route removal and the
/// adaptive roulette-wheel selection follow S. Ropke, D. Pisinger, "An adaptive
/// large neighborhood search heuristic for the pickup and delivery problem
/// with time windows", Transportation Science, 2006. String removal follows
/// J. Christiaens, G. Vanden Berghe, "Slack induction by string removals for
/// vehicle routing problems" (SISR), Transportation Science, 2020.
///
/// Each iteration is a real repair search (often hundreds to thousands of
/// nodes once the incumbent is good), so bound long runs with
/// [`VrpSolveOptions::node_limit`] / `time_limit_ms`.
#[derive(Debug, Clone)]
pub struct LnsOptions {
    /// Initial fraction of the successor variables released per iteration
    /// (clamped into (0, 1); NaN = 0.3); each neighbourhood then adapts its own.
    pub destroy_fraction: f64,
    /// Maximum number of LNS iterations (one repair search each).
    pub iterations: u64,
    /// Base node budget of each repair search (`LnsStrategy::repair_node_limit`:
    /// scaled by the Luby sequence of the iterations since the last
    /// improvement, at most 4x for the VRP). Luby sequence: M. Luby,
    /// A. Sinclair, D. Zuckerman, "Optimal speedup of Las Vegas algorithms",
    /// IPL 1993, <https://doi.org/10.1016/0020-0190(93)90029-9>.
    pub repair_node_limit: Option<u64>,
    /// Seed of the neighbourhood RNG (runs are deterministic for a seed unless
    /// the time limit stops them).
    pub seed: u64,
}

impl Default for LnsOptions {
    fn default() -> Self {
        LnsOptions {
            destroy_fraction: DEFAULT_DESTROY_FRACTION,
            iterations: 200,
            repair_node_limit: Some(2_000),
            seed: 0x5EED,
        }
    }
}

/// Limits for [`VrpModel::solve_with`]. Default: exact search, no limits.
#[derive(Debug, Clone, Default)]
pub struct VrpSolveOptions {
    pub node_limit: Option<u64>,
    pub time_limit_ms: Option<u64>,
    /// `Some`: first solution + LNS improvement instead of branch and bound.
    /// Incomplete: `optimal` is true only if LNS proved it (a repair with
    /// nothing fixed found nothing better). Without `node_limit` and
    /// `time_limit_ms`, the run is bounded by [`DEFAULT_LNS_NODE_BUDGET`]
    /// nodes in total (first solution included).
    pub lns: Option<LnsOptions>,
}

/// A multi-vehicle solution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VrpSolution {
    /// Per vehicle, the customers visited in order (node indices of the
    /// distance matrix, depot excluded; empty = vehicle unused).
    pub routes: Vec<Vec<usize>>,
    /// Total distance (every route starts and ends at node 0).
    pub cost: i64,
    /// `true` if the search finished without hitting a limit or using LNS.
    pub optimal: bool,
}

/// Why a set of routes is not a valid solution (see [`VrpModel::check_solution`]).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SolutionViolation {
    #[error("the model itself is invalid")]
    InvalidModel,
    #[error("{given} routes for {vehicles} vehicles")]
    TooManyRoutes { given: usize, vehicles: usize },
    #[error("node {node} does not exist or is the depot")]
    BadNode { node: usize },
    #[error("customer {customer} is not visited")]
    NotVisited { customer: usize },
    #[error("customer {customer} is visited more than once")]
    VisitedTwice { customer: usize },
    #[error("vehicle {vehicle} exceeds its capacity")]
    CapacityExceeded { vehicle: usize },
    #[error("customer {customer} is reached after its latest time")]
    TimeWindow { customer: usize },
    #[error("vehicle {vehicle} returns to the depot after its latest time")]
    DepotWindow { vehicle: usize },
    #[error("route cost overflows i64")]
    Overflow,
}

type E = SolveError<PropertyViolation>;
type TS = TrailingStateManager;
/// Arc lengths between giant nodes, shared by the branching and the LNS.
type SharedMatrix = Arc<[Vec<i64>]>;

/// Successor branching: smallest successor domain first, cheapest arc first;
/// then any remaining (auxiliary) variable, smallest value.
struct VrpBranch {
    succ: Vec<VarId>,
    /// Arc lengths between giant nodes.
    cost: SharedMatrix,
}

impl<S: StateManager> BranchingHeuristic<S> for VrpBranch {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let mut best: Option<(usize, usize)> = None; // (domain size, node)
        for (g, &s) in self.succ.iter().enumerate() {
            let v = vars.get_int_var(s);
            if v.is_fixed() || v.domain().is_empty() {
                continue;
            }
            let size = v.domain().size();
            if best.is_none_or(|(b, _)| size < b) {
                best = Some((size, g));
            }
        }
        if let Some((_, g)) = best {
            let v = vars.get_int_var(self.succ[g]);
            // Walk the present values only (no scan of [min, max]).
            let d = v.domain();
            let value = std::iter::successors(d.next_value(i64::MIN), |&j| {
                j.checked_add(1).and_then(|n| d.next_value(n))
            })
            .min_by_key(|&j| {
                usize::try_from(j)
                    .ok()
                    .and_then(|j| self.cost[g].get(j))
                    .copied()
                    .unwrap_or(i64::MAX)
            })?;
            return Some(Decision {
                var_id: self.succ[g],
                value,
                kind: DecisionKind::Assign,
            });
        }
        vars.int_vars()
            .find(|v| !v.is_fixed() && !v.domain().is_empty())
            .map(|v| Decision {
                var_id: v.id(),
                value: v.min(),
                kind: DecisionKind::Assign,
            })
    }
}

/// The giant-tour instance of a [`VrpModel`] with at least one customer (see
/// the module docs): which resources matter, the time bounds shifted by the
/// depot departure time, and the allowed arcs.
struct GiantTour<'a> {
    m: &'a VrpModel,
    /// Number of depot copies (vehicles).
    k: usize,
    /// Giant-tour size: `k` depot copies, then the customers.
    nn: usize,
    load_active: bool,
    time_active: bool,
    /// Capacities differ where they matter: post `load <= capacity[vehicle]`.
    hetero: bool,
    /// Largest capacity that can bind (at most the total demand).
    cap_eff: i128,
    /// Per vehicle, its capacity capped at `cap_eff`.
    caps: Vec<i128>,
    /// Per node of the distance matrix, earliest start of service.
    e: Vec<i128>,
    /// Per node of the distance matrix, latest start of service.
    l: Vec<i128>,
    /// Latest return to the depot.
    end_up: i128,
    /// Per giant node, its allowed successors in increasing order.
    allowed: Vec<Vec<usize>>,
}

impl GiantTour<'_> {
    /// Node of the distance matrix of giant node `g`.
    fn orig(&self, g: usize) -> usize {
        if g < self.k {
            0
        } else {
            g - self.k + 1
        }
    }

    /// Raw arc length between giant nodes (depot copy -> depot copy: 0).
    fn raw(&self, i: usize, j: usize) -> i128 {
        if i < self.k && j < self.k {
            0
        } else {
            i128::from(self.m.distance_matrix[self.orig(i)][self.orig(j)])
        }
    }

    /// Earliest start of service at giant node `g`.
    fn tlo(&self, g: usize) -> i128 {
        if g < self.k {
            0
        } else {
            self.e[g - self.k + 1]
        }
    }

    /// Latest start of service at giant node `g` (depot copies: return).
    fn tup(&self, g: usize) -> i128 {
        if g < self.k {
            self.end_up
        } else {
            self.l[g - self.k + 1]
        }
    }

    fn dem(&self, g: usize) -> i128 {
        i128::from(self.m.demand_of(self.orig(g)))
    }

    fn svc(&self, g: usize) -> i128 {
        if g < self.k {
            0
        } else {
            i128::from(self.m.service_of(g - self.k + 1))
        }
    }

    /// `mask[j]` = `j` is an allowed successor of `i` (`mask` is resized).
    fn allowed_mask(&self, i: usize, mask: &mut Vec<bool>) {
        mask.clear();
        mask.resize(self.nn, false);
        for &j in &self.allowed[i] {
            mask[j] = true;
        }
    }
}

/// The solver under construction and its pool of constant variables.
struct Builder {
    s: Solver<TS>,
    pool: HashMap<i64, VarId>,
}

impl Builder {
    /// The constant variable `v` (one per value).
    fn konst(&mut self, v: i128) -> Result<VarId, E> {
        let v = i64::try_from(v).map_err(|_| E::TooLarge)?;
        if let Some(&x) = self.pool.get(&v) {
            return Ok(x);
        }
        let x = self
            .s
            .add_int_var(Domain::try_from_range(v, v).ok_or(E::TooLarge)?);
        self.pool.insert(v, x);
        Ok(x)
    }

    /// Successor variables (one per giant node, over its allowed arcs) and
    /// the `Circuit` over them.
    fn post_successors(&mut self, gt: &GiantTour) -> Vec<VarId> {
        let succ: Vec<VarId> = gt
            .allowed
            .iter()
            .map(|row| {
                let vals: Vec<i64> = row.iter().map(|&j| j as i64).collect();
                self.s.add_int_var(Domain::from_values(&vals))
            })
            .collect();
        // Régin level: same time as value elimination on the measured
        // instances (giant tours of ~15 nodes), up to 15x fewer nodes on some.
        // On large dense giant tours Régin's per-call rebuild dominates
        // (n = 400 complete: 1.7x slower), so fall back above a size threshold.
        let level = if succ.len() <= GAC_CIRCUIT_MAX_NODES {
            AllDiffLevel::Domain
        } else {
            AllDiffLevel::ValueElim
        };
        let p = Circuit::with_level(self.s.next_prop_id(), succ.clone(), level);
        self.s.add_constraint(p);
        succ
    }

    /// Cost: `obj' = sum_i (cost[i][succ_i] - min_i)`. Returns the objective,
    /// the shift `sum_i min_i` and the arc lengths between giant nodes.
    fn post_cost(
        &mut self,
        gt: &GiantTour,
        succ: &[VarId],
    ) -> Result<(VarId, i128, SharedMatrix), E> {
        let nn = gt.nn;
        let mut cost_vars = Vec::with_capacity(nn);
        let mut base = 0i128;
        let mut span_total = 0i128;
        let mut cost_rows = Vec::with_capacity(nn);
        let mut mask = Vec::with_capacity(nn);
        for (i, row) in gt.allowed.iter().enumerate() {
            let lo = row.iter().map(|&j| gt.raw(i, j)).min().unwrap_or(0);
            let hi = row.iter().map(|&j| gt.raw(i, j)).max().unwrap_or(0);
            base += lo;
            span_total += hi - lo;
            gt.allowed_mask(i, &mut mask);
            let mut arr = Vec::with_capacity(nn);
            let mut plain = Vec::with_capacity(nn);
            for (j, &ok) in mask.iter().enumerate() {
                let v = if ok { gt.raw(i, j) - lo } else { 0 };
                arr.push(self.konst(v)?);
                plain.push(i64::try_from(gt.raw(i, j)).unwrap_or(i64::MAX));
            }
            cost_rows.push(plain);
            let cv = self.s.add_int_var(dom(0, hi - lo)?);
            let p = Element::new(self.s.next_prop_id(), arr, succ[i], cv);
            self.s.add_constraint(p);
            cost_vars.push(cv);
        }
        let obj = self.s.add_int_var(dom(0, span_total)?);
        let mut vs = vec![obj];
        vs.extend(&cost_vars);
        let mut ws = vec![1i64];
        ws.extend(std::iter::repeat_n(-1, nn));
        let p = WeightedSum::new(self.s.next_prop_id(), vs, ws, 0);
        self.s.add_constraint(p);
        Ok((obj, base, cost_rows.into()))
    }

    /// Vehicles (K > 1): the vehicle of each node, propagated along
    /// successors (`veh[succ[i]] = veh[i]`; depot copy `g` starts vehicle
    /// `g`). Symmetry breaking:
    /// * depot order: the route of vehicle `g` ends at depot copy
    ///   `g + 1 mod K` (`veh_in[g + 1] = g`), so each set of routes has
    ///   one giant tour instead of (K-1)! orderings of the depot copies;
    /// * identical vehicles (same effective capacity; the other vehicle
    ///   data are shared): for consecutive vehicles `a < b` of a class,
    ///   `first(a) <= first(b)`, where `first(v)` is the first customer of
    ///   `v` and `nn` for an empty route. Customers are distinct, so this
    ///   orders the used vehicles of a class by first customer and puts
    ///   the unused ones last. Any solution can be rearranged this way
    ///   (permuting routes among identical vehicles keeps feasibility and
    ///   cost); heterogeneous vehicles are not constrained.
    ///
    /// Returns the vehicle variable of each giant node (empty when K = 1).
    fn post_vehicles(&mut self, gt: &GiantTour, succ: &[VarId]) -> Result<Vec<VarId>, E> {
        let (k, nn) = (gt.k, gt.nn);
        let mut veh_out: Vec<VarId> = Vec::new();
        if k <= 1 {
            return Ok(veh_out);
        }
        let mut veh_in = Vec::with_capacity(nn);
        for g in 0..nn {
            if g < k {
                veh_in.push(self.konst(((g + k - 1) % k) as i128)?);
                veh_out.push(self.konst(g as i128)?);
            } else {
                let v = self.s.add_int_var(dom(0, k as i128 - 1)?);
                veh_in.push(v);
                veh_out.push(v);
            }
        }
        for i in 0..nn {
            let p = Element::new(self.s.next_prop_id(), veh_in.clone(), succ[i], veh_out[i]);
            self.s.add_constraint(p);
        }
        let class = |v: usize| if gt.load_active { gt.caps[v] } else { 0 };
        let first_of = (0..nn)
            .map(|j| self.konst(if j < k { nn as i128 } else { j as i128 }))
            .collect::<Result<Vec<_>, _>>()?;
        // Last `first` variable seen per capacity class.
        let mut last_first: Vec<(i128, VarId)> = Vec::new();
        for (v, &start) in succ.iter().enumerate().take(k) {
            let first = self.s.add_int_var(dom(k as i128, nn as i128)?);
            let p = Element::new(self.s.next_prop_id(), first_of.clone(), start, first);
            self.s.add_constraint(p);
            if let Some(slot) = last_first.iter_mut().find(|(c, _)| *c == class(v)) {
                let slack = self.s.add_int_var(dom(0, (nn - k) as i128)?);
                let p = WeightedSum::new(
                    self.s.next_prop_id(),
                    vec![first, slot.1, slack],
                    vec![1, -1, -1],
                    0,
                );
                self.s.add_constraint(p);
                slot.1 = first;
            } else {
                last_first.push((class(v), first));
            }
        }
        Ok(veh_out)
    }

    /// Load along successors, and with heterogeneous capacities
    /// `load + slack = capacity[vehicle]`.
    fn post_load(&mut self, gt: &GiantTour, succ: &[VarId], veh_out: &[VarId]) -> Result<(), E> {
        let (k, nn, cap_eff) = (gt.k, gt.nn, gt.cap_eff);
        let cap_dom = |lo: i128| dom(lo, cap_eff);
        let mut load_in: Vec<VarId> = Vec::with_capacity(nn);
        let mut load_out = Vec::with_capacity(nn);
        for g in 0..nn {
            if g < k {
                load_in.push(self.s.add_int_var(cap_dom(0)?));
                load_out.push(self.konst(0)?);
            } else {
                let v = self.s.add_int_var(cap_dom(gt.dem(g))?);
                load_in.push(v);
                load_out.push(v);
            }
        }
        let dem_consts = (0..nn)
            .map(|g| self.konst(gt.dem(g)))
            .collect::<Result<Vec<_>, _>>()?;
        for i in 0..nn {
            let ds = gt.allowed[i].iter().map(|&j| gt.dem(j));
            let (dmin, dmax) = (ds.clone().min().unwrap_or(0), ds.max().unwrap_or(0));
            let lmin = gt.allowed[i]
                .iter()
                .map(|&j| if j < k { 0 } else { gt.dem(j) })
                .min()
                .unwrap_or(0);
            let dsucc = self.s.add_int_var(dom(dmin, dmax)?);
            let p = Element::new(self.s.next_prop_id(), dem_consts.clone(), succ[i], dsucc);
            self.s.add_constraint(p);
            let lsucc = self.s.add_int_var(cap_dom(lmin)?);
            let p = Element::new(self.s.next_prop_id(), load_in.clone(), succ[i], lsucc);
            self.s.add_constraint(p);
            let p = WeightedSum::new(
                self.s.next_prop_id(),
                vec![lsucc, load_out[i], dsucc],
                vec![1, -1, -1],
                0,
            );
            self.s.add_constraint(p);
        }
        if gt.hetero {
            // load <= capacity[vehicle].
            let cap_consts = gt
                .caps
                .iter()
                .map(|&x| self.konst(x))
                .collect::<Result<Vec<_>, _>>()?;
            let (cmin, cmax) = (
                gt.caps.iter().copied().min().unwrap_or(0),
                gt.caps.iter().copied().max().unwrap_or(0),
            );
            for g in k..nn {
                let capv = self.s.add_int_var(dom(cmin, cmax)?);
                let p = Element::new(self.s.next_prop_id(), cap_consts.clone(), veh_out[g], capv);
                self.s.add_constraint(p);
                let slack = self.s.add_int_var(dom(0, cap_eff)?);
                let p = WeightedSum::new(
                    self.s.next_prop_id(),
                    vec![load_out[g], slack, capv],
                    vec![1, 1, -1],
                    0,
                );
                self.s.add_constraint(p);
            }
        }
        Ok(())
    }

    /// Time along successors:
    /// `t[succ] = t[i] + service[i] + dist(i, succ) + slack`, `slack >= 0`.
    fn post_time(&mut self, gt: &GiantTour, succ: &[VarId]) -> Result<(), E> {
        let (k, nn) = (gt.k, gt.nn);
        let mut t_in = Vec::with_capacity(nn);
        let mut t_out = Vec::with_capacity(nn);
        for g in 0..nn {
            let v = self.s.add_int_var(dom(gt.tlo(g), gt.tup(g))?);
            t_in.push(v);
            t_out.push(if g < k { self.konst(0)? } else { v });
        }
        let mut mask = Vec::with_capacity(nn);
        for i in 0..nn {
            let dd = |j: usize| gt.svc(i) + gt.raw(i, j);
            let dmin = gt.allowed[i].iter().map(|&j| dd(j)).min().unwrap_or(0);
            let dmax = gt.allowed[i].iter().map(|&j| dd(j)).max().unwrap_or(0);
            gt.allowed_mask(i, &mut mask);
            let arr = mask
                .iter()
                .enumerate()
                .map(|(j, &ok)| self.konst(if ok { dd(j) } else { dmin }))
                .collect::<Result<Vec<_>, _>>()?;
            let ddv = self.s.add_int_var(dom(dmin, dmax)?);
            let p = Element::new(self.s.next_prop_id(), arr, succ[i], ddv);
            self.s.add_constraint(p);
            let (tmin, tmax) = (
                gt.allowed[i].iter().map(|&j| gt.tlo(j)).min().unwrap_or(0),
                gt.allowed[i].iter().map(|&j| gt.tup(j)).max().unwrap_or(0),
            );
            let tsucc = self.s.add_int_var(dom(tmin, tmax)?);
            let p = Element::new(self.s.next_prop_id(), t_in.clone(), succ[i], tsucc);
            self.s.add_constraint(p);
            let slack = self.s.add_int_var(dom(0, gt.end_up)?);
            let p = WeightedSum::new(
                self.s.next_prop_id(),
                vec![tsucc, t_out[i], ddv, slack],
                vec![1, -1, -1, -1],
                0,
            );
            self.s.add_constraint(p);
        }
        Ok(())
    }
}

/// The LNS of [`LnsOptions`] on the successor variables, with the customer
/// removals of [`crate::vrp_lns`] sharing `dist` with the branching.
fn vrp_lns(o: &LnsOptions, gt: &GiantTour, succ: &[VarId], dist: SharedMatrix) -> LnsStrategy {
    let f = if o.destroy_fraction.is_nan() {
        DEFAULT_DESTROY_FRACTION
    } else {
        o.destroy_fraction
            .clamp(DESTROY_FRACTION_RANGE.0, DESTROY_FRACTION_RANGE.1)
    };
    let mut lns = LnsStrategy::new(f, o.iterations);
    lns.repair_node_limit = o.repair_node_limit;
    lns.seed = o.seed;
    lns.decision_vars = Some(succ.to_vec());
    lns.max_repair_scale = VRP_MAX_REPAIR_SCALE;
    let earliest: Vec<i64> = (0..gt.nn)
        .map(|g| i64::try_from(gt.tlo(g)).unwrap_or(i64::MAX))
        .collect();
    let data = Arc::new(RemovalData::new(succ.to_vec(), gt.k, dist, earliest));
    lns.neighbourhoods = Removal::ALL
        .iter()
        .map(|&r| LnsNeighbourhood::Custom(Arc::new(VrpRemoval::new(r, Arc::clone(&data)))))
        .chain(std::iter::once(LnsNeighbourhood::Random))
        .collect();
    lns
}

impl VrpModel {
    pub(crate) fn demand_of(&self, v: usize) -> i64 {
        if v == 0 {
            0
        } else {
            self.demands.get(v).copied().unwrap_or(0)
        }
    }

    pub(crate) fn service_of(&self, v: usize) -> i64 {
        if v == 0 {
            0
        } else {
            self.service_times.get(v).copied().unwrap_or(0)
        }
    }

    pub(crate) fn window_of(&self, v: usize) -> (i64, i64) {
        self.time_windows.get(v).copied().unwrap_or(NO_WINDOW)
    }

    /// Independent solution checker. `routes[v]` is the ordered customer list
    /// of vehicle `v` (depot excluded). Rules: each customer exactly once,
    /// load <= the vehicle's capacity, the vehicle leaves the depot at the
    /// depot window's lower bound, waits for a window to open, may not arrive
    /// after a customer's latest time, spends `service_times[c]` at each
    /// customer, and must be back by the depot window's upper bound (empty
    /// routes are unconstrained). Returns the total distance.
    pub fn check_solution(&self, routes: &[Vec<usize>]) -> Result<i64, SolutionViolation> {
        use SolutionViolation as V;
        if !self.check_properties().is_empty() {
            return Err(V::InvalidModel);
        }
        let n = self.distance_matrix.len();
        if routes.len() > self.capacities.len() {
            return Err(V::TooManyRoutes {
                given: routes.len(),
                vehicles: self.capacities.len(),
            });
        }
        let mut seen = vec![false; n];
        let mut total: i128 = 0;
        let (depot_lo, depot_hi) = self.window_of(0);
        for (vehicle, route) in routes.iter().enumerate() {
            let (mut load, mut t, mut prev) = (0i128, i128::from(depot_lo), 0usize);
            for &c in route {
                if c == 0 || c >= n {
                    return Err(V::BadNode { node: c });
                }
                if std::mem::replace(&mut seen[c], true) {
                    return Err(V::VisitedTwice { customer: c });
                }
                load += i128::from(self.demand_of(c));
                let d = i128::from(self.distance_matrix[prev][c]);
                total += d;
                let (lo, hi) = self.window_of(c);
                t = (t + d).max(i128::from(lo));
                if t > i128::from(hi) {
                    return Err(V::TimeWindow { customer: c });
                }
                t += i128::from(self.service_of(c));
                prev = c;
            }
            if load > i128::from(self.capacities[vehicle]) {
                return Err(V::CapacityExceeded { vehicle });
            }
            if !route.is_empty() {
                let d = i128::from(self.distance_matrix[prev][0]);
                total += d;
                if t + d > i128::from(depot_hi) {
                    return Err(V::DepotWindow { vehicle });
                }
            }
        }
        if let Some(customer) = (1..n).find(|&c| !seen[c]) {
            return Err(V::NotVisited { customer });
        }
        i64::try_from(total).map_err(|_| V::Overflow)
    }

    /// Exact multi-vehicle CVRPTW (see the module docs for the model).
    /// Equivalent to `solve_with(&VrpSolveOptions::default())`.
    pub fn solve(&self) -> Result<VrpSolution, SolveError<PropertyViolation>> {
        self.solve_with(&VrpSolveOptions::default())
    }

    /// The giant tour of a valid model with `n >= 2` matrix nodes;
    /// `Infeasible` when some customer's time window or some node's arcs
    /// leave nothing.
    fn giant_tour(&self) -> Result<GiantTour<'_>, E> {
        let n = self.distance_matrix.len();
        let k = self.capacities.len();
        let c = n - 1;
        let nn = k + c;
        let dist = |a: usize, b: usize| i128::from(self.distance_matrix[a][b]);

        // ---- which resources matter -----------------------------------
        let total_dem: i128 = (1..n).map(|v| i128::from(self.demand_of(v))).sum();
        let max_cap = self
            .capacities
            .iter()
            .copied()
            .map(i128::from)
            .max()
            .unwrap_or(0);
        let min_cap = self
            .capacities
            .iter()
            .copied()
            .map(i128::from)
            .min()
            .unwrap_or(0);
        let load_active = total_dem > min_cap && total_dem > 0;
        let cap_eff = max_cap.min(total_dem);
        let caps: Vec<i128> = self
            .capacities
            .iter()
            .map(|&x| i128::from(x).min(cap_eff))
            .collect();
        let hetero = load_active && caps.iter().any(|&x| x != caps[0]);
        let (depot_lo, depot_hi) = self.window_of(0);
        let time_active = depot_hi != i64::MAX || (1..n).any(|v| self.window_of(v).1 != i64::MAX);

        // ---- time bounds (shifted by the departure time) ----------------
        let origin = i128::from(depot_lo);
        let mut e = vec![0i128; n]; // earliest start of service
        let mut l = vec![0i128; n]; // latest start of service
        let mut end_up = 0i128; // latest return to the depot
        if time_active {
            let max_d = self
                .distance_matrix
                .iter()
                .flatten()
                .copied()
                .max()
                .unwrap_or(0);
            let max_lo = (1..n)
                .map(|v| i128::from(self.window_of(v).0) - origin)
                .max()
                .unwrap_or(0)
                .max(0);
            let sum_svc: i128 = (1..n).map(|v| i128::from(self.service_of(v))).sum();
            let h = if depot_hi != i64::MAX {
                i128::from(depot_hi) - origin
            } else {
                max_lo + sum_svc + (c as i128 + 1) * i128::from(max_d)
            };
            // Shortest path lengths (the matrix need not be metric).
            let mut sp: Vec<Vec<i128>> = (0..n)
                .map(|a| (0..n).map(|b| dist(a, b)).collect())
                .collect();
            for m in 0..n {
                for a in 0..n {
                    for b in 0..n {
                        sp[a][b] = sp[a][b].min(sp[a][m] + sp[m][b]);
                    }
                }
            }
            for v in 1..n {
                let (lo, hi) = self.window_of(v);
                let svc = i128::from(self.service_of(v));
                e[v] = (i128::from(lo) - origin).max(sp[0][v]).max(0);
                l[v] = (h - svc - sp[v][0]).min(if hi == i64::MAX {
                    i128::MAX
                } else {
                    i128::from(hi) - origin
                });
                if l[v] < e[v] {
                    return Err(E::Infeasible);
                }
                end_up = end_up.max(l[v] + svc + dist(v, 0));
            }
            end_up = end_up.min(h);
        }
        let mut gt = GiantTour {
            m: self,
            k,
            nn,
            load_active,
            time_active,
            hetero,
            cap_eff,
            caps,
            e,
            l,
            end_up,
            allowed: Vec::with_capacity(nn),
        };

        // ---- allowed arcs ----------------------------------------------
        // Depot copies are visited in index order (symmetry breaking, see
        // the module docs), so the only depot -> depot arc out of copy `i`
        // (an empty route) goes to copy `i + 1 mod K`.
        for i in 0..nn {
            let row: Vec<usize> = (0..nn)
                .filter(|&j| {
                    j != i
                        && !(i < k && j < k && j != (i + 1) % k)
                        && !(load_active && gt.dem(i) + gt.dem(j) > cap_eff)
                        && !(time_active
                            && (if i < k {
                                0
                            } else {
                                gt.e[i - k + 1] + gt.svc(i)
                            }) + gt.raw(i, j)
                                > gt.tup(j))
                })
                .collect();
            if row.is_empty() {
                return Err(E::Infeasible);
            }
            gt.allowed.push(row);
        }
        Ok(gt)
    }

    /// Like [`VrpModel::solve`] with node/time limits and optional LNS.
    /// `Err(Invalid)` for model violations, `Err(Infeasible)` if no routing
    /// exists, `Err(TooLarge)` if a needed domain exceeds the yanju-core cap,
    /// `Err(Unknown)` if a limit stopped the search before any solution.
    pub fn solve_with(&self, opts: &VrpSolveOptions) -> Result<VrpSolution, E> {
        let violations = self.check_properties();
        if !violations.is_empty() {
            return Err(SolveError::Invalid(violations));
        }
        let k = self.capacities.len();
        if self.distance_matrix.len() == 1 {
            return Ok(VrpSolution {
                routes: vec![Vec::new(); k],
                cost: 0,
                optimal: true,
            });
        }
        let gt = self.giant_tour()?;

        let mut b = Builder {
            s: Solver::new(),
            pool: HashMap::new(),
        };
        let succ = b.post_successors(&gt);
        let (obj, base, dist) = b.post_cost(&gt, &succ)?;
        let veh_out = b.post_vehicles(&gt, &succ)?;
        if gt.load_active {
            b.post_load(&gt, &succ, &veh_out)?;
        }
        if gt.time_active {
            b.post_time(&gt, &succ)?;
        }
        let mut solver = b.s;

        // ---- search --------------------------------------------------------
        solver.set_branching(VrpBranch {
            succ: succ.clone(),
            cost: Arc::clone(&dist),
        });
        // LNS without any limit gets a default total node budget: each
        // iteration is a real repair search, so 200 iterations x Luby-scaled
        // repair limits could run for minutes on 15-20 customers.
        let node_limit = match (&opts.lns, opts.node_limit, opts.time_limit_ms) {
            (Some(_), None, None) => Some(DEFAULT_LNS_NODE_BUDGET),
            (_, n, _) => n,
        };
        solver.set_config(SolveConfig {
            node_limit,
            time_limit_ms: opts.time_limit_ms,
            ..SolveConfig::default()
        });
        let mut lns_proven = false;
        let res = match &opts.lns {
            None => solver.minimize(obj),
            Some(o) => {
                let lns = vrp_lns(o, &gt, &succ, dist);
                let (res, proven) = lns.solve_with_proof(&mut solver, obj);
                lns_proven = proven;
                res
            }
        };
        if let Some(e) = status_error(&res) {
            return Err(e);
        }
        let sol = res.solution.as_ref().ok_or(E::Unknown)?;
        let mut routes = vec![Vec::new(); k];
        for (v, route) in routes.iter_mut().enumerate() {
            let mut g = v;
            loop {
                let nx = sol[&succ[g]] as usize;
                if nx < k {
                    break;
                }
                route.push(nx - k + 1);
                g = nx;
            }
        }
        let cost = self.check_solution(&routes).map_err(|_| E::Unknown)?;
        let optimal = lns_proven
            || opts.lns.is_none() && within_limits(&res, opts.node_limit, opts.time_limit_ms);
        if let Some(ov) = res.objective_value {
            debug_assert_eq!(i128::from(cost), base + i128::from(ov));
        }
        Ok(VrpSolution {
            routes,
            cost,
            optimal,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Successor domains of large instances with sparse allowed arcs are
    /// Discrete (span > 256, density < 1/64): the branching walks the real
    /// node values and picks the cheapest arc.
    #[test]
    fn vrp_branch_on_a_discrete_successor_domain() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        let s = store.add_int_var(Domain::from_values(&[3, 700, 999]));
        assert_eq!(
            store.get_int_var(s).domain().storage(),
            yanju_core::DomainStorage::Discrete
        );
        let mut cost = vec![100i64; 1000];
        cost[700] = 1;
        let mut h = VrpBranch {
            succ: vec![s],
            cost: vec![cost].into(),
        };
        let d = h
            .next_decision(&store, &TrailingStateManager::new())
            .unwrap();
        assert_eq!((d.var_id, d.value), (s, 700));
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scheduling model builder and property validator.
//! See specs.md § Feature 5 — Scheduling.
//! Unit tests: #[cfg(test)] at bottom.

use crate::error::SolveError;
use crate::model_util::status_error;
use thiserror::Error;
use yanju_core::{domain::Domain, solver::Solver, state::TrailingStateManager, variables::PropId};
use yanju_propagators::constraints::{Cumulative, WeightedSum};

/// A property violation detected by SchedModel::check_properties().
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SchedViolation {
    #[error("task {task} has a negative duration")]
    NegativeDuration { task: usize },

    #[error("task {task} has an infeasible time window (earliest_start > latest_end)")]
    InfeasibleTimeWindow { task: usize },

    #[error("circular precedence detected: {cycle:?}")]
    CircularPrecedence { cycle: Vec<usize> },

    #[error("task {task} references unknown resource {resource}")]
    UnknownResource { task: usize, resource: usize },

    #[error("task {task} has a negative resource usage")]
    NegativeResourceUsage { task: usize },

    #[error("precedence {index} references unknown task {task}")]
    PrecedenceOutOfRange { index: usize, task: usize },

    #[error("resource {resource} has non-positive capacity")]
    NonPositiveResourceCapacity { resource: usize },
}

/// A schedule: start time per task and the resulting makespan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub starts: Vec<i64>,
    pub makespan: i64,
}

/// A single task in the scheduling model.
#[derive(Debug, Clone)]
pub struct Task {
    pub duration: i64,
    pub earliest_start: i64,
    pub latest_end: i64,
    pub resource: Option<usize>,
    pub resource_usage: i64,
}

/// Precedence constraint: `before` must finish before `after` starts.
#[derive(Debug, Clone)]
pub struct Precedence {
    pub before: usize,
    pub after: usize,
}

/// Scheduling (resource-constrained project scheduling) model.
pub struct SchedModel {
    pub tasks: Vec<Task>,
    pub resources: Vec<i64>, // capacity per resource
    pub precedences: Vec<Precedence>,
}

pub struct SchedModelBuilder {
    tasks: Vec<Task>,
    resources: Vec<i64>,
    precedences: Vec<Precedence>,
}

impl Default for SchedModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SchedModelBuilder {
    pub fn new() -> Self {
        SchedModelBuilder {
            tasks: Vec::new(),
            resources: Vec::new(),
            precedences: Vec::new(),
        }
    }

    /// Add a resource with the given capacity.
    pub fn resource(mut self, capacity: i64) -> Self {
        self.resources.push(capacity);
        self
    }

    /// Add a task with the given duration and optional time window.
    pub fn task(mut self, duration: i64, earliest_start: i64, latest_end: i64) -> Self {
        self.tasks.push(Task {
            duration,
            earliest_start,
            latest_end,
            resource: None,
            resource_usage: 0,
        });
        self
    }

    /// Assign a resource and usage amount to the most-recently added task.
    pub fn uses_resource(mut self, resource: usize, usage: i64) -> Self {
        if let Some(t) = self.tasks.last_mut() {
            t.resource = Some(resource);
            t.resource_usage = usage;
        }
        self
    }

    /// Add a precedence: task `before` must finish before task `after` starts.
    pub fn precedes(mut self, before: usize, after: usize) -> Self {
        self.precedences.push(Precedence { before, after });
        self
    }

    pub fn build(self) -> SchedModel {
        SchedModel {
            tasks: self.tasks,
            resources: self.resources,
            precedences: self.precedences,
        }
    }
}

impl SchedModel {
    pub fn builder() -> SchedModelBuilder {
        SchedModelBuilder::new()
    }

    /// Validate all structural properties of the model.
    /// Returns a list of all violations found (not just the first one).
    ///
    /// Checks: NegativeDuration, InfeasibleTimeWindow (also window shorter than
    /// the duration), NegativeResourceUsage, PrecedenceOutOfRange, CircularPrecedence
    /// (deterministic DFS), UnknownResource, NonPositiveResourceCapacity.
    pub fn check_properties(&self) -> Vec<SchedViolation> {
        let mut out = Vec::new();
        for (task, t) in self.tasks.iter().enumerate() {
            if t.duration < 0 {
                out.push(SchedViolation::NegativeDuration { task });
            }
            if i128::from(t.latest_end) - i128::from(t.earliest_start) < i128::from(t.duration) {
                out.push(SchedViolation::InfeasibleTimeWindow { task });
            }
            if t.resource_usage < 0 {
                out.push(SchedViolation::NegativeResourceUsage { task });
            }
            if let Some(resource) = t.resource {
                if resource >= self.resources.len() {
                    out.push(SchedViolation::UnknownResource { task, resource });
                }
            }
        }
        for (index, p) in self.precedences.iter().enumerate() {
            for task in [p.before, p.after] {
                if task >= self.tasks.len() {
                    out.push(SchedViolation::PrecedenceOutOfRange { index, task });
                }
            }
        }
        for (resource, &c) in self.resources.iter().enumerate() {
            if c <= 0 {
                out.push(SchedViolation::NonPositiveResourceCapacity { resource });
            }
        }
        if let Some(cycle) = self.find_cycle() {
            out.push(SchedViolation::CircularPrecedence { cycle });
        }
        out
    }

    /// Deterministic cycle detection (iterative DFS, WHITE/GRAY/BLACK, nodes
    /// and successors visited in ascending order). Returns the first cycle
    /// found, in visit order, rotated to start at its smallest node.
    /// Precedences with out-of-range task indices are ignored.
    fn find_cycle(&self) -> Option<Vec<usize>> {
        let n = self.tasks.len();
        let mut adj = vec![Vec::new(); n];
        for p in &self.precedences {
            if p.before < n && p.after < n {
                adj[p.before].push(p.after);
            }
        }
        adj.iter_mut().for_each(|a| {
            a.sort_unstable();
            a.dedup();
        });
        // 0 = white, 1 = gray, 2 = black
        let mut color = vec![0u8; n];
        for root in 0..n {
            if color[root] != 0 {
                continue;
            }
            // (node, index of next successor to explore)
            let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
            color[root] = 1;
            while let Some(top) = stack.last_mut() {
                let u = top.0;
                if let Some(&v) = adj[u].get(top.1) {
                    top.1 += 1;
                    match color[v] {
                        0 => {
                            color[v] = 1;
                            stack.push((v, 0));
                        }
                        1 => {
                            let pos = stack.iter().position(|&(x, _)| x == v)?;
                            let mut cycle: Vec<usize> =
                                stack[pos..].iter().map(|&(x, _)| x).collect();
                            let min_at = cycle
                                .iter()
                                .enumerate()
                                .min_by_key(|&(_, &x)| x)
                                .map_or(0, |(i, _)| i);
                            cycle.rotate_left(min_at);
                            return Some(cycle);
                        }
                        _ => {}
                    }
                } else {
                    color[u] = 2;
                    stack.pop();
                }
            }
        }
        None
    }

    /// Minimise the makespan. Time is shifted by the smallest `earliest_start`.
    /// Model: one start variable per task within `[earliest_start,
    /// latest_end - duration]`; each precedence is the linear equality
    /// `start_after - start_before - slack = duration_before` with
    /// `slack in [0, lst(after) - ect(before)]` (WeightedSum); one Cumulative
    /// per resource; makespan `m in [max ect, max latest_end]` with
    /// `m = start_i + duration_i + slack_i` for all i (so `m >= end_i`).
    /// Errors: `Invalid`, `Infeasible`, or `TooLarge` when a variable's
    /// domain would exceed yanju-core's `MAX_DOMAIN_WIDTH`.
    pub fn solve(&self) -> Result<Schedule, SolveError<SchedViolation>> {
        type E = SolveError<SchedViolation>;
        let violations = self.check_properties();
        if !violations.is_empty() {
            return Err(SolveError::Invalid(violations));
        }
        let n = self.tasks.len();
        if n == 0 {
            return Ok(Schedule {
                starts: Vec::new(),
                makespan: 0,
            });
        }
        let big = |x: i128| i64::try_from(x).map_err(|_| E::TooLarge);
        let dom = |lo: i128, hi: i128| -> Result<Domain, E> {
            if lo > hi {
                return Err(E::Infeasible);
            }
            Domain::try_from_range(big(lo)?, big(hi)?).ok_or(E::TooLarge)
        };
        let origin = self
            .tasks
            .iter()
            .map(|t| i128::from(t.earliest_start))
            .min()
            .ok_or(E::Infeasible)?;
        // Shifted earliest start / earliest completion / latest start / latest end.
        let es = |i: usize| i128::from(self.tasks[i].earliest_start) - origin;
        let dur = |i: usize| i128::from(self.tasks[i].duration);
        let ect = |i: usize| es(i) + dur(i);
        let le = |i: usize| i128::from(self.tasks[i].latest_end) - origin;
        let lst = |i: usize| le(i) - dur(i);

        let mut solver = Solver::<TrailingStateManager>::new();
        let mut next = 0u32;
        let mut pid = || {
            let id = PropId(next);
            next += 1;
            id
        };
        let mut starts = Vec::with_capacity(n);
        for i in 0..n {
            starts.push(solver.add_int_var(dom(es(i), lst(i))?));
        }
        for p in &self.precedences {
            let slack = solver.add_int_var(dom(
                0.max(es(p.after) - lst(p.before) - dur(p.before)),
                lst(p.after) - es(p.before) - dur(p.before),
            )?);
            solver.add_constraint(WeightedSum::new(
                pid(),
                vec![starts[p.after], starts[p.before], slack],
                vec![1, -1, -1],
                self.tasks[p.before].duration,
            ));
        }
        for (r, &cap) in self.resources.iter().enumerate() {
            let users: Vec<usize> = (0..n)
                .filter(|&i| self.tasks[i].resource == Some(r))
                .collect();
            if users.is_empty() {
                continue;
            }
            solver.add_constraint(Cumulative::new(
                pid(),
                users.iter().map(|&i| starts[i]).collect(),
                users.iter().map(|&i| self.tasks[i].duration).collect(),
                users
                    .iter()
                    .map(|&i| self.tasks[i].resource_usage)
                    .collect(),
                cap,
            ));
        }
        let m_lo = (0..n).map(ect).max().ok_or(E::Infeasible)?;
        let m_hi = (0..n).map(le).max().ok_or(E::Infeasible)?;
        let makespan = solver.add_int_var(dom(m_lo, m_hi)?);
        for (i, t) in self.tasks.iter().enumerate() {
            let slack = solver.add_int_var(dom(0.max(m_lo - (lst(i) + dur(i))), m_hi - ect(i))?);
            solver.add_constraint(WeightedSum::new(
                pid(),
                vec![makespan, starts[i], slack],
                vec![1, -1, -1],
                t.duration,
            ));
        }
        let res = solver.minimize(makespan);
        if let Some(e) = status_error(&res) {
            return Err(e);
        }
        let sol = res.solution.ok_or(E::Unknown)?;
        let unshift = |v: i64| big(i128::from(v) + origin);
        let mut out = Vec::with_capacity(n);
        for v in &starts {
            out.push(unshift(sol[v])?);
        }
        Ok(Schedule {
            starts: out,
            makespan: unshift(sol[&makespan])?,
        })
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_valid_sched() -> SchedModel {
        SchedModel::builder()
            .resource(4) // resource 0, capacity 4
            .task(3, 0, 10) // task 0: duration 3, window [0,10]
            .uses_resource(0, 2)
            .task(5, 0, 15) // task 1: duration 5, window [0,15]
            .uses_resource(0, 1)
            .task(2, 2, 12) // task 2: duration 2, window [2,12]
            .precedes(0, 2) // task 0 → task 2
            .build()
    }

    #[test]
    fn test_sched_valid_model_has_no_violations() {
        let model = simple_valid_sched();
        let violations = model.check_properties();
        assert!(
            violations.is_empty(),
            "unexpected violations: {violations:?}"
        );
    }

    #[test]
    fn test_sched_detects_negative_duration() {
        let model = SchedModel::builder()
            .task(-1, 0, 10) // negative duration
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, SchedViolation::NegativeDuration { .. })),
            "expected NegativeDuration, got: {violations:?}"
        );
    }

    #[test]
    fn test_sched_detects_infeasible_time_window() {
        let model = SchedModel::builder()
            .task(3, 50, 20) // earliest_start > latest_end
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, SchedViolation::InfeasibleTimeWindow { .. })),
            "expected InfeasibleTimeWindow, got: {violations:?}"
        );
    }

    #[test]
    fn test_sched_detects_circular_precedence() {
        // 0 → 1 → 2 → 0 (cycle)
        let model = SchedModel::builder()
            .task(1, 0, 10)
            .task(1, 0, 10)
            .task(1, 0, 10)
            .precedes(0, 1)
            .precedes(1, 2)
            .precedes(2, 0) // closing the cycle
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, SchedViolation::CircularPrecedence { .. })),
            "expected CircularPrecedence, got: {violations:?}"
        );
    }

    #[test]
    fn test_sched_detects_unknown_resource() {
        let model = SchedModel::builder()
            .resource(4) // only resource 0
            .task(2, 0, 10)
            .uses_resource(99, 1) // resource 99 does not exist
            .build();
        let violations = model.check_properties();
        assert!(
            violations
                .iter()
                .any(|v| matches!(v, SchedViolation::UnknownResource { .. })),
            "expected UnknownResource, got: {violations:?}"
        );
    }

    #[test]
    fn test_sched_reports_all_violations() {
        let model = SchedModel::builder()
            .resource(-1) // non-positive capacity
            .task(-5, 50, 10) // negative duration + infeasible window
            .build();
        let violations = model.check_properties();
        // Expect at least: NegativeDuration + InfeasibleTimeWindow + NonPositiveResourceCapacity
        assert!(
            violations.len() >= 3,
            "expected at least 3 violations, got {}",
            violations.len()
        );
    }

    #[test]
    fn test_sched_no_cycle_in_dag() {
        // A valid DAG: 0 → 1 → 3, 2 → 3 (diamond)
        let model = SchedModel::builder()
            .task(1, 0, 10)
            .task(1, 0, 10)
            .task(1, 0, 10)
            .task(1, 0, 10)
            .precedes(0, 1)
            .precedes(0, 2)
            .precedes(1, 3)
            .precedes(2, 3)
            .build();
        let violations = model.check_properties();
        assert!(
            !violations
                .iter()
                .any(|v| matches!(v, SchedViolation::CircularPrecedence { .. })),
            "DAG should not have CircularPrecedence, got: {violations:?}"
        );
    }
}

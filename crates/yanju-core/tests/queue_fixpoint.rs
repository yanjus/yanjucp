// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Regression tests for the default fix-point (`QueueFixPoint`): it must
//! reach the same fix-point as `SimpleFixPoint` whatever happened before
//! the call (interrupted or failed fix-points, extra search levels, manual
//! nodes, writes outside fix-points), and leave no write log behind when
//! it is replaced.
//!
//! Every model has more than `SWEEP_MAX_PROPAGATORS` propagators so the
//! queue (not the small-model sweep) runs.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
use yanju_core::{
    domain::{Domain, PropagResult},
    queue::SWEEP_MAX_PROPAGATORS,
    solver::{SolveStatus, Solver},
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Variable, VariableStore},
    Decision, DecisionKind, PropId, Propagator, SimpleFixPoint, VarId,
};

/// `x <= y`, bounds.
struct Leq {
    id: PropId,
    xy: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for Leq {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let ymax = store.get_int_var(self.xy[1]).max();
        let a = store.get_int_var_mut(self.xy[0]).update_max(ymax, sm);
        if a == PropagResult::Failure {
            return a;
        }
        let xmin = store.get_int_var(self.xy[0]).min();
        let b = store.get_int_var_mut(self.xy[1]).update_min(xmin, sm);
        a.combine(b)
    }
    fn name(&self) -> &'static str {
        "Leq"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.xy
    }
    fn is_idempotent(&self) -> bool {
        true
    }
}

/// `x != y`, once either side is fixed.
struct Neq {
    id: PropId,
    xy: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for Neq {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut out = PropagResult::NoChange;
        for (a, b) in [(0, 1), (1, 0)] {
            let va = store.get_int_var(self.xy[a]);
            if va.is_fixed() {
                let v = va.min();
                match store.get_int_var_mut(self.xy[b]).remove(v, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    r => out = out.combine(r),
                }
            }
        }
        out
    }
    fn name(&self) -> &'static str {
        "Neq"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.xy
    }
}

/// Fixes `x = 7, y = 2` on its first call, then raises the cancel flag.
struct FixAndCancel {
    id: PropId,
    xy: [VarId; 2],
    flag: Arc<AtomicBool>,
    done: bool,
}

impl<S: StateManager> Propagator<S> for FixAndCancel {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.done {
            return PropagResult::NoChange;
        }
        self.done = true;
        let a = store.get_int_var_mut(self.xy[0]).assign(7, sm);
        let b = store.get_int_var_mut(self.xy[1]).assign(2, sm);
        self.flag.store(true, Ordering::Relaxed);
        a.combine(b)
    }
    fn name(&self) -> &'static str {
        "FixAndCancel"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.xy
    }
    fn is_idempotent(&self) -> bool {
        true
    }
}

/// Counts its calls; empty scope, prunes nothing.
struct Counting(PropId, Arc<AtomicUsize>);

impl<S: StateManager> Propagator<S> for Counting {
    fn propagate(&mut self, _sm: &mut S, _store: &mut VariableStore<S>) -> PropagResult {
        self.1.fetch_add(1, Ordering::Relaxed);
        PropagResult::NoChange
    }
    fn name(&self) -> &'static str {
        "Counting"
    }
    fn id(&self) -> PropId {
        self.0
    }
}

/// `SWEEP_MAX_PROPAGATORS` independent `a <= b` filler constraints
/// (ids from `first_id`), so the queue mode runs.
fn filler<S: StateManager>(s: &mut Solver<S>, first_id: u32, b_hi: i64) -> Vec<VarId> {
    let mut out = Vec::new();
    for k in 0..SWEEP_MAX_PROPAGATORS as u32 {
        let a = s.add_int_var(Domain::from_range(0, 1));
        let b = s.add_int_var(Domain::from_range(0, b_hi));
        s.add_constraint(Leq {
            id: PropId(first_id + k),
            xy: [a, b],
        });
        out.push(a);
    }
    out
}

fn solver<S: StateManager + Default>(simple: bool) -> Solver<S> {
    let mut s = Solver::<S>::new();
    if simple {
        s.add_property(SimpleFixPoint::new());
    }
    s
}

// ---- Interrupted fix-point, then a new solve at the same level -----------

fn interrupted_root<S: StateManager + Default>(simple: bool) -> (SolveStatus, SolveStatus) {
    let mut s = solver::<S>(simple);
    let flag = Arc::new(AtomicBool::new(false));
    s.set_cancel_flag(flag.clone());
    let x = s.add_int_var(Domain::from_range(0, 9));
    let y = s.add_int_var(Domain::from_range(0, 9));
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, y],
    });
    s.add_constraint(FixAndCancel {
        id: PropId(1),
        xy: [x, y],
        flag: flag.clone(),
        done: false,
    });
    filler(&mut s, 2, 3);
    let first = s.solve().status;
    flag.store(false, Ordering::Relaxed);
    (first, s.solve().status)
}

#[test]
fn interrupted_root_fix_point_is_fully_revised_next_time() {
    for (name, simple, queue) in [
        (
            "trailing",
            interrupted_root::<TrailingStateManager>(true),
            interrupted_root::<TrailingStateManager>(false),
        ),
        (
            "copying",
            interrupted_root::<CopyingStateManager>(true),
            interrupted_root::<CopyingStateManager>(false),
        ),
    ] {
        assert_eq!(simple.0, SolveStatus::Unknown, "{name}");
        assert_eq!(simple.1, SolveStatus::Unsat, "{name}");
        // x = 7, y = 2 violates x <= y: never Sat.
        assert_eq!(queue, simple, "{name}");
    }
}

/// Manual nodes: an interrupted `propagate` at a node, then `propagate`
/// again at the same node.
fn interrupted_manual<S: StateManager + Default>(simple: bool) -> PropagResult {
    let mut s = solver::<S>(simple);
    let flag = Arc::new(AtomicBool::new(false));
    s.set_cancel_flag(flag.clone());
    let x = s.add_int_var(Domain::from_range(0, 9));
    let y = s.add_int_var(Domain::from_range(0, 9));
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, y],
    });
    s.add_constraint(FixAndCancel {
        id: PropId(1),
        xy: [x, y],
        flag: flag.clone(),
        done: false,
    });
    filler(&mut s, 2, 3);
    s.push_node();
    let r = s.propagate();
    assert_eq!(r, PropagResult::Failure);
    assert!(s.interrupted().is_some());
    flag.store(false, Ordering::Relaxed);
    let r = s.propagate();
    s.pop_node();
    r
}

#[test]
fn interrupted_manual_node_is_fully_revised_next_time() {
    assert_eq!(
        interrupted_manual::<TrailingStateManager>(false),
        PropagResult::Failure
    );
    assert_eq!(
        interrupted_manual::<CopyingStateManager>(false),
        interrupted_manual::<CopyingStateManager>(true)
    );
}

// ---- A fix-point inside an extra level does not cover the root -----------

/// `x <= c` (c = 3) plus filler. Returns (x.max after the root
/// propagation, solutions, nodes).
fn root_after_extra_level<S: StateManager + Default>(simple: bool, how: &str) -> (i64, u64, u64) {
    let mut s = solver::<S>(simple);
    let x = s.add_int_var(Domain::from_range(0, 9));
    let c = s.add_int_var(Domain::from_range(3, 3));
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, c],
    });
    let fill = filler(&mut s, 1, 0);
    match how {
        "solve_with_fixed" => {
            let _ = s.solve_with_fixed(&[(fill[0], 0)]);
        }
        "minimize_with_fixed" => {
            let _ = s.minimize_with_fixed(x, &[(fill[0], 0)], Some(9));
        }
        "manual" => {
            s.push_node();
            assert_ne!(s.propagate(), PropagResult::Failure);
            s.pop_node();
        }
        _ => unreachable!(),
    }
    assert_ne!(s.propagate(), PropagResult::Failure);
    let xmax = s.store().get_int_var(x).max();
    let mut n = 0u64;
    let r = s.solve_all(|_| n += 1);
    (xmax, n, r.stats.nodes)
}

#[test]
fn root_is_propagated_after_a_search_in_an_extra_level() {
    for how in ["solve_with_fixed", "minimize_with_fixed", "manual"] {
        let simple = root_after_extra_level::<TrailingStateManager>(true, how);
        assert_eq!(simple.0, 3, "{how}");
        for (name, queue) in [
            (
                "trailing",
                root_after_extra_level::<TrailingStateManager>(false, how),
            ),
            (
                "copying",
                root_after_extra_level::<CopyingStateManager>(false, how),
            ),
        ] {
            assert_eq!(queue, simple, "{how} {name}");
        }
    }
}

// ---- A constraint posted after the root fix-point, revised in a child ---

/// `x <= y` is posted at depth 0 after a complete root fix-point, then first
/// revised inside a pushed level; after the pop, the root must still reach
/// its fix-point (`x <= 2`).
fn post_after_root<S: StateManager + Default>(simple: bool, how: &str) -> (i64, u64) {
    let mut s = solver::<S>(simple);
    let x = s.add_int_var(Domain::from_range(0, 3));
    let y = s.add_int_var(Domain::from_range(0, 2));
    let fill = filler(&mut s, 1, 1);
    // One more, so the root fix-point already runs the queue (not the sweep).
    let (a, b) = (fill[0], fill[1]);
    s.add_constraint(Leq {
        id: PropId(100),
        xy: [a, b],
    });
    assert_ne!(s.propagate(), PropagResult::Failure);
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, y],
    });
    match how {
        "solve_with_fixed" => {
            let _ = s.solve_with_fixed(&[(fill[0], 0)]);
        }
        "manual" => {
            s.push_node();
            assert_ne!(s.propagate(), PropagResult::Failure);
            s.pop_node();
        }
        _ => unreachable!(),
    }
    assert_ne!(s.propagate(), PropagResult::Failure);
    let xmax = s.store().get_int_var(x).max();
    (xmax, s.solve_all(|_| {}).stats.nodes)
}

#[test]
fn constraint_posted_after_the_root_fix_point_is_revised_at_the_root() {
    for how in ["solve_with_fixed", "manual"] {
        let simple = post_after_root::<TrailingStateManager>(true, how);
        assert_eq!(simple.0, 2, "{how}");
        assert_eq!(
            post_after_root::<TrailingStateManager>(false, how),
            simple,
            "{how} trailing"
        );
        assert_eq!(
            post_after_root::<CopyingStateManager>(false, how),
            simple,
            "{how} copying"
        );
    }
}

// ---- Writes outside fix-points, then push / fail / pop ------------------

fn assign(var_id: VarId, value: i64) -> Decision {
    Decision {
        var_id,
        value,
        kind: DecisionKind::Assign,
    }
}

/// `x <= y` at the root; `x = 7` is applied at the root *without*
/// propagating, then a child consumes that write (`x <= y` raises `y.min`
/// in the child only) and fails for another reason. Returns `y.min` at the
/// child's sibling (7: `x <= y` with `x = 7`).
fn write_then_failed_child<S: StateManager + Default>(simple: bool) -> i64 {
    let mut s = solver::<S>(simple);
    let x = s.add_int_var(Domain::from_range(0, 9));
    let y = s.add_int_var(Domain::from_range(0, 9));
    let z = s.add_int_var(Domain::from_range(0, 9));
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, y],
    });
    s.add_constraint(Neq {
        id: PropId(1),
        xy: [z, z],
    });
    filler(&mut s, 2, 3);
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_ne!(s.apply(&assign(x, 7)), PropagResult::Failure);
    // A child that fails on z != z (z fixed), after x <= y was revised.
    s.push_node();
    assert_ne!(s.apply(&assign(z, 0)), PropagResult::Failure);
    assert_eq!(s.propagate(), PropagResult::Failure);
    s.pop_node();
    // Its sibling.
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let ymin = s.store().get_int_var(y).min();
    s.pop_node();
    ymin
}

#[test]
fn writes_made_before_a_push_survive_a_failed_child() {
    for simple in [true, false] {
        assert_eq!(
            write_then_failed_child::<TrailingStateManager>(simple),
            7,
            "simple = {simple}"
        );
        assert_eq!(
            write_then_failed_child::<CopyingStateManager>(simple),
            7,
            "simple = {simple}"
        );
    }
}

/// Fails on its first call, then never again (a stand-in for whatever
/// makes a node fail; scope `[x]`).
struct FailOnce(PropId, [VarId; 1], bool);

impl<S: StateManager> Propagator<S> for FailOnce {
    fn propagate(&mut self, _sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if !self.2 && store.get_int_var(self.1[0]).is_fixed() {
            self.2 = true;
            return PropagResult::Failure;
        }
        PropagResult::NoChange
    }
    fn name(&self) -> &'static str {
        "FailOnce"
    }
    fn id(&self) -> PropId {
        self.0
    }
    fn scope(&self) -> &[VarId] {
        &self.1
    }
}

/// A node whose fix-point failed midway is not popped: propagating a child
/// pushed on it must revise everything (`y <= w` was queued when the
/// failure dropped the queue). Returns `w.min` in the child.
fn push_over_failed<S: StateManager + Default>(simple: bool) -> i64 {
    let mut s = solver::<S>(simple);
    let x = s.add_int_var(Domain::from_range(0, 9));
    let y = s.add_int_var(Domain::from_range(0, 9));
    let w = s.add_int_var(Domain::from_range(0, 9));
    s.add_constraint(Leq {
        id: PropId(0),
        xy: [x, y],
    });
    s.add_constraint(FailOnce(PropId(1), [x], false));
    s.add_constraint(Leq {
        id: PropId(2),
        xy: [y, w],
    });
    filler(&mut s, 3, 3);
    assert_ne!(s.propagate(), PropagResult::Failure);
    s.push_node();
    assert_ne!(s.apply(&assign(x, 7)), PropagResult::Failure);
    assert_eq!(s.propagate(), PropagResult::Failure);
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let wmin = s.store().get_int_var(w).min();
    s.pop_node();
    s.pop_node();
    wmin
}

#[test]
fn push_over_a_failed_node_is_fully_revised() {
    for simple in [true, false] {
        assert_eq!(push_over_failed::<TrailingStateManager>(simple), 7);
        assert_eq!(push_over_failed::<CopyingStateManager>(simple), 7);
    }
}

// ---- Replacing the algorithm turns the write log off ----------------------

#[test]
fn write_log_is_off_after_switching_away_from_the_queue() {
    let mut s = Solver::<TrailingStateManager>::new();
    let n = 7;
    let xs: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, n as i64 - 1)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            s.add_constraint(Neq {
                id: PropId(id),
                xy: [xs[i], xs[j]],
            });
            id += 1;
        }
    }
    assert!(id as usize > SWEEP_MAX_PROPAGATORS);
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert!(s.store().write_log_enabled(), "the queue turned it on");
    s.add_property(SimpleFixPoint::new());
    assert!(!s.store().write_log_enabled());
    let mut count = 0u64;
    s.solve_all(|_| count += 1);
    assert_eq!(count, 5040);
    let mut log = Vec::new();
    s.store_mut().take_write_log(&mut log);
    assert!(log.is_empty(), "write log leaked {} entries", log.len());
}

// ---- Empty-scope propagators run at every fix-point -----------------------

#[test]
fn empty_scope_propagator_is_revised_at_every_fix_point() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut s = Solver::<TrailingStateManager>::new();
    s.add_constraint(Counting(PropId(0), calls.clone()));
    filler(&mut s, 1, 3);
    for k in 1..=3 {
        assert_ne!(s.propagate(), PropagResult::Failure);
        assert_eq!(calls.load(Ordering::Relaxed), k);
    }
}

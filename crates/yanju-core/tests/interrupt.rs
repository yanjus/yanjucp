// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Long fix-points must honour the time limit and the cancel flag.
//!
//! `x = y + 1 ∧ y = x + 1` over `[0, W-1]` is unsatisfiable, but a
//! value-scanning propagator pair ping-pongs ~W/2 revisions of O(W) each
//! inside ONE fix-point before proving it. A solver that checked its limits
//! only between search nodes would run the root fix-point to the end (and
//! report Unsat) whatever the limit.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveConfig, SolveStats, SolveStatus, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{Variable, VariableStore},
    BranchingHeuristic, Decision, DecisionKind, FailureCause, PropId, Propagator, SearchObserver,
    VarId,
};

type SM = TrailingStateManager;

/// `x = y + c`, arc consistent by scanning every value (O(W) per revision).
/// Active only while `gate` (if any) has `max < gate_below`.
struct Shift {
    id: PropId,
    x: VarId,
    y: VarId,
    c: i64,
    gate: Option<(VarId, i64)>,
    scope: Vec<VarId>,
}

impl Shift {
    fn new(id: u32, x: VarId, y: VarId, c: i64, gate: Option<(VarId, i64)>) -> Self {
        let mut scope = vec![x, y];
        if let Some((g, _)) = gate {
            scope.push(g);
        }
        Shift {
            id: PropId(id),
            x,
            y,
            c,
            gate,
            scope,
        }
    }

    /// Keep the values `v` of `a` such that `b` contains `v - k`.
    fn filter<S: StateManager>(
        a: VarId,
        b: VarId,
        k: i64,
        sm: &mut S,
        store: &mut VariableStore<S>,
    ) -> PropagResult {
        let mut out = PropagResult::NoChange;
        let mut next = store.get_int_var(a).domain().next_value(i64::MIN);
        while let Some(v) = next {
            if !store.get_int_var(b).domain().contains(v - k) {
                match store.get_int_var_mut(a).remove(v, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    r => out = out.combine(r),
                }
            }
            next = store.get_int_var(a).domain().next_value(v + 1);
        }
        out
    }
}

impl<S: StateManager> Propagator<S> for Shift {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if let Some((g, below)) = self.gate {
            if store.get_int_var(g).max() >= below {
                return PropagResult::NoChange;
            }
        }
        let r1 = Self::filter(self.x, self.y, self.c, sm, store);
        if r1 == PropagResult::Failure {
            return r1;
        }
        let r2 = Self::filter(self.y, self.x, -self.c, sm, store);
        r1.combine(r2)
    }
    fn name(&self) -> &'static str {
        "Shift"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
}

fn ping_pong(w: i64) -> Solver<SM> {
    let mut s = Solver::<SM>::new();
    let x = s.add_int_var(Domain::from_range(0, w - 1));
    let y = s.add_int_var(Domain::from_range(0, w - 1));
    s.add_constraint(Shift::new(0, x, y, 1, None));
    s.add_constraint(Shift::new(1, y, x, 1, None));
    s
}

fn with_time_limit(s: &mut Solver<SM>, ms: u64) {
    s.set_config(SolveConfig {
        time_limit_ms: Some(ms),
        ..SolveConfig::default()
    });
}

/// Counts observer hooks.
#[derive(Default, Clone)]
struct Hooks {
    prop_start: Arc<AtomicU64>,
    prop_end: Arc<AtomicU64>,
    failures: Arc<AtomicU64>,
    ends: Arc<AtomicU64>,
}

impl<S: StateManager> SearchObserver<S> for Hooks {
    fn on_propagation_start(&mut self, _: u32) {
        self.prop_start.fetch_add(1, Ordering::Relaxed);
    }
    fn on_propagation_end(&mut self, _: u32, _: PropagResult) {
        self.prop_end.fetch_add(1, Ordering::Relaxed);
    }
    fn on_failure(&mut self, _: u32, _: FailureCause) {
        self.failures.fetch_add(1, Ordering::Relaxed);
    }
    fn on_search_end(&mut self, _: u32, _: &SolveStatus, _: &SolveStats) {
        self.ends.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn test_small_ping_pong_is_unsat_without_limits() {
    // The model really is unsatisfiable: the interrupt only changes the status.
    let mut s = ping_pong(64);
    assert_eq!(s.solve().status, SolveStatus::Unsat);
    with_time_limit(&mut s, 60_000);
    assert_eq!(s.solve().status, SolveStatus::Unsat);
}

#[test]
fn test_time_limit_interrupts_root_fix_point() {
    let mut s = ping_pong(1 << 16);
    let hooks = Hooks::default();
    s.set_observer(Box::new(hooks.clone()));
    with_time_limit(&mut s, 100);
    let t = Instant::now();
    let r = s.solve();
    let elapsed = t.elapsed();
    assert_eq!(r.status, SolveStatus::Timeout, "elapsed {elapsed:?}");
    assert!(elapsed < Duration::from_secs(1), "elapsed {elapsed:?}");
    assert!(r.solution.is_none());
    assert_eq!(r.stats.nodes, 1);
    // An interruption is not a failure: no on_failure, no on_propagation_end.
    assert_eq!(hooks.prop_start.load(Ordering::Relaxed), 1);
    assert_eq!(hooks.prop_end.load(Ordering::Relaxed), 0);
    assert_eq!(hooks.failures.load(Ordering::Relaxed), 0);
    assert_eq!(hooks.ends.load(Ordering::Relaxed), 1);
    assert_eq!(s.state_manager().level(), 0);
    // Same through the LNS entry points (fresh level, popped on return).
    let r = s.solve_with_fixed(&[]);
    assert_eq!(r.status, SolveStatus::Timeout);
    assert_eq!(s.state_manager().level(), 0);
}

#[test]
fn test_cancel_flag_interrupts_root_fix_point() {
    let mut s = ping_pong(1 << 16);
    let flag = Arc::new(AtomicBool::new(false));
    s.set_cancel_flag(Arc::clone(&flag));
    let setter = {
        let flag = Arc::clone(&flag);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            flag.store(true, Ordering::Relaxed);
        })
    };
    let t = Instant::now();
    let r = s.solve();
    let elapsed = t.elapsed();
    setter.join().unwrap();
    assert_eq!(r.status, SolveStatus::Unknown, "elapsed {elapsed:?}");
    assert!(elapsed < Duration::from_secs(1), "elapsed {elapsed:?}");
    assert_eq!(s.state_manager().level(), 0);
}

/// First unfixed variable, largest value first.
struct MaxFirst;

impl<S: StateManager> BranchingHeuristic<S> for MaxFirst {
    fn next_decision(&mut self, vars: &VariableStore<S>, _: &S) -> Option<Decision> {
        vars.int_vars().find(|v| !v.is_fixed()).map(|v| Decision {
            var_id: v.id(),
            value: v.max(),
            kind: DecisionKind::Assign,
        })
    }
}

#[test]
fn test_interrupted_minimize_keeps_best_solution() {
    // o ∈ {3, 7}; the ping-pong pair only wakes up once o < 7. MaxFirst finds
    // o = 7 (x, y free) first; the cut o < 7 then makes the o = 3 branch run
    // the long fix-point, which the time limit interrupts.
    let w = 1i64 << 16;
    let mut s = Solver::<SM>::new();
    let o = s.add_int_var(Domain::from_values(&[3, 7]));
    let x = s.add_int_var(Domain::from_range(0, w - 1));
    let y = s.add_int_var(Domain::from_range(0, w - 1));
    s.add_constraint(Shift::new(0, x, y, 1, Some((o, 7))));
    s.add_constraint(Shift::new(1, y, x, 1, Some((o, 7))));
    s.set_branching(MaxFirst);
    with_time_limit(&mut s, 200);
    let t = Instant::now();
    let r = s.minimize(o);
    let elapsed = t.elapsed();
    assert_eq!(r.status, SolveStatus::Sat, "elapsed {elapsed:?}");
    assert_eq!(r.objective_value, Some(7));
    assert_eq!(r.solution.as_ref().map(|a| a[&o]), Some(7));
    assert!(elapsed < Duration::from_secs(2), "elapsed {elapsed:?}");
    assert_eq!(s.state_manager().level(), 0);

    // minimize_with_fixed: the same, from an LNS entry point.
    let r = s.minimize_with_fixed(o, &[], None);
    assert_eq!(r.status, SolveStatus::Sat);
    assert_eq!(r.objective_value, Some(7));
    // With an improving bound only the long branch remains: Timeout.
    let r = s.minimize_with_fixed(o, &[], Some(7));
    assert_eq!(r.status, SolveStatus::Timeout);
    assert!(r.solution.is_none());
    assert_eq!(s.state_manager().level(), 0);
}

/// Exact node limit still holds next to the interrupt.
#[test]
fn test_node_limit_unchanged_by_interrupt_wiring() {
    let mut s = Solver::<SM>::new();
    for _ in 0..4 {
        s.add_int_var(Domain::from_range(0, 3));
    }
    s.set_config(SolveConfig {
        node_limit: Some(5),
        time_limit_ms: Some(60_000),
        ..SolveConfig::default()
    });
    let mut n = 0;
    let r = s.solve_all(|_| n += 1);
    assert_eq!(r.stats.nodes, 5);
    assert_eq!(r.status, SolveStatus::Sat);
}

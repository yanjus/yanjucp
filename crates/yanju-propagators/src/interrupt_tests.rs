// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Every AC-x polls the solver's interrupt (time limit / cancel flag)
//! inside its fix-point, and a `Changed` revision of a propagator whose
//! scope holds a non-integer id wakes everyone.

use crate::test_util::{enumerate_with, Model, SM};
use crate::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveConfig, SolveStatus, Solver},
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    ConsistencyAlgorithm, Interrupt, InterruptReason, Propagator,
};

/// `x = y + c`, arc consistent by scanning every value (O(W) per revision).
struct Shift {
    id: PropId,
    vars: [VarId; 2],
    c: i64,
}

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

impl<S: StateManager> Propagator<S> for Shift {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [x, y] = self.vars;
        let r1 = filter(x, y, self.c, sm, store);
        if r1 == PropagResult::Failure {
            return r1;
        }
        r1.combine(filter(y, x, -self.c, sm, store))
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
    fn is_stateless(&self) -> bool {
        true
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
}

/// Width of the long ping-pong: without the interrupt its root fix-point
/// runs for tens of seconds in debug builds (2^14 revisions of O(2^15) each); 2^15
/// rather than 2^16 keeps one poll period (64 revisions) well under the
/// 1 s bound in an unoptimised build running the whole workspace in parallel.
const WIDE: i64 = 1 << 15;

type Mk = fn() -> Box<dyn ConsistencyAlgorithm<SM>>;

fn algos() -> [(&'static str, Mk); 4] {
    [
        ("AC-3", || Box::new(PropFifo::<SM>::new())),
        ("AC-2001", || Box::new(VarFifoStamped::<SM>::new())),
        ("AC-4", || Box::new(PropCounterLifo::<SM>::new())),
        ("AC-6", || Box::new(PropCyclicSweep::<SM>::new())),
    ]
}

/// Forwards to a boxed algorithm (so `add_property` can take it).
struct Dyn(Box<dyn ConsistencyAlgorithm<SM>>);

impl ConsistencyAlgorithm<SM> for Dyn {
    fn add_propagator(&mut self, p: Box<dyn Propagator<SM>>) {
        self.0.add_propagator(p)
    }
    fn fix_point(&mut self, sm: &mut SM, store: &mut VariableStore<SM>) -> PropagResult {
        self.0.fix_point(sm, store)
    }
    fn last_failure(&self) -> Option<PropId> {
        self.0.last_failure()
    }
    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.0.set_interrupt(interrupt)
    }
    fn interrupted(&self) -> Option<InterruptReason> {
        self.0.interrupted()
    }
}

fn ping_pong(mk: Mk, w: i64) -> Solver<SM> {
    let mut s = Solver::<SM>::new();
    s.add_property(Dyn(mk()));
    let x = s.add_int_var(Domain::from_range(0, w - 1));
    let y = s.add_int_var(Domain::from_range(0, w - 1));
    s.add_constraint(Shift {
        id: PropId(0),
        vars: [x, y],
        c: 1,
    });
    s.add_constraint(Shift {
        id: PropId(1),
        vars: [y, x],
        c: 1,
    });
    s
}

#[test]
fn test_ac_x_ping_pong_small_is_unsat() {
    for (name, mk) in algos() {
        assert_eq!(
            ping_pong(mk, 64).solve().status,
            SolveStatus::Unsat,
            "{name}"
        );
    }
}

#[test]
fn test_ac_x_time_limit_interrupts_root_fix_point() {
    for (name, mk) in algos() {
        let mut s = ping_pong(mk, WIDE);
        s.set_config(SolveConfig {
            time_limit_ms: Some(100),
            ..SolveConfig::default()
        });
        let t = Instant::now();
        let r = s.solve();
        let elapsed = t.elapsed();
        assert_eq!(r.status, SolveStatus::Timeout, "{name}: {elapsed:?}");
        assert!(elapsed < Duration::from_secs(1), "{name}: {elapsed:?}");
        assert_eq!(s.state_manager().level(), 0, "{name}");
    }
}

#[test]
fn test_ac_x_cancel_flag_interrupts_root_fix_point() {
    for (name, mk) in algos() {
        let mut s = ping_pong(mk, WIDE);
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
        assert_eq!(r.status, SolveStatus::Unknown, "{name}: {elapsed:?}");
        assert!(elapsed < Duration::from_secs(1), "{name}: {elapsed:?}");
    }
}

/// Direct API: an interrupted fix-point reports `Failure` + `interrupted()`,
/// no `last_failure`; resuming afterwards (no interrupt) reaches the same
/// result as an uninterrupted run.
#[test]
fn test_ac_x_resume_after_interrupt_is_sound() {
    let past = Instant::now();
    for (name, mk) in algos() {
        let mut algo = mk();
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 1023));
        let y = store.add_int_var(Domain::from_range(0, 1023));
        // Satisfiable variant: x = y + 1 and y = x - 1 (same constraint twice).
        algo.add_propagator(Box::new(Shift {
            id: PropId(0),
            vars: [x, y],
            c: 1,
        }));
        algo.add_propagator(Box::new(Shift {
            id: PropId(1),
            vars: [y, x],
            c: -1,
        }));
        // Plus the unsat ping-pong on two other variables.
        let u = store.add_int_var(Domain::from_range(0, 1023));
        let v = store.add_int_var(Domain::from_range(0, 1023));
        algo.add_propagator(Box::new(Shift {
            id: PropId(2),
            vars: [u, v],
            c: 1,
        }));
        algo.add_propagator(Box::new(Shift {
            id: PropId(3),
            vars: [v, u],
            c: 1,
        }));
        algo.set_interrupt(Interrupt::new(None, Some(past)));
        assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(
            algo.interrupted(),
            Some(InterruptReason::Deadline),
            "{name}"
        );
        assert_eq!(algo.last_failure(), None, "{name}");
        // The ping-pong is far from done.
        assert!(store.get_int_var(u).size() > 100, "{name}");
        algo.set_interrupt(Interrupt::none());
        assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(algo.interrupted(), None, "{name}");
        assert!(algo.last_failure().is_some(), "{name}");
    }
}

#[test]
fn test_ac_x_results_unchanged_with_armed_interrupt() {
    for seed in 0..120u64 {
        let m = Model::random(seed);
        for algo in [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)] {
            assert_eq!(
                enumerate_with(&m, algo, true),
                enumerate_with(&m, algo, false),
                "seed {seed}, algo {algo:?}"
            );
        }
    }
}

// ---- Mixed scopes (sequence and integer variables) -------------------------

/// Scope `[seq, x]`: removes position 0 from the sequence variable `seq`
/// and, in the same revision, the maximum of `x`.
struct SeqAndInt {
    vars: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for SeqAndInt {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [q, x] = self.vars;
        if !store.get_seq_var(q).possible().contains(0) {
            return PropagResult::NoChange;
        }
        let _ = store.get_seq_var_mut(q).remove_possible(0, sm);
        let xv = store.get_int_var_mut(x);
        let m = xv.max();
        xv.remove(m, sm)
    }
    fn name(&self) -> &'static str {
        "SeqAndInt"
    }
    fn id(&self) -> PropId {
        PropId(1)
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
}

/// Scope `[seq, y]`: once position 0 left `seq`, fixes `y` to 0.
struct SeqToY {
    vars: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for SeqToY {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [q, y] = self.vars;
        if store.get_seq_var(q).possible().contains(0) {
            return PropagResult::NoChange;
        }
        store.get_int_var_mut(y).assign(0, sm)
    }
    fn name(&self) -> &'static str {
        "SeqToY"
    }
    fn id(&self) -> PropId {
        PropId(0)
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
}

#[test]
fn test_ac_x_mixed_scope_change_wakes_sequence_watchers() {
    for (name, mk) in algos() {
        let mut algo = mk();
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 5));
        let y = store.add_int_var(Domain::from_range(0, 5));
        // Sequence ids 0, 1, 2: id 2 is not an integer variable.
        store.add_seq_var(4);
        store.add_seq_var(4);
        let q = store.add_seq_var(4);
        assert_eq!(q, VarId(2));
        // SeqToY is revised first (no-op), then SeqAndInt changes both the
        // sequence and x: SeqToY must be woken through the sequence.
        algo.add_propagator(Box::new(SeqToY { vars: [q, y] }));
        algo.add_propagator(Box::new(SeqAndInt { vars: [q, x] }));
        assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(store.get_int_var(x).max(), 4, "{name}");
        assert!(store.get_int_var(y).is_fixed(), "{name}: y not woken");
        assert_eq!(store.get_int_var(y).min(), 0, "{name}");
    }
}

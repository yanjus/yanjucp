// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `ArcNetwork`, the arc-oriented engine (specs.md Feature 2, issue #48).
//!
//! Covers the "Arc-oriented engine" bullets of the Feature 2 Tests list and
//! the engine contract of `ConsistencyAlgorithm`: same fix-point as `PropFifo`
//! on random mixed models (binary arcs plus opaque propagators), exact arc
//! traces and `ArcCounters` on hand examples, n-queens(8) = 92 for every
//! `AcAlgo`, the interrupt / `last_failure` / `take_propagators` contract, and
//! `inspired_by() == "AC-3"`.
//!
//! This file was written before the implementation: it is expected not to
//! compile until `ArcNetwork`, `ArcCounters` and `ArcRevise` exist.
//!
//! ## Assumed API (not implemented yet; the tester chose these)
//!
//! - `yanju_core::ArcRevise<S>` (re-exported at the crate root). Its method
//!   `arc_vars(&self) -> [VarId; 2]` and
//!   `revise(&mut self, side: usize, sm: &mut S, store: &mut VariableStore<S>)
//!   -> PropagResult`. Spec: "`BinaryAc` implements `arcs()`; every other
//!   propagator returns `None`". The spec does not say where the trait lives;
//!   the hook `Propagator::arcs(&mut self) -> Option<&mut dyn ArcRevise<S>>`
//!   is in yanju-core, so the trait is assumed there too.
//! - `yanju_propagators::{ArcNetwork, ArcCounters}` (crate root re-exports).
//! - `ArcNetwork::<S>::new()`, a `ConsistencyAlgorithm<S>` (so `add_propagator`,
//!   `fix_point`, `last_failure`, `take_propagators`, `set_interrupt`,
//!   `interrupted` work as for the other engines); builder methods
//!   `with_counters(self, ArcCounters) -> Self` and `with_trace(self, bool) -> Self`;
//!   inherent `last_trace(&self) -> &[(PropId, usize, usize)]` (propagator, side,
//!   number of removed values), and inherent `inspired_by(&self) -> &'static str`.
//! - `ArcCounters::new()` (`Clone`, the clones share their atomics), with
//!   `revisions()`, `enqueues()`, `dequeues()` (all `u64`) and `reset(&self)`.
//!   `enqueues()` counts every push into the queue, the initial queue included.
//! - The initial queue holds every arc in posting order, side 0 before side 1,
//!   and it is rebuilt at every `fix_point` (spec: "Initially every arc").
//! - `Solver::add_property`, `add_int_var`, `add_constraint`, `solve_all`,
//!   `set_cancel_flag` as in the other tests.
//! - `Interrupt::new(Option<Arc<AtomicBool>>, Option<Instant>)`, `Interrupt::none()`,
//!   `InterruptReason::{Cancelled, Deadline}`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use yanju_core::domain::{Domain, PropagResult};
use yanju_core::solver::Solver;
use yanju_core::state::{CopyingStateManager, StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VarId, VariableStore};
use yanju_core::{ConsistencyAlgorithm, Interrupt, InterruptReason, Propagator};
use yanju_propagators::binary::{AcAlgo, BinaryAc, Extension, Intension, PredOp, Predicate};
use yanju_propagators::{AllDifferent, ArcCounters, ArcNetwork, NotEqual, PropFifo, Sum};

type Trail = TrailingStateManager;
type Cp = CopyingStateManager;

const ALGOS: [AcAlgo; 4] = [AcAlgo::Ac3, AcAlgo::Ac4, AcAlgo::Ac6, AcAlgo::Ac2001];

// ---------------------------------------------------------------------------
// Deterministic randomness and random binary relations (as in binary_ac.rs)
// ---------------------------------------------------------------------------

/// xorshift64, seeded: the same seed gives the same networks on every run.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.next() % 100 < pct
    }
}

/// Meaning of the predicate op codes (specs.md Feature 4 table).
fn pred_holds(op: u8, k: i64, a: i64, b: i64) -> bool {
    match op {
        0 => a == b + k,
        1 => a != b + k,
        2 => a < b + k,
        3 => a <= b + k,
        4 => (a - b).abs() == k,
        5 => (a - b).abs() != k,
        _ => panic!("op code {op} out of range"),
    }
}

fn pred_op(code: u8) -> PredOp {
    match code {
        0 => PredOp::Eq,
        1 => PredOp::Ne,
        2 => PredOp::Lt,
        3 => PredOp::Le,
        4 => PredOp::AbsEq,
        5 => PredOp::AbsNe,
        _ => panic!("op code {code} out of range"),
    }
}

/// A binary relation kept as data, so the brute force and the solver see the
/// same meaning.
#[derive(Clone, Debug)]
enum Rel {
    Allowed(Vec<(i64, i64)>),
    Forbidden(Vec<(i64, i64)>),
    Pred(u8, i64),
    Closure(u8, i64),
}

fn random_dom(rng: &mut Rng) -> Vec<i64> {
    let lo = rng.range(-2, 2);
    let width = rng.below(5) as i64;
    let mut v: Vec<i64> = (lo..=lo + width).filter(|_| rng.chance(75)).collect();
    if v.is_empty() {
        v.push(lo);
    }
    v
}

fn random_rel(rng: &mut Rng, dx: &[i64], dy: &[i64]) -> Rel {
    let mut pairs = Vec::new();
    for &a in dx {
        for &b in dy {
            if rng.chance(50) {
                pairs.push((a, b));
            }
        }
    }
    match rng.below(4) {
        0 => Rel::Allowed(pairs),
        1 => Rel::Forbidden(pairs),
        2 => Rel::Pred(rng.below(6) as u8, rng.range(0, 2)),
        _ => Rel::Closure(rng.below(6) as u8, rng.range(0, 2)),
    }
}

// ---------------------------------------------------------------------------
// Random mixed models: binary arcs plus opaque propagators
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Net {
    doms: Vec<Vec<i64>>,
    /// `(x, y, relation)` over variable indices, `x != y`.
    bin: Vec<(usize, usize, Rel)>,
    /// `x != y + c`, as `NotEqual`.
    ne: Vec<(usize, usize, i64)>,
    /// `Sum(vars, total)`.
    sums: Vec<(Vec<usize>, i64)>,
    /// `AllDifferent(vars)`.
    alldiff: Vec<Vec<usize>>,
}

fn random_net(rng: &mut Rng) -> Net {
    let n = 3 + rng.below(4);
    let doms: Vec<Vec<i64>> = (0..n).map(|_| random_dom(rng)).collect();
    let mut bin = Vec::new();
    for _ in 0..1 + rng.below(5) {
        let x = rng.below(n);
        let y = (x + 1 + rng.below(n - 1)) % n;
        let rel = random_rel(rng, &doms[x], &doms[y]);
        bin.push((x, y, rel));
    }
    let mut ne = Vec::new();
    for _ in 0..rng.below(3) {
        let x = rng.below(n);
        let y = (x + 1 + rng.below(n - 1)) % n;
        ne.push((x, y, rng.range(-1, 1)));
    }
    let mut sums = Vec::new();
    if rng.chance(40) {
        let k = 2 + rng.below(2);
        let vars: Vec<usize> = (0..k).map(|i| (i * 2 + rng.below(2)) % n).collect();
        let mut vars = vars;
        vars.sort_unstable();
        vars.dedup();
        if vars.len() >= 2 {
            sums.push((vars, rng.range(0, 6)));
        }
    }
    let mut alldiff = Vec::new();
    if rng.chance(30) {
        let mut all: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            all.swap(i, rng.below(i + 1));
        }
        all.truncate(2 + rng.below(n - 1));
        alldiff.push(all);
    }
    Net {
        doms,
        bin,
        ne,
        sums,
        alldiff,
    }
}

fn make_vars<S: StateManager>(store: &mut VariableStore<S>, net: &Net) -> Vec<VarId> {
    net.doms
        .iter()
        .map(|d| store.add_int_var(Domain::from_values(d)))
        .collect()
}

/// `BinaryAc` for one relation, boxed so the constraints can share a list.
fn bin_box<S: StateManager + Default + 'static>(
    id: PropId,
    x: VarId,
    y: VarId,
    rel: &Rel,
    algo: AcAlgo,
    sm: &mut S,
) -> Box<dyn Propagator<S>> {
    match rel {
        Rel::Allowed(p) => Box::new(BinaryAc::new(id, Extension::allowed(x, y, p), algo, sm)),
        Rel::Forbidden(p) => Box::new(BinaryAc::new(id, Extension::forbidden(x, y, p), algo, sm)),
        Rel::Pred(op, k) => Box::new(BinaryAc::new(
            id,
            Predicate::new(x, y, pred_op(*op), *k),
            algo,
            sm,
        )),
        Rel::Closure(op, k) => {
            let (op, k) = (*op, *k);
            Box::new(BinaryAc::new(
                id,
                Intension::new(x, y, move |a, b| pred_holds(op, k, a, b)),
                algo,
                sm,
            ))
        }
    }
}

/// Every propagator of a random mixed net, in a fixed order.
fn mixed_props<S: StateManager + Default + 'static>(
    net: &Net,
    vars: &[VarId],
    bin_algo: AcAlgo,
    sm: &mut S,
) -> Vec<Box<dyn Propagator<S>>> {
    let mut out: Vec<Box<dyn Propagator<S>>> = Vec::new();
    let mut id = 0u32;
    for (x, y, rel) in &net.bin {
        out.push(bin_box(PropId(id), vars[*x], vars[*y], rel, bin_algo, sm));
        id += 1;
    }
    for &(x, y, c) in &net.ne {
        out.push(Box::new(NotEqual::new(PropId(id), vars[x], vars[y], c)));
        id += 1;
    }
    for (vs, total) in &net.sums {
        let v: Vec<VarId> = vs.iter().map(|&i| vars[i]).collect();
        out.push(Box::new(Sum::new(PropId(id), v, *total)));
        id += 1;
    }
    for vs in &net.alldiff {
        let v: Vec<VarId> = vs.iter().map(|&i| vars[i]).collect();
        out.push(Box::new(AllDifferent::new(PropId(id), v)));
        id += 1;
    }
    out
}

fn doms_of<S: StateManager>(store: &VariableStore<S>, vars: &[VarId]) -> Vec<Vec<i64>> {
    vars.iter()
        .map(|&v| store.get_int_var(v).domain().iter().collect())
        .collect()
}

/// `(result, domains)`. After a failure the domains are not comparable (each
/// engine stops where it finds the wipe-out), so they are not recorded.
type Snap = (PropagResult, Vec<Vec<i64>>);

fn snap<S: StateManager>(r: PropagResult, store: &VariableStore<S>, vars: &[VarId]) -> Snap {
    if r == PropagResult::Failure {
        (r, Vec::new())
    } else {
        (r, doms_of(store, vars))
    }
}

/// A search-like walk: the root fix-point, then a seeded sequence of
/// push / assign / fix-point / pop steps. Every snapshot is returned, and a pop
/// must restore exactly the domains (and then propagate to no change) of the
/// fix-point it returns to.
fn walk<S, A>(mut algo: A, net: &Net, bin_algo: AcAlgo, seed: u64) -> Vec<Snap>
where
    S: StateManager + Default + 'static,
    A: ConsistencyAlgorithm<S>,
{
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let vars = make_vars(&mut store, net);
    for p in mixed_props::<S>(net, &vars, bin_algo, &mut sm) {
        algo.add_propagator(p);
    }
    let mut out = Vec::new();
    let r = algo.fix_point(&mut sm, &mut store);
    out.push(snap(r, &store, &vars));
    let mut rng = Rng::new(seed);
    let mut stack: Vec<Snap> = Vec::new();
    // An infeasible root is never branched on: a pop back to it would fail.
    let mut failed = r == PropagResult::Failure;
    for _ in 0..12 {
        let cur = doms_of(&store, &vars);
        let open: Vec<usize> = (0..vars.len()).filter(|&i| cur[i].len() > 1).collect();
        if !failed && stack.len() < 3 && !open.is_empty() && rng.chance(60) {
            let i = open[rng.below(open.len())];
            let v = cur[i][rng.below(cur[i].len())];
            stack.push(out.last().unwrap().clone());
            sm.push();
            let _ = store.get_int_var_mut(vars[i]).assign(v, &mut sm);
            let r = algo.fix_point(&mut sm, &mut store);
            failed = r == PropagResult::Failure;
            out.push(snap(r, &store, &vars));
        } else if let Some(before) = stack.pop() {
            sm.pop();
            let r = algo.fix_point(&mut sm, &mut store);
            assert_ne!(
                r,
                PropagResult::Failure,
                "{bin_algo:?}: fix-point after pop fails"
            );
            let s = snap(r, &store, &vars);
            assert_eq!(
                s.1, before.1,
                "{bin_algo:?}: pop did not restore the domains"
            );
            failed = false;
            out.push(s);
        }
    }
    while let Some(before) = stack.pop() {
        sm.pop();
        let r = algo.fix_point(&mut sm, &mut store);
        assert_ne!(
            r,
            PropagResult::Failure,
            "{bin_algo:?}: fix-point after pop fails"
        );
        let s = snap(r, &store, &vars);
        assert_eq!(
            s.1, before.1,
            "{bin_algo:?}: pop did not restore the domains"
        );
        out.push(s);
    }
    out
}

// ---------------------------------------------------------------------------
// Fix-point equal to PropFifo on random mixed models
// ---------------------------------------------------------------------------

fn check_same_as_prop_fifo<S: StateManager + Default + 'static>(seeds: u64) {
    for seed in 0..seeds {
        let mut rng = Rng::new(seed ^ 0xA5A5);
        let net = random_net(&mut rng);
        for algo in ALGOS {
            let want = walk::<S, _>(PropFifo::<S>::new(), &net, algo, seed);
            let got = walk::<S, _>(ArcNetwork::<S>::new(), &net, algo, seed);
            assert_eq!(got, want, "seed {seed}, {algo:?}: ArcNetwork != PropFifo");
        }
    }
}

#[test]
fn test_arc_network_fixpoint_equals_prop_fifo_random_mixed_trailing() {
    check_same_as_prop_fifo::<Trail>(150);
}

#[test]
fn test_arc_network_fixpoint_equals_prop_fifo_random_mixed_copying() {
    check_same_as_prop_fifo::<Cp>(150);
}

// ---------------------------------------------------------------------------
// Hand examples: exact arc traces and counters
// ---------------------------------------------------------------------------

/// Plain tuples of a trace, so the comparisons do not need `PropId` in a `Vec`.
fn trace_of(t: &[(PropId, usize, usize)]) -> Vec<(u32, usize, usize)> {
    t.iter().map(|&(p, s, r)| (p.0, s, r)).collect()
}

/// `x < y` over `{1, 2, 3}`, one constraint `c0` (PropId 0).
///
/// Initial queue: `(c0,0)`, `(c0,1)`. Revise `(c0,0)` (x): x=3 has no y > 3,
/// removed (1). Other arcs on x: none, and `(c0,1)` is excluded (same
/// constraint). Revise `(c0,1)` (y): y=1 has no x < 1, removed (1). Other arcs
/// on y: none. Queue empty. Fix-point x = {1, 2}, y = {2, 3}.
///
/// Trace `[(c0,0,1), (c0,1,1)]`; revisions 2, enqueues 2 (the initial queue),
/// dequeues 2.
#[test]
fn test_hand_single_lt_trace_and_counters() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let counters = ArcCounters::new();
    let mut algo = ArcNetwork::<Trail>::new()
        .with_counters(counters.clone())
        .with_trace(true);
    let c0 = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    algo.add_propagator(Box::new(c0));
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Changed);
    assert_eq!(doms_of(&store, &[x, y]), vec![vec![1, 2], vec![2, 3]]);
    assert_eq!(
        trace_of(algo.last_trace()),
        vec![(0, 0, 1), (0, 1, 1)],
        "trace"
    );
    assert_eq!(counters.revisions(), 2, "revisions");
    assert_eq!(counters.enqueues(), 2, "enqueues");
    assert_eq!(counters.dequeues(), 2, "dequeues");
}

/// The `x < y < z` chain over `{1, 2, 3}`: `c0` = `x < y` (PropId 0), `c1` =
/// `y < z` (PropId 1). Arcs in the initial queue: `(c0,0)`, `(c0,1)`, `(c1,0)`,
/// `(c1,1)`.
///
/// 1. `(c0,0)` revises x: x=3 unsupported, removed (1). Arcs on x other than
///    c0: none. Queue: `(c0,1) (c1,0) (c1,1)`.
/// 2. `(c0,1)` revises y against x={1,2}: y=1 unsupported, removed (1). Arcs
///    revising z supported by y: `(c1,1)`, already queued (no enqueue). Queue:
///    `(c1,0) (c1,1)`.
/// 3. `(c1,0)` revises y against z={1,2,3}: y=3 unsupported, removed (1). The
///    arc revising x supported by y is `(c0,0)` (c0 is not c1, so it is
///    enqueued). Queue: `(c1,1) (c0,0)`.
/// 4. `(c1,1)` revises z against y={2}: z=1 and z=2 unsupported, removed (2).
///    Arcs on z other than c1: none. Queue: `(c0,0)`.
/// 5. `(c0,0)` revises x against y={2}: x=2 unsupported (needs y > 2), removed
///    (1). Arcs on x other than c0: none. Queue empty.
///
/// Fix-point x = {1}, y = {2}, z = {3}. Trace
/// `[(c0,0,1), (c0,1,1), (c1,0,1), (c1,1,2), (c0,0,1)]`.
/// Enqueues: 4 initial + 1 (step 3) = 5. Revisions = dequeues = 5.
#[test]
fn test_hand_chain_x_lt_y_lt_z_trace_and_counters() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let z = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let counters = ArcCounters::new();
    let mut algo = ArcNetwork::<Trail>::new()
        .with_counters(counters.clone())
        .with_trace(true);
    let c0 = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    let c1 = BinaryAc::new(
        PropId(1),
        Predicate::new(y, z, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    algo.add_propagator(Box::new(c0));
    algo.add_propagator(Box::new(c1));
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Changed);
    assert_eq!(doms_of(&store, &[x, y, z]), vec![vec![1], vec![2], vec![3]]);
    assert_eq!(
        trace_of(algo.last_trace()),
        vec![(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 2), (0, 0, 1)],
        "trace"
    );
    assert_eq!(counters.revisions(), 5, "revisions");
    assert_eq!(counters.enqueues(), 5, "enqueues");
    assert_eq!(counters.dequeues(), 5, "dequeues");
}

/// The trace is off by default (no entries), and it is cleared at each
/// fix-point. Every fix-point starts from every arc (spec: "Initially every
/// arc"), so a second fix-point with no domain change revises the 2 arcs of
/// the single constraint with no removal.
#[test]
fn test_trace_off_by_default_and_cleared_per_fixpoint() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut off = ArcNetwork::<Trail>::new();
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    off.add_propagator(Box::new(c));
    assert_eq!(off.fix_point(&mut sm, &mut store), PropagResult::Changed);
    assert!(off.last_trace().is_empty(), "trace is off by default");

    let mut on = ArcNetwork::<Trail>::new().with_trace(true);
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    on.add_propagator(Box::new(c));
    assert_eq!(on.fix_point(&mut sm, &mut store), PropagResult::NoChange);
    assert_eq!(trace_of(on.last_trace()), vec![(0, 0, 0), (0, 1, 0)]);
    assert_eq!(on.fix_point(&mut sm, &mut store), PropagResult::NoChange);
    assert_eq!(
        trace_of(on.last_trace()),
        vec![(0, 0, 0), (0, 1, 0)],
        "the second fix-point's trace replaces the first"
    );
}

/// The counters do not depend on the state manager, and `reset` zeroes them.
#[test]
fn test_counters_reset_and_clone_sharing() {
    let counters = ArcCounters::new();
    let other = counters.clone();
    let mut sm = Cp::new();
    let mut store = VariableStore::<Cp>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut algo = ArcNetwork::<Cp>::new().with_counters(counters.clone());
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac2001,
        &mut sm,
    );
    algo.add_propagator(Box::new(c));
    let _ = algo.fix_point(&mut sm, &mut store);
    assert_eq!(other.revisions(), 2, "clones share the cells");
    counters.reset();
    assert_eq!(other.revisions(), 0);
    assert_eq!(other.enqueues(), 0);
    assert_eq!(other.dequeues(), 0);
}

// ---------------------------------------------------------------------------
// Arcs: BinaryAc opts in, opaque propagators do not
// ---------------------------------------------------------------------------

#[test]
fn test_binary_ac_exposes_arcs_and_opaque_propagators_do_not() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    {
        let arcs = c.arcs().expect("BinaryAc implements arcs()");
        assert_eq!(arcs.arc_vars(), [x, y]);
        // Side 0 (x): x = 3 has no support, so one value goes.
        assert_eq!(arcs.revise(0, &mut sm, &mut store), PropagResult::Changed);
        assert_eq!(arcs.revise(0, &mut sm, &mut store), PropagResult::NoChange);
        // Side 1 (y): y = 1 has no support.
        assert_eq!(arcs.revise(1, &mut sm, &mut store), PropagResult::Changed);
    }
    assert_eq!(doms_of(&store, &[x, y]), vec![vec![1, 2], vec![2, 3]]);

    let mut ne = NotEqual::<Trail>::new(PropId(1), x, y, 0);
    assert!(ne.arcs().is_none(), "opaque propagators are not arcs");
}

// ---------------------------------------------------------------------------
// n-queens(8) = 92 under ArcNetwork with every AcAlgo
// ---------------------------------------------------------------------------

fn queens_solutions<S: StateManager + Default + 'static>(n: usize, algo: AcAlgo) -> u64 {
    let mut s = Solver::<S>::new();
    let xs: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, n as i64 - 1)))
        .collect();
    s.add_property(ArcNetwork::new());
    let mut id = 0u32;
    for i in 0..n {
        for j in i + 1..n {
            let c = BinaryAc::new(
                PropId(id),
                Predicate::new(xs[i], xs[j], PredOp::Ne, 0),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
            id += 1;
            let c = BinaryAc::new(
                PropId(id),
                Predicate::new(xs[i], xs[j], PredOp::AbsNe, (j - i) as i64),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
            id += 1;
        }
    }
    s.solve_all(|_| {}).stats.solutions_found
}

#[test]
fn test_n_queens_8_has_92_solutions_under_arc_network_every_algo() {
    for algo in ALGOS {
        assert_eq!(queens_solutions::<Trail>(8, algo), 92, "trailing {algo:?}");
        assert_eq!(queens_solutions::<Cp>(8, algo), 92, "copying {algo:?}");
    }
}

// ---------------------------------------------------------------------------
// Interrupt / last_failure / take_propagators contract
// ---------------------------------------------------------------------------

/// `x < y` and `y < x` over `0..=1023`: unsatisfiable, with a ping-pong of
/// about two thousand revisions, so a past deadline fires long before the
/// wipe-out.
fn pingpong_net(sm: &mut Trail, store: &mut VariableStore<Trail>) -> (ArcNetwork<Trail>, VarId) {
    let x = store.add_int_var(Domain::from_range(0, 1023));
    let y = store.add_int_var(Domain::from_range(0, 1023));
    let mut algo = ArcNetwork::<Trail>::new();
    let c0 = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        sm,
    );
    let c1 = BinaryAc::new(
        PropId(1),
        Predicate::new(y, x, PredOp::Lt, 0),
        AcAlgo::Ac3,
        sm,
    );
    algo.add_propagator(Box::new(c0));
    algo.add_propagator(Box::new(c1));
    (algo, x)
}

#[test]
fn test_arc_network_deadline_interrupt_is_reported_and_resumable() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let (mut algo, x) = pingpong_net(&mut sm, &mut store);
    algo.set_interrupt(Interrupt::new(None, Some(Instant::now())));
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(algo.interrupted(), Some(InterruptReason::Deadline));
    assert_eq!(algo.last_failure(), None, "an interrupt is not a wipe-out");
    assert!(
        store.get_int_var(x).domain().size() > 100,
        "ping-pong is far from done"
    );

    algo.set_interrupt(Interrupt::none());
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(algo.interrupted(), None);
    assert!(algo.last_failure().is_some(), "the wipe-out is reported");
}

#[test]
fn test_arc_network_cancel_flag_interrupt_is_reported() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let (mut algo, _) = pingpong_net(&mut sm, &mut store);
    let flag = Arc::new(AtomicBool::new(true));
    algo.set_interrupt(Interrupt::new(Some(flag), None));
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(algo.interrupted(), Some(InterruptReason::Cancelled));
    assert_eq!(algo.last_failure(), None);
}

/// `last_failure` names the propagator whose arc wiped a domain out. The
/// opaque `NotEqual` (PropId 1) never fails, so the answer does not depend on
/// the interleaving.
#[test]
fn test_arc_network_last_failure_names_the_wiping_constraint() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let z = store.add_int_var(Domain::from_values(&[1]));
    let mut algo = ArcNetwork::<Trail>::new();
    let c0 = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac2001,
        &mut sm,
    );
    algo.add_propagator(Box::new(c0));
    algo.add_propagator(Box::new(NotEqual::new(PropId(1), y, z, 0)));
    assert_eq!(algo.last_failure(), None, "nothing failed yet");
    assert_eq!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(algo.last_failure(), Some(PropId(0)));
    assert_eq!(algo.interrupted(), None);
}

#[test]
fn test_arc_network_last_failure_is_none_after_success() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut algo = ArcNetwork::<Trail>::new();
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    algo.add_propagator(Box::new(c));
    assert_ne!(algo.fix_point(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(algo.last_failure(), None);
}

/// `take_propagators` hands back every propagator in insertion order, so a
/// later `Solver::add_property` can move them to this engine.
#[test]
fn test_arc_network_take_propagators_returns_insertion_order() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut algo = ArcNetwork::<Trail>::new();
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    algo.add_propagator(Box::new(c));
    algo.add_propagator(Box::new(NotEqual::new(PropId(1), x, y, 0)));
    let mut taken = algo
        .take_propagators()
        .expect("ArcNetwork hands its propagators back");
    assert_eq!(taken.len(), 2);
    assert_eq!(taken[0].scope(), &[x, y][..]);
    assert_eq!(taken[1].scope(), &[x, y][..]);
    assert!(taken[0].arcs().is_some(), "BinaryAc keeps its arcs");
    assert!(taken[1].arcs().is_none());
}

/// Posting before or after `add_property(ArcNetwork)` gives the same domains
/// (posted constraints are moved to the new engine).
#[test]
fn test_arc_network_add_property_before_and_after_constraints_agree() {
    fn run(engine_first: bool) -> Vec<Vec<i64>> {
        let mut s = Solver::<Trail>::new();
        let xs: Vec<VarId> = (0..4)
            .map(|_| s.add_int_var(Domain::from_range(0, 4)))
            .collect();
        let post = |s: &mut Solver<Trail>| {
            for i in 0..3 {
                let c = BinaryAc::new(
                    PropId(i as u32),
                    Predicate::new(xs[i], xs[i + 1], PredOp::Lt, 0),
                    AcAlgo::Ac4,
                    s.state_manager_mut(),
                );
                s.add_constraint(c);
            }
        };
        if engine_first {
            s.add_property(ArcNetwork::new());
            post(&mut s);
        } else {
            post(&mut s);
            s.add_property(ArcNetwork::new());
        }
        let _ = s.propagate();
        xs.iter()
            .map(|&v| s.store().get_int_var(v).domain().iter().collect())
            .collect()
    }
    let a = run(true);
    assert_eq!(a, run(false));
    // x0 < x1 < x2 < x3 over 0..=4: x0 = 0 .. x3 = 3 is the hull after
    // arc consistency, with x3 in {3, 4} and x0 in {0, 1}.
    assert_eq!(a[0], vec![0, 1]);
    assert_eq!(a[3], vec![3, 4]);
}

#[test]
fn test_arc_network_inspired_by_is_ac3() {
    assert_eq!(ArcNetwork::<Trail>::new().inspired_by(), "AC-3");
    assert_eq!(ArcNetwork::<Cp>::new().inspired_by(), "AC-3");
}

// ---------------------------------------------------------------------------
// No allocation in propagate after the first call (counting allocator)
// ---------------------------------------------------------------------------

struct Counting;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: forwards to `System`; only bumps a thread-local counter.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> u64 {
    ALLOCS.with(|c| c.get())
}

/// `ArcNetwork` itself: a fix-point after warm-up must not allocate for the
/// queue or the trace-off path (the queue is sized when the arcs are added).
#[test]
fn test_arc_network_no_allocation_after_first_fixpoint() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, 40));
    let y = store.add_int_var(Domain::from_range(0, 40));
    let mut algo = ArcNetwork::<Trail>::new();
    let c = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac2001,
        &mut sm,
    );
    algo.add_propagator(Box::new(c));
    let _ = algo.fix_point(&mut sm, &mut store);
    let mut measured = 0u64;
    for round in 0..60u64 {
        sm.push();
        let v = (round * 7 % 37) as i64 + 1;
        let w = (round * 11 % 37) as i64;
        let _ = store.get_int_var_mut(x).update_max(v, &mut sm);
        let _ = store.get_int_var_mut(y).update_min(w, &mut sm);
        let before = allocs();
        let _ = algo.fix_point(&mut sm, &mut store);
        let after = allocs();
        if round >= 10 {
            measured += after - before;
        }
        sm.pop();
    }
    assert_eq!(measured, 0, "fix_point allocated after warm-up");
}

// ---------------------------------------------------------------------------
// Solver-level smoke test with the engine name
// ---------------------------------------------------------------------------

#[test]
fn test_arc_network_chain_through_the_solver() {
    let mut s = Solver::<Trail>::new();
    let x = s.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = s.add_int_var(Domain::from_values(&[1, 2, 3]));
    let z = s.add_int_var(Domain::from_values(&[1, 2, 3]));
    s.add_property(ArcNetwork::new());
    let c0 = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        s.state_manager_mut(),
    );
    s.add_constraint(c0);
    let c1 = BinaryAc::new(
        PropId(1),
        Predicate::new(y, z, PredOp::Lt, 0),
        AcAlgo::Ac3,
        s.state_manager_mut(),
    );
    s.add_constraint(c1);
    let _ = s.propagate();
    assert_eq!(
        s.store().get_int_var(x).domain().iter().collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        s.store().get_int_var(y).domain().iter().collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(
        s.store().get_int_var(z).domain().iter().collect::<Vec<_>>(),
        vec![3]
    );
}

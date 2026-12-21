// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Textbook binary arc consistency (specs.md Feature 2): AC-3, AC-4, AC-6 and
//! AC-2001 as `BinaryAc`, one `AcAlgo` per constraint.
//!
//! Covers every bullet of the "Tests" list of Feature 2: hand examples,
//! brute-force closure on random networks (both state managers, every
//! engine), MAC agreement and n-queens(8) = 92, backtracking walks, exact
//! check counts on fixed examples, the check inequalities, no allocation after
//! the first call (counting allocator, per thread), and the `MAX_PAIRS` limit.
//!
//! ## Assumed API (not implemented yet; the tester chose these)
//!
//! - `yanju_propagators::binary::{AcAlgo, AcCounters, BinaryAc, BinaryAcError,
//!   BinaryRelation, Extension, Intension, Predicate, PredOp}`.
//! - `AcAlgo::{Ac3, Ac4, Ac6, Ac2001}`: `Copy + Eq + Debug`, `Default = Ac2001`,
//!   `Display` / `FromStr` as `"AC3"`, `"AC4"`, `"AC6"`, `"AC2001"`.
//! - `Extension::allowed(x, y, &[(a, b)])`, `Extension::forbidden(x, y, &[(a, b)])`
//!   (`a` is the value of `x`, `b` of `y`).
//! - `Intension::new(x, y, impl Fn(i64, i64) -> bool + Send + Sync + 'static)`.
//! - `Predicate::new(x, y, PredOp, k: i64)`, with `PredOp::{Eq, Ne, Lt, Le,
//!   AbsEq, AbsNe}` in the codes order of specs.md Feature 4: `x = y + k`,
//!   `x != y + k`, `x < y + k`, `x <= y + k`, `|x - y| = k`, `|x - y| != k`.
//! - `BinaryAc::new(id: PropId, relation, algo, sm: &mut S) -> BinaryAc<S, R>`
//!   (the spec signature: no store, so the hulls are read at the first
//!   `propagate`; it implements `Propagator<S>`, `scope() == [x, y]`).
//! - `BinaryAc::try_new(id, relation, algo, store: &VariableStore<S>, sm: &mut S)
//!   -> Result<BinaryAc<S, R>, BinaryAcError>`: the hulls are known here, so this
//!   refuses a hull product above `MAX_PAIRS` with `BinaryAcError::TooLarge { .. }`.
//!   (The spec says "refused at construction" but gives `new` no store argument.)
//! - `BinaryAc::with_counters(self, AcCounters) -> Self`;
//!   `BinaryAc::<S, R>::MAX_PAIRS` = `1 << 24`.
//! - `AcCounters::new()` (`Clone`, shares its atomics), `checks()`, `list_ops()`,
//!   `removals()` and `reset()` (takes `&self`), all `u64`.
//! - Engines (renamed): `PropFifo`, `VarFifoStamped`, `PropCounterLifo`,
//!   `PropCyclicSweep` at the crate root, `QueueFixPoint` (`yanju_core`),
//!   `SimpleFixPoint` (`yanju_core`), `EventFixPoint` (`yanju_core::events`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;

use yanju_core::domain::{Domain, PropagResult};
use yanju_core::events::EventFixPoint;
use yanju_core::solver::{SimpleFixPoint, Solver};
use yanju_core::state::{CopyingStateManager, StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VarId, VariableStore};
use yanju_core::{Decision, Propagator, QueueFixPoint};
use yanju_propagators::binary::{
    AcAlgo, AcCounters, BinaryAc, BinaryAcError, BinaryRelation, Extension, Intension, PredOp,
    Predicate,
};
use yanju_propagators::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};

type Trail = TrailingStateManager;
type Cp = CopyingStateManager;

const ALGOS: [AcAlgo; 4] = [AcAlgo::Ac3, AcAlgo::Ac4, AcAlgo::Ac6, AcAlgo::Ac2001];

/// The seven fix-point engines: the three yanju-core ones and the four
/// renamed yanju-propagators ones.
#[derive(Clone, Copy, Debug)]
enum Engine {
    Queue,
    Simple,
    Event,
    PropFifo,
    VarFifoStamped,
    PropCounterLifo,
    PropCyclicSweep,
}

const ENGINES: [Engine; 7] = [
    Engine::Queue,
    Engine::Simple,
    Engine::Event,
    Engine::PropFifo,
    Engine::VarFifoStamped,
    Engine::PropCounterLifo,
    Engine::PropCyclicSweep,
];

fn install<S: StateManager + Default + 'static>(s: &mut Solver<S>, e: Engine) {
    match e {
        Engine::Queue => s.add_property(QueueFixPoint::<S>::new()),
        Engine::Simple => s.add_property(SimpleFixPoint::<S>::new()),
        Engine::Event => s.add_property(EventFixPoint::<S>::new()),
        Engine::PropFifo => s.add_property(PropFifo::<S>::new()),
        Engine::VarFifoStamped => s.add_property(VarFifoStamped::<S>::new()),
        Engine::PropCounterLifo => s.add_property(PropCounterLifo::<S>::new()),
        Engine::PropCyclicSweep => s.add_property(PropCyclicSweep::<S>::new()),
    }
}

// ---------------------------------------------------------------------------
// Deterministic randomness and random networks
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

/// A relation of a random network, kept as data so that the brute force and
/// the solver see the same meaning.
#[derive(Clone, Debug)]
enum Rel {
    /// Allowed pairs `(a, b)` for `(x, y)`.
    Allowed(Vec<(i64, i64)>),
    /// Forbidden pairs.
    Forbidden(Vec<(i64, i64)>),
    /// `Predicate` (op code, k).
    Pred(u8, i64),
    /// The same predicate as an `Intension` closure.
    Closure(u8, i64),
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

impl Rel {
    fn holds(&self, a: i64, b: i64) -> bool {
        match self {
            Rel::Allowed(p) => p.contains(&(a, b)),
            Rel::Forbidden(p) => !p.contains(&(a, b)),
            Rel::Pred(op, k) | Rel::Closure(op, k) => pred_holds(*op, *k, a, b),
        }
    }
}

#[derive(Clone, Debug)]
struct Net {
    doms: Vec<Vec<i64>>,
    /// `(x, y, relation)` over variable indices, `x != y`.
    cons: Vec<(usize, usize, Rel)>,
}

fn random_dom(rng: &mut Rng) -> Vec<i64> {
    let lo = rng.range(-3, 3);
    let width = rng.below(6) as i64;
    let mut v: Vec<i64> = (lo..=lo + width).filter(|_| rng.chance(70)).collect();
    if v.is_empty() {
        v.push(lo + rng.range(0, width));
    }
    v
}

fn random_pairs(rng: &mut Rng, dx: &[i64], dy: &[i64]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for &a in dx {
        for &b in dy {
            if rng.chance(50) {
                out.push((a, b));
            }
        }
    }
    out
}

fn random_rel(rng: &mut Rng, dx: &[i64], dy: &[i64]) -> Rel {
    match rng.below(4) {
        0 => Rel::Allowed(random_pairs(rng, dx, dy)),
        1 => Rel::Forbidden(random_pairs(rng, dx, dy)),
        2 => Rel::Pred(rng.below(6) as u8, rng.range(-2, 2)),
        _ => Rel::Closure(rng.below(6) as u8, rng.range(-2, 2)),
    }
}

/// 2 to 4 variables with random holes; every pair gets 1 to 3 constraints with
/// probability 70%; at least one constraint.
fn random_net(rng: &mut Rng) -> Net {
    let n = 2 + rng.below(3);
    let doms: Vec<Vec<i64>> = (0..n).map(|_| random_dom(rng)).collect();
    let mut cons = Vec::new();
    for x in 0..n {
        for y in x + 1..n {
            if rng.chance(70) {
                for _ in 0..1 + rng.below(3) {
                    let (a, b) = if rng.chance(50) { (x, y) } else { (y, x) };
                    let rel = random_rel(rng, &doms[a], &doms[b]);
                    cons.push((a, b, rel));
                }
            }
        }
    }
    if cons.is_empty() {
        cons.push((0, 1, Rel::Pred(1, 0)));
    }
    Net { doms, cons }
}

/// Brute-force arc consistency closure: repeat "remove every unsupported
/// value" over all constraints until nothing changes. `None` on a wipe-out.
fn brute_closure(net: &Net) -> Option<Vec<Vec<i64>>> {
    let mut d = net.doms.clone();
    loop {
        let mut changed = false;
        for (x, y, rel) in &net.cons {
            let dy = d[*y].clone();
            let keep: Vec<i64> = d[*x]
                .iter()
                .copied()
                .filter(|&a| dy.iter().any(|&b| rel.holds(a, b)))
                .collect();
            if keep.len() != d[*x].len() {
                changed = true;
                d[*x] = keep;
            }
            let dx = d[*x].clone();
            let keep: Vec<i64> = d[*y]
                .iter()
                .copied()
                .filter(|&b| dx.iter().any(|&a| rel.holds(a, b)))
                .collect();
            if keep.len() != d[*y].len() {
                changed = true;
                d[*y] = keep;
            }
        }
        if !changed {
            break;
        }
    }
    if d.iter().any(|v| v.is_empty()) {
        None
    } else {
        Some(d)
    }
}

/// Number of solutions by enumeration of the initial domains.
fn brute_solutions(net: &Net) -> u64 {
    fn rec(net: &Net, i: usize, asg: &mut Vec<i64>) -> u64 {
        if i == net.doms.len() {
            let ok = net.cons.iter().all(|(x, y, r)| r.holds(asg[*x], asg[*y]));
            return u64::from(ok);
        }
        let mut n = 0;
        for &v in &net.doms[i] {
            asg[i] = v;
            n += rec(net, i + 1, asg);
        }
        n
    }
    rec(net, 0, &mut vec![0; net.doms.len()])
}

// ---------------------------------------------------------------------------
// Building solvers and propagators
// ---------------------------------------------------------------------------

/// Post one constraint through the spec API (`BinaryAc::new` with the solver's
/// state manager). Each relation form is a different concrete type.
fn post<S: StateManager + Default + 'static>(
    s: &mut Solver<S>,
    id: u32,
    x: VarId,
    y: VarId,
    rel: &Rel,
    algo: AcAlgo,
) {
    match rel {
        Rel::Allowed(p) => {
            let c = BinaryAc::new(
                PropId(id),
                Extension::allowed(x, y, p),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
        }
        Rel::Forbidden(p) => {
            let c = BinaryAc::new(
                PropId(id),
                Extension::forbidden(x, y, p),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
        }
        Rel::Pred(op, k) => {
            let c = BinaryAc::new(
                PropId(id),
                Predicate::new(x, y, pred_op(*op), *k),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
        }
        Rel::Closure(op, k) => {
            let (op, k) = (*op, *k);
            let c = BinaryAc::new(
                PropId(id),
                Intension::new(x, y, move |a, b| pred_holds(op, k, a, b)),
                algo,
                s.state_manager_mut(),
            );
            s.add_constraint(c);
        }
    }
}

fn build<S: StateManager + Default + 'static>(
    net: &Net,
    engine: Engine,
    algo: AcAlgo,
) -> (Solver<S>, Vec<VarId>) {
    let mut s = Solver::<S>::new();
    let vars: Vec<VarId> = net
        .doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    install(&mut s, engine);
    for (i, (x, y, rel)) in net.cons.iter().enumerate() {
        post(&mut s, i as u32, vars[*x], vars[*y], rel, algo);
    }
    (s, vars)
}

fn doms_of<S: StateManager>(s: &Solver<S>, vars: &[VarId]) -> Vec<Vec<i64>> {
    vars.iter()
        .map(|&v| s.store().get_int_var(v).domain().iter().collect())
        .collect()
}

/// Solve the root fix-point of a network; returns the result and the domains.
fn root<S: StateManager + Default + 'static>(
    net: &Net,
    engine: Engine,
    algo: AcAlgo,
) -> (PropagResult, Vec<Vec<i64>>) {
    let (mut s, vars) = build::<S>(net, engine, algo);
    let r = s.propagate();
    (r, doms_of(&s, &vars))
}

/// `(solutions, nodes, backtracks)` of a full enumeration with the default
/// search (input order, minimum value first).
fn solve_counts<S: StateManager + Default + 'static>(
    net: &Net,
    engine: Engine,
    algo: AcAlgo,
) -> (u64, u64, u64) {
    let (mut s, _) = build::<S>(net, engine, algo);
    let r = s.solve_all(|_| {});
    (r.stats.solutions_found, r.stats.nodes, r.stats.backtracks)
}

/// Check that `current` is a fixed point of the network: a fresh solver
/// posted on exactly those domains, propagated, must not move them.
fn assert_fixed_point<S: StateManager + Default + 'static>(
    net: &Net,
    current: &[Vec<i64>],
    engine: Engine,
    algo: AcAlgo,
    tag: &str,
) {
    let mut fresh = net.clone();
    fresh.doms = current.to_vec();
    let (r, got) = root::<S>(&fresh, engine, algo);
    assert_ne!(r, PropagResult::Failure, "{tag}: fresh post fails");
    assert_eq!(got, current, "{tag}: domains are not the fixed point");
}

fn values_to_set(v: &[Vec<i64>]) -> Vec<BTreeSet<i64>> {
    v.iter().map(|d| d.iter().copied().collect()).collect()
}

// ---------------------------------------------------------------------------
// Hand examples
// ---------------------------------------------------------------------------

/// `x < y`, `y < z` over `{1, 2, 3}`: arc consistency gives `x = 1`, `y = 2`,
/// `z = 3` (`y` has to be below `z <= 3` and above `x >= 1`: `y` in `{2}`).
#[test]
fn test_hand_chain_x_lt_y_lt_z_gives_1_2_3() {
    let net = Net {
        doms: vec![vec![1, 2, 3]; 3],
        cons: vec![(0, 1, Rel::Pred(2, 0)), (1, 2, Rel::Pred(2, 0))],
    };
    for engine in ENGINES {
        for algo in ALGOS {
            let (r, d) = root::<Trail>(&net, engine, algo);
            assert_ne!(r, PropagResult::Failure, "{engine:?} {algo:?}");
            assert_eq!(d, vec![vec![1], vec![2], vec![3]], "{engine:?} {algo:?}");
            let (r, d) = root::<Cp>(&net, engine, algo);
            assert_ne!(r, PropagResult::Failure);
            assert_eq!(
                d,
                vec![vec![1], vec![2], vec![3]],
                "copying {engine:?} {algo:?}"
            );
        }
    }
}

/// `x < y` over `{1, 2, 3}` removes `3` from `x` (no `y > 3`) and `1` from `y`
/// (no `x < 1`): `x in {1, 2}`, `y in {2, 3}`. Directly on `BinaryAc`.
#[test]
fn test_hand_no_support_values_are_removed_each_algo() {
    for algo in ALGOS {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Lt, 0),
            algo,
            &mut sm,
        );
        let r = p.propagate(&mut sm, &mut store);
        assert_ne!(r, PropagResult::Failure, "{algo:?}");
        assert_eq!(
            store.get_int_var(x).domain().iter().collect::<Vec<_>>(),
            vec![1, 2],
            "{algo:?}"
        );
        assert_eq!(
            store.get_int_var(y).domain().iter().collect::<Vec<_>>(),
            vec![2, 3],
            "{algo:?}"
        );
    }
}

/// An inconsistent network wipes a domain out: `x < y` and `y < x`.
#[test]
fn test_hand_wipeout_is_failure_each_algo_and_engine() {
    let net = Net {
        doms: vec![vec![1, 2, 3]; 2],
        cons: vec![(0, 1, Rel::Pred(2, 0)), (1, 0, Rel::Pred(2, 0))],
    };
    for engine in ENGINES {
        for algo in ALGOS {
            let (r, _) = root::<Trail>(&net, engine, algo);
            assert_eq!(r, PropagResult::Failure, "{engine:?} {algo:?}");
            let (mut s, _) = build::<Trail>(&net, engine, algo);
            let res = s.solve();
            assert_eq!(res.stats.solutions_found, 0, "{engine:?} {algo:?}");
        }
    }
}

/// Each relation form gives the same closure for `x < y` over `{1, 2, 3}`.
#[test]
fn test_hand_relation_forms_agree() {
    let lt: Vec<(i64, i64)> = (1..=3)
        .flat_map(|a| (1..=3).map(move |b| (a, b)))
        .filter(|&(a, b)| a < b)
        .collect();
    let not_lt: Vec<(i64, i64)> = (1..=3)
        .flat_map(|a| (1..=3).map(move |b| (a, b)))
        .filter(|&(a, b)| a >= b)
        .collect();
    let forms = [
        Rel::Allowed(lt.clone()),
        Rel::Forbidden(not_lt),
        Rel::Closure(2, 0),
        Rel::Pred(2, 0),
    ];
    for rel in &forms {
        let net = Net {
            doms: vec![vec![1, 2, 3]; 2],
            cons: vec![(0, 1, rel.clone())],
        };
        for algo in ALGOS {
            let (r, d) = root::<Trail>(&net, Engine::Queue, algo);
            assert_ne!(r, PropagResult::Failure, "{rel:?} {algo:?}");
            assert_eq!(d, vec![vec![1, 2], vec![2, 3]], "{rel:?} {algo:?}");
        }
    }
}

/// Every `Predicate` op, with hand-computed closures over small domains.
/// Columns: op code, k, dom x, dom y, expected x, expected y.
#[test]
fn test_hand_every_predicate_op() {
    type Row = (
        u8,
        i64,
        &'static [i64],
        &'static [i64],
        &'static [i64],
        &'static [i64],
    );
    let rows: [Row; 7] = [
        // x = y + 1: pairs (2,1), (3,2) only.
        (0, 1, &[1, 2, 3], &[1, 2, 3], &[2, 3], &[1, 2]),
        // x != y + 1: every value has a support, nothing removed.
        (1, 1, &[1, 2, 3], &[1, 2, 3], &[1, 2, 3], &[1, 2, 3]),
        // x < y - 1: only (1, 3).
        (2, -1, &[1, 2, 3], &[1, 2, 3], &[1], &[3]),
        // x <= y - 1, i.e. x < y: x in {1,2}, y in {2,3}.
        (3, -1, &[1, 2, 3], &[1, 2, 3], &[1, 2], &[2, 3]),
        // |x - y| = 2: pairs (1,3), (3,1).
        (4, 2, &[1, 2, 3], &[1, 2, 3], &[1, 3], &[1, 3]),
        // |x - y| != 1 with x = 1: y = 2 is removed.
        (5, 1, &[1], &[1, 2], &[1], &[1]),
        // |x - y| = 1: every value has a support.
        (4, 1, &[1, 2, 3], &[1, 2, 3], &[1, 2, 3], &[1, 2, 3]),
    ];
    for (code, k, dx, dy, ex, ey) in rows {
        for algo in ALGOS {
            let mut sm = Trail::new();
            let mut store = VariableStore::<Trail>::new();
            let x = store.add_int_var(Domain::from_values(dx));
            let y = store.add_int_var(Domain::from_values(dy));
            let mut p = BinaryAc::new(
                PropId(0),
                Predicate::new(x, y, pred_op(code), k),
                algo,
                &mut sm,
            );
            let r = p.propagate(&mut sm, &mut store);
            let tag = format!("op {code} k {k} {algo:?}");
            assert_ne!(r, PropagResult::Failure, "{tag}");
            assert_eq!(
                store.get_int_var(x).domain().iter().collect::<Vec<_>>(),
                ex,
                "{tag}"
            );
            assert_eq!(
                store.get_int_var(y).domain().iter().collect::<Vec<_>>(),
                ey,
                "{tag}"
            );
        }
    }
}

/// The argument order does not matter: `x` and `y` swapped, with the
/// transposed pairs, give the same domains.
#[test]
fn test_hand_argument_order() {
    let pairs = [(1, 2), (1, 3), (2, 3)];
    let transposed: Vec<(i64, i64)> = pairs.iter().map(|&(a, b)| (b, a)).collect();
    for algo in ALGOS {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(PropId(0), Extension::allowed(x, y, &pairs), algo, &mut sm);
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        let forward = (
            store.get_int_var(x).domain().iter().collect::<Vec<_>>(),
            store.get_int_var(y).domain().iter().collect::<Vec<_>>(),
        );

        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x2 = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y2 = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(
            PropId(0),
            Extension::allowed(y2, x2, &transposed),
            algo,
            &mut sm,
        );
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        let swapped = (
            store.get_int_var(x2).domain().iter().collect::<Vec<_>>(),
            store.get_int_var(y2).domain().iter().collect::<Vec<_>>(),
        );
        assert_eq!(forward, swapped, "{algo:?}");
        assert_eq!(forward, (vec![1, 2], vec![2, 3]), "{algo:?}");
    }
}

#[test]
fn test_binary_ac_flags_and_scope() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2]));
    let y = store.add_int_var(Domain::from_values(&[1, 2]));
    for algo in ALGOS {
        let p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Ne, 0),
            algo,
            &mut sm,
        );
        assert!(p.is_idempotent(), "{algo:?}");
        assert!(!p.is_stateless(), "{algo:?}");
        assert_eq!(p.scope(), [x, y].as_slice(), "{algo:?}");
    }
}

#[test]
fn test_ac_algo_default_display_and_from_str() {
    assert_eq!(AcAlgo::default(), AcAlgo::Ac2001);
    assert_eq!(AcAlgo::Ac3.to_string(), "AC3");
    assert_eq!(AcAlgo::Ac4.to_string(), "AC4");
    assert_eq!(AcAlgo::Ac6.to_string(), "AC6");
    assert_eq!(AcAlgo::Ac2001.to_string(), "AC2001");
    assert_eq!("AC3".parse::<AcAlgo>().unwrap(), AcAlgo::Ac3);
    assert_eq!("AC4".parse::<AcAlgo>().unwrap(), AcAlgo::Ac4);
    assert_eq!("AC6".parse::<AcAlgo>().unwrap(), AcAlgo::Ac6);
    assert_eq!("AC2001".parse::<AcAlgo>().unwrap(), AcAlgo::Ac2001);
    assert!("AC5".parse::<AcAlgo>().is_err());
}

// ---------------------------------------------------------------------------
// Brute force and MAC
// ---------------------------------------------------------------------------

/// Root fix-point of random networks equals the brute-force arc-consistency
/// closure, for every algorithm, every engine and both state managers.
fn root_closure_matches_brute_force<S: StateManager + Default + 'static>() {
    let mut rng = Rng::new(0xB1_0A_C0);
    for case in 0..40 {
        let net = random_net(&mut rng);
        let want = brute_closure(&net);
        for engine in ENGINES {
            for algo in ALGOS {
                let (r, got) = root::<S>(&net, engine, algo);
                let tag = format!("case {case} {engine:?} {algo:?} net {net:?}");
                match &want {
                    None => assert_eq!(r, PropagResult::Failure, "{tag}"),
                    Some(w) => {
                        assert_ne!(r, PropagResult::Failure, "{tag}");
                        assert_eq!(values_to_set(&got), values_to_set(w), "{tag}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_random_root_closure_matches_brute_force_trailing() {
    root_closure_matches_brute_force::<Trail>();
}

#[test]
fn test_random_root_closure_matches_brute_force_copying() {
    root_closure_matches_brute_force::<Cp>();
}

/// Under search, every engine and every algorithm gives the brute-force number
/// of solutions, and the same nodes and backtracks (same domains after each
/// fix-point, so the same search tree).
#[test]
fn test_mac_agreement_random_small_instances() {
    let mut rng = Rng::new(0x005E_A2C4);
    for case in 0..25 {
        let net = random_net(&mut rng);
        let expected = brute_solutions(&net);
        let mut reference: Option<(u64, u64, u64)> = None;
        for engine in ENGINES {
            for algo in ALGOS {
                let got = solve_counts::<Trail>(&net, engine, algo);
                assert_eq!(got.0, expected, "case {case} {engine:?} {algo:?}");
                let r = *reference.get_or_insert(got);
                assert_eq!(got, r, "case {case} {engine:?} {algo:?}: tree differs");
            }
        }
        let copy = solve_counts::<Cp>(&net, Engine::PropFifo, AcAlgo::Ac2001);
        assert_eq!(copy, reference.unwrap(), "case {case}: copying differs");
    }
}

/// Constraints `(x, y, relation)` and domains of a network.
type NetParts = (Vec<(usize, usize, Rel)>, Vec<Vec<i64>>);

/// n-queens with `x_i != x_j` and `|x_i - x_j| != j - i` as `Predicate`s.
fn queens_net(n: usize) -> NetParts {
    let doms = vec![(0..n as i64).collect::<Vec<_>>(); n];
    let mut cons = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            cons.push((i, j, Rel::Pred(1, 0)));
            cons.push((i, j, Rel::Pred(5, (j - i) as i64)));
        }
    }
    (cons, doms)
}

fn queens_counts<S: StateManager + Default + 'static>(
    n: usize,
    engine: Engine,
    algo: AcAlgo,
) -> u64 {
    let (cons, doms) = queens_net(n);
    let net = Net { doms, cons };
    solve_counts::<S>(&net, engine, algo).0
}

#[test]
fn test_n_queens_6_and_8_solution_counts_all_engines_and_algos() {
    for engine in ENGINES {
        for algo in ALGOS {
            assert_eq!(
                queens_counts::<Trail>(6, engine, algo),
                4,
                "{engine:?} {algo:?}"
            );
            assert_eq!(
                queens_counts::<Trail>(8, engine, algo),
                92,
                "{engine:?} {algo:?}"
            );
            assert_eq!(
                queens_counts::<Cp>(8, engine, algo),
                92,
                "copying {engine:?} {algo:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Backtracking walks
// ---------------------------------------------------------------------------

/// Random push / decide / propagate / pop walks on a solver: after every
/// propagate that succeeds, the domains equal a fresh solver posted on exactly
/// those domains (so the reversible structures describe the current state),
/// and popping back to the root restores the root closure.
fn backtracking_walk<S: StateManager + Default + 'static>(seed: u64, engine: Engine, algo: AcAlgo) {
    let mut rng = Rng::new(seed);
    let net = random_net(&mut rng);
    let (mut s, vars) = build::<S>(&net, engine, algo);
    if s.propagate() == PropagResult::Failure {
        return;
    }
    let root_doms = doms_of(&s, &vars);
    let mut depth = 0usize;
    for step in 0..40 {
        if depth < 4 && rng.chance(60) {
            let cur = doms_of(&s, &vars);
            let i = rng.below(vars.len());
            let a = cur[i][rng.below(cur[i].len())];
            let d = if rng.chance(50) {
                Decision::assign(vars[i], a)
            } else {
                Decision::remove(vars[i], a)
            };
            s.push_node();
            depth += 1;
            let mut r = s.apply(&d);
            if r != PropagResult::Failure {
                r = s.propagate();
            }
            if r == PropagResult::Failure {
                // Back out of the failed node: the state is the previous one.
                s.pop_node();
                depth -= 1;
                assert_ne!(s.propagate(), PropagResult::Failure, "step {step}");
            }
        } else if depth > 0 {
            s.pop_node();
            depth -= 1;
            assert_ne!(s.propagate(), PropagResult::Failure, "step {step}: pop");
        } else {
            continue;
        }
        let now = doms_of(&s, &vars);
        assert_fixed_point::<S>(
            &net,
            &now,
            engine,
            algo,
            &format!("seed {seed} step {step}"),
        );
    }
    while depth > 0 {
        s.pop_node();
        depth -= 1;
    }
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(
        doms_of(&s, &vars),
        root_doms,
        "seed {seed}: root not restored"
    );
}

#[test]
fn test_backtracking_walks_trailing() {
    for seed in 0..10 {
        for engine in ENGINES {
            for algo in ALGOS {
                backtracking_walk::<Trail>(seed, engine, algo);
            }
        }
    }
}

#[test]
fn test_backtracking_walks_copying() {
    for seed in 0..6 {
        for engine in ENGINES {
            for algo in ALGOS {
                backtracking_walk::<Cp>(seed + 100, engine, algo);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact check counts
// ---------------------------------------------------------------------------
//
// Derivations use the algorithms of specs.md Feature 2 and the counting
// convention that every call of `BinaryRelation::check` counts one. The scans
// are in ascending domain order and stop at the first support. `revise(x)`
// runs before `revise(y)`, and the pair repeats while a round removes a value.
//
// Example A: `x < y` (`Predicate` Lt, k = 0) on x, y in {1, 2, 3}, one root call.
//   AC-3. Round 1, revise(x): a=1 checks y=1 (no), y=2 (yes): 2. a=2 checks
//   y=1, 2 (no), y=3 (yes): 3. a=3 checks y=1, 2, 3 (all no): 3, removed.
//   Subtotal 8. revise(y) over x in {1, 2}: b=1 checks x=1, 2 (both no): 2,
//   removed; b=2 checks x=1 (yes): 1; b=3 checks x=1 (yes): 1. Subtotal 4.
//   Round 2, revise(x) over y in {2, 3}: a=1 checks y=2 (yes): 1; a=2 checks
//   y=2 (no), y=3 (yes): 2. Subtotal 3. revise(y): b=2 checks x=1: 1; b=3 checks
//   x=1: 1. Subtotal 2, nothing removed. Total 8 + 4 + 3 + 2 = 17.
//   AC-2001. revise(x): a=1 searches from the start (no Last yet): 2, Last=2;
//   a=2: 3, Last=3; a=3: 3, removed. Subtotal 8. revise(y): b=1: 2, removed;
//   b=2: 1, Last=1; b=3: 1, Last=1. Subtotal 4. Round 2: every Last is still in
//   its domain (Last(x,1)=2 in {2,3}, Last(x,2)=3 in {2,3}, Last(y,2)=1 and
//   Last(y,3)=1 in {1,2}), so 0 checks. Total 12.
//   AC-4. Initialisation checks each of the 3 x 3 pairs once: 9. Afterwards
//   no check at all (the counters are decremented by the removals).
//   AC-6. The spec's initialisation does the x side completely, removals
//   applied at once, then the y side on the reduced x. x side: a=1: 2
//   (support 2); a=2: 3 (support 3); a=3: 3, removed. Subtotal 8. y side over
//   x in {1, 2}: b=1 checks x=1, 2 (both no): 2, removed; b=2: 1 (support 1);
//   b=3: 1 (support 1). Subtotal 4. The removed x=3 and y=1 support nothing:
//   0. Total 12 (13 if x=3 were still scanned by b=1).
//
// Example B: `x != y` (`Predicate` Ne, k = 0) on x, y in {1, 2, 3}.
//   Root, no value removed.
//   AC-3: revise(x): a=1 checks y=1 (no), y=2 (yes): 2; a=2 checks y=1 (yes): 1;
//   a=3 checks y=1 (yes): 1. Subtotal 4. revise(y): b=1 checks x=1 (no), x=2
//   (yes): 2; b=2 checks x=1 (yes): 1; b=3 checks x=1 (yes): 1. Subtotal 4.
//   Total 8.
//   AC-2001: the same scans, leaving the Last pointers Last(x,1)=2,
//   Last(x,2)=1, Last(x,3)=1, Last(y,1)=2, Last(y,2)=1, Last(y,3)=1. Total 8.
//   AC-6: x-side a=1: 2 (support 2), a=2: 1 (support 1), a=3: 1 (support 1),
//   subtotal 4; y-side b=1: 2 (support 2), b=2: 1, b=3: 1, subtotal 4. Total 8.
//   AC-4: each of the 3 x 3 pairs is checked once: 9.
//   Then the decision x := 2 removes 1 and 3 from x, and one more propagate.
//   AC-3: round 1, revise(x): a=2 checks y=1 (yes): 1. revise(y) over x = {2}:
//   b=1 checks x=2 (yes): 1; b=2 checks x=2 (no): 1, removed; b=3 checks x=2
//   (yes): 1. Round 2: revise(x) over y in {1, 3}: a=2 checks y=1 (yes): 1;
//   revise(y): b=1 checks x=2 (yes): 1; b=3 checks x=2 (yes): 1. Total
//   1 + 3 + 1 + 2 = 7.
//   AC-2001: revise(x): a=2 keeps Last(x,2)=1 (still in D(y)): 0. revise(y)
//   over x = {2}: b=1 keeps Last(y,1)=2 (in D(x)): 0; b=2: Last(y,2)=1 is not in
//   D(x), search after 1: x=2 (no): 1, removed; b=3: Last(y,3)=1 is not in D(x),
//   search after 1: x=2 (yes): 1, Last(y,3)=2. Round 2: every Last in its
//   domain: 0. Total 2.
//   AC-4: 0 (no check after initialisation).
//   AC-6: the removed x-values 1 and 3 supported (y,2) and (y,3). (y,2) looks
//   for a new support in D(x) = {2} after 1: check (2,2) no: 1, removed.
//   (y,3): check (2,3) yes: 1, new support 2. Removing y=2 only touches
//   x-values whose support is y=2, here x=1, already removed: 0. Total 2.
//   Totals for root + decision: AC-3 15, AC-2001 10, AC-4 9, AC-6 10.

/// Example A, root call.
#[test]
fn test_checks_hand_example_a_root() {
    let expected = [
        (AcAlgo::Ac3, 17u64),
        (AcAlgo::Ac2001, 12),
        (AcAlgo::Ac4, 9),
        (AcAlgo::Ac6, 12),
    ];
    for (algo, want) in expected {
        let counters = AcCounters::new();
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Lt, 0),
            algo,
            &mut sm,
        )
        .with_counters(counters.clone());
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(counters.checks(), want, "checks {algo:?}");
        assert_eq!(counters.removals(), 2, "removals {algo:?}");
    }
}

/// Example B: root and one decision. Also checks that the relation form does
/// not change the count (`Extension::forbidden` of the diagonal, and
/// `Intension`, make the same calls).
#[test]
fn test_checks_hand_example_b_root_and_decision() {
    fn run<R: BinaryRelation + 'static>(
        algo: AcAlgo,
        rel: impl Fn(VarId, VarId) -> R,
    ) -> (u64, u64) {
        let counters = AcCounters::new();
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p =
            BinaryAc::new(PropId(0), rel(x, y), algo, &mut sm).with_counters(counters.clone());
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        let root = counters.checks();
        sm.push();
        let _ = store.get_int_var_mut(x).assign(2, &mut sm);
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        (root, counters.checks())
    }
    let want = [
        (AcAlgo::Ac3, 8u64, 15u64),
        (AcAlgo::Ac2001, 8, 10),
        (AcAlgo::Ac4, 9, 9),
        (AcAlgo::Ac6, 8, 10),
    ];
    for (algo, root_want, total_want) in want {
        let pred = run(algo, |x, y| Predicate::new(x, y, PredOp::Ne, 0));
        assert_eq!(pred, (root_want, total_want), "Predicate {algo:?}");
        let forb = run(algo, |x, y| {
            Extension::forbidden(x, y, &[(1, 1), (2, 2), (3, 3)])
        });
        assert_eq!(forb, (root_want, total_want), "Extension {algo:?}");
        let clo = run(algo, |x, y| Intension::new(x, y, |a, b| a != b));
        assert_eq!(clo, (root_want, total_want), "Intension {algo:?}");
    }
}

/// AC-4 has no list or counter updates on the revisions it reads, and no check
/// after its initialisation: a decision adds no check.
#[test]
fn test_ac4_no_checks_after_initialisation_example() {
    let counters = AcCounters::new();
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
    let mut p = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac4,
        &mut sm,
    )
    .with_counters(counters.clone());
    assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(counters.checks(), 9);
    assert!(counters.list_ops() > 0);
    sm.push();
    let _ = store.get_int_var_mut(x).assign(1, &mut sm);
    assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
    assert_eq!(counters.checks(), 9);
}

/// AC-3 and AC-2001 keep no support lists; AC-4 and AC-6 do. `reset` zeroes
/// every counter.
#[test]
fn test_counter_list_ops_and_reset() {
    for algo in ALGOS {
        let counters = AcCounters::new();
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Lt, 0),
            algo,
            &mut sm,
        )
        .with_counters(counters.clone());
        let _ = p.propagate(&mut sm, &mut store);
        match algo {
            AcAlgo::Ac3 | AcAlgo::Ac2001 => assert_eq!(counters.list_ops(), 0, "{algo:?}"),
            AcAlgo::Ac4 | AcAlgo::Ac6 => assert!(counters.list_ops() > 0, "{algo:?}"),
        }
        assert!(counters.checks() > 0, "{algo:?}");
        counters.reset();
        assert_eq!(
            (counters.checks(), counters.list_ops(), counters.removals()),
            (0, 0, 0),
            "{algo:?}"
        );
    }
}

/// Without `with_counters` the propagator computes the same closure (the
/// counters are an optional handle, not part of the result).
#[test]
fn test_without_counters_same_closure() {
    for algo in ALGOS {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let y = store.add_int_var(Domain::from_values(&[1, 2, 3]));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Lt, 0),
            algo,
            &mut sm,
        );
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(
            store.get_int_var(x).domain().iter().collect::<Vec<_>>(),
            vec![1, 2]
        );
    }
}

/// Checks of one root call of the first constraint of `net`, through the direct
/// API (`Intension` closure over the relation).
fn root_checks(net: &Net, algo: AcAlgo) -> u64 {
    let (x, y, rel) = net.cons[0].clone();
    let counters = AcCounters::new();
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let vx = store.add_int_var(Domain::from_values(&net.doms[x]));
    let vy = store.add_int_var(Domain::from_values(&net.doms[y]));
    let mut p = BinaryAc::new(
        PropId(0),
        Intension::new(vx, vy, move |a, b| rel.holds(a, b)),
        algo,
        &mut sm,
    )
    .with_counters(counters.clone());
    let _ = p.propagate(&mut sm, &mut store);
    counters.checks()
}

/// Random single-constraint networks: `checks(AC-2001) <= checks(AC-3)` at the
/// root fix-point. Both do the same revisions (same removals), and the Last
/// pointer never lies before the first support AC-3 scans to.
#[test]
fn test_checks_ac2001_le_ac3_on_random_networks() {
    let mut rng = Rng::new(0x00C0_DE07);
    for case in 0..80 {
        let net = random_net(&mut rng);
        let c3 = root_checks(&net, AcAlgo::Ac3);
        let c2001 = root_checks(&net, AcAlgo::Ac2001);
        assert!(
            c2001 <= c3,
            "case {case}: AC-2001 {c2001} > AC-3 {c3}, net {net:?}"
        );
    }
}

/// On random networks, AC-4 checks every pair of the root domains exactly once
/// during initialisation, and then performs no check at all, also after a
/// later bound change.
#[test]
fn test_ac4_checks_are_pair_count_then_zero_on_random_networks() {
    let mut rng = Rng::new(0xA4_A4);
    for case in 0..60 {
        let net = random_net(&mut rng);
        let (x, y, rel) = net.cons[0].clone();
        let (dx, dy) = (net.doms[x].clone(), net.doms[y].clone());
        let counters = AcCounters::new();
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let vx = store.add_int_var(Domain::from_values(&dx));
        let vy = store.add_int_var(Domain::from_values(&dy));
        let mut p = BinaryAc::new(
            PropId(0),
            Intension::new(vx, vy, move |a, b| rel.holds(a, b)),
            AcAlgo::Ac4,
            &mut sm,
        )
        .with_counters(counters.clone());
        let r = p.propagate(&mut sm, &mut store);
        assert_eq!(
            counters.checks(),
            (dx.len() * dy.len()) as u64,
            "case {case}: initialisation pair count"
        );
        if r != PropagResult::Failure {
            let after_init = counters.checks();
            sm.push();
            let _ = store
                .get_int_var_mut(vx)
                .update_max(dx[dx.len() / 2], &mut sm);
            let _ = p.propagate(&mut sm, &mut store);
            assert_eq!(
                counters.checks(),
                after_init,
                "case {case}: check after init"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// No allocation after the first call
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

/// Rounds of push, bound changes, `propagate`, pop, on a 41-value pair. Only
/// the `propagate` calls are measured, after warm-up rounds (the first call
/// builds the structures and the trail capacity grows once).
fn no_alloc_rounds<S: StateManager + Default>(algo: AcAlgo) {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let x = store.add_int_var(Domain::from_range(0, 40));
    let y = store.add_int_var(Domain::from_range(0, 40));
    let mut p = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        algo,
        &mut sm,
    );
    let _ = p.propagate(&mut sm, &mut store);
    let mut measured = 0u64;
    for round in 0..60u64 {
        sm.push();
        let v = (round * 7 % 37) as i64 + 1;
        let w = (round * 11 % 37) as i64;
        let _ = store.get_int_var_mut(x).update_max(v, &mut sm);
        let _ = store.get_int_var_mut(y).update_min(w, &mut sm);
        let before = allocs();
        let _ = p.propagate(&mut sm, &mut store);
        let after = allocs();
        if round >= 10 {
            measured += after - before;
        }
        sm.pop();
    }
    assert_eq!(measured, 0, "{algo:?}: propagate allocated after warm-up");
}

#[test]
fn test_no_allocation_after_first_call_trailing() {
    for algo in ALGOS {
        no_alloc_rounds::<Trail>(algo);
    }
}

#[test]
fn test_no_allocation_after_first_call_copying() {
    for algo in ALGOS {
        no_alloc_rounds::<Cp>(algo);
    }
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

#[test]
fn test_max_pairs_constant_is_two_to_the_24() {
    assert_eq!(BinaryAc::<Trail, Extension>::MAX_PAIRS, 1 << 24);
}

/// A hull product of 2^25 (4096 x 8192 values) is refused at post time.
#[test]
fn test_hull_product_above_max_pairs_is_refused() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, (1 << 12) - 1));
    let y = store.add_int_var(Domain::from_range(0, (1 << 13) - 1));
    let err = BinaryAc::try_new(
        PropId(0),
        Predicate::new(x, y, PredOp::Ne, 0),
        AcAlgo::Ac2001,
        &store,
        &mut sm,
    )
    .err()
    .expect("2^25 pairs must be refused");
    assert!(matches!(err, BinaryAcError::TooLarge { .. }));
}

/// Exactly `MAX_PAIRS` (2^12 x 2^12 = 2^24) is accepted.
#[test]
fn test_hull_product_at_max_pairs_is_accepted() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, (1 << 12) - 1));
    let y = store.add_int_var(Domain::from_range(0, (1 << 12) - 1));
    for algo in ALGOS {
        let ok = BinaryAc::try_new(
            PropId(0),
            Predicate::new(x, y, PredOp::Ne, 0),
            algo,
            &store,
            &mut sm,
        );
        assert!(ok.is_ok(), "{algo:?}: 2^24 pairs must be accepted");
    }
}

/// The charge is the hull, not the number of values: two values spread over
/// `[0, 2^40]` cost 2^41 pairs against a binary domain.
#[test]
fn test_hull_not_cardinality_is_charged() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[0, 1 << 40]));
    let y = store.add_int_var(Domain::from_values(&[0, 1]));
    let err = BinaryAc::try_new(
        PropId(0),
        Predicate::new(x, y, PredOp::Ne, 0),
        AcAlgo::Ac3,
        &store,
        &mut sm,
    )
    .err()
    .expect("hull product 2^41 must be refused");
    assert!(matches!(err, BinaryAcError::TooLarge { .. }));
}

/// Two full-range hulls (`{i64::MIN, i64::MAX}`): the product, 2^128,
/// overflows `u128`; `try_new` refuses it instead of wrapping.
#[test]
fn test_full_range_hulls_are_refused() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[i64::MIN, i64::MAX]));
    let y = store.add_int_var(Domain::from_values(&[i64::MIN, i64::MAX]));
    for algo in ALGOS {
        let err = BinaryAc::try_new(
            PropId(0),
            Predicate::new(x, y, PredOp::Eq, 0),
            algo,
            &store,
            &mut sm,
        )
        .err()
        .expect("full-range hulls must be refused");
        assert!(matches!(err, BinaryAcError::TooLarge { .. }), "{algo:?}");
    }
}

/// `new` defers the check to the first `propagate`, which panics (the
/// documented path) rather than dividing by zero.
#[test]
#[should_panic(expected = "MAX_PAIRS")]
fn test_full_range_hulls_panic_at_first_call_with_new() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[i64::MIN, i64::MAX]));
    let y = store.add_int_var(Domain::from_values(&[i64::MIN, i64::MAX]));
    let mut p = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Eq, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    let _ = p.propagate(&mut sm, &mut store);
}

/// Pairs at the `i64` limits on small hulls: the pairs outside the hulls are
/// ignored, no overflow, and the closure is the expected one.
#[test]
fn test_extension_extreme_pairs_on_small_hulls() {
    let extreme = [(i64::MIN, i64::MIN), (i64::MAX, i64::MAX), (0, 1), (1, 1)];
    let (direct_x, direct_y) = (VarId(0), VarId(1));
    let e = Extension::allowed(direct_x, direct_y, &extreme);
    assert!(e.check(i64::MIN, i64::MIN) && e.check(i64::MAX, i64::MAX));
    assert!(e.check(0, 1) && !e.check(0, 0));
    for algo in ALGOS {
        for allowed in [true, false] {
            let mut sm = Trail::new();
            let mut store = VariableStore::<Trail>::new();
            let x = store.add_int_var(Domain::from_range(0, 2));
            let y = store.add_int_var(Domain::from_range(0, 2));
            let rel = if allowed {
                Extension::allowed(x, y, &extreme)
            } else {
                Extension::forbidden(x, y, &extreme)
            };
            let mut p =
                BinaryAc::try_new(PropId(0), rel, algo, &store, &mut sm).expect("3 x 3 hulls");
            assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
            let got: [Vec<i64>; 2] = [x, y].map(|v| store.get_int_var(v).domain().iter().collect());
            // allowed {(0,1), (1,1)}: x in {0, 1}, y = {1}; forbidden: no
            // value loses all its supports.
            let want = if allowed {
                [vec![0, 1], vec![1]]
            } else {
                [vec![0, 1, 2], vec![0, 1, 2]]
            };
            assert_eq!(got, want, "{algo:?} allowed={allowed}");
            // The relation agrees with the listed pairs inside the hulls.
            for a in 0..3 {
                for b in 0..3 {
                    let listed = extreme.contains(&(a, b));
                    assert_eq!(p.relation().check(a, b), listed == allowed);
                }
            }
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the AC-x cross-check unit tests: deterministic random
//! small models solved by AC-3, AC-2001, AC-4, AC-6 and yanju-core's default
//! fix-point (`QueueFixPoint`, reached through `Solver::new()`), which must
//! all reach identical domains.

use crate::{
    AllDifferent, Among, Circuit, Cumulative, Element, Gcc, PropCounterLifo, PropCyclicSweep,
    PropFifo, Sum, VarFifoStamped, WeightedSum,
};
use std::sync::{Arc, Mutex};
use yanju_core::{
    domain::{Domain, DomainStorage, PropagResult},
    solver::{SolveConfig, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, Variable, VariableStore},
    BranchingHeuristic, ConsistencyAlgorithm, Decision, DecisionKind, Propagator,
};

pub(crate) type SM = TrailingStateManager;

/// xorshift64 PRNG (deterministic, seedable).
pub(crate) struct Rng(u64);
impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub(crate) fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    pub(crate) fn chance(&mut self, pct: u64) -> bool {
        self.next() % 100 < pct
    }
    /// `k` distinct indices out of `0..n`.
    fn pick(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        for i in 0..k.min(n) {
            let j = i + self.below(n - i);
            all.swap(i, j);
        }
        all.truncate(k.min(n));
        all
    }
}

/// A store with one integer variable per domain of `doms`, and their ids.
pub(crate) fn store_of<S: StateManager>(doms: &[Vec<i64>]) -> (VariableStore<S>, Vec<VarId>) {
    let mut st = VariableStore::<S>::new();
    let ids = doms
        .iter()
        .map(|d| st.add_int_var(Domain::from_values(d)))
        .collect();
    (st, ids)
}

/// The domains of `ids` in `st`.
pub(crate) fn doms_of<S: StateManager>(st: &VariableStore<S>, ids: &[VarId]) -> Vec<Vec<i64>> {
    ids.iter()
        .map(|&x| st.get_int_var(x).domain().iter().collect())
        .collect()
}

/// `x < y` on bounds. `scoped == false` reports an empty scope (exercises
/// the "watch everything" path); `step == true` removes at most one value
/// per call, hence is not idempotent.
pub(crate) struct Lt {
    id: PropId,
    xy: [VarId; 2],
    scoped: bool,
    step: bool,
}

impl Lt {
    pub(crate) fn new(id: PropId, x: VarId, y: VarId, scoped: bool, step: bool) -> Self {
        Lt {
            id,
            xy: [x, y],
            scoped,
            step,
        }
    }
}

impl<S: StateManager> Propagator<S> for Lt {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [x, y] = self.xy;
        let (xmin, xmax) = {
            let d = store.get_int_var(x).domain();
            (d.min(), d.max())
        };
        let (ymin, ymax) = {
            let d = store.get_int_var(y).domain();
            (d.min(), d.max())
        };
        if self.step {
            if xmax >= ymax {
                return store.get_int_var_mut(x).remove(xmax, sm);
            }
            if ymin <= xmin {
                return store.get_int_var_mut(y).remove(ymin, sm);
            }
            return PropagResult::NoChange;
        }
        let a = match ymax.checked_sub(1) {
            Some(b) => store.get_int_var_mut(x).update_max(b, sm),
            None => PropagResult::Failure,
        };
        if a == PropagResult::Failure {
            return a;
        }
        let xmin = store.get_int_var(x).min();
        let b = match xmin.checked_add(1) {
            Some(b) => store.get_int_var_mut(y).update_min(b, sm),
            None => PropagResult::Failure,
        };
        a.combine(b)
    }
    fn name(&self) -> &'static str {
        "Lt"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn is_idempotent(&self) -> bool {
        !self.step
    }
    fn is_stateless(&self) -> bool {
        true
    }
    fn scope(&self) -> &[VarId] {
        if self.scoped {
            &self.xy
        } else {
            &[]
        }
    }
}

/// One constraint of a random model, rebuilt for every algorithm.
#[derive(Clone, Debug)]
pub(crate) enum Con {
    AllDiff(Vec<VarId>),
    Sum(Vec<VarId>, i64),
    WSum(Vec<VarId>, Vec<i64>, i64),
    Element(Vec<VarId>, VarId, VarId),
    Among(Vec<VarId>, Vec<i64>, VarId),
    Gcc(Vec<VarId>, Vec<(i64, usize)>, Vec<(i64, usize)>),
    Cumulative(Vec<VarId>, Vec<i64>, Vec<i64>, i64),
    Circuit(Vec<VarId>),
    Lt(VarId, VarId, bool, bool),
}

impl Con {
    pub(crate) fn build(&self, id: u32) -> Box<dyn Propagator<SM>> {
        let id = PropId(id);
        match self.clone() {
            Con::AllDiff(v) => Box::new(AllDifferent::new(id, v)),
            Con::Sum(v, t) => Box::new(Sum::new(id, v, t)),
            Con::WSum(v, w, t) => Box::new(WeightedSum::new(id, v, w, t)),
            Con::Element(a, i, v) => Box::new(Element::new(id, a, i, v)),
            Con::Among(v, vals, c) => Box::new(Among::new(id, v, vals, c)),
            Con::Gcc(v, lo, up) => Box::new(Gcc::new(id, v, lo, up)),
            Con::Cumulative(s, d, r, c) => Box::new(Cumulative::new(id, s, d, r, c)),
            Con::Circuit(s) => Box::new(Circuit::new(id, s)),
            Con::Lt(x, y, scoped, step) => Box::new(Lt {
                id,
                xy: [x, y],
                scoped,
                step,
            }),
        }
    }
}

/// A random model: initial domains + constraints.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub(crate) doms: Vec<Vec<i64>>,
    pub(crate) cons: Vec<Con>,
}

impl Model {
    /// Deterministic random model for `seed`: 4..=7 general variables with
    /// random subsets of -2..=5, plus a 3..=4-node circuit block.
    pub(crate) fn random(seed: u64) -> Model {
        let mut r = Rng::new(seed);
        let nv = 4 + r.below(4);
        let mut doms: Vec<Vec<i64>> = (0..nv)
            .map(|_| loop {
                let d: Vec<i64> = (-2..=5).filter(|_| r.chance(55)).collect();
                if !d.is_empty() {
                    break d;
                }
            })
            .collect();
        let vid = |i: usize| VarId(i as u32);
        let mut cons = Vec::new();
        for _ in 0..2 + r.below(4) {
            let k = 2 + r.below(nv - 1);
            let vs: Vec<VarId> = r.pick(nv, k).into_iter().map(vid).collect();
            let c = match r.below(9) {
                0 => Con::AllDiff(vs),
                1 => Con::Sum(vs, r.range(-2, 10)),
                2 => {
                    let w = vs
                        .iter()
                        .map(|_| {
                            if r.chance(50) {
                                r.range(1, 3)
                            } else {
                                -r.range(1, 3)
                            }
                        })
                        .collect();
                    Con::WSum(vs, w, r.range(-4, 6))
                }
                3 if vs.len() >= 3 => {
                    let (iv, val) = (vs[0], vs[1]);
                    Con::Element(vs[2..].to_vec(), iv, val)
                }
                4 if vs.len() >= 2 => {
                    let vals = (0..1 + r.below(3)).map(|_| r.range(-2, 5)).collect();
                    let c = vs[vs.len() - 1];
                    Con::Among(vs[..vs.len() - 1].to_vec(), vals, c)
                }
                5 => {
                    let lo = (0..r.below(3))
                        .map(|_| (r.range(-2, 5), r.below(2)))
                        .collect();
                    let up = (0..r.below(3))
                        .map(|_| (r.range(-2, 5), 1 + r.below(2)))
                        .collect();
                    Con::Gcc(vs, lo, up)
                }
                6 => {
                    let d = vs.iter().map(|_| r.range(0, 3)).collect();
                    let res = vs.iter().map(|_| r.range(0, 2)).collect();
                    Con::Cumulative(vs, d, res, r.range(1, 3))
                }
                7 => Con::Lt(vs[0], vs[1], r.chance(50), r.chance(50)),
                _ => Con::AllDiff(vs),
            };
            cons.push(c);
        }
        if r.chance(40) {
            let k = 3 + r.below(2);
            let base = doms.len();
            for _ in 0..k {
                let d: Vec<i64> = (0..k as i64).filter(|_| r.chance(75)).collect();
                doms.push(if d.is_empty() { vec![0] } else { d });
            }
            cons.push(Con::Circuit((base..base + k).map(vid).collect()));
        }
        Model { doms, cons }
    }

    /// The initial store, every domain built in `storage`.
    fn store_with(&self, storage: DomainStorage) -> VariableStore<SM> {
        let mut st = VariableStore::new();
        for d in &self.doms {
            st.add_int_var(dom(d, storage));
        }
        st
    }
}

/// `vals` as a domain in `storage` (the test models always fit).
fn dom(vals: &[i64], storage: DomainStorage) -> Domain {
    Domain::try_from_values_with_storage(vals, storage).expect("test domain fits its storage")
}

pub(crate) fn domains(store: &VariableStore<SM>) -> Vec<Vec<i64>> {
    store
        .int_vars()
        .map(|v| v.domain().iter().collect())
        .collect()
}

/// Root fix-point of `model` under `algo`: `None` on failure, else the domains.
pub(crate) fn root_fix_point(
    model: &Model,
    algo: impl ConsistencyAlgorithm<SM>,
) -> Option<Vec<Vec<i64>>> {
    root_fix_point_with(model, algo, DomainStorage::Auto)
}

/// [`root_fix_point`] with every domain built in `storage`.
pub(crate) fn root_fix_point_with(
    model: &Model,
    mut algo: impl ConsistencyAlgorithm<SM>,
    storage: DomainStorage,
) -> Option<Vec<Vec<i64>>> {
    for (i, c) in model.cons.iter().enumerate() {
        algo.add_propagator(c.build(i as u32));
    }
    let mut sm = SM::new();
    let mut st = model.store_with(storage);
    if algo.fix_point(&mut sm, &mut st) == PropagResult::Failure {
        return None;
    }
    // At a fix-point, a second call can never prune.
    assert_ne!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
    Some(domains(&st))
}

/// Installs a consistency algorithm on a fresh solver.
type SetAlgo = Box<dyn FnOnce(&mut Solver<SM>)>;

/// Lets a boxed propagator be posted with `Solver::add_constraint`.
struct Boxed(Box<dyn Propagator<SM>>);
impl Propagator<SM> for Boxed {
    fn propagate(&mut self, sm: &mut SM, store: &mut VariableStore<SM>) -> PropagResult {
        self.0.propagate(sm, store)
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn id(&self) -> PropId {
        self.0.id()
    }
    fn is_idempotent(&self) -> bool {
        self.0.is_idempotent()
    }
    fn is_stateless(&self) -> bool {
        self.0.is_stateless()
    }
    fn scope(&self) -> &[VarId] {
        self.0.scope()
    }
}

/// First-unfixed / min-value branching that records the domains it sees at
/// its first call (i.e. right after the root fix-point).
struct RecordRoot(Arc<Mutex<Option<Vec<Vec<i64>>>>>);
impl BranchingHeuristic<SM> for RecordRoot {
    fn next_decision(&mut self, vars: &VariableStore<SM>, _: &SM) -> Option<Decision> {
        let mut seen = self.0.lock().unwrap();
        if seen.is_none() {
            *seen = Some(domains(vars));
        }
        vars.int_vars()
            .find(|v| !v.domain().is_fixed())
            .map(|v| Decision {
                var_id: v.id(),
                value: v.domain().min(),
                kind: DecisionKind::Assign,
            })
    }
}

fn solver_for(model: &Model, algo: Option<SetAlgo>, storage: DomainStorage) -> Solver<SM> {
    let mut s = Solver::<SM>::new();
    for d in &model.doms {
        s.add_int_var(dom(d, storage));
    }
    if let Some(set) = algo {
        set(&mut s);
    }
    for (i, c) in model.cons.iter().enumerate() {
        s.add_constraint(Boxed(c.build(i as u32)));
    }
    s
}

/// Root fix-point of `model` under yanju-core's default fix-point
/// (`QueueFixPoint`).
pub(crate) fn root_fix_point_default(model: &Model) -> Option<Vec<Vec<i64>>> {
    root_fix_point_default_with(model, DomainStorage::Auto)
}

/// [`root_fix_point_default`] with every domain built in `storage`.
fn root_fix_point_default_with(model: &Model, storage: DomainStorage) -> Option<Vec<Vec<i64>>> {
    let mut s = solver_for(model, None, storage);
    let seen = Arc::new(Mutex::new(None));
    s.set_branching(RecordRoot(Arc::clone(&seen)));
    s.set_config(SolveConfig {
        node_limit: Some(2),
        ..SolveConfig::default()
    });
    let res = s.solve();
    let seen = seen.lock().unwrap().take();
    match seen {
        Some(d) => Some(d),
        // Never branched: the root failed, or it was already a solution.
        None => res.solution.map(|a| {
            (0..model.doms.len())
                .map(|i| vec![a[&VarId(i as u32)]])
                .collect()
        }),
    }
}

/// `(nodes, sorted solutions)` of a full enumeration with the given algorithm
/// (`None` = the default `QueueFixPoint`; `Some(0..=3)` = AC-3, AC-2001,
/// AC-4, AC-6; `Some(4)` = `QueueFixPoint::always_queue`; larger =
/// `SimpleFixPoint`).
pub(crate) fn enumerate(model: &Model, algo: Option<usize>) -> (u64, Vec<Vec<i64>>) {
    enumerate_with(model, algo, false)
}

/// [`enumerate`]; with `limits`, a far time limit and an unset cancel flag
/// are installed (the fix-point interrupt is armed but never fires).
pub(crate) fn enumerate_with(
    model: &Model,
    algo: Option<usize>,
    limits: bool,
) -> (u64, Vec<Vec<i64>>) {
    enumerate_full(model, algo, limits, DomainStorage::Auto)
}

/// [`enumerate_with`] with every domain built in `storage`.
fn enumerate_full(
    model: &Model,
    algo: Option<usize>,
    limits: bool,
    storage: DomainStorage,
) -> (u64, Vec<Vec<i64>>) {
    let set: Option<SetAlgo> = match algo {
        None => None,
        Some(0) => Some(Box::new(|s| s.add_property(PropFifo::new()))),
        Some(1) => Some(Box::new(|s| s.add_property(VarFifoStamped::new()))),
        Some(2) => Some(Box::new(|s| s.add_property(PropCounterLifo::new()))),
        Some(3) => Some(Box::new(|s| s.add_property(PropCyclicSweep::new()))),
        // The propagation queue on every model size (the default sweeps
        // small models), and the plain re-run-everything loop.
        Some(4) => Some(Box::new(|s| {
            s.add_property(yanju_core::QueueFixPoint::always_queue())
        })),
        Some(_) => Some(Box::new(|s| {
            s.add_property(yanju_core::SimpleFixPoint::new())
        })),
    };
    let mut s = solver_for(model, set, storage);
    if limits {
        s.set_config(SolveConfig {
            time_limit_ms: Some(3_600_000),
            ..SolveConfig::default()
        });
        s.set_cancel_flag(Arc::new(std::sync::atomic::AtomicBool::new(false)));
    }
    let n = model.doms.len();
    let mut sols = Vec::new();
    let res = s.solve_all(|a: &Assignment| {
        sols.push((0..n).map(|i| a[&VarId(i as u32)]).collect::<Vec<i64>>());
    });
    sols.sort();
    (res.stats.nodes, sols)
}

/// Cross-check `cases` random models (seeds `base..base+cases`): AC-3,
/// AC-2001, AC-4, AC-6 and the default `QueueFixPoint` reach identical root
/// domains, and full enumerations visit the same number of nodes with the
/// same solutions. Returns how many models had a non-failing root (sanity).
pub(crate) fn cross_check(base: u64, cases: u64) -> usize {
    let mut consistent = 0;
    for seed in base..base + cases {
        let m = Model::random(seed);
        let reference = root_fix_point(&m, PropFifo::new());
        let others = [
            ("AC-2001", root_fix_point(&m, VarFifoStamped::new())),
            ("AC-4", root_fix_point(&m, PropCounterLifo::new())),
            ("AC-6", root_fix_point(&m, PropCyclicSweep::new())),
            ("QueueFixPoint", root_fix_point_default(&m)),
        ];
        for (name, got) in &others {
            assert_eq!(&reference, got, "seed {seed}: {name} != AC-3 on {m:?}");
        }
        if reference.is_some() {
            consistent += 1;
        }
        let ref_enum = enumerate(&m, None);
        for a in 0..4 {
            assert_eq!(
                enumerate(&m, Some(a)),
                ref_enum,
                "seed {seed}: algorithm #{a} search differs from the default QueueFixPoint on {m:?}"
            );
        }
    }
    consistent
}

/// Random walks on one long-lived `(sm, store, algo)` triple: random domain
/// changes, `push`/`pop` (also popping levels where no fix-point ran, or
/// where it failed) and fix-points. Every fix-point result must equal a
/// full fix-point from scratch (fresh AC-3 instance, which revises every
/// propagator) on a copy of the current domains. Exercises the stamp-based
/// fix-point entry (`sched::Watches::seed`). Returns the number of
/// fix-points checked.
pub(crate) fn random_walk(
    base: u64,
    cases: u64,
    steps: usize,
    make: fn() -> Box<dyn ConsistencyAlgorithm<SM>>,
) -> usize {
    random_walk_with(base, cases, steps, make, DomainStorage::Auto)
}

/// [`random_walk`] with the long-lived store's domains built in `storage`
/// (the from-scratch references keep the default storage, so this also
/// checks Bitset/Discrete agreement on every fix-point of the walk).
pub(crate) fn random_walk_with(
    base: u64,
    cases: u64,
    steps: usize,
    make: fn() -> Box<dyn ConsistencyAlgorithm<SM>>,
    storage: DomainStorage,
) -> usize {
    let mut checked = 0;
    for seed in base..base + cases {
        let m = Model::random(seed);
        let mut r = Rng::new(seed ^ 0xABCD);
        let mut algo = make();
        for (i, c) in m.cons.iter().enumerate() {
            algo.add_propagator(c.build(i as u32));
        }
        let mut st = m.store_with(storage);
        let mut sm = SM::new();
        let nv = m.doms.len();
        for _ in 0..steps {
            match r.below(10) {
                // Change a domain (only meaningful on non-empty domains).
                0..=3 if !st.any_empty() => {
                    let x = VarId(r.below(nv) as u32);
                    let v = r.range(-2, 5);
                    let xv = st.get_int_var_mut(x);
                    let _ = match r.below(4) {
                        0 => xv.assign(v, &mut sm),
                        1 => xv.update_min(v, &mut sm),
                        2 => xv.update_max(v, &mut sm),
                        _ => xv.remove(v, &mut sm),
                    };
                }
                4 | 5 => sm.push(),
                6 if sm.level() > 0 => sm.pop(),
                _ => {
                    if st.any_empty() {
                        if sm.level() > 0 {
                            sm.pop();
                        }
                        continue;
                    }
                    let snapshot = Model {
                        doms: domains(&st),
                        cons: m.cons.clone(),
                    };
                    let expected = root_fix_point(&snapshot, PropFifo::new());
                    let got = algo.fix_point(&mut sm, &mut st);
                    let got = (got != PropagResult::Failure).then(|| domains(&st));
                    assert_eq!(
                        got, expected,
                        "seed {seed}: incremental != scratch on {m:?}"
                    );
                    checked += 1;
                }
            }
            if st.any_empty() && sm.level() == 0 {
                break;
            }
        }
    }
    checked
}

/// Cross-check `cases` random models under forced Bitset vs forced Discrete
/// storage (same values): every algorithm (AC-3, AC-2001, AC-4, AC-6, the
/// default `QueueFixPoint`; for the enumerations also
/// `QueueFixPoint::always_queue` and `SimpleFixPoint`) reaches the same root
/// domains, and full enumerations visit the same number of nodes with the
/// same solutions. Returns the number of models whose root did not fail.
pub(crate) fn cross_check_storage(base: u64, cases: u64) -> usize {
    use DomainStorage::{Bitset, Discrete};
    let mut consistent = 0;
    for seed in base..base + cases {
        let m = Model::random(seed);
        let roots = |s: DomainStorage| {
            [
                root_fix_point_with(&m, PropFifo::new(), s),
                root_fix_point_with(&m, VarFifoStamped::new(), s),
                root_fix_point_with(&m, PropCounterLifo::new(), s),
                root_fix_point_with(&m, PropCyclicSweep::new(), s),
                root_fix_point_default_with(&m, s),
            ]
        };
        let (dense, sparse) = (roots(Bitset), roots(Discrete));
        assert_eq!(dense, sparse, "seed {seed}: Bitset != Discrete on {m:?}");
        if dense[0].is_some() {
            consistent += 1;
        }
        for algo in [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)] {
            assert_eq!(
                enumerate_full(&m, algo, false, Bitset),
                enumerate_full(&m, algo, false, Discrete),
                "seed {seed}: algorithm {algo:?} search differs between storages on {m:?}"
            );
        }
    }
    consistent
}

impl Model {
    /// Deterministic random model over *wide* values: 3..=5 variables whose
    /// domains mix small values with values near `±2^40`, `10^12` and the
    /// `i64` limits (so Auto stores them as Discrete), at most 4 values per
    /// domain (brute force stays cheap), and constraints whose parameters
    /// sometimes involve those far values. No `Lt` with `step` (its
    /// non-idempotent revisions are already covered on dense models).
    pub(crate) fn random_wide(seed: u64) -> Model {
        const FAR: [i64; 7] = [
            -(1 << 40),
            1 << 40,
            1_000_000_000_003,
            i64::MAX - 1,
            i64::MIN + 1,
            i64::MAX,
            i64::MIN,
        ];
        let mut r = Rng::new(seed);
        let nv = 3 + r.below(3);
        let mut doms: Vec<Vec<i64>> = (0..nv)
            .map(|_| {
                let k = 1 + r.below(4);
                let mut d: Vec<i64> = (0..k)
                    .map(|_| {
                        if r.chance(45) {
                            FAR[r.below(FAR.len())]
                        } else {
                            r.range(-2, 5)
                        }
                    })
                    .collect();
                d.sort_unstable();
                d.dedup();
                d
            })
            .collect();
        let pick_val = |r: &mut Rng, doms: &[Vec<i64>]| {
            let d = &doms[r.below(doms.len())];
            d[r.below(d.len())]
        };
        let vid = |i: usize| VarId(i as u32);
        let mut cons = Vec::new();
        for _ in 0..1 + r.below(3) {
            let k = 2 + r.below(nv - 1);
            let vs: Vec<VarId> = r.pick(nv, k).into_iter().map(vid).collect();
            let c = match r.below(8) {
                0 => Con::AllDiff(vs),
                1 => {
                    // Often the sum of one assignment (feasible), else small.
                    let t = if r.chance(60) {
                        let s: i128 = vs
                            .iter()
                            .map(|v| {
                                let d = &doms[v.0 as usize];
                                i128::from(d[r.below(d.len())])
                            })
                            .sum();
                        i64::try_from(s).unwrap_or(0)
                    } else {
                        r.range(-2, 10)
                    };
                    Con::Sum(vs, t)
                }
                2 => {
                    let w: Vec<i64> = vs
                        .iter()
                        .map(|_| {
                            if r.chance(50) {
                                r.range(1, 3)
                            } else {
                                -r.range(1, 3)
                            }
                        })
                        .collect();
                    let t = if r.chance(60) {
                        let s: i128 = vs
                            .iter()
                            .zip(&w)
                            .map(|(v, &wi)| {
                                let d = &doms[v.0 as usize];
                                i128::from(wi) * i128::from(d[r.below(d.len())])
                            })
                            .sum();
                        i64::try_from(s).unwrap_or(0)
                    } else {
                        r.range(-4, 6)
                    };
                    Con::WSum(vs, w, t)
                }
                3 if vs.len() >= 3 => Con::Element(vs[2..].to_vec(), vs[0], vs[1]),
                4 => {
                    let vals = (0..1 + r.below(3))
                        .map(|_| pick_val(&mut r, &doms))
                        .collect();
                    let c = vs[vs.len() - 1];
                    Con::Among(vs[..vs.len() - 1].to_vec(), vals, c)
                }
                5 => {
                    let lo = (0..r.below(3))
                        .map(|_| (pick_val(&mut r, &doms), r.below(2)))
                        .collect();
                    let up = (0..r.below(3))
                        .map(|_| (pick_val(&mut r, &doms), 1 + r.below(2)))
                        .collect();
                    Con::Gcc(vs, lo, up)
                }
                6 => {
                    let d = vs.iter().map(|_| r.range(0, 3)).collect();
                    let res = vs.iter().map(|_| r.range(0, 2)).collect();
                    Con::Cumulative(vs, d, res, r.range(1, 3))
                }
                _ => Con::Lt(vs[0], vs[1], r.chance(50), false),
            };
            cons.push(c);
        }
        if r.chance(30) {
            // Successors over {0..k} plus far values (pruned by the range pass).
            let k = 3usize;
            let base = doms.len();
            for _ in 0..k {
                let mut d: Vec<i64> = (0..k as i64).filter(|_| r.chance(75)).collect();
                d.push(FAR[r.below(FAR.len())]);
                d.sort_unstable();
                d.dedup();
                doms.push(d);
            }
            cons.push(Con::Circuit((base..base + k).map(vid).collect()));
        }
        Model { doms, cons }
    }
}

impl Con {
    /// The declarative meaning of the constraint on a full assignment `x`
    /// (`x[i]` = value of `VarId(i)`), in exact `i128` arithmetic.
    pub(crate) fn holds(&self, x: &[i64]) -> bool {
        let val = |v: &VarId| x[v.0 as usize];
        let wide = |v: &VarId| i128::from(val(v));
        match self {
            Con::AllDiff(vs) => (0..vs.len()).all(|i| (0..i).all(|j| val(&vs[i]) != val(&vs[j]))),
            Con::Sum(vs, t) => vs.iter().map(wide).sum::<i128>() == i128::from(*t),
            Con::WSum(vs, w, t) => {
                vs.len() == w.len()
                    && vs
                        .iter()
                        .zip(w)
                        .map(|(v, &wi)| wide(v) * i128::from(wi))
                        .sum::<i128>()
                        == i128::from(*t)
            }
            Con::Element(a, i, v) => usize::try_from(val(i))
                .ok()
                .and_then(|k| a.get(k))
                .is_some_and(|ak| val(ak) == val(v)),
            Con::Among(vs, vals, c) => {
                vs.iter().filter(|v| vals.contains(&val(v))).count() as i128 == wide(c)
            }
            Con::Gcc(vs, lo, up) => {
                let count = |value: i64| vs.iter().filter(|v| val(v) == value).count();
                lo.iter().all(|&(value, l)| count(value) >= l)
                    && up.iter().all(|&(value, h)| count(value) <= h)
            }
            Con::Cumulative(s, d, r, cap) => {
                let n = s.len();
                if d.len() != n || r.len() != n || *cap < 0 {
                    return false;
                }
                if (0..n).any(|i| d[i] < 0 || r[i] < 0 || (d[i] > 0 && r[i] > *cap)) {
                    return false;
                }
                // Every task must end at a representable time.
                if (0..n).any(|i| val(&s[i]).checked_add(d[i]).is_none()) {
                    return false;
                }
                // The load is maximal at some task start.
                (0..n).all(|i| {
                    let t = val(&s[i]);
                    let load: i64 = (0..n)
                        .filter(|&j| val(&s[j]) <= t && t < val(&s[j]) + d[j])
                        .map(|j| r[j])
                        .sum();
                    load <= *cap
                })
            }
            Con::Circuit(succ) => {
                let n = succ.len();
                if n == 0 {
                    return true;
                }
                let next = |i: usize| usize::try_from(val(&succ[i])).ok().filter(|&j| j < n);
                let mut seen = vec![false; n];
                let mut cur = 0;
                for _ in 0..n {
                    if seen[cur] {
                        return false;
                    }
                    seen[cur] = true;
                    match next(cur) {
                        Some(j) => cur = j,
                        None => return false,
                    }
                }
                cur == 0
            }
            Con::Lt(a, b, _, _) => val(a) < val(b),
        }
    }
}

/// Every full assignment of `model` satisfying all its constraints, sorted.
pub(crate) fn brute_force(model: &Model) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(model.doms.len());
    fn go(model: &Model, cur: &mut Vec<i64>, out: &mut Vec<Vec<i64>>) {
        if cur.len() == model.doms.len() {
            if model.cons.iter().all(|c| c.holds(cur)) {
                out.push(cur.clone());
            }
            return;
        }
        for &v in &model.doms[cur.len()] {
            cur.push(v);
            go(model, cur, out);
            cur.pop();
        }
    }
    go(model, &mut cur, &mut out);
    out.sort();
    out
}

/// Wide-value oracle: for `cases` models from [`Model::random_wide`], the
/// solutions enumerated by every algorithm (AC-3, AC-2001, AC-4, AC-6, the
/// default `QueueFixPoint`, `QueueFixPoint::always_queue`, `SimpleFixPoint`)
/// on Auto (hence Discrete) domains are exactly the brute force solutions,
/// and the root fix-point never removes a value that belongs to a solution.
/// Returns the number of satisfiable models.
pub(crate) fn wide_oracle_check(base: u64, cases: u64) -> usize {
    let mut sat = 0;
    for seed in base..base + cases {
        let m = Model::random_wide(seed);
        let expected = brute_force(&m);
        if !expected.is_empty() {
            sat += 1;
        }
        for algo in [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)] {
            let (_, sols) = enumerate_full(&m, algo, false, DomainStorage::Auto);
            assert_eq!(sols, expected, "seed {seed}: algorithm {algo:?} on {m:?}");
        }
        let root = root_fix_point_with(&m, PropFifo::new(), DomainStorage::Discrete);
        match root {
            None => assert!(expected.is_empty(), "seed {seed}: root failed on {m:?}"),
            Some(doms) => {
                for sol in &expected {
                    for (i, v) in sol.iter().enumerate() {
                        assert!(doms[i].contains(v), "seed {seed}: {v} pruned from x{i}");
                    }
                }
            }
        }
    }
    sat
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! n-ary generalised arc consistency (specs.md Feature 2, issue #48):
//! `NaryAc` with `GacAlgo::{Gac3, Gac2001, GacSchema, Str2}`.
//!
//! Covers every bullet of the `NaryAc` Tests list: brute-force GAC closure on
//! random networks (arity 2 to 4, holes, every algorithm, both the `allowed`
//! and the `forbidden` form), MAC agreement, backtracking walks, arity 2 equal
//! to `BinaryAc`, hand-computed check counts, `Str2` touching only the changed
//! variables (through the counters), no allocation after the first call, the
//! limits, and `NeedsExtension`.
//!
//! This file was written before the implementation: it is expected not to
//! compile until `yanju_propagators::nary` exists.
//!
//! ## Assumed API (not implemented yet; the tester chose these)
//!
//! - Module `yanju_propagators::nary` with `GacAlgo`, `NaryAc`, `NaryAcError`,
//!   `NaryExtension`, `NaryIntension`, `NaryRelation`.
//! - `GacAlgo::{Gac3, Gac2001, GacSchema, Str2}`: `Copy + Eq + Debug`. The spec
//!   gives `Default = Str2` for extensions; it is not asserted here.
//! - `NaryExtension::allowed(vars: &[VarId], tuples: &[Vec<i64>])`,
//!   `NaryExtension::forbidden(vars, tuples)`. A tuple is `t[j]` = value of
//!   `vars[j]`. Arity is `vars.len() >= 2`, the variables distinct.
//! - `NaryIntension::new(vars: &[VarId], f: impl Fn(&[i64]) -> bool + Send + Sync)`.
//! - `NaryRelation` (trait) with `vars(&self) -> &[VarId]`,
//!   `check(&self, t: &[i64]) -> bool`, `on_hulls(&mut self, lo, hi)`.
//! - `NaryAc::<S, R>::new(id: PropId, relation: R, algo: GacAlgo, sm: &mut S)`,
//!   `NaryAc::<S, R>::try_new(id, relation, algo, store: &VariableStore<S>, sm: &mut S)
//!   -> Result<NaryAc<S, R>, NaryAcError>`, `with_counters(self, AcCounters) -> Self`
//!   (the `AcCounters` of `yanju_propagators::binary`), and
//!   `NaryAc::<S, R>::MAX_TUPLES` (`1 << 24`, as an integer).
//! - `NaryAcError::TooLarge { .. }` (a hull product above `MAX_SEARCH` = 2^20 for
//!   `Gac3` / `Gac2001`, a `Gac2001` `Last` above 2^24 words, or a tuple count
//!   above `MAX_TUPLES`) and `NaryAcError::NeedsExtension { .. }`
//!   (`GacSchema` or `Str2` over an intension). A `BadScope`-style error for
//!   arity < 2 or repeated variables is not asserted.
//! - Counters (`AcCounters`): `checks()` counts calls to `NaryRelation::check`
//!   (for Gac3 and Gac2001). For `Str2` (no relation calls) it counts the
//!   validity tests of S^val, i.e. one per (tuple of S, changed variable).
//!   This is the assumption behind `test_str2_touches_only_changed_variables`.
//! - `Solver::add_constraint`, `solve_all` (`stats.solutions_found`, `nodes`,
//!   `backtracks`) and `add_property(PropFifo::new())` as in the binary tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use yanju_core::domain::{Domain, PropagResult};
use yanju_core::solver::Solver;
use yanju_core::state::{CopyingStateManager, StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VarId, VariableStore};
use yanju_core::Propagator;
use yanju_propagators::binary::{AcAlgo, AcCounters, BinaryAc, Extension, PredOp, Predicate};
use yanju_propagators::nary::{GacAlgo, NaryAc, NaryAcError, NaryExtension, NaryIntension};
use yanju_propagators::PropFifo;

type Trail = TrailingStateManager;
type Cp = CopyingStateManager;

/// The four algorithms, all of them (relations of every form).
const GAC_ALL: [GacAlgo; 4] = [
    GacAlgo::Gac3,
    GacAlgo::Gac2001,
    GacAlgo::GacSchema,
    GacAlgo::Str2,
];
/// The algorithms that also take an intension (the others are extension-only).
const GAC_ANY_RELATION: [GacAlgo; 2] = [GacAlgo::Gac3, GacAlgo::Gac2001];

// ---------------------------------------------------------------------------
// Deterministic randomness, relations as data, and the brute-force oracle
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

/// An intension with a fixed meaning for each `kind`, so the brute force and
/// the solver see the same relation.
fn closure_holds(kind: u8, k: i64, t: &[i64]) -> bool {
    match kind {
        0 => t.iter().sum::<i64>() <= k + 2,
        1 => t[0] != t[t.len() - 1] + k,
        _ => t[0] < t[1] + k,
    }
}

/// A relation over a scope, kept as data.
#[derive(Clone, Debug)]
enum NRel {
    Allowed(Vec<Vec<i64>>),
    Forbidden(Vec<Vec<i64>>),
    Closure(u8, i64),
}

impl NRel {
    fn holds(&self, t: &[i64]) -> bool {
        match self {
            NRel::Allowed(p) => p.iter().any(|q| q == t),
            NRel::Forbidden(p) => !p.iter().any(|q| q == t),
            NRel::Closure(kind, k) => closure_holds(*kind, *k, t),
        }
    }
}

/// `(scope, relation)` over indices of `doms`.
#[derive(Clone, Debug)]
struct NNet {
    doms: Vec<Vec<i64>>,
    cons: Vec<(Vec<usize>, NRel)>,
}

/// Cartesian product, in lexicographic order.
fn product(doms: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let mut out: Vec<Vec<i64>> = vec![vec![]];
    for d in doms {
        let mut next = Vec::with_capacity(out.len() * d.len());
        for t in &out {
            for &a in d {
                let mut u = t.clone();
                u.push(a);
                next.push(u);
            }
        }
        out = next;
    }
    out
}

fn random_dom(rng: &mut Rng) -> Vec<i64> {
    let lo = rng.range(-2, 2);
    let width = rng.below(5) as i64;
    let mut v: Vec<i64> = (lo..=lo + width).filter(|_| rng.chance(70)).collect();
    if v.is_empty() {
        v.push(lo);
    }
    v
}

/// A random network of arity 2 to 4 over 3 to 5 variables, with holes in the
/// domains. `extension_only` drops the intensions.
fn random_nnet(rng: &mut Rng, extension_only: bool) -> NNet {
    let n = 3 + rng.below(3);
    let doms: Vec<Vec<i64>> = (0..n).map(|_| random_dom(rng)).collect();
    let mut cons = Vec::new();
    for _ in 0..1 + rng.below(3) {
        let arity = (2 + rng.below(3)).min(n);
        let mut scope: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            scope.swap(i, rng.below(i + 1));
        }
        scope.truncate(arity);
        let sdoms: Vec<Vec<i64>> = scope.iter().map(|&i| doms[i].clone()).collect();
        let rel = match rng.below(if extension_only { 2 } else { 3 }) {
            0 => NRel::Allowed(
                product(&sdoms)
                    .into_iter()
                    .filter(|_| rng.chance(40))
                    .collect(),
            ),
            1 => NRel::Forbidden(
                product(&sdoms)
                    .into_iter()
                    .filter(|_| rng.chance(30))
                    .collect(),
            ),
            _ => NRel::Closure(rng.below(3) as u8, rng.range(0, 2)),
        };
        cons.push((scope, rel));
    }
    NNet { doms, cons }
}

/// The same network with every `Allowed` written as the complement
/// `Forbidden` over the initial domains: the same relation, the other form.
fn as_forbidden(net: &NNet) -> NNet {
    let cons = net
        .cons
        .iter()
        .map(|(scope, rel)| {
            let rel = match rel {
                NRel::Allowed(t) => {
                    let sd: Vec<Vec<i64>> = scope.iter().map(|&j| net.doms[j].clone()).collect();
                    NRel::Forbidden(
                        product(&sd)
                            .into_iter()
                            .filter(|u| !t.contains(u))
                            .collect(),
                    )
                }
                other => other.clone(),
            };
            (scope.clone(), rel)
        })
        .collect();
    NNet {
        doms: net.doms.clone(),
        cons,
    }
}

fn restrict(t: &[i64], scope: &[usize]) -> Vec<i64> {
    scope.iter().map(|&j| t[j]).collect()
}

/// Number of solutions of the network over its initial domains.
fn brute_count(doms: &[Vec<i64>], cons: &[(Vec<usize>, NRel)]) -> u64 {
    product(doms)
        .iter()
        .filter(|t| cons.iter().all(|(s, r)| r.holds(&restrict(t, s))))
        .count() as u64
}

/// Does `a` for `scope[pos]` have a tuple of the current domains satisfying `rel`?
fn has_support(doms: &[Vec<i64>], scope: &[usize], rel: &NRel, pos: usize, a: i64) -> bool {
    let sdoms: Vec<Vec<i64>> = scope
        .iter()
        .enumerate()
        .map(|(j, &v)| if j == pos { vec![a] } else { doms[v].clone() })
        .collect();
    product(&sdoms).iter().any(|t| rel.holds(t))
}

/// The GAC closure by brute force: repeat, removing every unsupported value,
/// until nothing changes. `None` when a domain empties.
fn brute_closure(doms: &[Vec<i64>], cons: &[(Vec<usize>, NRel)]) -> Option<Vec<Vec<i64>>> {
    let mut d = doms.to_vec();
    loop {
        let mut changed = false;
        for (scope, rel) in cons {
            for (pos, &v) in scope.iter().enumerate() {
                let keep: Vec<i64> = d[v]
                    .iter()
                    .copied()
                    .filter(|&a| has_support(&d, scope, rel, pos, a))
                    .collect();
                if keep.len() != d[v].len() {
                    if keep.is_empty() {
                        return None;
                    }
                    d[v] = keep;
                    changed = true;
                }
            }
        }
        if !changed {
            return Some(d);
        }
    }
}

// ---------------------------------------------------------------------------
// Building propagators
// ---------------------------------------------------------------------------

/// `NaryAc` for one constraint, boxed for the direct (propagate) tests.
fn make_boxed<S: StateManager + Default + 'static>(
    id: u32,
    vars: &[VarId],
    rel: &NRel,
    algo: GacAlgo,
    sm: &mut S,
) -> Box<dyn Propagator<S>> {
    match rel {
        NRel::Allowed(t) => Box::new(NaryAc::new(
            PropId(id),
            NaryExtension::allowed(vars, t),
            algo,
            sm,
        )),
        NRel::Forbidden(t) => Box::new(NaryAc::new(
            PropId(id),
            NaryExtension::forbidden(vars, t),
            algo,
            sm,
        )),
        NRel::Closure(kind, k) => {
            let (kind, k) = (*kind, *k);
            Box::new(NaryAc::new(
                PropId(id),
                NaryIntension::new(vars, move |t: &[i64]| closure_holds(kind, k, t)),
                algo,
                sm,
            ))
        }
    }
}

/// Post every constraint of `net` on a solver.
fn post_solver<S: StateManager + Default + 'static>(
    s: &mut Solver<S>,
    vars: &[VarId],
    net: &NNet,
    algo: GacAlgo,
) {
    for (i, (scope, rel)) in net.cons.iter().enumerate() {
        let sv: Vec<VarId> = scope.iter().map(|&j| vars[j]).collect();
        let id = PropId(i as u32);
        match rel {
            NRel::Allowed(t) => {
                let c = NaryAc::new(
                    id,
                    NaryExtension::allowed(&sv, t),
                    algo,
                    s.state_manager_mut(),
                );
                s.add_constraint(c);
            }
            NRel::Forbidden(t) => {
                let c = NaryAc::new(
                    id,
                    NaryExtension::forbidden(&sv, t),
                    algo,
                    s.state_manager_mut(),
                );
                s.add_constraint(c);
            }
            NRel::Closure(kind, k) => {
                let (kind, k) = (*kind, *k);
                let c = NaryAc::new(
                    id,
                    NaryIntension::new(&sv, move |t: &[i64]| closure_holds(kind, k, t)),
                    algo,
                    s.state_manager_mut(),
                );
                s.add_constraint(c);
            }
        }
    }
}

/// Fix-point over a list of propagators (each one is idempotent, the loop is
/// only a safety net across propagators).
fn fix<S: StateManager>(
    props: &mut [Box<dyn Propagator<S>>],
    sm: &mut S,
    store: &mut VariableStore<S>,
) -> PropagResult {
    let mut any = false;
    loop {
        let mut round = false;
        for p in props.iter_mut() {
            match p.propagate(sm, store) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => {
                    round = true;
                    any = true;
                }
                PropagResult::NoChange => {}
            }
        }
        if !round {
            break;
        }
    }
    if any {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

fn doms_of<S: StateManager>(store: &VariableStore<S>, vars: &[VarId]) -> Vec<Vec<i64>> {
    vars.iter()
        .map(|&v| store.get_int_var(v).domain().iter().collect())
        .collect()
}

/// Root fix-point of a net with one algorithm, on fresh variables.
fn root<S: StateManager + Default + 'static>(
    net: &NNet,
    algo: GacAlgo,
) -> (PropagResult, Vec<Vec<i64>>) {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let vars: Vec<VarId> = net
        .doms
        .iter()
        .map(|d| store.add_int_var(Domain::from_values(d)))
        .collect();
    let mut props: Vec<Box<dyn Propagator<S>>> = net
        .cons
        .iter()
        .enumerate()
        .map(|(i, (scope, rel))| {
            let sv: Vec<VarId> = scope.iter().map(|&j| vars[j]).collect();
            make_boxed::<S>(i as u32, &sv, rel, algo, &mut sm)
        })
        .collect();
    let r = fix(&mut props, &mut sm, &mut store);
    (r, doms_of(&store, &vars))
}

// ---------------------------------------------------------------------------
// Brute-force GAC closure, every algorithm, both forms
// ---------------------------------------------------------------------------

fn check_closure_against_brute<S: StateManager + Default + 'static>(seeds: u64) {
    for seed in 0..seeds {
        let mut rng = Rng::new(seed ^ 0x51);
        let net = random_nnet(&mut rng, false);
        let forbidden = as_forbidden(&net);
        let ext_only = !net.cons.iter().any(|(_, r)| matches!(r, NRel::Closure(..)));
        let algos: &[GacAlgo] = if ext_only {
            &GAC_ALL
        } else {
            &GAC_ANY_RELATION
        };
        let want = brute_closure(&net.doms, &net.cons);
        for &algo in algos {
            for (form, n) in [("given", &net), ("forbidden", &forbidden)] {
                let (r, got) = root::<S>(n, algo);
                match &want {
                    None => assert_eq!(r, PropagResult::Failure, "seed {seed} {algo:?} {form}"),
                    Some(d) => {
                        assert_ne!(r, PropagResult::Failure, "seed {seed} {algo:?} {form}");
                        assert_eq!(&got, d, "seed {seed} {algo:?} {form}: not the GAC closure");
                    }
                }
            }
        }
    }
}

#[test]
fn test_gac_closure_matches_brute_force_trailing() {
    check_closure_against_brute::<Trail>(400);
}

#[test]
fn test_gac_closure_matches_brute_force_copying() {
    check_closure_against_brute::<Cp>(400);
}

// ---------------------------------------------------------------------------
// MAC agreement: same solutions as brute force, same search tree everywhere
// ---------------------------------------------------------------------------

/// `(solutions, nodes, backtracks)` of a full enumeration.
fn solve_counts<S: StateManager + Default + 'static>(
    net: &NNet,
    algo: GacAlgo,
    fifo: bool,
) -> (u64, u64, u64) {
    let mut s = Solver::<S>::new();
    let vars: Vec<VarId> = net
        .doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    if fifo {
        s.add_property(PropFifo::new());
    }
    post_solver(&mut s, &vars, net, algo);
    let r = s.solve_all(|_| {});
    (r.stats.solutions_found, r.stats.nodes, r.stats.backtracks)
}

#[test]
fn test_mac_agreement_random_small_instances() {
    for seed in 0..120u64 {
        let mut rng = Rng::new(seed ^ 0x77);
        let net = random_nnet(&mut rng, false);
        let want = brute_count(&net.doms, &net.cons);
        let ext_only = !net.cons.iter().any(|(_, r)| matches!(r, NRel::Closure(..)));
        let algos: &[GacAlgo] = if ext_only {
            &GAC_ALL
        } else {
            &GAC_ANY_RELATION
        };
        for fifo in [false, true] {
            let mut tree = None;
            for &algo in algos {
                let got = solve_counts::<Trail>(&net, algo, fifo);
                assert_eq!(got.0, want, "seed {seed} {algo:?} fifo={fifo}: solutions");
                let t = *tree.get_or_insert((got.1, got.2));
                assert_eq!(
                    (got.1, got.2),
                    t,
                    "seed {seed} {algo:?}: nodes/backtracks differ"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Backtracking walks: after each pop, the restored state is a fix-point
// ---------------------------------------------------------------------------

/// Random push / assign / propagate / pop steps. After every propagation the
/// domains are the brute-force closure of the current domains (or a Failure
/// exactly when the closure is empty), and a pop followed by a propagation
/// gives back the domains of the fix-point that was pushed on.
fn backtracking_walk<S: StateManager + Default + 'static>(seed: u64, algo: GacAlgo) {
    let mut rng = Rng::new(seed ^ 0xBEEF);
    let ext_only = algo == GacAlgo::GacSchema || algo == GacAlgo::Str2;
    let net = random_nnet(&mut rng, ext_only);
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let vars: Vec<VarId> = net
        .doms
        .iter()
        .map(|d| store.add_int_var(Domain::from_values(d)))
        .collect();
    let mut props: Vec<Box<dyn Propagator<S>>> = net
        .cons
        .iter()
        .enumerate()
        .map(|(i, (scope, rel))| {
            let sv: Vec<VarId> = scope.iter().map(|&j| vars[j]).collect();
            make_boxed::<S>(i as u32, &sv, rel, algo, &mut sm)
        })
        .collect();
    let tag = format!("seed {seed} {algo:?}");
    let root_r = fix(&mut props, &mut sm, &mut store);
    let mut stack: Vec<Vec<Vec<i64>>> = Vec::new();
    let root_d = doms_of(&store, &vars);
    match brute_closure(&net.doms, &net.cons) {
        None => assert_eq!(root_r, PropagResult::Failure, "{tag}: root"),
        Some(d) => {
            assert_ne!(root_r, PropagResult::Failure, "{tag}: root");
            assert_eq!(root_d, d, "{tag}: root closure");
        }
    }
    // An infeasible root is never branched on: a pop back to it would fail.
    let mut failed = root_r == PropagResult::Failure;
    for _ in 0..12 {
        let cur = doms_of(&store, &vars);
        let open: Vec<usize> = (0..vars.len()).filter(|&i| cur[i].len() > 1).collect();
        if !failed && stack.len() < 4 && !open.is_empty() && rng.chance(60) {
            let i = open[rng.below(open.len())];
            let v = cur[i][rng.below(cur[i].len())];
            stack.push(cur.clone());
            sm.push();
            let _ = store.get_int_var_mut(vars[i]).assign(v, &mut sm);
            let r = fix(&mut props, &mut sm, &mut store);
            failed = r == PropagResult::Failure;
            let assigned = doms_of(&store, &vars);
            let mut from = cur.clone();
            from[i] = vec![v];
            match brute_closure(&from, &net.cons) {
                None => assert_eq!(r, PropagResult::Failure, "{tag}: assign {i}={v}"),
                Some(d) => {
                    assert_ne!(r, PropagResult::Failure, "{tag}: assign {i}={v}");
                    assert_eq!(assigned, d, "{tag}: assign {i}={v} closure");
                }
            }
        } else if let Some(before) = stack.pop() {
            sm.pop();
            failed = false;
            let r = fix(&mut props, &mut sm, &mut store);
            assert_ne!(r, PropagResult::Failure, "{tag}: propagate after pop");
            assert_eq!(doms_of(&store, &vars), before, "{tag}: pop did not restore");
        }
    }
    while let Some(before) = stack.pop() {
        sm.pop();
        let r = fix(&mut props, &mut sm, &mut store);
        assert_ne!(r, PropagResult::Failure, "{tag}: propagate after pop");
        assert_eq!(doms_of(&store, &vars), before, "{tag}: pop did not restore");
    }
}

#[test]
fn test_backtracking_walks_every_algo_trailing() {
    for seed in 0..60u64 {
        for algo in GAC_ALL {
            backtracking_walk::<Trail>(seed, algo);
        }
    }
}

#[test]
fn test_backtracking_walks_every_algo_copying() {
    for seed in 0..60u64 {
        for algo in GAC_ALL {
            backtracking_walk::<Cp>(seed, algo);
        }
    }
}

// ---------------------------------------------------------------------------
// Arity 2 gives the same domains as BinaryAc
// ---------------------------------------------------------------------------

#[test]
fn test_arity_two_gives_the_same_domains_as_binary_ac() {
    for seed in 0..200u64 {
        let mut rng = Rng::new(seed ^ 0x2222);
        let dx = random_dom(&mut rng);
        let dy = random_dom(&mut rng);
        let mut pairs = Vec::new();
        for &a in &dx {
            for &b in &dy {
                if rng.chance(45) {
                    pairs.push((a, b));
                }
            }
        }
        let forbidden = rng.chance(50);
        let net = NNet {
            doms: vec![dx.clone(), dy.clone()],
            cons: vec![(
                vec![0, 1],
                if forbidden {
                    NRel::Forbidden(pairs.iter().map(|&(a, b)| vec![a, b]).collect())
                } else {
                    NRel::Allowed(pairs.iter().map(|&(a, b)| vec![a, b]).collect())
                },
            )],
        };
        // The reference: BinaryAc on the same relation.
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&dx));
        let y = store.add_int_var(Domain::from_values(&dy));
        let mut b = if forbidden {
            BinaryAc::new(
                PropId(0),
                Extension::forbidden(x, y, &pairs),
                AcAlgo::Ac2001,
                &mut sm,
            )
        } else {
            BinaryAc::new(
                PropId(0),
                Extension::allowed(x, y, &pairs),
                AcAlgo::Ac2001,
                &mut sm,
            )
        };
        let rb = b.propagate(&mut sm, &mut store);
        let want = doms_of(&store, &[x, y]);
        for algo in GAC_ALL {
            let (r, got) = root::<Trail>(&net, algo);
            assert_eq!(
                r == PropagResult::Failure,
                rb == PropagResult::Failure,
                "seed {seed} {algo:?}"
            );
            if rb != PropagResult::Failure {
                assert_eq!(got, want, "seed {seed} {algo:?}: arity 2 != BinaryAc");
            }
        }
    }
    // The predicate form of BinaryAc, for the same check with an intension.
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, 4));
    let y = store.add_int_var(Domain::from_range(0, 4));
    let mut b = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Lt, 0),
        AcAlgo::Ac3,
        &mut sm,
    );
    let _ = b.propagate(&mut sm, &mut store);
    let want = doms_of(&store, &[x, y]);
    let net = NNet {
        doms: vec![(0..=4).collect(), (0..=4).collect()],
        cons: vec![(vec![0, 1], NRel::Closure(2, 0))],
    };
    for algo in GAC_ANY_RELATION {
        let (_, got) = root::<Trail>(&net, algo);
        assert_eq!(got, want, "{algo:?}: x < y over 0..=4");
    }
}

// ---------------------------------------------------------------------------
// Hand-computed check counts
// ---------------------------------------------------------------------------

/// Example N1: three variables over `{0, 1}`, one extension
/// `T = {(0,0,0), (1,1,0)}`. The closure is `x2 = {0}` (value 1 of x2 is in no
/// tuple); `x0`, `x1` keep both values.
///
/// Tuples are enumerated in lexicographic order over the current domains; a
/// value `a` of `x_i` searches the tuples with `t[i] = a` until one is allowed
/// (one `check` per tuple looked at).
///
/// GAC3, pass 1 (domains `{0,1}^3`):
///   x0 = 0: `(0,0,0)` allowed, 1 check. x0 = 1: `(1,0,0)` no, `(1,0,1)` no,
///   `(1,1,0)` yes, 3 checks. Subtotal 4.
///   x1 = 0: `(0,0,0)` yes, 1 check. x1 = 1: `(0,1,0)` no, `(0,1,1)` no,
///   `(1,1,0)` yes, 3 checks. Subtotal 4.
///   x2 = 0: `(0,0,0)` yes, 1 check. x2 = 1: `(0,0,1)`, `(0,1,1)`, `(1,0,1)`,
///   `(1,1,1)` all no, 4 checks, value removed. Subtotal 5.
///   Pass 1 = 13 checks. A removal happened, so pass 2.
/// GAC3, pass 2 (domains `{0,1} x {0,1} x {0}`: the valid tuples are
///   `(0,0,0), (0,1,0), (1,0,0), (1,1,0)`):
///   x0 = 0: 1 check. x0 = 1: `(1,0,0)` no, `(1,1,0)` yes, 2 checks. Subtotal 3.
///   x1 = 0: 1 check. x1 = 1: `(0,1,0)` no, `(1,1,0)` yes, 2 checks. Subtotal 3.
///   x2 = 0: 1 check. Subtotal 1.
///   Pass 2 = 7 checks, no removal, stop.
/// GAC3 total: 13 + 7 = 20.
///
/// GAC2001 keeps `Last[x_i, a]`, the first tuple found for `(x_i, a)`. A tuple
/// that is still valid (all its values in the current domains) needs no check:
/// it satisfied the relation when it was found, and the relation is pure. Pass 1
/// has no `Last` yet, so it is the same search as GAC3: 13 checks. In pass 2 all
/// six stored `Last` tuples are still valid, so 0 checks.
/// GAC2001 total: 13.
#[test]
fn test_hand_check_counts_gac3_and_gac2001_example_n1() {
    let want = [(GacAlgo::Gac3, 20u64), (GacAlgo::Gac2001, 13)];
    for (algo, total) in want {
        let counters = AcCounters::new();
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x0 = store.add_int_var(Domain::from_values(&[0, 1]));
        let x1 = store.add_int_var(Domain::from_values(&[0, 1]));
        let x2 = store.add_int_var(Domain::from_values(&[0, 1]));
        let tuples = vec![vec![0, 0, 0], vec![1, 1, 0]];
        let mut p = NaryAc::new(
            PropId(0),
            NaryExtension::allowed(&[x0, x1, x2], &tuples),
            algo,
            &mut sm,
        )
        .with_counters(counters.clone());
        assert_ne!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(
            doms_of(&store, &[x0, x1, x2]),
            vec![vec![0, 1], vec![0, 1], vec![0]]
        );
        assert_eq!(counters.checks(), total, "checks {algo:?}");
        assert_eq!(counters.removals(), 1, "removals {algo:?}");
    }
}

/// Example N2 for `Str2`: three variables over `{0, 1, 2}`, `T = {(0,0,0),
/// (0,1,1), (1,1,1), (2,2,0), (2,0,2)}`. Every value has a tuple, so the root
/// call removes nothing and `S` holds the 5 tuples.
///
/// Step 1: remove 1 from x (its tuple `(1,1,1)` goes). Only x changed, so the
/// validity tests are one per tuple of `S`: 5 tests. The remaining tuples
/// `(0,0,0), (0,1,1), (2,2,0), (2,0,2)` support every value of y and z, and
/// x = {0, 2}: no more removal, so the call reports `NoChange` (`Changed`
/// means the call itself removed values; the table shrank, not a domain).
/// Step 2: remove 2 from z (its tuple `(2,0,2)` goes). Only z changed, 4
/// tuples of `S` tested: 4 tests. Supports: x = {0, 2}, y = {0, 1, 2}, z = {0, 1}.
/// No removal: `NoChange`.
/// Step 3: nothing changed, 0 tests.
#[test]
fn test_str2_touches_only_changed_variables_counters() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_values(&[0, 1, 2]));
    let y = store.add_int_var(Domain::from_values(&[0, 1, 2]));
    let z = store.add_int_var(Domain::from_values(&[0, 1, 2]));
    let tuples = vec![
        vec![0, 0, 0],
        vec![0, 1, 1],
        vec![1, 1, 1],
        vec![2, 2, 0],
        vec![2, 0, 2],
    ];
    let counters = AcCounters::new();
    let mut p = NaryAc::new(
        PropId(0),
        NaryExtension::allowed(&[x, y, z], &tuples),
        GacAlgo::Str2,
        &mut sm,
    )
    .with_counters(counters.clone());
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    let root = counters.checks();

    let _ = store.get_int_var_mut(x).remove(1, &mut sm);
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    assert_eq!(
        counters.checks() - root,
        5,
        "x changed: one test per tuple of S"
    );
    assert_eq!(
        doms_of(&store, &[x, y, z]),
        vec![vec![0, 2], vec![0, 1, 2], vec![0, 1, 2]]
    );

    let after_x = counters.checks();
    let _ = store.get_int_var_mut(z).remove(2, &mut sm);
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    assert_eq!(
        counters.checks() - after_x,
        4,
        "z changed: 4 tuples of S, not 3 * 4"
    );
    assert_eq!(
        doms_of(&store, &[x, y, z]),
        vec![vec![0, 2], vec![0, 1, 2], vec![0, 1]]
    );

    let after_z = counters.checks();
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    assert_eq!(
        counters.checks(),
        after_z,
        "nothing changed: nothing touched"
    );
}

/// `checks` of the same walk for `Gac2001` is at most that of `Gac3` (the
/// `Last` pointers never make more calls than the scan from the start). Each
/// constraint is propagated once, from fresh domains, on both algorithms.
#[test]
fn test_gac2001_never_more_checks_than_gac3_on_random_networks() {
    for seed in 0..80u64 {
        let mut rng = Rng::new(seed ^ 0x3131);
        let net = random_nnet(&mut rng, true);
        let mut totals = Vec::new();
        for algo in [GacAlgo::Gac3, GacAlgo::Gac2001] {
            let counters = AcCounters::new();
            let mut sm = Trail::new();
            let mut store = VariableStore::<Trail>::new();
            let vars: Vec<VarId> = net
                .doms
                .iter()
                .map(|d| store.add_int_var(Domain::from_values(d)))
                .collect();
            for (i, (scope, rel)) in net.cons.iter().enumerate() {
                let sv: Vec<VarId> = scope.iter().map(|&j| vars[j]).collect();
                let mut p: Box<dyn Propagator<Trail>> = match rel {
                    NRel::Allowed(t) => Box::new(
                        NaryAc::new(
                            PropId(i as u32),
                            NaryExtension::allowed(&sv, t),
                            algo,
                            &mut sm,
                        )
                        .with_counters(counters.clone()),
                    ),
                    NRel::Forbidden(t) => Box::new(
                        NaryAc::new(
                            PropId(i as u32),
                            NaryExtension::forbidden(&sv, t),
                            algo,
                            &mut sm,
                        )
                        .with_counters(counters.clone()),
                    ),
                    NRel::Closure(..) => continue,
                };
                let _ = p.propagate(&mut sm, &mut store);
            }
            totals.push(counters.checks());
        }
        assert!(
            totals[1] <= totals[0],
            "seed {seed}: Gac2001 {} > Gac3 {}",
            totals[1],
            totals[0]
        );
    }
}

// ---------------------------------------------------------------------------
// Relations outside the hull, NeedsExtension, flags and scope
// ---------------------------------------------------------------------------

#[test]
fn test_tuples_outside_the_hull_are_never_in_the_domain() {
    for algo in GAC_ALL {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_values(&[0, 1]));
        let y = store.add_int_var(Domain::from_values(&[0, 1]));
        let tuples = vec![vec![0, 0], vec![1, 1], vec![9, 9]];
        let mut p = NaryAc::new(
            PropId(0),
            NaryExtension::allowed(&[x, y], &tuples),
            algo,
            &mut sm,
        );
        assert_eq!(
            p.propagate(&mut sm, &mut store),
            PropagResult::NoChange,
            "{algo:?}"
        );
        assert_eq!(
            doms_of(&store, &[x, y]),
            vec![vec![0, 1], vec![0, 1]],
            "{algo:?}"
        );
    }
}

#[test]
fn test_gac_schema_and_str2_need_an_extension() {
    for algo in [GacAlgo::GacSchema, GacAlgo::Str2] {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_range(0, 3));
        let y = store.add_int_var(Domain::from_range(0, 3));
        let r = NaryAc::try_new(
            PropId(0),
            NaryIntension::new(&[x, y], |t: &[i64]| t[0] < t[1]),
            algo,
            &store,
            &mut sm,
        );
        assert!(
            matches!(r, Err(NaryAcError::NeedsExtension { .. })),
            "{algo:?} over an intension"
        );
        // The extension forms are accepted.
        let ok = NaryAc::try_new(
            PropId(1),
            NaryExtension::allowed(&[x, y], &[vec![0, 1]]),
            algo,
            &store,
            &mut sm,
        );
        assert!(ok.is_ok(), "{algo:?} over an extension");
    }
}

#[test]
fn test_nary_ac_flags_and_scope() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, 2));
    let y = store.add_int_var(Domain::from_range(0, 2));
    let z = store.add_int_var(Domain::from_range(0, 2));
    for algo in GAC_ALL {
        let p = NaryAc::new(
            PropId(0),
            NaryExtension::allowed(&[x, y, z], &[vec![0, 0, 0]]),
            algo,
            &mut sm,
        );
        assert!(p.is_idempotent(), "{algo:?}: idempotent");
        assert!(!p.is_stateless(), "{algo:?}: stateful");
        assert_eq!(p.scope(), &[x, y, z][..], "{algo:?}: scope");
    }
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

#[test]
fn test_max_tuples_constant_is_two_to_the_24() {
    assert_eq!(NaryAc::<Trail, NaryExtension>::MAX_TUPLES, 1 << 24);
}

#[test]
fn test_max_search_constant_is_two_to_the_20() {
    assert_eq!(NaryAc::<Trail, NaryExtension>::MAX_SEARCH, 1 << 20);
}

/// A hull product above `MAX_SEARCH` = 2^20 is refused for `Gac3` and
/// `Gac2001`, over an intension and over an extension, and nothing of that
/// size is allocated (the check happens before anything is built).
#[test]
fn test_hull_product_above_max_search_is_refused() {
    for algo in GAC_ANY_RELATION {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        // 1024 * 1025 > 2^20.
        let x = store.add_int_var(Domain::from_range(0, 1023));
        let y = store.add_int_var(Domain::from_range(0, 1024));
        let r = NaryAc::try_new(
            PropId(0),
            NaryIntension::new(&[x, y], |t: &[i64]| t[0] <= t[1]),
            algo,
            &store,
            &mut sm,
        );
        assert!(matches!(r, Err(NaryAcError::TooLarge { .. })), "{algo:?}");
        // A one-tuple table over 12 variables of 10 values: 10^12.
        let vs: Vec<VarId> = (0..12)
            .map(|_| store.add_int_var(Domain::from_range(0, 9)))
            .collect();
        let r = NaryAc::try_new(
            PropId(1),
            NaryExtension::allowed(&vs, &[vec![0; 12]]),
            algo,
            &store,
            &mut sm,
        );
        assert!(matches!(r, Err(NaryAcError::TooLarge { .. })), "{algo:?}");
        // Str2 and GacSchema are not bounded by the hull product.
        for other in [GacAlgo::Str2, GacAlgo::GacSchema] {
            assert!(NaryAc::try_new(
                PropId(2),
                NaryExtension::allowed(&vs, &[vec![0; 12]]),
                other,
                &store,
                &mut sm,
            )
            .is_ok());
        }
    }
}

/// `new` defers the domain limits to the first `propagate`, which panics.
#[test]
#[should_panic(expected = "NaryAc")]
fn test_hull_product_above_max_search_panics_at_first_call_with_new() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let vs: Vec<VarId> = (0..12)
        .map(|_| store.add_int_var(Domain::from_range(0, 9)))
        .collect();
    let mut p = NaryAc::new(
        PropId(0),
        NaryExtension::allowed(&vs, &[vec![0; 12]]),
        GacAlgo::Gac3,
        &mut sm,
    );
    let _ = p.propagate(&mut sm, &mut store);
}

/// Exactly 2^20 is accepted, and the search is lazy: a relation that is
/// always true costs one check per value, and no tuple table is built.
#[test]
fn test_intension_hull_product_at_max_search_is_accepted_and_lazy() {
    for algo in GAC_ANY_RELATION {
        let mut sm = Trail::new();
        let mut store = VariableStore::<Trail>::new();
        let x = store.add_int_var(Domain::from_range(0, 1023));
        let y = store.add_int_var(Domain::from_range(0, 1023));
        let counters = AcCounters::new();
        let mut p = NaryAc::try_new(
            PropId(0),
            NaryIntension::new(&[x, y], |_t: &[i64]| true),
            algo,
            &store,
            &mut sm,
        )
        .unwrap_or_else(|e| panic!("{algo:?}: 2^20 refused: {e:?}"))
        .with_counters(counters.clone());
        assert_eq!(
            p.propagate(&mut sm, &mut store),
            PropagResult::NoChange,
            "{algo:?}"
        );
        assert_eq!(store.get_int_var(x).domain().size(), 1024);
        assert!(counters.checks() <= 2 * 2 * 1024, "{algo:?}");
    }
}

/// `Gac2001`'s `Last` (`arity * sum of hull sizes` words) above 2^24 is
/// refused even when the hull product is within `MAX_SEARCH`; `Gac3`, which
/// keeps nothing, accepts it.
#[test]
fn test_gac2001_last_storage_above_two_to_the_24_is_refused() {
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    // 16 variables: one of 2^20 values and 15 fixed. Product 2^20; Last =
    // 16 * (2^20 + 15) words > 2^24.
    let mut vs = vec![store.add_int_var(Domain::from_range(0, (1 << 20) - 1))];
    vs.extend((0..15).map(|_| store.add_int_var(Domain::from_range(0, 0))));
    let rel = || NaryIntension::new(&vs, |_t: &[i64]| true);
    let r = NaryAc::try_new(PropId(0), rel(), GacAlgo::Gac2001, &store, &mut sm);
    assert!(matches!(r, Err(NaryAcError::TooLarge { .. })));
    assert!(NaryAc::try_new(PropId(1), rel(), GacAlgo::Gac3, &store, &mut sm).is_ok());
}

/// `MAX_TUPLES` extension: 2^24 tuples are accepted, 2^24 + 1 are refused. The
/// tuple vectors are about a gigabyte, so this only runs with `--ignored`.
#[test]
#[ignore = "allocates 2^24 tuples (about 1 GB); run with --ignored"]
fn test_extension_at_and_above_max_tuples() {
    let limit = NaryAc::<Trail, NaryExtension>::MAX_TUPLES as usize;
    let mut sm = Trail::new();
    let mut store = VariableStore::<Trail>::new();
    let x = store.add_int_var(Domain::from_range(0, 4095));
    let y = store.add_int_var(Domain::from_range(0, 4095));
    let tuples: Vec<Vec<i64>> = (0..limit)
        .map(|i| vec![(i % 4096) as i64, (i / 4096) as i64])
        .collect();
    let ok = NaryAc::try_new(
        PropId(0),
        NaryExtension::allowed(&[x, y], &tuples),
        GacAlgo::Str2,
        &store,
        &mut sm,
    );
    assert!(ok.is_ok(), "2^24 tuples must be accepted");
    let mut more = tuples;
    // Every pair of the hulls is already a tuple (and duplicates are one
    // tuple): the extra one is outside them.
    more.push(vec![4096, 0]);
    let r = NaryAc::try_new(
        PropId(1),
        NaryExtension::allowed(&[x, y], &more),
        GacAlgo::Str2,
        &store,
        &mut sm,
    );
    assert!(
        matches!(r, Err(NaryAcError::TooLarge { .. })),
        "2^24 + 1 tuples"
    );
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

fn no_alloc_rounds<S: StateManager + Default>(algo: GacAlgo) {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let x = store.add_int_var(Domain::from_range(0, 5));
    let y = store.add_int_var(Domain::from_range(0, 5));
    let z = store.add_int_var(Domain::from_range(0, 5));
    let mut tuples = Vec::new();
    for a in 0i64..6 {
        for b in 0i64..6 {
            if (a + 2 * b) % 3 != 0 {
                tuples.push(vec![a, b, (a * b) % 6]);
            }
        }
    }
    let mut p = NaryAc::new(
        PropId(0),
        NaryExtension::allowed(&[x, y, z], &tuples),
        algo,
        &mut sm,
    );
    let _ = p.propagate(&mut sm, &mut store);
    let mut measured = 0u64;
    for round in 0..60u64 {
        sm.push();
        let v = (round % 5) as i64 + 1;
        let w = (round % 4) as i64;
        let _ = store.get_int_var_mut(x).update_max(v, &mut sm);
        let _ = store.get_int_var_mut(y).update_min(w, &mut sm);
        let before = allocs();
        let _ = p.propagate(&mut sm, &mut store);
        let after = allocs();
        // The bounds cycle every 20 rounds (lcm of 5 and 4): the warm-up
        // covers one full cycle, so the state manager's trail has reached
        // its deepest level (round 15 is the first to trail x, y and z).
        if round >= 20 {
            measured += after - before;
        }
        sm.pop();
    }
    assert_eq!(measured, 0, "{algo:?}: propagate allocated after warm-up");
}

#[test]
fn test_no_allocation_after_first_call_trailing() {
    for algo in GAC_ALL {
        no_alloc_rounds::<Trail>(algo);
    }
}

#[test]
fn test_no_allocation_after_first_call_copying() {
    for algo in GAC_ALL {
        no_alloc_rounds::<Cp>(algo);
    }
}

// ---------------------------------------------------------------------------
// Rebuilds after a pop above the first call keep the full table
// ---------------------------------------------------------------------------

/// First call below the root on narrowed hulls, `pop` to the root, then a
/// propagation on the wider domains: the tuples outside the first hulls must
/// still be there (allowed: they are supports; forbidden: they are refused).
fn rebuild_after_pop<S: StateManager + Default>(algo: GacAlgo, allowed: bool) -> Vec<Vec<i64>> {
    let mut sm = S::default();
    let mut st = VariableStore::<S>::new();
    let x = st.add_int_var(Domain::from_range(0, 1));
    let y = st.add_int_var(Domain::from_range(0, 1));
    let z = st.add_int_var(Domain::from_range(0, 1));
    let rel = if allowed {
        NaryExtension::allowed(&[x, y, z], &[vec![0, 0, 0], vec![1, 1, 1]])
    } else {
        NaryExtension::forbidden(&[x, y, z], &[vec![1, 1, 1]])
    };
    let mut p = NaryAc::new(PropId(0), rel, algo, &mut sm);
    sm.push();
    let _ = st.get_int_var_mut(x).remove(1, &mut sm);
    assert_ne!(
        p.propagate(&mut sm, &mut st),
        PropagResult::Failure,
        "{algo:?}"
    );
    sm.pop();
    sm.push();
    let _ = st.get_int_var_mut(y).remove(0, &mut sm);
    if !allowed {
        let _ = st.get_int_var_mut(z).remove(0, &mut sm);
    }
    if p.propagate(&mut sm, &mut st) == PropagResult::Failure {
        return Vec::new();
    }
    let out = doms_of(&st, &[x, y, z]);
    sm.pop();
    out
}

#[test]
fn test_rebuild_after_pop_above_first_call_keeps_the_full_table() {
    for algo in GAC_ALL {
        let want_allowed = vec![vec![1], vec![1], vec![1]];
        let want_forbidden = vec![vec![0], vec![1], vec![1]];
        assert_eq!(
            rebuild_after_pop::<Trail>(algo, true),
            want_allowed,
            "{algo:?}"
        );
        assert_eq!(
            rebuild_after_pop::<Cp>(algo, true),
            want_allowed,
            "{algo:?}"
        );
        assert_eq!(
            rebuild_after_pop::<Trail>(algo, false),
            want_forbidden,
            "{algo:?}"
        );
        assert_eq!(
            rebuild_after_pop::<Cp>(algo, false),
            want_forbidden,
            "{algo:?}"
        );
    }
}

/// The same through `Solver::solve_with_fixed` (the LNS entry point): the
/// first solve lays the constraint out below the root.
#[test]
fn test_solve_with_fixed_twice_keeps_the_full_table() {
    for algo in GAC_ALL {
        let mut s = Solver::<Trail>::new();
        s.add_property(PropFifo::new());
        let x = s.add_int_var(Domain::from_range(0, 1));
        let y = s.add_int_var(Domain::from_range(0, 1));
        let z = s.add_int_var(Domain::from_range(0, 1));
        let rel = NaryExtension::allowed(&[x, y, z], &[vec![0, 0, 0], vec![1, 1, 1]]);
        let c = NaryAc::new(PropId(0), rel, algo, s.state_manager_mut());
        s.add_constraint(c);
        let vals = |a: &Option<yanju_core::variables::Assignment>| {
            a.as_ref().map(|a| [a[&x], a[&y], a[&z]])
        };
        let a = s.solve_with_fixed(&[(x, 0)]);
        assert_eq!(vals(&a.solution), Some([0, 0, 0]), "{algo:?}");
        let b = s.solve_with_fixed(&[(x, 1)]);
        assert_eq!(vals(&b.solution), Some([1, 1, 1]), "{algo:?}");
        assert_eq!(s.solve_all(|_| {}).stats.solutions_found, 2, "{algo:?}");

        let mut s = Solver::<Trail>::new();
        s.add_property(PropFifo::new());
        let x = s.add_int_var(Domain::from_range(0, 1));
        let y = s.add_int_var(Domain::from_range(0, 1));
        let z = s.add_int_var(Domain::from_range(0, 1));
        let rel = NaryExtension::forbidden(&[x, y, z], &[vec![1, 1, 1]]);
        let c = NaryAc::new(PropId(0), rel, algo, s.state_manager_mut());
        s.add_constraint(c);
        assert!(s.solve_with_fixed(&[(x, 0)]).solution.is_some(), "{algo:?}");
        let b = s.solve_with_fixed(&[(x, 1), (y, 1), (z, 1)]);
        assert!(b.solution.is_none(), "{algo:?}");
        assert_eq!(s.solve_all(|_| {}).stats.solutions_found, 7, "{algo:?}");
    }
}

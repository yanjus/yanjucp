// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Shared helpers of the `fim_*` integration tests: solver configurations,
//! a static-order heuristic, brute-force itemset enumeration, fixtures.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use yanju_core::variables::{Variable, VariableStore};
use yanju_core::{
    BranchingHeuristic, CopyingStateManager, Decision, DecisionKind, SearchControl, Solver,
    StateManager, TrailingStateManager, VarId,
};
use yanju_mining::data::{Format, TransactionDb};
use yanju_propagators::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};

/// Consistency algorithm of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    Default,
    PropFifo,
    VarFifoStamped,
    PropCounterLifo,
    PropCyclicSweep,
}

pub const ALGOS: [Algo; 5] = [
    Algo::Default,
    Algo::PropFifo,
    Algo::VarFifoStamped,
    Algo::PropCounterLifo,
    Algo::PropCyclicSweep,
];

/// Branching of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branching {
    /// Solver default: first unfixed variable (by id), min value.
    Default,
    /// Items by ascending support, value 0 first (OscaR `binaryStatic`).
    SupportOrder,
}

/// Static variable order, smallest value first (a test-local stand-in for
/// yanju-search's `StaticOrder`). Falls back to any unfixed variable.
pub struct StaticOrder {
    pub order: Vec<VarId>,
}

impl<S: StateManager> BranchingHeuristic<S> for StaticOrder {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        self.order
            .iter()
            .map(|&v| vars.get_int_var(v))
            .chain(vars.int_vars())
            .find(|x| !x.is_fixed())
            .map(|x| Decision {
                var_id: x.id(),
                value: x.min(),
                kind: DecisionKind::Assign,
            })
    }
}

/// A fresh solver with the given consistency algorithm installed (before
/// any constraint is posted).
pub fn solver<S: StateManager + Default>(algo: Algo) -> Solver<S> {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::new()),
        Algo::PropCounterLifo => s.add_property(PropCounterLifo::new()),
        Algo::PropCyclicSweep => s.add_property(PropCyclicSweep::new()),
    }
    s
}

/// What a model reports per solution.
pub type Sol = (Vec<u32>, Option<i64>);

/// Item variables and an optional extra variable reported per solution.
pub type Built = (Vec<VarId>, Option<VarId>);

/// A model-building closure for one state manager.
pub type BuildFn<'a, S> = &'a dyn Fn(&mut Solver<S>) -> Built;

/// Build a model with `build` (returns item vars and optional extra var to
/// report), enumerate every solution, return them sorted. Panics on a
/// duplicate solution (each pattern must be found exactly once).
pub fn enumerate<S: StateManager + Default>(
    algo: Algo,
    branching: Branching,
    db: &TransactionDb,
    build: BuildFn<'_, S>,
) -> Vec<Sol> {
    let mut s = solver::<S>(algo);
    let (items, extra) = build(&mut s);
    if branching == Branching::SupportOrder {
        s.set_branching(StaticOrder {
            order: yanju_mining::fim::support_order_vars(&items, db),
        });
    }
    let mut sols = Vec::new();
    s.solve_all_with(|store| {
        sols.push((
            yanju_mining::fim::itemset(store, &items),
            extra.map(|v| store.get_int_var(v).min()),
        ));
        SearchControl::Continue
    });
    let n = sols.len();
    sols.sort();
    sols.dedup();
    assert_eq!(n, sols.len(), "a pattern was enumerated twice");
    sols
}

/// Run `enumerate` on both state managers, every algorithm and both
/// branchings; assert they all agree and return the common result.
pub fn enumerate_everywhere(
    db: &TransactionDb,
    build_t: BuildFn<'_, TrailingStateManager>,
    build_c: BuildFn<'_, CopyingStateManager>,
) -> Vec<Sol> {
    let reference = enumerate(Algo::Default, Branching::Default, db, build_t);
    for algo in ALGOS {
        for br in [Branching::Default, Branching::SupportOrder] {
            let t = enumerate(algo, br, db, build_t);
            assert_eq!(t, reference, "Trailing {algo:?} {br:?}");
            let c = enumerate(algo, br, db, build_c);
            assert_eq!(c, reference, "Copying {algo:?} {br:?}");
        }
    }
    reference
}

/// Generic over the state manager: implement once, run everywhere.
pub trait ModelBuilder {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>);
}

pub fn run_everywhere<B: ModelBuilder>(db: &TransactionDb, b: &B) -> Vec<Sol> {
    enumerate_everywhere(db, &|s| b.build(s), &|s| b.build(s))
}

// ---- brute force ----

/// Support of every itemset over items `1..n_items` (bitmask enumeration).
pub fn all_supports(db: &TransactionDb) -> BTreeMap<Vec<u32>, usize> {
    let n = db.n_items() - 1;
    assert!(n <= 16, "brute force over {n} items");
    let mut out = BTreeMap::new();
    for mask in 0u32..(1 << n) {
        let set: Vec<u32> = (0..n as u32)
            .filter(|b| mask & (1 << b) != 0)
            .map(|b| b + 1)
            .collect();
        let sup = db
            .transactions()
            .iter()
            .filter(|t| set.iter().all(|i| t.binary_search(i).is_ok()))
            .count();
        out.insert(set, sup);
    }
    out
}

/// True if no item outside `set` occurs in every transaction covering it.
pub fn is_closed(db: &TransactionDb, set: &[u32]) -> bool {
    let cover: Vec<&[u32]> = db
        .transactions()
        .iter()
        .filter(|t| set.iter().all(|i| t.binary_search(i).is_ok()))
        .map(|t| &**t)
        .collect();
    (1..db.n_items() as u32)
        .filter(|i| !set.contains(i))
        .all(|i| !cover.iter().all(|t| t.binary_search(&i).is_ok()))
}

pub fn bf_frequent(db: &TransactionDb, minsup: usize) -> Vec<Sol> {
    all_supports(db)
        .into_iter()
        .filter(|&(_, s)| s >= minsup)
        .map(|(k, _)| (k, None))
        .collect()
}

pub fn bf_closed(db: &TransactionDb, minsup: usize) -> Vec<Sol> {
    all_supports(db)
        .into_iter()
        .filter(|(k, s)| *s >= minsup && is_closed(db, k))
        .map(|(k, _)| (k, None))
        .collect()
}

/// Itemsets with support in `lo..=hi`, reported with their support.
pub fn bf_cover_size(db: &TransactionDb, lo: usize, hi: usize) -> Vec<Sol> {
    all_supports(db)
        .into_iter()
        .filter(|&(_, s)| s >= lo && s <= hi)
        .map(|(k, s)| (k, Some(s as i64)))
        .collect()
}

pub fn bf_cover_closure(db: &TransactionDb, lo: usize, hi: usize) -> Vec<Sol> {
    all_supports(db)
        .into_iter()
        .filter(|(k, s)| *s >= lo && *s <= hi && is_closed(db, k))
        .map(|(k, s)| (k, Some(s as i64)))
        .collect()
}

// ---- fixtures ----

pub fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn fixture(name: &str) -> TransactionDb {
    Format::Tdb
        .read_path(fixture_path(name))
        .unwrap()
        .into_transactions()
        .unwrap()
}

/// Parse an SPMF / OscaR solution file (`"1 2 3 #SUP: 2"` per line) into
/// `(itemset, support)` pairs, sorted.
pub fn parse_solutions(text: &str) -> Vec<(Vec<u32>, usize)> {
    let mut v: Vec<(Vec<u32>, usize)> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (set, sup) = l.split_once("#SUP:").unwrap();
            let mut set: Vec<u32> = set.split_whitespace().map(|x| x.parse().unwrap()).collect();
            set.sort_unstable();
            (set, sup.trim().parse().unwrap())
        })
        .collect();
    v.sort();
    v
}

pub fn set_of(sols: &[Sol]) -> BTreeSet<Vec<u32>> {
    sols.iter().map(|(k, _)| k.clone()).collect()
}

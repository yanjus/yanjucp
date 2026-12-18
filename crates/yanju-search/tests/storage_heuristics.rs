// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Heuristics and strategies on Discrete domains.
//!
//! 1. Same values, forced Bitset vs forced Discrete storage: the solver,
//!    every propagator and every heuristic must behave identically.
//! 2. Every value multiplied by a huge `K`: an isomorphic model whose domains
//!    only fit as Discrete universes (`DomainStorage::Auto` picks it). Every
//!    built-in heuristic depends only on value order, domain sizes and
//!    failures, so with relabelling-invariant propagators (Régin's GAC
//!    `AllDifferent`, linear sums) the search is identical node for node.
//!    (The value-elimination `AllDifferent` is *not* used here: its cheap
//!    pigeonhole test looks at the span `max - min`, which scaling changes.)
//!
//! Every value a heuristic chooses must be a real domain value (never a rank).

use std::collections::HashMap;
use yanju_core::{
    domain::{Domain, DomainStorage},
    solver::{SolveConfig, SolveStatus, Solver},
    state::TrailingStateManager,
    variables::{PropId, VarId, VariableStore},
    BranchingHeuristic, Decision, DecisionImpact,
};
use yanju_propagators::{AllDiffLevel, AllDifferent, WeightedSum};
use yanju_search::{
    heuristics::{ImpactBased, RandomVal, RandomVar},
    strategies::{LnsStrategy, RestartStrategy},
    DomDeg, DomWDeg, FirstFail,
};

type SM = TrailingStateManager;
const K: i64 = 1_000_000_000_000;

/// How a model is built: value scale, storage, `AllDifferent` level.
#[derive(Clone, Copy, Debug)]
struct Variant {
    scale: i64,
    storage: DomainStorage,
    level: AllDiffLevel,
}

const DENSE: Variant = Variant {
    scale: 1,
    storage: DomainStorage::Bitset,
    level: AllDiffLevel::ValueElim,
};
const SPARSE: Variant = Variant {
    scale: 1,
    storage: DomainStorage::Discrete,
    level: AllDiffLevel::ValueElim,
};
const DENSE_GAC: Variant = Variant {
    scale: 1,
    storage: DomainStorage::Bitset,
    level: AllDiffLevel::Domain,
};
const SPREAD_GAC: Variant = Variant {
    scale: K,
    storage: DomainStorage::Auto,
    level: AllDiffLevel::Domain,
};

/// The two comparisons of the module docs.
const PAIRS: [(Variant, Variant); 2] = [(DENSE, SPARSE), (DENSE_GAC, SPREAD_GAC)];

fn dom(lo: i64, hi: i64, v: Variant) -> Domain {
    let vals: Vec<i64> = (lo..=hi).map(|k| k * v.scale).collect();
    let d = Domain::try_from_values_with_storage(&vals, v.storage).unwrap();
    let want = match (v.storage, v.scale) {
        (DomainStorage::Auto, 1) => DomainStorage::Bitset,
        (DomainStorage::Auto, _) => DomainStorage::Discrete,
        (s, _) => s,
    };
    assert_eq!(d.storage(), want);
    d
}

/// n-queens (rows `q`, diagonals `d1 = q + i`, `d2 = q - i`); returns the
/// solver and the row variables.
fn queens(n: usize, v: Variant) -> (Solver<SM>, Vec<VarId>) {
    let mut s = Solver::<SM>::new();
    let n_i = n as i64;
    let q: Vec<_> = (0..n).map(|_| s.add_int_var(dom(1, n_i, v))).collect();
    let d1: Vec<_> = (0..n_i)
        .map(|i| s.add_int_var(dom(1 + i, n_i + i, v)))
        .collect();
    let d2: Vec<_> = (0..n_i)
        .map(|i| s.add_int_var(dom(1 - i, n_i - i, v)))
        .collect();
    let mut next = 0u32;
    let mut pid = || {
        next += 1;
        PropId(next - 1)
    };
    for vars in [&q, &d1, &d2] {
        s.add_constraint(AllDifferent::with_level(pid(), vars.clone(), v.level));
    }
    for i in 0..n {
        let off = i as i64 * v.scale;
        s.add_constraint(WeightedSum::new(
            pid(),
            vec![q[i], d1[i]],
            vec![1, -1],
            -off,
        ));
        s.add_constraint(WeightedSum::new(pid(), vec![q[i], d2[i]], vec![1, -1], off));
    }
    (s, q)
}

type Make = fn(&Solver<SM>) -> Box<dyn BranchingHeuristic<SM>>;

fn heuristics() -> Vec<(&'static str, Make)> {
    vec![
        ("FirstFail", |_| Box::new(FirstFail)),
        ("DomDeg", |s| {
            let mut deg: HashMap<VarId, usize> = HashMap::new();
            for (_, scope) in s.constraint_scopes() {
                for &v in scope {
                    *deg.entry(v).or_default() += 1;
                }
            }
            Box::new(DomDeg::new(deg))
        }),
        ("DomWDeg", |s| {
            Box::new(DomWDeg::from_scopes(s.constraint_scopes()))
        }),
        ("RandomVar", |_| Box::new(RandomVar::new(42))),
        ("RandomVal", |_| Box::new(RandomVal::new(FirstFail, 7))),
        ("ImpactBased", |_| Box::new(ImpactBased::new())),
    ]
}

/// Forwards to a boxed heuristic and checks every chosen value.
struct Checked(Box<dyn BranchingHeuristic<SM>>);
impl BranchingHeuristic<SM> for Checked {
    fn next_decision(&mut self, vars: &VariableStore<SM>, sm: &SM) -> Option<Decision> {
        let d = self.0.next_decision(vars, sm)?;
        assert!(vars.get_int_var(d.var_id).contains(d.value), "{d:?}");
        Some(d)
    }
    fn on_failure(&mut self, p: Option<PropId>, d: Option<&Decision>) {
        self.0.on_failure(p, d);
    }
    fn wants_impacts(&self) -> bool {
        self.0.wants_impacts()
    }
    fn on_decision_impact(&mut self, d: &Decision, i: DecisionImpact) {
        self.0.on_decision_impact(d, i);
    }
    fn on_restart(&mut self) {
        self.0.on_restart();
    }
}

/// `(nodes, backtracks, sorted unscaled solutions)` of a full enumeration.
fn enumerate(n: usize, v: Variant, make: Make) -> (u64, u64, Vec<Vec<i64>>) {
    let (mut s, q) = queens(n, v);
    let h = make(&s);
    s.set_branching(Checked(h));
    let mut sols = Vec::new();
    let r = s.solve_all(|a| sols.push(q.iter().map(|x| a[x] / v.scale).collect::<Vec<_>>()));
    sols.sort();
    (r.stats.nodes, r.stats.backtracks, sols)
}

#[test]
fn test_every_heuristic_searches_identically_on_discrete_domains() {
    for (name, make) in heuristics() {
        for (a, b) in PAIRS {
            let x = enumerate(7, a, make);
            assert_eq!(x.2.len(), 40, "{name}");
            assert_eq!(enumerate(7, b, make), x, "{name}: {a:?} vs {b:?}");
        }
    }
}

#[test]
fn test_restart_strategy_is_identical_on_discrete_domains() {
    let run = |v: Variant| {
        let (mut s, q) = queens(10, v);
        let h = DomWDeg::from_scopes(s.constraint_scopes());
        s.set_branching(Checked(Box::new(h)));
        let r = RestartStrategy::luby(5).solve(&mut s);
        assert_eq!(r.status, SolveStatus::Sat);
        let sol = r.solution.unwrap();
        (
            r.stats.nodes,
            q.iter().map(|x| sol[x] / v.scale).collect::<Vec<_>>(),
        )
    };
    for (a, b) in PAIRS {
        assert_eq!(run(a), run(b), "{a:?} vs {b:?}");
    }
}

/// `o = x0 + 2·x1 - x2` with `x` all-different over `{k·scale}`: minimise
/// `o` (the bound `o < incumbent` lands in holes of a Discrete universe).
fn objective_model(v: Variant) -> (Solver<SM>, VarId) {
    let mut s = Solver::<SM>::new();
    let x: Vec<_> = (0..4).map(|_| s.add_int_var(dom(-3, 4, v))).collect();
    let o = s.add_int_var(dom(-20, 20, v));
    s.add_constraint(AllDifferent::with_level(PropId(0), x.clone(), v.level));
    s.add_constraint(WeightedSum::new(
        PropId(1),
        vec![x[0], x[1], x[2], o],
        vec![1, 2, -1, -1],
        0,
    ));
    s.set_branching(Checked(Box::new(FirstFail)));
    (s, o)
}

#[test]
fn test_minimize_and_lns_on_discrete_objective() {
    let bnb = |v: Variant| {
        let (mut s, o) = objective_model(v);
        let r = s.minimize(o);
        assert_eq!(r.status, SolveStatus::Sat);
        (r.objective_value.unwrap() / v.scale, r.stats.nodes)
    };
    let lns = |v: Variant| {
        let (mut s, o) = objective_model(v);
        s.set_config(SolveConfig {
            node_limit: Some(5_000),
            ..SolveConfig::default()
        });
        let r = LnsStrategy::new(0.5, 20).solve(&mut s, o);
        assert_eq!(r.status, SolveStatus::Sat);
        (r.objective_value.unwrap() / v.scale, r.stats.nodes)
    };
    for (a, b) in PAIRS {
        let dense = bnb(a);
        // x1 = -3, x0 = -2, x2 = 4.
        assert_eq!(dense.0, -2 - 2 * 3 - 4);
        assert_eq!(bnb(b), dense, "{a:?} vs {b:?}");
        assert_eq!(lns(b), lns(a), "{a:?} vs {b:?}");
    }
}

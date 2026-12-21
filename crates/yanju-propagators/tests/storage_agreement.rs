// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Full-search agreement between domain storages: n-queens solved with every
//! AC-x algorithm, both `AllDifferent` levels and both state managers must
//! visit the same nodes and find the same solutions whether its domains are
//! Bitsets or Discrete universes. With Régin's GAC `AllDifferent` (which only
//! cares about value identity) the same holds after scaling every value by a
//! huge factor `K` (an isomorphic model whose domains only fit as Discrete);
//! the value-elimination level is excluded from that comparison because its
//! cheap pigeonhole test looks at the span `max - min`, which scaling changes
//! (sound, but weaker on spread-out values).

use yanju_core::{
    domain::{Domain, DomainStorage},
    solver::Solver,
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::PropId,
    ConsistencyAlgorithm,
};
use yanju_propagators::{
    AllDiffLevel, AllDifferent, PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped,
    WeightedSum,
};

/// Values are `k·scale` for `k` in `lo..=hi`.
fn dom(lo: i64, hi: i64, scale: i64, storage: DomainStorage) -> Domain {
    let vals: Vec<i64> = (lo..=hi).map(|k| k * scale).collect();
    Domain::try_from_values_with_storage(&vals, storage).expect("fits")
}

/// `(solutions, nodes, backtracks, sorted solutions as unscaled rows)`.
type Outcome = (u64, u64, u64, Vec<Vec<i64>>);

/// n-queens as in `integration_test.rs` (rows `q`, diagonals `d1 = q + i`,
/// `d2 = q - i`, channelled by `WeightedSum`), every value multiplied by
/// `scale`. Default (min value, input order) branching.
fn queens<S: StateManager + Default, A: ConsistencyAlgorithm<S> + 'static>(
    n: usize,
    scale: i64,
    storage: DomainStorage,
    level: AllDiffLevel,
    algo: A,
) -> Outcome {
    let mut s = Solver::<S>::new();
    let n_i = n as i64;
    let q: Vec<_> = (0..n)
        .map(|_| s.add_int_var(dom(1, n_i, scale, storage)))
        .collect();
    let d1: Vec<_> = (0..n as i64)
        .map(|i| s.add_int_var(dom(1 + i, n_i + i, scale, storage)))
        .collect();
    let d2: Vec<_> = (0..n as i64)
        .map(|i| s.add_int_var(dom(1 - i, n_i - i, scale, storage)))
        .collect();
    s.add_property(algo);
    let mut next = 0u32;
    let mut pid = || {
        next += 1;
        PropId(next - 1)
    };
    for vars in [&q, &d1, &d2] {
        s.add_constraint(AllDifferent::with_level(pid(), vars.clone(), level));
    }
    for i in 0..n {
        let off = i as i64 * scale;
        s.add_constraint(WeightedSum::new(
            pid(),
            vec![q[i], d1[i]],
            vec![1, -1],
            -off,
        ));
        s.add_constraint(WeightedSum::new(pid(), vec![q[i], d2[i]], vec![1, -1], off));
    }
    let mut sols = Vec::new();
    let res = s.solve_all(|a| sols.push(q.iter().map(|x| a[x] / scale).collect::<Vec<_>>()));
    sols.sort();
    (
        res.stats.solutions_found,
        res.stats.nodes,
        res.stats.backtracks,
        sols,
    )
}

fn all_algos<S: StateManager + Default>(
    n: usize,
    scale: i64,
    storage: DomainStorage,
    level: AllDiffLevel,
) -> Vec<Outcome> {
    vec![
        queens::<S, _>(n, scale, storage, level, PropFifo::new()),
        queens::<S, _>(n, scale, storage, level, VarFifoStamped::new()),
        queens::<S, _>(n, scale, storage, level, PropCounterLifo::new()),
        queens::<S, _>(n, scale, storage, level, PropCyclicSweep::new()),
    ]
}

fn agree<S: StateManager + Default>(n: usize, solutions: u64) {
    const K: i64 = 1_000_000_000_000;
    for level in [AllDiffLevel::ValueElim, AllDiffLevel::Domain] {
        let dense = all_algos::<S>(n, 1, DomainStorage::Bitset, level);
        assert_eq!(dense[0].0, solutions, "n={n} {level:?}");
        let sparse = all_algos::<S>(n, 1, DomainStorage::Discrete, level);
        assert_eq!(dense, sparse, "n={n} {level:?}: Bitset vs Discrete");
        if level == AllDiffLevel::Domain {
            let spread = all_algos::<S>(n, K, DomainStorage::Auto, level);
            assert_eq!(dense, spread, "n={n} {level:?}: values ×{K}");
        }
    }
}

#[test]
fn test_n_queens_search_is_identical_for_both_storages_trailing() {
    agree::<TrailingStateManager>(6, 4);
    agree::<TrailingStateManager>(8, 92);
}

#[test]
fn test_n_queens_search_is_identical_for_both_storages_copying() {
    agree::<CopyingStateManager>(6, 4);
    agree::<CopyingStateManager>(7, 40);
}

#[test]
fn test_scaled_queens_domains_are_discrete() {
    let d = dom(1, 8, 1_000_000_000_000, DomainStorage::Auto);
    assert_eq!(d.storage(), DomainStorage::Discrete);
    assert_eq!(
        dom(1, 8, 1, DomainStorage::Auto).storage(),
        DomainStorage::Bitset
    );
}

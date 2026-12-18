// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ItemsetPatternVar` + `MinSupport` + `PatternBranching`:
//! * domain and kernel invariants under random updates and restores, on
//!   both state managers;
//! * frequent itemsets (with their supports) equal a brute-force
//!   enumeration on the fixtures and on random databases, with every
//!   consistency algorithm, both state managers, every selector and both
//!   branch orders;
//! * with the same item order and branch order, the pattern-variable model
//!   explores exactly the search tree of the native-variable `Fim` model
//!   (same node and backtrack counts): the abstraction changes the
//!   representation, not the search.

mod fim_common;

use fim_common::*;
use proptest::prelude::*;
use yanju_core::{
    CopyingStateManager, SearchControl, Solver, StateManager, StructVar, TrailingStateManager,
};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_itemset_var, itemset_of, post_min_support, ItemsetPatternVar, PatternBranching, PatternVar,
    Selector,
};
mod common;
use common::gen::tdb;

type Pv<S> = ItemsetPatternVar<S>;

/// Frequent itemsets with their supports, by brute force.
fn bf(db: &TransactionDb, minsup: usize) -> Vec<Sol> {
    all_supports(db)
        .into_iter()
        .filter(|&(_, s)| s >= minsup)
        .map(|(k, s)| (k, Some(s as i64)))
        .collect()
}

/// Enumerate the frequent itemsets with the pattern-variable model; each is
/// reported with the cover size of the fixed variable. Returns the sorted
/// solutions and the (nodes, backtracks) counts. Panics on a duplicate.
fn pv<S: StateManager + Default>(
    algo: Algo,
    selector: Selector,
    commit_first: bool,
    db: &TransactionDb,
    minsup: usize,
) -> (Vec<Sol>, u64, u64) {
    let mut s = solver::<S>(algo);
    let p = add_itemset_var(&mut s, db);
    post_min_support::<S, Pv<S>>(&mut s, p, minsup);
    let b = PatternBranching::<Pv<S>>::new(p, selector);
    if commit_first {
        s.set_branching(b);
    } else {
        s.set_branching(b.refute_first());
    }
    let mut sols = Vec::new();
    let r = s.solve_all_with(|store| {
        let v = store.struct_var::<Pv<S>>(p).unwrap();
        assert!(v.is_fixed());
        sols.push((itemset_of(store, p), Some(v.cover_size() as i64)));
        SearchControl::Continue
    });
    let n = sols.len();
    sols.sort();
    sols.dedup();
    assert_eq!(n, sols.len(), "an itemset was enumerated twice");
    (sols, r.stats.nodes, r.stats.backtracks)
}

/// Every configuration agrees with the brute force.
fn check_all(db: &TransactionDb, minsup: usize) {
    let want = bf(db, minsup);
    let order = fim::support_order(db);
    for algo in ALGOS {
        for sel in [
            Selector::Smallest,
            Selector::Static(order.clone()),
            Selector::MinExtensionSupport,
        ] {
            for commit_first in [true, false] {
                let t = pv::<TrailingStateManager>(algo, sel.clone(), commit_first, db, minsup);
                assert_eq!(t.0, want, "Trailing {algo:?} {sel:?} {commit_first}");
                let c = pv::<CopyingStateManager>(algo, sel.clone(), commit_first, db, minsup);
                assert_eq!(c.0, want, "Copying {algo:?} {sel:?} {commit_first}");
                assert_eq!((t.1, t.2), (c.1, c.2), "same tree on both managers");
            }
        }
    }
}

/// The native-variable `Fim` model with the support order, value 0 first
/// (OscaR `binaryStatic`): (nodes, backtracks).
fn nv_fim_tree(db: &TransactionDb, minsup: usize) -> (u64, u64) {
    let mut s = solver::<TrailingStateManager>(Algo::Default);
    let items = fim::add_item_vars(&mut s, db);
    fim::post_fim(&mut s, &items, minsup, db).unwrap();
    s.set_branching(StaticOrder {
        order: fim::support_order_vars(&items, db),
    });
    let r = s.solve_all_with(|_| SearchControl::Continue);
    (r.stats.nodes, r.stats.backtracks)
}

/// Same item order, exclude first: the pattern-variable tree equals the
/// native-variable one.
fn check_same_tree(db: &TransactionDb, minsup: usize) {
    let (_, nodes, fails) = pv::<TrailingStateManager>(
        Algo::Default,
        Selector::Static(fim::support_order(db)),
        false,
        db,
        minsup,
    );
    assert_eq!((nodes, fails), nv_fim_tree(db, minsup), "minsup {minsup}");
}

#[test]
fn fixtures_every_minsup() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        for minsup in 0..=db.n_trans() + 1 {
            check_all(&db, minsup);
            check_same_tree(&db, minsup);
        }
    }
}

#[test]
fn degenerate_databases() {
    let empty = TransactionDb::new(vec![]).unwrap();
    assert_eq!(empty.n_items(), 1);
    for minsup in 0..=1 {
        check_all(&empty, minsup);
    }
    let blank = TransactionDb::with_n_items(vec![vec![], vec![]], Some(3)).unwrap();
    for minsup in 0..=3 {
        check_all(&blank, minsup);
    }
}

/// The variable's own operations: epsilon, errors, bulk operations, the
/// decision interface and the change counter.
#[test]
fn itemset_var_operations() {
    let db = fixture("contextPasquier99.txt");
    let mut sm = TrailingStateManager::new();
    let mut v = Pv::new(&db, &mut sm);
    let n = db.n_items() as u32;
    assert!(v.is_excluded(0) && !v.is_candidate(0));
    assert_eq!(v.candidates().len(), (n - 1) as usize);
    assert_eq!(v.cover_size(), db.n_trans());
    assert!(v.can_terminate() && !v.is_fixed());
    let c0 = v.changes();
    use yanju_core::PropagResult::*;
    assert_eq!(v.require(1, &mut sm), Changed);
    assert_eq!(v.require(1, &mut sm), NoChange);
    assert_eq!(v.exclude(1, &mut sm), Failure);
    assert_eq!(v.require(0, &mut sm), Failure); // epsilon
    assert_eq!(v.require(n + 5, &mut sm), Failure); // not an item
    assert_eq!(v.exclude(n + 5, &mut sm), NoChange);
    assert_eq!(v.cover_size(), db.item_support(1));
    assert_eq!(v.changes(), c0 + 1);
    // Decision interface: op 0 = require / exclude; anything else fails.
    assert_eq!(v.apply(0, 2, false, &mut sm), Changed);
    assert!(v.is_excluded(2));
    assert_eq!(v.apply(7, 3, true, &mut sm), Failure);
    assert_eq!(v.apply(0, -1, true, &mut sm), Failure);
    sm.push();
    assert_eq!(v.exclude_all(&mut sm), Changed);
    assert!(v.is_fixed() && v.required() == [1]);
    sm.pop();
    sm.push();
    assert_eq!(v.require_all(&mut sm), Changed);
    assert!(v.is_fixed() && v.excluded().len() == 2);
    assert_eq!(v.cover_size(), v.support_lower_bound());
    sm.pop();
    assert_eq!(v.cover_size(), db.item_support(1));
    assert!(!v.is_fixed());
}

/// Snapshot of the semantic state: (required, possible, excluded) sorted,
/// cover as sorted transaction ids.
type State = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<usize>);

fn state<S: StateManager>(v: &Pv<S>) -> State {
    let sorted = |s: &[u32]| {
        let mut x = s.to_vec();
        x.sort_unstable();
        x
    };
    let mut cover: Vec<usize> = v.cover().iter().collect();
    cover.sort_unstable();
    (
        sorted(v.required()),
        sorted(v.possible()),
        sorted(v.excluded()),
        cover,
    )
}

/// Transactions containing every item of `items`.
fn bf_cover(db: &TransactionDb, items: &[u32]) -> Vec<usize> {
    db.transactions()
        .iter()
        .enumerate()
        .filter(|(_, t)| items.iter().all(|i| t.binary_search(i).is_ok()))
        .map(|(tid, _)| tid)
        .collect()
}

/// Random require / exclude / bulk updates and push / pop: partition and
/// cover invariants hold after every step, every query matches the brute
/// force, and every pop restores the state of its push.
fn walk<S: StateManager + Default>(
    db: &TransactionDb,
    ops: &[(u8, u32)],
) -> Result<(), TestCaseError> {
    let mut sm = S::default();
    let mut v = Pv::new(db, &mut sm);
    let n = db.n_items() as u32;
    let mut saved: Vec<State> = Vec::new();
    for &(op, x) in ops {
        let i = x % (n + 1);
        match op % 8 {
            0 | 1 => {
                saved.push(state(&v));
                sm.push();
            }
            2 => {
                if let Some(want) = saved.pop() {
                    sm.pop();
                    prop_assert_eq!(state(&v), want);
                }
            }
            3 | 4 => {
                let _ = v.require(i, &mut sm);
            }
            5 => {
                let _ = v.exclude(i, &mut sm);
            }
            6 => {
                let _ = v.require_all(&mut sm);
            }
            _ => {
                let _ = v.exclude_all(&mut sm);
            }
        }
        let (req, pos, exc, cover) = state(&v);
        let mut all: Vec<u32> = req.iter().chain(&pos).chain(&exc).copied().collect();
        all.sort_unstable();
        prop_assert_eq!(all, (0..n).collect::<Vec<_>>());
        prop_assert!(exc.contains(&0));
        prop_assert_eq!(&cover, &bf_cover(db, &req));
        prop_assert_eq!(v.cover_size(), cover.len());
        let mut full = req.clone();
        full.extend(&pos);
        prop_assert_eq!(v.support_lower_bound(), bf_cover(db, &full).len());
        for &e in &pos {
            let mut with = req.clone();
            with.push(e);
            let exact = bf_cover(db, &with).len();
            prop_assert_eq!(v.support_after(e, usize::MAX), exact);
            for cap in [0, 1, exact, exact + 1] {
                let got = v.support_after(e, cap);
                let ok = if exact >= cap {
                    got == exact
                } else {
                    got < cap
                };
                prop_assert!(
                    ok,
                    "support_after({}, {}) = {} (exact {})",
                    e,
                    cap,
                    got,
                    exact
                );
            }
            prop_assert_eq!(v.cover_subset_of(e), exact == cover.len());
        }
    }
    while let Some(want) = saved.pop() {
        sm.pop();
        prop_assert_eq!(state(&v), want);
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn random_domain_walks(
        db in tdb(9, 140),
        ops in proptest::collection::vec((any::<u8>(), any::<u32>()), 0..80),
    ) {
        walk::<TrailingStateManager>(&db, &ops)?;
        walk::<CopyingStateManager>(&db, &ops)?;
    }

    #[test]
    fn random_small_databases(db in tdb(7, 12), frac in 0.0f64..1.1) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_all(&db, minsup);
        check_same_tree(&db, minsup);
    }

    /// More than 64 transactions: several words, word removal from the
    /// sparse cover.
    #[test]
    fn random_multiword_databases(db in tdb(6, 150), frac in 0.0f64..0.8) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_all(&db, minsup);
        check_same_tree(&db, minsup);
    }
}

/// Two pattern variables over one database share their columns, and a
/// solver can hold both: here, the frequent itemsets of two thresholds at
/// once (pairs), checked against the brute force.
#[test]
fn two_variables_share_columns() {
    let db = fixture("contextPasquier99.txt");
    let mut s = Solver::<TrailingStateManager>::new();
    let cols = Pv::<TrailingStateManager>::columns_of(&db);
    let a = Pv::with_columns(cols.clone(), db.n_trans(), s.state_manager_mut());
    let b = Pv::with_columns(cols.clone(), db.n_trans(), s.state_manager_mut());
    assert!(std::sync::Arc::ptr_eq(a.columns(), b.columns()));
    let a = s.store_mut().add_struct_var(Box::new(a));
    let b = s.store_mut().add_struct_var(Box::new(b));
    post_min_support::<_, Pv<_>>(&mut s, a, 3);
    post_min_support::<_, Pv<_>>(&mut s, b, 4);
    struct Both(
        PatternBranching<Pv<TrailingStateManager>>,
        PatternBranching<Pv<TrailingStateManager>>,
    );
    impl yanju_core::BranchingHeuristic<TrailingStateManager> for Both {
        fn next_decision(
            &mut self,
            vars: &yanju_core::variables::VariableStore<TrailingStateManager>,
            sm: &TrailingStateManager,
        ) -> Option<yanju_core::Decision> {
            self.0
                .next_decision(vars, sm)
                .or_else(|| self.1.next_decision(vars, sm))
        }
    }
    s.set_branching(Both(
        PatternBranching::new(a, Selector::Smallest),
        PatternBranching::new(b, Selector::MinExtensionSupport),
    ));
    let mut n = 0usize;
    s.solve_all_with(|store| {
        let (x, y) = (itemset_of(store, a), itemset_of(store, b));
        let sup = all_supports(&db);
        assert!(sup[&x] >= 3 && sup[&y] >= 4);
        n += 1;
        SearchControl::Continue
    });
    assert_eq!(n, bf(&db, 3).len() * bf(&db, 4).len());
}

/// The selectors pick what they promise (min-extension-support: an item of
/// smallest extension support, ties to the smallest id).
#[test]
fn selectors_pick_the_promised_item() {
    use yanju_core::BranchingHeuristic;
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        let mut s = Solver::<TrailingStateManager>::new();
        let p = add_itemset_var(&mut s, &db);
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<Pv<_>>(p).unwrap();
        let _ = v.require(1, sm); // a non-trivial cover
        let v = store.struct_var::<Pv<_>>(p).unwrap();
        let best = v
            .candidates()
            .iter()
            .map(|&e| (v.support_after(e, usize::MAX), e))
            .min()
            .unwrap();
        let mut b = PatternBranching::<Pv<_>>::new(p, Selector::MinExtensionSupport);
        let d = b.next_decision(store, sm).unwrap();
        assert_eq!(d.value, i64::from(best.1), "{name}");
        let mut b = PatternBranching::<Pv<_>>::new(p, Selector::Smallest);
        let d = b.next_decision(store, sm).unwrap();
        assert_eq!(d.value, i64::from(*v.candidates().iter().min().unwrap()));
        let order: Vec<u32> = v.candidates().iter().rev().copied().collect();
        let mut b = PatternBranching::<Pv<_>>::new(p, Selector::Static(order.clone()));
        let d = b.next_decision(store, sm).unwrap();
        assert_eq!(d.value, i64::from(order[0]));
        assert_eq!(
            d.kind,
            yanju_core::DecisionKind::Refine(yanju_mining::pattern::OP_COMMIT)
        );
        let mut b = PatternBranching::<Pv<_>>::new(p, Selector::Smallest).refute_first();
        let d = b.next_decision(store, sm).unwrap();
        assert_eq!(
            d.kind,
            yanju_core::DecisionKind::Refute(yanju_mining::pattern::OP_COMMIT)
        );
    }
}

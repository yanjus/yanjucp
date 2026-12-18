// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Itemset pattern-variable constraints: `ClosedItemset`, the support and
//! size views, class supports and `Zdc` on one itemset variable.
//! * every model equals a brute-force enumeration (with the values of its
//!   integer variables) on the fixtures and on random databases, with every
//!   consistency algorithm and both state managers;
//! * closed frequent itemsets: the pattern-variable model (shared kernel),
//!   `ClosedFim` (fused) and `CoverSize` + `Closure` (duplicated kernel)
//!   agree, and with the same item order explore the same search tree;
//! * top-1 discriminative itemset: the one-variable model reaches the
//!   brute-force optimum.

mod fim_common;

use fim_common::*;
use proptest::prelude::*;
use yanju_core::{
    CopyingStateManager, Domain, SearchControl, Solver, StateManager, TrailingStateManager, VarId,
};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim::{self, Chi2, InfGain, Scaled, ZdcFunction};
use yanju_mining::pattern::{
    add_class_support_var, add_itemset_var, add_size_var, add_support_var, class_mask, itemset_of,
    post_closed_itemset, post_min_support, ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_propagators::bitset::BitSet;

type Pv<S> = ItemsetPatternVar<S>;

/// A solution: the itemset and the values of the reported integer variables.
type Row = (Vec<u32>, Vec<i64>);

/// Enumerate with a pattern-variable model. `build` posts the constraints
/// on the itemset variable and returns the integer variables to report;
/// they must be fixed once the itemset variable is. Panics on a duplicate.
fn run_pv<S: StateManager + Default>(
    algo: Algo,
    selector: Selector,
    commit_first: bool,
    db: &TransactionDb,
    build: &dyn Fn(&mut Solver<S>, VarId) -> Vec<VarId>,
) -> (Vec<Row>, u64, u64) {
    let mut s = solver::<S>(algo);
    let x = add_itemset_var(&mut s, db);
    let report = build(&mut s, x);
    let b = PatternBranching::<Pv<S>>::new(x, selector);
    if commit_first {
        s.set_branching(b);
    } else {
        s.set_branching(b.refute_first());
    }
    let mut rows = Vec::new();
    let r = s.solve_all_with(|store| {
        let vals = report
            .iter()
            .map(|&v| {
                let x = store.get_int_var(v);
                assert_eq!(x.min(), x.max(), "reported variable not fixed");
                x.min()
            })
            .collect();
        rows.push((itemset_of(store, x), vals));
        SearchControl::Continue
    });
    let n = rows.len();
    rows.sort();
    rows.dedup();
    assert_eq!(n, rows.len(), "a solution was enumerated twice");
    (rows, r.stats.nodes, r.stats.backtracks)
}

/// Every consistency algorithm, both managers, every selector, both branch
/// orders: all equal `want`.
fn check_everywhere(
    db: &TransactionDb,
    want: &[Row],
    bt: &dyn Fn(&mut Solver<TrailingStateManager>, VarId) -> Vec<VarId>,
    bc: &dyn Fn(&mut Solver<CopyingStateManager>, VarId) -> Vec<VarId>,
) {
    let order = fim::support_order(db);
    for algo in ALGOS {
        for sel in [
            Selector::Smallest,
            Selector::Static(order.clone()),
            Selector::MinExtensionSupport,
        ] {
            for commit_first in [true, false] {
                let t = run_pv(algo, sel.clone(), commit_first, db, bt);
                assert_eq!(t.0, want, "Trailing {algo:?} {sel:?} {commit_first}");
                let c = run_pv(algo, sel.clone(), commit_first, db, bc);
                assert_eq!(c.0, want, "Copying {algo:?} {sel:?} {commit_first}");
                assert_eq!((t.1, t.2), (c.1, c.2), "same tree on both managers");
            }
        }
    }
}

/// Restrict an integer variable at the root.
fn restrict<S: StateManager>(s: &mut Solver<S>, v: VarId, lo: i64, hi: i64) {
    let (sm, store) = s.parts_mut();
    let x = store.get_int_var_mut(v);
    let _ = x.update_min(lo, sm);
    let _ = x.update_max(hi, sm);
}

// ---------------------------------------------------------------- closed

fn closed_model<S: StateManager>(minsup: usize) -> impl Fn(&mut Solver<S>, VarId) -> Vec<VarId> {
    move |s, x| {
        post_min_support::<S, Pv<S>>(s, x, minsup);
        post_closed_itemset(s, x);
        let sup = add_support_var::<S, Pv<S>>(s, x);
        vec![sup]
    }
}

fn bf_closed_rows(db: &TransactionDb, minsup: usize) -> Vec<Row> {
    all_supports(db)
        .into_iter()
        .filter(|(k, s)| *s >= minsup && is_closed(db, k))
        .map(|(k, s)| (k, vec![s as i64]))
        .collect()
}

fn check_closed(db: &TransactionDb, minsup: usize) {
    let want = bf_closed_rows(db, minsup);
    check_everywhere(
        db,
        &want,
        &closed_model::<TrailingStateManager>(minsup),
        &closed_model::<CopyingStateManager>(minsup),
    );
}

/// The three architectures of the shared-versus-duplicated-kernel
/// comparison, same order (support order, exclude first): their solutions
/// and (nodes, backtracks).
fn closed_trees(db: &TransactionDb, minsup: usize) -> [(Vec<Vec<u32>>, u64, u64); 3] {
    // Pattern variable, shared kernel.
    let (rows, n, b) = run_pv::<TrailingStateManager>(
        Algo::Default,
        Selector::Static(fim::support_order(db)),
        false,
        db,
        &|s, x| {
            post_min_support::<_, Pv<_>>(s, x, minsup);
            post_closed_itemset(s, x);
            vec![]
        },
    );
    let pv = (rows.into_iter().map(|r| r.0).collect(), n, b);
    let nv = |dup: bool| {
        let mut s = solver::<TrailingStateManager>(Algo::Default);
        let items = fim::add_item_vars(&mut s, db);
        if dup {
            let sup = s.add_int_var(Domain::from_range(minsup as i64, db.n_trans() as i64));
            fim::post_cover_size(&mut s, &items, sup, db).unwrap();
            fim::post_closure(&mut s, &items, db).unwrap();
        } else {
            fim::post_closed_fim(&mut s, &items, minsup, db).unwrap();
        }
        s.set_branching(StaticOrder {
            order: fim::support_order_vars(&items, db),
        });
        let mut sols = Vec::new();
        let r = s.solve_all_with(|store| {
            sols.push(fim::itemset(store, &items));
            SearchControl::Continue
        });
        sols.sort();
        (sols, r.stats.nodes, r.stats.backtracks)
    };
    [pv, nv(false), nv(true)]
}

fn check_closed_trees(db: &TransactionDb, minsup: usize) {
    let want: Vec<Vec<u32>> = bf_closed_rows(db, minsup)
        .into_iter()
        .map(|r| r.0)
        .collect();
    let [pv, fused, dup] = closed_trees(db, minsup);
    assert_eq!(pv.0, want, "pv minsup {minsup}");
    assert_eq!(fused.0, want, "ClosedFim minsup {minsup}");
    assert_eq!(dup.0, want, "CoverSize + Closure minsup {minsup}");
    assert_eq!(
        (pv.1, pv.2),
        (fused.1, fused.2),
        "pv vs fused, minsup {minsup}"
    );
    assert_eq!((pv.1, pv.2), (dup.1, dup.2), "pv vs dup, minsup {minsup}");
}

#[test]
fn closed_fixtures_every_minsup() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        for minsup in 1..=db.n_trans() + 1 {
            check_closed(&db, minsup);
            check_closed_trees(&db, minsup);
        }
        // No threshold: the pattern-variable model alone (the NV globals
        // are not defined for an empty cover).
        check_closed(&db, 0);
    }
}

#[test]
fn closed_rejects_an_excluded_closure_item() {
    // Every transaction has items 1 and 2: {1} is not closed, and once 2 is
    // excluded no closed itemset contains 1.
    let db = TransactionDb::new(vec![vec![1, 2], vec![1, 2, 3], vec![3]]).unwrap();
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_itemset_var(&mut s, &db);
    post_closed_itemset(&mut s, x);
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<Pv<_>>(x).unwrap();
        let _ = v.exclude(2, sm);
    }
    s.set_branching(PatternBranching::<Pv<_>>::new(x, Selector::Smallest));
    let mut sols = Vec::new();
    s.solve_all_with(|store| {
        sols.push(itemset_of(store, x));
        SearchControl::Continue
    });
    sols.sort();
    // Without 2: {} and {3} are closed; {1} and {1, 3} have 2 in their
    // closure.
    assert_eq!(sols, vec![vec![], vec![3]]);
}

// ---------------------------------------------------------- support view

fn support_model<S: StateManager>(
    lo: i64,
    hi: i64,
) -> impl Fn(&mut Solver<S>, VarId) -> Vec<VarId> {
    move |s, x| {
        let sup = add_support_var::<S, Pv<S>>(s, x);
        restrict(s, sup, lo, hi);
        vec![sup]
    }
}

fn check_support_view(db: &TransactionDb, lo: usize, hi: usize) {
    let want: Vec<Row> = all_supports(db)
        .into_iter()
        .filter(|&(_, s)| s >= lo && s <= hi)
        .map(|(k, s)| (k, vec![s as i64]))
        .collect();
    let (lo, hi) = (lo as i64, hi as i64);
    check_everywhere(
        db,
        &want,
        &support_model::<TrailingStateManager>(lo, hi),
        &support_model::<CopyingStateManager>(lo, hi),
    );
}

/// The support view with `sup >= θ` and `CoverSize` explore the
/// same tree as `MinSupport` (static order, exclude first).
fn check_support_view_tree(db: &TransactionDb, minsup: usize) {
    let order = || Selector::Static(fim::support_order(db));
    let view = run_pv::<TrailingStateManager>(Algo::Default, order(), false, db, &|s, x| {
        let sup = add_support_var::<_, Pv<_>>(s, x);
        restrict(s, sup, minsup as i64, i64::MAX);
        vec![]
    });
    let dedicated = run_pv::<TrailingStateManager>(Algo::Default, order(), false, db, &|s, x| {
        post_min_support::<_, Pv<_>>(s, x, minsup);
        vec![]
    });
    let mut s = solver::<TrailingStateManager>(Algo::Default);
    let items = fim::add_item_vars(&mut s, db);
    let sup = s.add_int_var(Domain::from_range(
        minsup as i64,
        db.n_trans().max(minsup) as i64,
    ));
    fim::post_cover_size(&mut s, &items, sup, db).unwrap();
    s.set_branching(StaticOrder {
        order: fim::support_order_vars(&items, db),
    });
    let r = s.solve_all_with(|_| SearchControl::Continue);
    assert_eq!(view.0, dedicated.0);
    assert_eq!(
        (view.1, view.2),
        (dedicated.1, dedicated.2),
        "view vs MinSupport"
    );
    assert_eq!(view.0.len() as u64, r.stats.solutions_found);
    assert_eq!(
        (view.1, view.2),
        (r.stats.nodes, r.stats.backtracks),
        "view vs CoverSize, minsup {minsup}"
    );
}

#[test]
fn support_view_fixtures() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        let n = db.n_trans();
        for lo in 0..=n + 1 {
            for hi in [lo, lo + 1, n] {
                check_support_view(&db, lo, hi);
            }
            check_support_view_tree(&db, lo);
        }
    }
}

// ------------------------------------------------------------- size view

fn size_model<S: StateManager>(
    minsup: usize,
    lo: i64,
    hi: i64,
) -> impl Fn(&mut Solver<S>, VarId) -> Vec<VarId> {
    move |s, x| {
        post_min_support::<S, Pv<S>>(s, x, minsup);
        let size = add_size_var(s, x);
        restrict(s, size, lo, hi);
        vec![size]
    }
}

fn check_size_view(db: &TransactionDb, minsup: usize, lo: usize, hi: usize) {
    let want: Vec<Row> = all_supports(db)
        .into_iter()
        .filter(|(k, s)| *s >= minsup && k.len() >= lo && k.len() <= hi)
        .map(|(k, _)| {
            let l = k.len() as i64;
            (k, vec![l])
        })
        .collect();
    let (lo, hi) = (lo as i64, hi as i64);
    check_everywhere(
        db,
        &want,
        &size_model::<TrailingStateManager>(minsup, lo, hi),
        &size_model::<CopyingStateManager>(minsup, lo, hi),
    );
}

#[test]
fn size_view_fixtures() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        let m = db.n_items() - 1;
        for minsup in [0, 1, 2, 3] {
            for (lo, hi) in [(0, 0), (0, 1), (1, 2), (2, 2), (2, m), (m, m), (3, 1)] {
                check_size_view(&db, minsup, lo, hi);
            }
        }
    }
}

// ------------------------------------------- class supports and Zdc

/// `(p, n)` of every itemset of a labelled database (label 1 positive).
fn class_supports(db: &TransactionDb) -> Vec<(Vec<u32>, i64, i64)> {
    let labels = db.labels().unwrap();
    all_supports(db)
        .into_keys()
        .map(|k| {
            let (mut p, mut n) = (0, 0);
            for (t, tr) in db.transactions().iter().enumerate() {
                if k.iter().all(|i| tr.binary_search(i).is_ok()) {
                    if labels[t] == 1 {
                        p += 1;
                    } else {
                        n += 1;
                    }
                }
            }
            (k, p, n)
        })
        .collect()
}

fn class_model<S: StateManager>(
    db: &TransactionDb,
    p_min: i64,
    n_max: i64,
) -> impl Fn(&mut Solver<S>, VarId) -> Vec<VarId> {
    let pos = class_mask(db, 1).unwrap();
    let neg = class_mask(db, 0).unwrap();
    move |s, x| {
        let p = add_class_support_var(s, x, pos.clone()).unwrap();
        let n = add_class_support_var(s, x, neg.clone()).unwrap();
        restrict(s, p, p_min, i64::MAX);
        restrict(s, n, 0, n_max);
        vec![p, n]
    }
}

fn check_class(db: &TransactionDb, p_min: i64, n_max: i64) {
    let want: Vec<Row> = class_supports(db)
        .into_iter()
        .filter(|&(_, p, n)| p >= p_min && n <= n_max)
        .map(|(k, p, n)| (k, vec![p, n]))
        .collect();
    check_everywhere(
        db,
        &want,
        &class_model::<TrailingStateManager>(db, p_min, n_max),
        &class_model::<CopyingStateManager>(db, p_min, n_max),
    );
}

fn zdc_score<F: ZdcFunction>(f: &F, p: i64, n: i64, np: i64, nn: i64) -> Option<i64> {
    let v = f.eval(p, n, np, nn);
    v.is_finite().then(|| v.floor() as i64)
}

/// `score = floor(f(p, n))` with `score >= s0`, on one itemset variable.
fn zdc_model<S: StateManager, F: ZdcFunction + Clone + 'static>(
    db: &TransactionDb,
    f: F,
    s0: i64,
    top: i64,
) -> impl Fn(&mut Solver<S>, VarId) -> Vec<VarId> {
    let pos = class_mask(db, 1).unwrap();
    let neg = class_mask(db, 0).unwrap();
    move |s, x| {
        let (np, nn) = (pos.count(), neg.count());
        let p = add_class_support_var(s, x, pos.clone()).unwrap();
        let n = add_class_support_var(s, x, neg.clone()).unwrap();
        let score = s.add_int_var(Domain::from_range(s0, top));
        fim::post_zdc(s, p, n, np, nn, f.clone(), score).unwrap();
        vec![p, n, score]
    }
}

fn check_zdc<F: ZdcFunction + Clone + 'static>(db: &TransactionDb, f: F, s0: i64) {
    let labels = db.labels().unwrap();
    let np = labels.iter().filter(|&&l| l == 1).count() as i64;
    let nn = db.n_trans() as i64 - np;
    let top = 1_000_000;
    let want: Vec<Row> = class_supports(db)
        .into_iter()
        .filter_map(|(k, p, n)| {
            let sc = zdc_score(&f, p, n, np, nn)?;
            (sc >= s0).then_some((k, vec![p, n, sc]))
        })
        .collect();
    check_everywhere(
        db,
        &want,
        &zdc_model::<TrailingStateManager, F>(db, f.clone(), s0, top),
        &zdc_model::<CopyingStateManager, F>(db, f.clone(), s0, top),
    );
}

/// Top-1 by `minimize(-score)`: the optimum equals the brute-force one.
fn check_top1<F: ZdcFunction + Clone + 'static>(db: &TransactionDb, f: F) {
    let labels = db.labels().unwrap();
    let np = labels.iter().filter(|&&l| l == 1).count() as i64;
    let nn = db.n_trans() as i64 - np;
    let best = class_supports(db)
        .into_iter()
        .filter_map(|(_, p, n)| zdc_score(&f, p, n, np, nn))
        .max()
        .unwrap();
    let top = 1_000_000;
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_itemset_var(&mut s, db);
    let score = zdc_model::<TrailingStateManager, F>(db, f, 0, top)(&mut s, x)[2];
    let neg = s.add_int_var(Domain::from_range(-top, 0));
    let id = s.next_prop_id();
    s.add_constraint(yanju_propagators::WeightedSum::new(
        id,
        vec![score, neg],
        vec![1, 1],
        0,
    ));
    s.set_branching(PatternBranching::<Pv<_>>::new(
        x,
        Selector::Static(fim::support_order(db)),
    ));
    let r = s.minimize(neg);
    assert_eq!(r.objective_value, Some(-best.max(0)));
}

#[test]
fn class_supports_and_zdc_fixture() {
    let db = fixture("contextPasquier99.txt");
    let labels: Vec<i32> = (0..db.n_trans()).map(|t| (t % 2) as i32).collect();
    let db = db.with_labels(labels).unwrap();
    for p_min in 0..=3 {
        for n_max in 0..=3 {
            check_class(&db, p_min, n_max);
        }
    }
    let chi2 = Scaled {
        f: Chi2,
        scale: 1000.0,
    };
    for s0 in [0, 1, 500, 1000, 2000, 5000] {
        check_zdc(&db, chi2, s0);
    }
    check_top1(&db, chi2);
    check_top1(
        &db,
        Scaled {
            f: InfGain,
            scale: 1000.0,
        },
    );
}

#[test]
fn class_mask_errors() {
    let db = TransactionDb::new(vec![vec![1], vec![2]]).unwrap();
    assert!(class_mask(&db, 1).is_err());
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_itemset_var(&mut s, &db);
    assert!(add_class_support_var(&mut s, x, BitSet::new(3)).is_err());
}

// ---------------------------------------------------------- random dbs

/// Random database with `n_items - 1` real items and random 0/1 labels.
fn ldb(max_items: usize, max_trans: usize) -> impl Strategy<Value = TransactionDb> {
    (1..=max_items, 0..=max_trans).prop_flat_map(|(n_items, n_trans)| {
        let real = n_items - 1;
        (
            proptest::collection::vec(proptest::collection::vec(any::<bool>(), real), n_trans),
            proptest::collection::vec(0..2i32, n_trans),
        )
            .prop_map(move |(rows, labels)| {
                let raw: Vec<Vec<u32>> = rows
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .enumerate()
                            .filter(|&(_, b)| b)
                            .map(|(i, _)| i as u32 + 1)
                            .collect()
                    })
                    .collect();
                TransactionDb::with_n_items(raw, Some(n_items))
                    .unwrap()
                    .with_labels(labels)
                    .unwrap()
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn random_closed(db in ldb(7, 12), frac in 0.0f64..1.1) {
        let minsup = (frac * db.n_trans() as f64).ceil() as usize;
        check_closed(&db, minsup);
        if minsup >= 1 {
            check_closed_trees(&db, minsup);
        }
    }

    #[test]
    fn random_multiword_closed(db in ldb(6, 150), frac in 0.05f64..0.6) {
        let minsup = ((frac * db.n_trans() as f64).ceil() as usize).max(1);
        check_closed_trees(&db, minsup);
    }

    #[test]
    fn random_views(db in ldb(6, 10), a in 0usize..6, b in 0usize..6, minsup in 0usize..4) {
        check_support_view(&db, a.min(b), a.max(b));
        check_support_view_tree(&db, a);
        check_size_view(&db, minsup, a.min(b), a.max(b));
    }

    #[test]
    fn random_class_supports(db in ldb(6, 10), p_min in 0i64..4, n_max in 0i64..4) {
        check_class(&db, p_min, n_max);
        let np = db.labels().unwrap().iter().filter(|&&l| l == 1).count();
        if np > 0 && np < db.n_trans() {
            let chi2 = Scaled { f: Chi2, scale: 1000.0 };
            check_zdc(&db, chi2, 300 * p_min);
            check_top1(&db, chi2);
        }
    }
}

#[test]
fn support_view_at_its_upper_bound_keeps_the_cover() {
    // sup fixed to |C| = 3 at the root: only items in every transaction
    // (here 1) stay possible, on both views of the support (the rule of
    // CoverSize for `|C| == min(sup)`, implied by the extension rule).
    let db = TransactionDb::new(vec![vec![1, 2], vec![1, 3], vec![1, 2, 3]]).unwrap();
    for class in [false, true] {
        let mut s = Solver::<TrailingStateManager>::new();
        let x = add_itemset_var(&mut s, &db);
        let sup = if class {
            let all = BitSet::full(db.n_trans());
            add_class_support_var(&mut s, x, all).unwrap()
        } else {
            add_support_var::<_, Pv<_>>(&mut s, x)
        };
        restrict(&mut s, sup, 3, 3);
        let mut seen = Vec::new();
        s.set_branching(PatternBranching::<Pv<_>>::new(x, Selector::Smallest));
        s.solve_all_with(|store| {
            seen.push(itemset_of(store, x));
            SearchControl::Continue
        });
        seen.sort();
        assert_eq!(seen, vec![vec![], vec![1]], "class view: {class}");
        // The root fix-point alone already excluded 2 and 3.
        let mut s = Solver::<TrailingStateManager>::new();
        let x = add_itemset_var(&mut s, &db);
        let sup = add_support_var::<_, Pv<_>>(&mut s, x);
        restrict(&mut s, sup, 3, 3);
        let mut nodes = 0;
        s.set_branching(PatternBranching::<Pv<_>>::new(x, Selector::Smallest));
        let r = s.solve_all_with(|_| SearchControl::Continue);
        nodes += r.stats.nodes;
        assert_eq!(r.stats.solutions_found, 2);
        assert!(nodes <= 3, "one decision on item 1: {nodes} nodes");
    }
}

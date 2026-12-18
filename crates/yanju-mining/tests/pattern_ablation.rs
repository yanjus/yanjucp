// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Every ablation setting (coarse events, dynamic dispatch, the three
//! support strategies, dense covers) enumerates exactly the brute-force
//! solutions: frequent itemsets (two selectors), closed itemsets, the
//! support view and class supports. Every setting filters exactly as the
//! default one, so the search trees must also be identical (node counts):
//! a stale support cache that only over-estimates supports would keep the
//! solutions right but explore more nodes.
//!
//! The settings are process-wide, so this file holds a single test that
//! goes through them sequentially (no other test of this binary can build
//! a model concurrently).

use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::pattern::{
    add_class_support_var, add_itemset_var, add_support_var, class_mask, itemset_of,
    post_closed_itemset, post_min_support, set_ablation, Ablation, ItemsetPatternVar,
    PatternBranching, Selector, SupportCache,
};
use yanju_propagators::set_dense_mode;
mod common;
use common::oracle::cover;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn brute(db: &TransactionDb, minsup: usize, closed: bool, pos_min: usize) -> BTreeSet<Vec<u32>> {
    let n = db.n_items() as u32;
    let labels = db.labels();
    let mut out = BTreeSet::new();
    for mask in 0u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        let c = cover(db, &x);
        if c.len() < minsup {
            continue;
        }
        if let Some(l) = labels {
            if c.iter().filter(|&&t| l[t] == 1).count() < pos_min {
                continue;
            }
        }
        if closed {
            let in_all = |i: u32| c.iter().all(|&t| db.transaction(t).unwrap().contains(&i));
            if (1..n).any(|i| !x.contains(&i) && in_all(i)) {
                continue;
            }
        }
        out.insert(x);
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Model {
    Frequent,
    FrequentMinExt,
    Closed,
    View,
    ClassSupport,
}

fn solve(db: &TransactionDb, m: Model, minsup: usize, pos_min: usize) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, db);
    match m {
        Model::Frequent | Model::FrequentMinExt => post_min_support::<S, P>(&mut s, x, minsup),
        Model::Closed => {
            post_min_support::<S, P>(&mut s, x, minsup);
            post_closed_itemset(&mut s, x);
        }
        Model::View => {
            let sup = add_support_var::<S, P>(&mut s, x);
            let (sm, st) = s.parts_mut();
            let _ = st.get_int_var_mut(sup).update_min(minsup as i64, sm);
        }
        Model::ClassSupport => {
            post_min_support::<S, P>(&mut s, x, minsup);
            let p = add_class_support_var(&mut s, x, class_mask(db, 1).unwrap()).unwrap();
            let (sm, st) = s.parts_mut();
            let _ = st.get_int_var_mut(p).update_min(pos_min as i64, sm);
        }
    }
    let sel = match m {
        Model::FrequentMinExt => Selector::MinExtensionSupport,
        _ => Selector::Smallest,
    };
    s.set_branching(PatternBranching::<P>::new(x, sel));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(out.insert(itemset_of(st, x)), "duplicate solution");
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

/// A deterministic pseudo-random labelled database (xorshift).
fn random_db(seed: u64, n_trans: usize, n_items: u32) -> TransactionDb {
    let mut r = seed | 1;
    let mut next = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..n_trans {
        let row: Vec<u32> = (1..n_items).filter(|_| next() % 100 < 55).collect();
        rows.push(row);
        labels.push((next() % 2) as i32);
    }
    TransactionDb::with_n_items(rows, Some(n_items as usize))
        .unwrap()
        .with_labels(labels)
        .unwrap()
}

#[test]
fn every_ablation_enumerates_the_same_solutions() {
    let caches = [
        SupportCache::OnDemand,
        SupportCache::Cached,
        SupportCache::Incremental,
    ];
    // > 64 transactions: several bitset words.
    let dbs: Vec<TransactionDb> = (1..=6)
        .map(|k| random_db(k * 7919, 70 + 9 * k as usize, 9))
        .collect();
    let mut checked = 0;
    let mut base_nodes = std::collections::HashMap::new();
    for dense in [false, true] {
        set_dense_mode(dense);
        for coarse in [false, true] {
            for (dyn_dispatch, refinement_objects) in [(false, false), (true, false), (false, true)]
            {
                for &cache in &caches {
                    set_ablation(Ablation {
                        coarse_events: coarse,
                        dyn_dispatch,
                        support_cache: cache,
                        refinement_objects,
                    });
                    for db in &dbs {
                        for minsup in [1, db.n_trans() / 5, db.n_trans() / 3] {
                            for m in [
                                Model::Frequent,
                                Model::FrequentMinExt,
                                Model::Closed,
                                Model::View,
                                Model::ClassSupport,
                            ] {
                                let pos_min = minsup / 2;
                                let closed = matches!(m, Model::Closed);
                                let want = if matches!(m, Model::ClassSupport) {
                                    brute(db, minsup, false, pos_min)
                                } else {
                                    let plain = db.clone();
                                    brute(&strip_labels(&plain), minsup, closed, 0)
                                };
                                let ctx = format!(
                                    "dense={dense} coarse={coarse} dyn={dyn_dispatch} {cache:?} {m:?} minsup={minsup}"
                                );
                                let (got, nodes) = solve(db, m, minsup, pos_min);
                                assert_eq!(got, want, "{ctx}");
                                let key = (db.n_trans(), minsup, format!("{m:?}"));
                                let base = *base_nodes.entry(key).or_insert(nodes);
                                assert_eq!(nodes, base, "search tree differs: {ctx}");
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    set_dense_mode(false);
    set_ablation(Ablation::default());
    assert_eq!(checked, 2 * 2 * 3 * 3 * 6 * 3 * 5);
}

fn strip_labels(db: &TransactionDb) -> TransactionDb {
    TransactionDb::with_n_items(
        db.transactions().iter().map(|t| t.to_vec()).collect(),
        Some(db.n_items()),
    )
    .unwrap()
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The fused `ClassSupports` (one cover scan for all the classes) filters
//! exactly as one `ClassSupport` per class: same solutions and same search
//! tree (node count) on random labelled databases, with lower and upper
//! bounds on the class supports, sparse and dense covers, labels
//! interleaved or grouped by class (whole zero words in a class mask);
//! two classes (the dedicated two-class scan) and one class (the general
//! scan).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{PropagResult, SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::pattern::{
    add_class_support_var, add_class_support_vars, add_itemset_var, class_mask, itemset_of,
    post_min_support, ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_propagators::set_dense_mode;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn db(rows: Vec<Vec<u32>>, labels: Vec<i32>, n_items: u32, grouped: bool) -> TransactionDb {
    let mut rl: Vec<(Vec<u32>, i32)> = rows.into_iter().zip(labels).collect();
    if grouped {
        rl.sort_by_key(|r| -r.1);
    }
    let (rows, labels): (Vec<_>, Vec<_>) = rl.into_iter().unzip();
    TransactionDb::with_n_items(rows, Some(n_items as usize))
        .unwrap()
        .with_labels(labels)
        .unwrap()
}

/// `bounds[k] = (min, max)` on the support of class `k` (labels 1, 0).
fn solve(
    db: &TransactionDb,
    fused: bool,
    minsup: usize,
    bounds: [(i64, i64); 2],
    one: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, db);
    if minsup > 0 {
        post_min_support::<S, P>(&mut s, x, minsup);
    }
    let mut masks = vec![class_mask(db, 1).unwrap(), class_mask(db, 0).unwrap()];
    if one {
        masks.pop();
    }
    let sups = if fused {
        add_class_support_vars(&mut s, x, masks).unwrap()
    } else {
        masks
            .into_iter()
            .map(|m| add_class_support_var(&mut s, x, m).unwrap())
            .collect()
    };
    {
        let (sm, st) = s.parts_mut();
        for (&v, &(lo, hi)) in sups.iter().zip(&bounds) {
            let d = st.get_int_var_mut(v);
            if d.update_min(lo, sm) == PropagResult::Failure
                || d.update_max(hi, sm) == PropagResult::Failure
            {
                return (BTreeSet::new(), 0);
            }
        }
    }
    s.set_branching(PatternBranching::<P>::new(x, Selector::Smallest));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(out.insert(itemset_of(st, x)), "duplicate solution");
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn brute(db: &TransactionDb, minsup: usize, bounds: [(i64, i64); 2]) -> BTreeSet<Vec<u32>> {
    let n = db.n_items() as u32;
    let l = db.labels().unwrap();
    let mut out = BTreeSet::new();
    for mask in 0u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        let c: Vec<usize> = (0..db.n_trans())
            .filter(|&t| x.iter().all(|i| db.transaction(t).unwrap().contains(i)))
            .collect();
        let p = c.iter().filter(|&&t| l[t] == 1).count() as i64;
        let q = c.len() as i64 - p;
        if c.len() >= minsup
            && (bounds[0].0..=bounds[0].1).contains(&p)
            && (bounds[1].0..=bounds[1].1).contains(&q)
        {
            out.insert(x);
        }
    }
    out
}

fn instance() -> impl Strategy<Value = (Vec<Vec<u32>>, Vec<i32>, u32)> {
    (4u32..9, 1usize..200).prop_flat_map(|(n_items, n_trans)| {
        (
            proptest::collection::vec(
                proptest::collection::btree_set(1..n_items, 0..n_items as usize)
                    .prop_map(|s| s.into_iter().collect::<Vec<u32>>()),
                n_trans,
            ),
            proptest::collection::vec(0i32..2, n_trans),
            Just(n_items),
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]
    #[test]
    fn fused_filters_as_one_per_class(
        (rows, labels, n_items) in instance(),
        grouped in any::<bool>(),
        one in any::<bool>(),
        dense in any::<bool>(),
        minsup_f in 0.0f64..0.4,
        lo in (0.0f64..0.5, 0.0f64..0.5),
        hi in (0.3f64..1.1, 0.3f64..1.1),
    ) {
        let db = db(rows, labels, n_items, grouped);
        let np = db.labels().unwrap().iter().filter(|&&l| l == 1).count() as f64;
        let nn = db.n_trans() as f64 - np;
        let bounds = [
            ((lo.0 * np) as i64, (hi.0 * np) as i64),
            if one { (0, nn as i64) } else { ((lo.1 * nn) as i64, (hi.1 * nn) as i64) },
        ];
        let minsup = (minsup_f * db.n_trans() as f64) as usize;
        set_dense_mode(dense);
        let (a, na) = solve(&db, false, minsup, bounds, one);
        let (b, nb) = solve(&db, true, minsup, bounds, one);
        set_dense_mode(false);
        prop_assert_eq!(&a, &b);
        prop_assert_eq!(na, nb, "search tree differs");
        prop_assert_eq!(b, brute(&db, minsup, bounds));
    }
}

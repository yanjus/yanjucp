// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Concept learning with k = 2, 3 itemset variables: the minimum error
//! of the PV and the decomposed (STD) branch-and-bound models equals the
//! brute-force minimum over sets of at most k frequent non-empty itemsets.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::decomp::post_std_concept_learning;
use yanju_mining::fim;
use yanju_mining::pattern::{
    post_concept_learning, BranchingChain, ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_search::{StaticOrder, ValueOrder};
mod common;
use common::gen::tdb_dense_labelled;
use common::oracle::cover_set as cover;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn brute(db: &TransactionDb, minsup: usize, k: usize) -> Option<i64> {
    let n = db.n_items() as u32;
    let lab = db.labels().unwrap();
    let sets: Vec<BTreeSet<usize>> = (1u32..(1 << (n - 1)))
        .map(|m| {
            (1..n)
                .filter(|&i| m >> (i - 1) & 1 == 1)
                .collect::<Vec<u32>>()
        })
        .map(|x| cover(db, &x))
        .filter(|c| c.len() >= minsup)
        .collect();
    let err = |u: &BTreeSet<usize>| {
        (0..db.n_trans())
            .filter(|t| (lab[*t] == 1) != u.contains(t))
            .count() as i64
    };
    let mut best: Option<i64> = None;
    let mut upd = |e: i64| best = Some(best.map_or(e, |b| b.min(e)));
    let m = sets.len();
    for a in 0..m {
        for b in a..m {
            let u: BTreeSet<usize> = sets[a].union(&sets[b]).copied().collect();
            if k == 2 {
                upd(err(&u));
                continue;
            }
            for sc in &sets[b..] {
                let v: BTreeSet<usize> = u.union(sc).copied().collect();
                upd(err(&v));
            }
        }
    }
    best
}

fn pv(db: &TransactionDb, minsup: usize, k: usize) -> Option<i64> {
    let mut s = Solver::<S>::new();
    let (xs, err) = post_concept_learning(&mut s, db, k, minsup).unwrap();
    let ord = fim::support_order(db);
    s.set_branching(
        xs.iter()
            .map(|&x| PatternBranching::<P>::new(x, Selector::Static(ord.clone())).refute_first())
            .fold(BranchingChain::new(), BranchingChain::then),
    );
    s.minimize(err).objective_value
}

fn std(db: &TransactionDb, minsup: usize, k: usize) -> Option<i64> {
    let mut s = Solver::<S>::new();
    let m = post_std_concept_learning(&mut s, db, k, minsup).unwrap();
    let mut order: Vec<_> = m
        .patterns
        .iter()
        .flat_map(|p| fim::support_order_vars(&p.items, db))
        .collect();
    order.push(m.err);
    s.set_branching(StaticOrder::new(order, ValueOrder::Min));
    s.minimize(m.err).objective_value
}

fn tdb() -> impl Strategy<Value = TransactionDb> {
    tdb_dense_labelled(3..=6, 2..=40, 25..85)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(250))]
    #[test]
    fn concept_learning(db in tdb(), fs in 0.0f64..0.4, k in 2usize..=3) {
        let minsup = ((db.n_trans() as f64 * fs).ceil() as usize).max(1);
        let want = brute(&db, minsup, k);
        prop_assert_eq!(pv(&db, minsup, k), want);
        prop_assert_eq!(std(&db, minsup, k), want);
    }
}

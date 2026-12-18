// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Pattern sets of k itemset variables (coverage, maximum pairwise
//! overlap, minimum support each, symmetry broken by a lexicographic order)
//! enumerate exactly the brute-force sets.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    itemset_of, post_pattern_set, BranchingChain, ItemsetPatternVar, PatternBranching, Selector,
};
mod common;
use common::gen::tdb_dense;
use common::oracle::cover_set as cover;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

/// 0/1 characteristic vector over the items `1..n` (the lexicographic
/// order of the symmetry breaking).
fn bits(x: &[u32], n: u32) -> Vec<u8> {
    (1..n).map(|i| u8::from(x.contains(&i))).collect()
}

fn brute(
    db: &TransactionDb,
    minsup: usize,
    cov: usize,
    ov: Option<usize>,
) -> BTreeSet<Vec<Vec<u32>>> {
    let n = db.n_items() as u32;
    let sets: Vec<Vec<u32>> = (1u32..(1 << (n - 1)))
        .map(|m| (1..n).filter(|&i| m >> (i - 1) & 1 == 1).collect())
        .filter(|x: &Vec<u32>| cover(db, x).len() >= minsup)
        .collect();
    let mut out = BTreeSet::new();
    for a in &sets {
        for b in &sets {
            if bits(a, n) >= bits(b, n) {
                continue;
            }
            let (ca, cb) = (cover(db, a), cover(db, b));
            if ca.union(&cb).count() < cov {
                continue;
            }
            if let Some(k) = ov {
                if ca.intersection(&cb).count() > k {
                    continue;
                }
            }
            out.insert(vec![a.clone(), b.clone()]);
        }
    }
    out
}

fn pv(db: &TransactionDb, minsup: usize, cov: usize, ov: Option<usize>) -> BTreeSet<Vec<Vec<u32>>> {
    let mut s = Solver::<S>::new();
    let xs = post_pattern_set(&mut s, db, 2, minsup, cov, ov);
    let ord = fim::support_order(db);
    s.set_branching(
        xs.iter()
            .map(|&x| PatternBranching::<P>::new(x, Selector::Static(ord.clone())).refute_first())
            .fold(BranchingChain::new(), BranchingChain::then),
    );
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        assert!(
            out.insert(xs.iter().map(|&x| itemset_of(st, x)).collect()),
            "duplicate set"
        );
        SearchControl::Continue
    });
    out
}

fn tdb() -> impl Strategy<Value = TransactionDb> {
    tdb_dense(2..=6, 1..=40, 25..85)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(250))]
    #[test]
    fn pattern_sets(db in tdb(), fs in 0.0f64..0.5, fc in 0.0f64..1.0, ov in prop::option::of(0usize..10)) {
        let minsup = ((db.n_trans() as f64 * fs).ceil() as usize).max(1);
        let cov = (db.n_trans() as f64 * fc) as usize;
        prop_assert_eq!(pv(&db, minsup, cov, ov), brute(&db, minsup, cov, ov));
    }
}

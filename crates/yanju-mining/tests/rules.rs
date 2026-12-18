// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Association rules `X → Y`: the pattern-variable model
//! (two itemset variables, `Disjoint`, `JointMinSupport`, `MinConfidence`,
//! `NonEmpty`) and the native model (two `CoverSize` + linear constraints)
//! both enumerate exactly the brute-force rules; the PV model explores no
//! more nodes than the native one.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_rule_vars, itemset_of, post_association_rule, BranchingChain, ItemsetPatternVar,
    PatternBranching, Selector,
};
use yanju_search::{StaticOrder, ValueOrder};
mod common;
use common::gen::tdb_dense;
use common::oracle::sup;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;
type Rule = (Vec<u32>, Vec<u32>);

fn brute(db: &TransactionDb, minsup: usize, num: u64, den: u64) -> BTreeSet<Rule> {
    let n = db.n_items() as u32 - 1; // real items 1..=n
    let mut out = BTreeSet::new();
    let pow3 = 3u32.pow(n);
    for code in 0..pow3 {
        let (mut x, mut y) = (vec![], vec![]);
        let mut c = code;
        for i in 1..=n {
            match c % 3 {
                1 => x.push(i),
                2 => y.push(i),
                _ => {}
            }
            c /= 3;
        }
        if x.is_empty() || y.is_empty() {
            continue;
        }
        let xy: Vec<u32> = x.iter().chain(&y).copied().collect();
        let (sxy, sx) = (sup(db, &xy) as u128, sup(db, &x) as u128);
        if sxy >= minsup as u128 && u128::from(den) * sxy >= u128::from(num) * sx {
            out.insert((x, y));
        }
    }
    out
}

fn pv(db: &TransactionDb, minsup: usize, num: u64, den: u64) -> (BTreeSet<Rule>, u64) {
    let mut s = Solver::<S>::new();
    let (x, y) = add_rule_vars(&mut s, db);
    post_association_rule(&mut s, x, y, minsup, num, den).unwrap();
    let ord = fim::support_order(db);
    s.set_branching(
        BranchingChain::new()
            .then(PatternBranching::<P>::new(x, Selector::Static(ord.clone())).refute_first())
            .finally(PatternBranching::<P>::new(y, Selector::Static(ord)).refute_first()),
    );
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(
            out.insert((itemset_of(st, x), itemset_of(st, y))),
            "duplicate rule"
        );
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn nv(db: &TransactionDb, minsup: usize, num: u64, den: u64) -> (BTreeSet<Rule>, u64) {
    let mut s = Solver::<S>::new();
    let (x, y) = fim::post_association_rule_nv(&mut s, db, minsup, num, den).unwrap();
    let mut order = fim::support_order_vars(&x, db);
    order.extend(fim::support_order_vars(&y, db));
    s.set_branching(StaticOrder::new(order, ValueOrder::Min));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(
            out.insert((fim::itemset(st, &x), fim::itemset(st, &y))),
            "duplicate rule"
        );
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn tdb(max_items: usize, max_trans: usize) -> impl Strategy<Value = TransactionDb> {
    tdb_dense(2..=max_items, 1..=max_trans, 25..85)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(250))]
    #[test]
    fn rules_match_brute_force(
        db in tdb(7, 140),
        frac in 0.0f64..0.5,
        conf in prop_oneof![Just((0u64, 1u64)), (1u64..10).prop_map(|c| (c, 10u64))],
    ) {
        let minsup = ((db.n_trans() as f64 * frac).ceil() as usize).max(1);
        let (num, den) = conf;
        let want = brute(&db, minsup, num, den);
        let (got_pv, n_pv) = pv(&db, minsup, num, den);
        let (got_nv, n_nv) = nv(&db, minsup, num, den);
        prop_assert_eq!(&got_pv, &want);
        prop_assert_eq!(&got_nv, &want);
        prop_assert!(n_pv <= n_nv, "PV {} nodes > NV {}", n_pv, n_nv);
    }
}

/// Confidences whose `num · |L_X|` overflows u64 (fixed-point fractions
/// with a huge denominator, `num = u64::MAX`) or exceeds 1: the PV model
/// still enumerates exactly the brute-force rules.
#[test]
fn rules_wide_confidence_match_brute_force() {
    let rows = vec![
        vec![1, 2, 3],
        vec![1, 2],
        vec![1, 3, 4],
        vec![2, 3, 4],
        vec![1, 2, 3, 4],
        vec![1, 4],
        vec![2, 4],
        vec![1, 2, 4],
    ];
    let db = TransactionDb::with_n_items(rows, Some(5)).unwrap();
    let m = u64::MAX;
    for (num, den) in [
        (m / 2 + 1, m),
        (m / 10 * 7, m),
        (m / 3, m / 2),
        (m, m),
        (m, 1),
        (3, 2),
    ] {
        for minsup in [1, 2] {
            let want = brute(&db, minsup, num, den);
            let (got, _) = pv(&db, minsup, num, den);
            assert_eq!(got, want, "confidence {num}/{den}, minsup {minsup}");
        }
    }
}

/// A positive confidence over a zero denominator is rejected at posting.
#[test]
fn rules_zero_denominator_is_an_error() {
    let db = TransactionDb::with_n_items(vec![vec![1, 2]], Some(3)).unwrap();
    let mut s = Solver::<S>::new();
    let (x, y) = add_rule_vars(&mut s, &db);
    assert!(post_association_rule(&mut s, x, y, 1, 1, 0).is_err());
    let mut s = Solver::<S>::new();
    let (x, y) = add_rule_vars(&mut s, &db);
    assert!(post_association_rule(&mut s, x, y, 1, 0, 0).is_ok());
}

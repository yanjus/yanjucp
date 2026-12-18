// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The private-cover and DC variants of `ClosedItemset` (the DC
//! exclusion rule of `CoverClosure` / ClosedPattern) enumerate exactly the
//! closed frequent itemsets. The private cover filters exactly as the shared
//! one (same tree as `pv-closed`); the DC variant filters as `CoverClosure`
//! (same tree as `nv-coverclosure` under the same branching).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_itemset_var, itemset_of, post_closed_itemset, post_closed_itemset_with, post_min_support,
    ClosedOptions, ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_search::{StaticOrder, ValueOrder};
mod common;
use common::gen::tdb_dense;

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn brute(db: &TransactionDb, minsup: usize) -> BTreeSet<Vec<u32>> {
    let n = db.n_items() as u32;
    let cover = |x: &[u32]| -> Vec<usize> {
        (0..db.n_trans())
            .filter(|&t| x.iter().all(|i| db.transaction(t).unwrap().contains(i)))
            .collect()
    };
    let mut out = BTreeSet::new();
    for mask in 0u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        let c = cover(&x);
        if c.len() < minsup {
            continue;
        }
        let in_all = |i: u32| c.iter().all(|&t| db.transaction(t).unwrap().contains(&i));
        if (1..n).any(|i| !x.contains(&i) && in_all(i)) {
            continue;
        }
        out.insert(x);
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Arm {
    Pv,
    PvUnshared,
    PvDc,
    NvCoverClosure,
}

fn solve(db: &TransactionDb, arm: Arm, minsup: usize) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let mut out = BTreeSet::new();
    let nodes = if let Arm::NvCoverClosure = arm {
        let items = fim::add_item_vars(&mut s, db);
        let hi = db.n_trans().max(minsup) as i64;
        let sup = s.add_int_var(Domain::from_range(minsup as i64, hi));
        fim::post_cover_closure(&mut s, &items, sup, db).unwrap();
        s.set_branching(StaticOrder::new(
            fim::support_order_vars(&items, db),
            ValueOrder::Min,
        ));
        let r = s.solve_all_with(|st| {
            assert!(out.insert(fim::itemset(st, &items)), "duplicate solution");
            SearchControl::Continue
        });
        r.stats.nodes
    } else {
        let x = add_itemset_var(&mut s, db);
        post_min_support::<S, P>(&mut s, x, minsup);
        match arm {
            Arm::Pv => post_closed_itemset(&mut s, x),
            Arm::PvUnshared => post_closed_itemset_with(
                &mut s,
                x,
                ClosedOptions {
                    unshared: true,
                    dc_minsup: None,
                },
            ),
            _ => post_closed_itemset_with(
                &mut s,
                x,
                ClosedOptions {
                    unshared: false,
                    dc_minsup: Some(minsup),
                },
            ),
        }
        let b =
            PatternBranching::<P>::new(x, Selector::Static(fim::support_order(db))).refute_first();
        s.set_branching(b);
        let r = s.solve_all_with(|st| {
            assert!(out.insert(itemset_of(st, x)), "duplicate solution");
            SearchControl::Continue
        });
        r.stats.nodes
    };
    (out, nodes)
}

fn tdb(max_items: usize, max_trans: usize) -> impl Strategy<Value = TransactionDb> {
    tdb_dense(2..=max_items, 0..=max_trans, 20..80)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    #[test]
    fn closed_variants_match_brute_force(db in tdb(9, 150), frac in 0.0f64..0.6) {
        let minsup = ((db.n_trans() as f64 * frac).ceil() as usize).max(1);
        let want = brute(&db, minsup);
        let (pv, pv_nodes) = solve(&db, Arm::Pv, minsup);
        let (un, un_nodes) = solve(&db, Arm::PvUnshared, minsup);
        let (dc, dc_nodes) = solve(&db, Arm::PvDc, minsup);
        let (cc, cc_nodes) = solve(&db, Arm::NvCoverClosure, minsup);
        prop_assert_eq!(&pv, &want);
        prop_assert_eq!(&un, &want);
        prop_assert_eq!(&dc, &want);
        prop_assert_eq!(&cc, &want);
        prop_assert_eq!(un_nodes, pv_nodes);
        prop_assert!(dc_nodes <= pv_nodes);
        prop_assert_eq!(dc_nodes, cc_nodes, "DC variant vs CoverClosure tree");
    }
}

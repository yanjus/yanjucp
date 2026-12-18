// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Item constraints on the itemset variable (`ItemsetWeight`, membership
//! views): exact solution sets against a brute force and against the
//! native-variable formulation (`Fim` + `WeightedSum` over the item
//! variables), on random databases, weights and bounds.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    CopyingStateManager, Domain, SearchControl, Solver, StateManager, TrailingStateManager, VarId,
};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_itemset_var, add_membership_vars, add_weight_var, itemset_of, post_min_support,
    ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_propagators::WeightedSum;
mod common;
use common::oracle::sup as support;

#[derive(Clone, Debug)]
struct Query {
    minsup: usize,
    /// (weights per item id, lo, hi) constraints on Σ weights.
    sums: Vec<(Vec<u64>, i64, i64)>,
    /// forced memberships (item, value)
    forced: Vec<(u32, i64)>,
}

fn brute(db: &TransactionDb, q: &Query) -> BTreeSet<Vec<u32>> {
    let n = db.n_items() as u32;
    let mut out = BTreeSet::new();
    for mask in 0u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        if support(db, &x) < q.minsup {
            continue;
        }
        let ok_sums = q.sums.iter().all(|(w, lo, hi)| {
            let s: u64 = x.iter().map(|&i| w[i as usize]).sum();
            (s as i64) >= *lo && (s as i64) <= *hi
        });
        let ok_forced = q.forced.iter().all(|&(i, v)| x.contains(&i) == (v == 1));
        if ok_sums && ok_forced {
            out.insert(x);
        }
    }
    out
}

fn pv<S: StateManager + Default>(
    db: &TransactionDb,
    q: &Query,
    sel: Selector,
) -> BTreeSet<Vec<u32>> {
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, db);
    post_min_support::<S, ItemsetPatternVar<S>>(&mut s, x, q.minsup);
    for (w, lo, hi) in &q.sums {
        let t = add_weight_var(&mut s, x, w.clone());
        let (sm, st) = s.parts_mut();
        let v = st.get_int_var_mut(t);
        let _ = v.update_min(*lo, sm);
        let _ = v.update_max(*hi, sm);
    }
    let items: Vec<u32> = q.forced.iter().map(|&(i, _)| i).collect();
    let views = add_membership_vars(&mut s, x, &items);
    let mut infeasible = false;
    {
        let (sm, st) = s.parts_mut();
        for (b, &(_, v)) in views.iter().zip(&q.forced) {
            infeasible |= st.get_int_var_mut(*b).assign(v, sm) == yanju_core::PropagResult::Failure;
        }
    }
    let mut out = BTreeSet::new();
    if infeasible {
        return out;
    }
    s.set_branching(PatternBranching::<ItemsetPatternVar<S>>::new(x, sel));
    s.solve_all_with(|st| {
        assert!(out.insert(itemset_of(st, x)), "duplicate");
        SearchControl::Continue
    });
    out
}

fn nv(db: &TransactionDb, q: &Query) -> BTreeSet<Vec<u32>> {
    let mut s = Solver::<TrailingStateManager>::new();
    let items = fim::add_item_vars(&mut s, db);
    fim::post_fim(&mut s, &items, q.minsup, db).unwrap();
    for (w, lo, hi) in &q.sums {
        let total = s.add_int_var(Domain::from_range(*lo, *hi));
        let mut vars: Vec<VarId> = items[1..].to_vec();
        let mut ws: Vec<i64> = (1..items.len()).map(|i| w[i] as i64).collect();
        vars.push(total);
        ws.push(-1);
        let id = s.next_prop_id();
        s.add_constraint(WeightedSum::new(id, vars, ws, 0));
    }
    for &(i, v) in &q.forced {
        let (sm, st) = s.parts_mut();
        if st.get_int_var_mut(items[i as usize]).assign(v, sm) == yanju_core::PropagResult::Failure
        {
            return BTreeSet::new();
        }
    }
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        out.insert(fim::itemset(st, &items));
        SearchControl::Continue
    });
    out
}

fn check(db: &TransactionDb, q: &Query) {
    let want = brute(db, q);
    assert_eq!(nv(db, q), want, "NV {q:?}");
    for sel in [Selector::Smallest, Selector::MinExtensionSupport] {
        assert_eq!(
            pv::<TrailingStateManager>(db, q, sel.clone()),
            want,
            "PV {q:?}"
        );
        assert_eq!(
            pv::<CopyingStateManager>(db, q, sel),
            want,
            "PV copying {q:?}"
        );
    }
}

#[test]
fn weight_and_membership_fixture() {
    let db = TransactionDb::new(vec![
        vec![1, 3, 4],
        vec![2, 3, 5],
        vec![1, 2, 3, 5],
        vec![2, 5],
        vec![1, 2, 3, 5],
    ])
    .unwrap();
    let cost = vec![0, 3, 1, 4, 1, 5];
    let cat = vec![0, 1, 0, 1, 0, 0];
    for minsup in 0..4 {
        for hi in [0, 3, 5, 8, 20] {
            for lo in [0, 1, 4] {
                check(
                    &db,
                    &Query {
                        minsup,
                        sums: vec![(cost.clone(), lo, hi), (cat.clone(), 1, 1)],
                        forced: vec![],
                    },
                );
            }
        }
        check(
            &db,
            &Query {
                minsup,
                sums: vec![],
                forced: vec![(2, 1), (4, 0)],
            },
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]
    #[test]
    fn weight_and_membership_random(
        rows in prop::collection::vec(prop::collection::btree_set(1u32..7, 0..6), 1..9),
        minsup in 0usize..4,
        w1 in prop::collection::vec(0u64..6, 7),
        w2 in prop::collection::vec(0u64..2, 7),
        lo1 in 0i64..8, span1 in 0i64..12, lo2 in 0i64..3, span2 in 0i64..3,
        forced in prop::collection::vec((1u32..7, 0i64..2), 0..3),
    ) {
        let raw: Vec<Vec<u32>> = rows.into_iter().map(|r| r.into_iter().collect()).collect();
        let db = TransactionDb::with_n_items(raw, Some(7)).unwrap();
        let mut forced = forced;
        forced.sort();
        forced.dedup_by_key(|f| f.0);
        let q = Query {
            minsup,
            sums: vec![(w1, lo1, lo1 + span1), (w2, lo2, lo2 + span2)],
            forced,
        };
        check(&db, &q);
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `MinAverage` (average item weight >= v) on an itemset variable
//! enumerates exactly the brute-force frequent itemsets of average >= v,
//! in the support order and in descending-weight order, and
//! prunes as the native linear form `Σ (w_i - v) x_i >= 0` (same tree under
//! the same order).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_itemset_var, add_size_var, itemset_of, post_min_average, post_min_support,
    ItemsetPatternVar, PatternBranching, Selector,
};
use yanju_propagators::WeightedSum;
use yanju_search::{StaticOrder, ValueOrder};

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn brute(db: &TransactionDb, minsup: usize, w: &[i64], v: i64) -> BTreeSet<Vec<u32>> {
    let n = db.n_items() as u32;
    let mut out = BTreeSet::new();
    for mask in 1u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        let sup = (0..db.n_trans())
            .filter(|&t| x.iter().all(|i| db.transaction(t).unwrap().contains(i)))
            .count();
        let s: i64 = x.iter().map(|&i| w[i as usize]).sum();
        if sup >= minsup && s >= v * x.len() as i64 {
            out.insert(x);
        }
    }
    out
}

fn order(db: &TransactionDb, w: &[i64], by_weight: bool) -> Vec<u32> {
    if by_weight {
        let mut o: Vec<u32> = (1..db.n_items() as u32).collect();
        o.sort_by_key(|&i| std::cmp::Reverse(w[i as usize]));
        o
    } else {
        fim::support_order(db)
    }
}

fn pv(
    db: &TransactionDb,
    minsup: usize,
    w: &[i64],
    v: i64,
    by_weight: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, db);
    post_min_support::<S, P>(&mut s, x, minsup);
    post_min_average(&mut s, x, w, v);
    let k = add_size_var(&mut s, x);
    {
        let (sm, st) = s.parts_mut();
        let _ = st.get_int_var_mut(k).update_min(1, sm);
    }
    s.set_branching(
        PatternBranching::<P>::new(x, Selector::Static(order(db, w, by_weight))).refute_first(),
    );
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        out.insert(itemset_of(st, x));
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn nv(
    db: &TransactionDb,
    minsup: usize,
    w: &[i64],
    v: i64,
    by_weight: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let items = fim::add_item_vars(&mut s, db);
    fim::post_fim(&mut s, &items, minsup, db).unwrap();
    let n = items.len();
    let d: Vec<i64> = (1..n).map(|i| w[i] - v).collect();
    let hi: i64 = d.iter().filter(|&&x| x > 0).sum();
    let slack = s.add_int_var(Domain::from_range(0, hi.max(0)));
    let mut vars = items[1..].to_vec();
    let mut ws = d;
    vars.push(slack);
    ws.push(-1);
    let id = s.next_prop_id();
    s.add_constraint(WeightedSum::new(id, vars, ws, 0));
    let k = s.add_int_var(Domain::from_range(1, (n - 1).max(1) as i64));
    let mut vars = items[1..].to_vec();
    let mut ws = vec![1i64; vars.len()];
    vars.push(k);
    ws.push(-1);
    let id = s.next_prop_id();
    s.add_constraint(WeightedSum::new(id, vars, ws, 0));
    let mut o: Vec<_> = order(db, w, by_weight)
        .into_iter()
        .map(|i| items[i as usize])
        .collect();
    o.extend([slack, k]);
    s.set_branching(StaticOrder::new(o, ValueOrder::Min));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        out.insert(fim::itemset(st, &items));
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn tdb() -> impl Strategy<Value = (TransactionDb, Vec<i64>)> {
    (2usize..=8, 1usize..=80, 25u32..85).prop_flat_map(|(n_items, n_trans, dens)| {
        (
            proptest::collection::vec(proptest::collection::vec(0u32..100, n_items - 1), n_trans),
            proptest::collection::vec(1i64..=10, n_items),
        )
            .prop_map(move |(rows, w)| {
                let raw: Vec<Vec<u32>> = rows
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .enumerate()
                            .filter(|&(_, b)| b < dens)
                            .map(|(i, _)| i as u32 + 1)
                            .collect()
                    })
                    .collect();
                (TransactionDb::with_n_items(raw, Some(n_items)).unwrap(), w)
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    #[test]
    fn min_average(input in tdb(), frac in 0.0f64..0.5, v in 1i64..=10, by_weight in any::<bool>()) {
        let (db, w) = input;
        let minsup = ((db.n_trans() as f64 * frac).ceil() as usize).max(1);
        let want = brute(&db, minsup, &w, v);
        let (a, na) = pv(&db, minsup, &w, v, by_weight);
        let (b, nb) = nv(&db, minsup, &w, v, by_weight);
        prop_assert_eq!(&a, &want);
        prop_assert_eq!(&b, &want);
        prop_assert_eq!(na, nb);
    }
}

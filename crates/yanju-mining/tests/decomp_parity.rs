// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The decomposed (STD) models give exactly the solutions of the
//! native-variable globals and of a brute force: frequent and closed
//! itemsets (with support and class-support values), frequent sequential
//! patterns, and time-constrained ones. On both state managers and with
//! the default fix-point and AC-3.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    CopyingStateManager, SearchControl, Solver, StateManager, TrailingStateManager, VarId,
};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::decomp::{post_std_itemset, post_std_sequence, StdItemsetOptions};
use yanju_mining::{fim, spm};
use yanju_propagators::PropFifo;
mod common;
use common::oracle::cover;

fn solver<S: StateManager + Default>(ac3: bool) -> Solver<S> {
    let mut s = Solver::<S>::new();
    if ac3 {
        s.add_property(PropFifo::<S>::new());
    }
    s
}

// ---------------------------------------------------------------- itemsets

/// (itemset, support) of every frequent (closed) itemset by enumeration.
fn brute_items(db: &TransactionDb, minsup: usize, closed: bool) -> BTreeSet<(Vec<u32>, usize)> {
    let n = db.n_items() as u32;
    let mut out = BTreeSet::new();
    for mask in 0u32..(1 << (n - 1)) {
        let x: Vec<u32> = (1..n).filter(|&i| mask >> (i - 1) & 1 == 1).collect();
        let c = cover(db, &x);
        if c.len() < minsup {
            continue;
        }
        if closed {
            let in_all = |i: u32| c.iter().all(|&t| db.transaction(t).unwrap().contains(&i));
            if (1..n).any(|i| !x.contains(&i) && in_all(i)) {
                continue;
            }
        }
        out.insert((x, c.len()));
    }
    out
}

fn std_items<S: StateManager + Default>(
    db: &TransactionDb,
    minsup: usize,
    closed: bool,
    ac3: bool,
) -> BTreeSet<(Vec<u32>, usize)> {
    let mut s = solver::<S>(ac3);
    let opts = StdItemsetOptions {
        minsup,
        closed,
        support: Some((0, db.n_trans())),
        class_masks: vec![],
    };
    let m = post_std_itemset(&mut s, db, &opts).unwrap();
    let sup = m.support.unwrap();
    let mut out = BTreeSet::new();
    let mut dup = false;
    s.solve_all_with(|st| {
        let v = st.get_int_var(sup);
        assert_eq!(v.min(), v.max(), "support not fixed at a solution");
        dup |= !out.insert((m.itemset(st), v.min() as usize));
        SearchControl::Continue
    });
    assert!(!dup, "an itemset was found twice");
    out
}

fn nv_items(db: &TransactionDb, minsup: usize, closed: bool) -> BTreeSet<Vec<u32>> {
    let mut s = Solver::<TrailingStateManager>::new();
    let m = if closed {
        fim::ItemsetModel::closed(&mut s, db, minsup)
    } else {
        fim::ItemsetModel::frequent(&mut s, db, minsup)
    }
    .unwrap();
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        out.insert(m.itemset(st));
        SearchControl::Continue
    });
    out
}

fn check_items(db: &TransactionDb, minsup: usize) {
    for closed in [false, true] {
        let want = brute_items(db, minsup, closed);
        let want_sets: BTreeSet<Vec<u32>> = want.iter().map(|(x, _)| x.clone()).collect();
        assert_eq!(
            nv_items(db, minsup, closed),
            want_sets,
            "NV closed={closed}"
        );
        for ac3 in [false, true] {
            assert_eq!(
                std_items::<TrailingStateManager>(db, minsup, closed, ac3),
                want
            );
            assert_eq!(
                std_items::<CopyingStateManager>(db, minsup, closed, ac3),
                want
            );
        }
    }
}

#[test]
fn std_itemsets_pasquier() {
    let db = TransactionDb::new(vec![
        vec![1, 3, 4],
        vec![2, 3, 5],
        vec![1, 2, 3, 5],
        vec![2, 5],
        vec![1, 2, 3, 5],
    ])
    .unwrap();
    for minsup in 0..=6 {
        check_items(&db, minsup);
    }
}

#[test]
fn std_class_supports() {
    let db = TransactionDb::new(vec![vec![1, 2], vec![1], vec![2, 3], vec![1, 2, 3]]).unwrap();
    let mask = vec![true, false, true, false];
    let mut s = Solver::<TrailingStateManager>::new();
    let opts = StdItemsetOptions {
        minsup: 1,
        closed: false,
        support: None,
        class_masks: vec![mask.clone(), mask.iter().map(|b| !b).collect()],
    };
    let m = post_std_itemset(&mut s, &db, &opts).unwrap();
    let (p, n) = (m.class_supports[0], m.class_supports[1]);
    let mut seen = 0;
    s.solve_all_with(|st| {
        let x = m.itemset(st);
        let c = cover(&db, &x);
        let cp = c.iter().filter(|&&t| mask[t]).count() as i64;
        assert_eq!(st.get_int_var(p).min(), cp);
        assert_eq!(st.get_int_var(n).min(), c.len() as i64 - cp);
        seen += 1;
        SearchControl::Continue
    });
    assert_eq!(seen, brute_items(&db, 1, false).len());
}

// --------------------------------------------------------------- sequences

fn collect(s: &mut Solver<impl StateManager>, vars: &[VarId]) -> BTreeSet<Vec<u32>> {
    let mut out = BTreeSet::new();
    let mut dup = false;
    s.solve_all_with(|st| {
        dup |= !out.insert(spm::decode(st, vars));
        SearchControl::Continue
    });
    assert!(!dup, "a pattern was found twice");
    out
}

fn nv_seq(
    db: &SequenceDb,
    l: usize,
    minsup: usize,
    o: Option<spm::TimeOptions>,
) -> BTreeSet<Vec<u32>> {
    let mut s = Solver::<TrailingStateManager>::new();
    let vars = match o {
        None => spm::post_ppic(&mut s, l, minsup, db),
        Some(o) => spm::post_ppict(&mut s, l, minsup, db, o).unwrap(),
    };
    collect(&mut s, &vars)
}

fn std_seq<S: StateManager + Default>(
    db: &SequenceDb,
    l: usize,
    minsup: usize,
    o: Option<spm::TimeOptions>,
    ac3: bool,
) -> BTreeSet<Vec<u32>> {
    let mut s = solver::<S>(ac3);
    let m = post_std_sequence(&mut s, l, minsup, db, o).unwrap();
    collect(&mut s, &m.pattern)
}

fn brute_seq(
    db: &SequenceDb,
    l: usize,
    minsup: usize,
    o: Option<spm::TimeOptions>,
) -> BTreeSet<Vec<u32>> {
    let items = db.frequent_items(1);
    let sup = |p: &[u32]| match o {
        None => spm::support(db, p),
        Some(o) => spm::support_with_time(db, p, &o),
    };
    let mut out = BTreeSet::new();
    let mut stack: Vec<Vec<u32>> = items.iter().map(|&i| vec![i]).collect();
    while let Some(p) = stack.pop() {
        if sup(&p) >= minsup {
            out.insert(p.clone());
        }
        if p.len() < l {
            for &i in &items {
                let mut q = p.clone();
                q.push(i);
                stack.push(q);
            }
        }
    }
    out
}

fn check_seq(db: &SequenceDb, l: usize, minsup: usize, o: Option<spm::TimeOptions>) {
    let want = brute_seq(db, l, minsup, o);
    assert_eq!(nv_seq(db, l, minsup, o), want, "NV {o:?}");
    for ac3 in [false, true] {
        assert_eq!(
            std_seq::<TrailingStateManager>(db, l, minsup, o, ac3),
            want,
            "{o:?}"
        );
        assert_eq!(
            std_seq::<CopyingStateManager>(db, l, minsup, o, ac3),
            want,
            "{o:?}"
        );
    }
}

fn time_opts() -> Vec<Option<spm::TimeOptions>> {
    vec![
        None,
        Some(spm::TimeOptions::default()),
        Some(spm::TimeOptions::new(0, u64::MAX, 0, 1)),
        Some(spm::TimeOptions::new(0, 3, 0, u64::MAX)),
        Some(spm::TimeOptions::new(2, 5, 1, 2)),
    ]
}

#[test]
fn std_sequences_fixture() {
    let db = SequenceDb::new(
        vec![
            vec![1, 2, 4, 3, 2],
            vec![2, 1, 1, 4, 3, 1, 2],
            vec![1, 2, 4, 4, 2, 5, 3],
            vec![1, 3, 3, 2],
        ],
        None,
    )
    .unwrap();
    for o in time_opts() {
        for minsup in 1..=4 {
            check_seq(&db, 4, minsup, o);
        }
    }
}

#[test]
fn std_sequences_timed_fixture() {
    let db = SequenceDb::new(
        vec![
            vec![1, 2, 4, 3, 2],
            vec![2, 1, 1, 4, 3, 1, 2],
            vec![1, 3, 3, 2],
        ],
        Some(vec![
            vec![2, 5, 6, 10, 11],
            vec![1, 2, 9, 12, 15, 18, 24],
            vec![1, 2, 2, 4],
        ]),
    )
    .unwrap();
    for o in [
        Some(spm::TimeOptions::new(0, 10, 1, 4)),
        Some(spm::TimeOptions::new(3, 20, 0, 7)),
        Some(spm::TimeOptions::new(0, u64::MAX, 0, 0)),
    ] {
        for minsup in 1..=3 {
            check_seq(&db, 3, minsup, o);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn std_itemsets_random(
        rows in prop::collection::vec(prop::collection::btree_set(1u32..7, 0..6), 1..9),
        minsup in 0usize..5,
    ) {
        let raw: Vec<Vec<u32>> = rows.into_iter().map(|r| r.into_iter().collect()).collect();
        let db = TransactionDb::with_n_items(raw, Some(7)).unwrap();
        check_items(&db, minsup);
    }

    #[test]
    fn std_sequences_random(
        seqs in prop::collection::vec(prop::collection::vec(1u32..5, 1..7), 1..6),
        minsup in 1usize..4,
        oi in 0usize..5,
    ) {
        let db = SequenceDb::new(seqs, None).unwrap();
        check_seq(&db, 3, minsup, time_opts()[oi]);
    }
}

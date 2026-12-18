// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Terminate / forbid-terminate decisions (`PatternBranching::
//! terminate_first`) enumerate exactly the solutions of the plain
//! refinement branching, each once: frequent and closed itemsets, plain and
//! time-constrained sequences (minimum span: termination forbidden by
//! `MinSupport` below the complete support).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_itemset_var, add_sequence_var, add_timed_sequence_var, itemset_of, post_closed_itemset,
    post_min_support, sequence_of, ItemsetPatternVar, PatternBranching, Selector,
    SequencePatternVar,
};
use yanju_mining::spm::TimeOptions;
mod common;
use common::gen::tdb_dense;

type S = TrailingStateManager;
type Ip = ItemsetPatternVar<S>;
type Sp = SequencePatternVar<S>;

fn itemsets(
    db: &TransactionDb,
    minsup: usize,
    closed: bool,
    tf: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, db);
    post_min_support::<S, Ip>(&mut s, x, minsup);
    if closed {
        post_closed_itemset(&mut s, x);
    }
    let mut b =
        PatternBranching::<Ip>::new(x, Selector::Static(fim::support_order(db))).refute_first();
    if tf {
        b = b.terminate_first();
    }
    s.set_branching(b);
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(out.insert(itemset_of(st, x)), "duplicate itemset");
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn sequences(
    db: &SequenceDb,
    o: Option<TimeOptions>,
    minsup: usize,
    tf: bool,
) -> BTreeSet<Vec<u32>> {
    let mut s = Solver::<S>::new();
    let x = match o {
        Some(o) => add_timed_sequence_var(&mut s, db, o).unwrap(),
        None => add_sequence_var(&mut s, db),
    };
    post_min_support::<S, Sp>(&mut s, x, minsup);
    let mut b = PatternBranching::<Sp>::new(x, Selector::MaxExtensionSupport);
    if tf {
        b = b.terminate_first();
    }
    s.set_branching(b);
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        assert!(out.insert(sequence_of(st, x)), "duplicate sequence");
        SearchControl::Continue
    });
    out
}

fn tdb() -> impl Strategy<Value = TransactionDb> {
    tdb_dense(2..=8, 1..=90, 20..85)
}

fn sdb() -> impl Strategy<Value = SequenceDb> {
    (1usize..=6).prop_flat_map(|n| {
        prop::collection::vec(prop::collection::vec((1u32..=4, 0u64..=3), 0..=8), n).prop_map(
            |rows| {
                let seqs = rows
                    .iter()
                    .map(|r| r.iter().map(|e| e.0).collect())
                    .collect();
                let times = rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .scan(0u64, |t, e| {
                                *t += e.1;
                                Some(*t)
                            })
                            .collect()
                    })
                    .collect();
                SequenceDb::new(seqs, Some(times)).unwrap()
            },
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn itemsets_same_solutions(db in tdb(), frac in 0.0f64..0.7, closed in any::<bool>()) {
        let minsup = ((db.n_trans() as f64 * frac).ceil() as usize).max(1);
        let (a, _) = itemsets(&db, minsup, closed, false);
        let (b, _) = itemsets(&db, minsup, closed, true);
        prop_assert_eq!(a, b);
    }

    #[test]
    fn sequences_same_solutions(db in sdb(), minsup in 1usize..4, min_span in 0u64..5, timed in any::<bool>()) {
        let o = timed.then_some(TimeOptions { min_span, max_span: u64::MAX, min_gap: 0, max_gap: u64::MAX });
        prop_assert_eq!(sequences(&db, o, minsup, false), sequences(&db, o, minsup, true));
    }
}

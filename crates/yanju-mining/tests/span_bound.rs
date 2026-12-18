// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `MinSpanBound` (bounded extension consistency for the minimum span)
//! removes no solution, never explores more nodes than the
//! termination check alone, and the post-filter `min_span_support`
//! matches the definition (`support_with_time` without gaps).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::SequenceDb;
use yanju_mining::pattern::{
    add_timed_sequence_var, post_min_span_bound, post_min_support, sequence_of, PatternBranching,
    Selector, SequencePatternVar,
};
use yanju_mining::spm::{self, TimeOptions};
mod common;
use common::gen::{time_opts, timed_sdb};

type S = TrailingStateManager;
type Sv = SequencePatternVar<S>;

fn solve(db: &SequenceDb, o: TimeOptions, minsup: usize, bound: bool) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_timed_sequence_var(&mut s, db, o).unwrap();
    post_min_support::<S, Sv>(&mut s, x, minsup);
    if bound {
        post_min_span_bound(&mut s, x, minsup).unwrap();
    }
    s.set_branching(PatternBranching::<Sv>::new(
        x,
        Selector::MaxExtensionSupport,
    ));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        let p = sequence_of(st, x);
        if !p.is_empty() {
            assert!(out.insert(p), "duplicate solution");
        }
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn arb_db() -> impl Strategy<Value = SequenceDb> {
    timed_sdb(1..=8, 0..=9)
}

fn arb_opts() -> impl Strategy<Value = TimeOptions> {
    time_opts(1..=8, 0..=2)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn span_bound_keeps_every_solution(db in arb_db(), o in arb_opts(), minsup in 1usize..4) {
        let (plain, n_plain) = solve(&db, o, minsup, false);
        let (bounded, n_bounded) = solve(&db, o, minsup, true);
        prop_assert_eq!(&bounded, &plain);
        prop_assert!(n_bounded <= n_plain);
        for p in &plain {
            prop_assert!(spm::support_with_time(&db, p, &o) >= minsup);
        }
    }

    #[test]
    fn post_filter_matches_definition(db in arb_db(), span in 0u64..10, p in prop::collection::vec(1u32..=4, 2..=4)) {
        let o = TimeOptions { min_span: span, max_span: u64::MAX, min_gap: 0, max_gap: u64::MAX };
        prop_assert_eq!(spm::min_span_support(&db, &p, span), spm::support_with_time(&db, &p, &o));
    }
}

/// The bound prunes: one long sequence holds the only span-feasible
/// occurrences, the others are short.
#[test]
fn span_bound_prunes() {
    let mut seqs = vec![vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 4]];
    let mut times = vec![(0..10).collect::<Vec<u64>>()];
    for _ in 0..5 {
        seqs.push(vec![1, 2, 3, 4]);
        times.push(vec![0, 1, 2, 3]);
    }
    let db = SequenceDb::new(seqs, Some(times)).unwrap();
    let o = TimeOptions {
        min_span: 6,
        max_span: u64::MAX,
        min_gap: 0,
        max_gap: u64::MAX,
    };
    let (a, na) = solve(&db, o, 2, false);
    let (b, nb) = solve(&db, o, 2, true);
    assert_eq!(a, b);
    assert!(nb < na, "bound {nb} nodes vs plain {na}");
}

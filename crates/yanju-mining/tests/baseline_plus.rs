// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Strengthened native-variable baselines:
//! * ClosedFim+ (`ClosedFimOptions`: skip refuted items, rescan only when
//!   the cover changed): the closed frequent itemsets of a brute force,
//!   everywhere, and the same search tree as OscaR's `ClosedFIM` for every
//!   combination of the two shortcuts;
//! * PPICt with the minimum-span bound (`post_ppict_with(.., true)`): the
//!   same patterns as plain PPICt and as a brute force over
//!   `spm::support_with_time`, never more nodes.

mod fim_common;

use fim_common::*;
use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{SearchControl, Solver, StateManager, TrailingStateManager, VarId};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::fim::{self, ClosedFimOptions};
use yanju_mining::spm::{self, TimeOptions};
use yanju_search::{StaticOrder, ValueOrder};
mod common;
use common::gen::{tdb, time_opts, timed_sdb};

const OPTS: [ClosedFimOptions; 4] = [
    ClosedFimOptions {
        skip_refuted: false,
        rescan_on_cover_change: false,
    },
    ClosedFimOptions {
        skip_refuted: true,
        rescan_on_cover_change: false,
    },
    ClosedFimOptions {
        skip_refuted: false,
        rescan_on_cover_change: true,
    },
    ClosedFimOptions {
        skip_refuted: true,
        rescan_on_cover_change: true,
    },
];

struct ClosedPlusB<'a>(&'a TransactionDb, usize, ClosedFimOptions);
impl ModelBuilder for ClosedPlusB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.0);
        fim::post_closed_fim_with(s, &items, self.1, self.0, self.2).unwrap();
        (items, None)
    }
}

/// `(solutions, nodes, failures)` with the support-order branching (the
/// benchmark's), value 0 or 1 first.
fn tree(
    db: &TransactionDb,
    minsup: usize,
    o: ClosedFimOptions,
    one_first: bool,
) -> (Vec<Vec<u32>>, u64, u64) {
    let mut s = Solver::<TrailingStateManager>::new();
    let items = fim::add_item_vars(&mut s, db);
    fim::post_closed_fim_with(&mut s, &items, minsup, db, o).unwrap();
    let order = fim::support_order_vars(&items, db);
    let vo = if one_first {
        ValueOrder::Max
    } else {
        ValueOrder::Min
    };
    s.set_branching(StaticOrder::new(order, vo));
    let mut sols = Vec::new();
    let r = s.solve_all_with(|st| {
        sols.push(fim::itemset(st, &items));
        SearchControl::Continue
    });
    sols.sort();
    (sols, r.stats.nodes, r.stats.backtracks)
}

fn check_closed(db: &TransactionDb, minsup: usize) {
    let want = bf_closed(db, minsup);
    let base = [false, true].map(|f| tree(db, minsup, OPTS[0], f));
    for o in OPTS {
        assert_eq!(
            run_everywhere(db, &ClosedPlusB(db, minsup, o)),
            want,
            "{o:?}"
        );
        for (k, f) in [false, true].into_iter().enumerate() {
            let t = tree(db, minsup, o, f);
            assert_eq!(t, base[k], "same tree as ClosedFIM: {o:?} one_first {f}");
        }
    }
}

#[test]
fn closed_plus_fixtures() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        for minsup in 0..=db.n_trans() + 1 {
            check_closed(&db, minsup);
        }
    }
}

// ---- PPICt with the minimum-span bound ----

fn ppict(
    db: &SequenceDb,
    o: TimeOptions,
    minsup: usize,
    max_len: usize,
    bound: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<TrailingStateManager>::new();
    let vars = spm::post_ppict_with(&mut s, max_len, minsup, db, o, bound).unwrap();
    let mut got = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(
            got.insert(spm::decode(st, &vars)),
            "pattern enumerated twice"
        );
        SearchControl::Continue
    });
    (got, r.stats.nodes)
}

fn bf(db: &SequenceDb, o: &TimeOptions, minsup: usize, max_len: usize) -> BTreeSet<Vec<u32>> {
    let mut all = BTreeSet::new();
    for s in db.sequences() {
        for mask in 1u32..(1 << s.len()) {
            let p: Vec<u32> = (0..s.len())
                .filter(|j| mask & (1 << j) != 0)
                .map(|j| s[j])
                .collect();
            if p.len() <= max_len {
                all.insert(p);
            }
        }
    }
    all.into_iter()
        .filter(|p| spm::support_with_time(db, p, o) >= minsup)
        .collect()
}

fn check_span(db: &SequenceDb, o: TimeOptions, minsup: usize) {
    let l = db.len_seq_max();
    if minsup == 0 || l == 0 {
        return;
    }
    let want = bf(db, &o, minsup, l);
    let (plain, n0) = ppict(db, o, minsup, l, false);
    let (bounded, n1) = ppict(db, o, minsup, l, true);
    assert_eq!(plain, want, "PPICt {o:?} minsup {minsup}");
    assert_eq!(bounded, want, "PPICt + span bound {o:?} minsup {minsup}");
    assert!(n1 <= n0, "the bound never adds nodes ({n1} > {n0})");
    if o.min_span == 0 {
        assert_eq!(n1, n0, "no minimum span: the bound is a no-op");
    }
}

fn arb_sdb() -> impl Strategy<Value = SequenceDb> {
    timed_sdb(1..=5, 0..=7)
}

fn arb_opts() -> impl Strategy<Value = TimeOptions> {
    time_opts(0..=6, 0..=2)
}

#[test]
fn span_bound_prunes_on_a_fixture() {
    // Item 1 is frequent with item 2 right after it, but only sequence 0
    // leaves room for a span of 5 after its 1: the bound cuts <1 ..>.
    let db = SequenceDb::new(
        vec![vec![1, 2, 3, 3], vec![1, 2, 3], vec![3, 1, 2]],
        Some(vec![vec![0, 1, 5, 6], vec![0, 1, 2], vec![0, 4, 5]]),
    )
    .unwrap();
    let o = TimeOptions::new(5, u64::MAX, 0, u64::MAX);
    check_span(&db, o, 2);
    let (_, n0) = ppict(&db, o, 2, 4, false);
    let (_, n1) = ppict(&db, o, 2, 4, true);
    assert!(n1 < n0, "{n1} vs {n0}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn closed_plus_random(db in tdb(7, 12), frac in 0.0f64..1.1) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_closed(&db, minsup);
    }

    #[test]
    fn closed_plus_multiword(db in tdb(5, 150), frac in 0.0f64..0.8) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_closed(&db, minsup);
    }

    #[test]
    fn span_bound_random(db in arb_sdb(), o in arb_opts(), minsup in 1usize..4) {
        check_span(&db, o, minsup);
    }
}

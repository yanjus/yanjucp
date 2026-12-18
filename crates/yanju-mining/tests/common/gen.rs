// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Proptest generators. Items are `1..n_items`; times are cumulative sums
//! of random steps.

use proptest::prelude::*;
use std::ops::{Range, RangeInclusive};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::spm::TimeOptions;

/// Transactions from one row of flags per transaction (`flag(i)` true:
/// item `i + 1` is present).
fn rows_to_tdb<T: Copy>(
    rows: Vec<Vec<T>>,
    n_items: usize,
    flag: impl Fn(T) -> bool,
) -> TransactionDb {
    let raw: Vec<Vec<u32>> = rows
        .into_iter()
        .map(|r| {
            r.into_iter()
                .enumerate()
                .filter(|(_, b)| flag(*b))
                .map(|(i, _)| i as u32 + 1)
                .collect()
        })
        .collect();
    TransactionDb::with_n_items(raw, Some(n_items)).unwrap()
}

/// `1..=max_items` item ids, `0..=max_trans` transactions, every item
/// present with probability 1/2.
pub fn tdb(max_items: usize, max_trans: usize) -> impl Strategy<Value = TransactionDb> {
    (1..=max_items, 0..=max_trans).prop_flat_map(|(n_items, n_trans)| {
        let real = n_items - 1;
        proptest::collection::vec(proptest::collection::vec(any::<bool>(), real), n_trans)
            .prop_map(move |rows| rows_to_tdb(rows, n_items, |b| b))
    })
}

/// `items` item ids, `trans` transactions, every item present with a
/// probability of `dens` percent (one density per database).
pub fn tdb_dense(
    items: RangeInclusive<usize>,
    trans: RangeInclusive<usize>,
    dens: Range<u32>,
) -> impl Strategy<Value = TransactionDb> {
    (items, trans, dens).prop_flat_map(|(n_items, n_trans, dens)| {
        let real = n_items - 1;
        proptest::collection::vec(proptest::collection::vec(0u32..100, real), n_trans)
            .prop_map(move |rows| rows_to_tdb(rows, n_items, |b| b < dens))
    })
}

/// [`tdb_dense`] with a label in `{0, 1}` per transaction.
pub fn tdb_dense_labelled(
    items: RangeInclusive<usize>,
    trans: RangeInclusive<usize>,
    dens: Range<u32>,
) -> impl Strategy<Value = TransactionDb> {
    (items, trans, dens).prop_flat_map(|(n_items, n_trans, dens)| {
        (
            proptest::collection::vec(proptest::collection::vec(0u32..100, n_items - 1), n_trans),
            proptest::collection::vec(0i32..2, n_trans),
        )
            .prop_map(move |(rows, labels)| {
                rows_to_tdb(rows, n_items, |b| b < dens)
                    .with_labels(labels)
                    .unwrap()
            })
    })
}

/// Cumulative times of `(symbol, step)` events.
pub fn times_of(events: &[(u32, u64)]) -> Vec<u64> {
    events
        .iter()
        .scan(0u64, |t, e| {
            *t += e.1;
            Some(*t)
        })
        .collect()
}

/// A database of `(symbol, time step)` rows, with times when `timed`.
pub fn rows_to_sdb(rows: &[Vec<(u32, u64)>], timed: bool) -> SequenceDb {
    let seqs: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| r.iter().map(|e| e.0).collect())
        .collect();
    let times = timed.then(|| rows.iter().map(|r| times_of(r)).collect());
    SequenceDb::new(seqs, times).unwrap()
}

/// `n` timed sequences of `len` events over the symbols `1..=4`, time
/// steps in `0..=3`.
pub fn timed_sdb(
    n: RangeInclusive<usize>,
    len: RangeInclusive<usize>,
) -> impl Strategy<Value = SequenceDb> {
    n.prop_flat_map(move |n| {
        prop::collection::vec(prop::collection::vec((1u32..=4, 0u64..=3), len.clone()), n)
            .prop_map(|rows| rows_to_sdb(&rows, true))
    })
}

/// Time options with the minimum span in `min_span`, the minimum gap in
/// `min_gap`, and each maximum either unbounded or the minimum plus up to 6
/// (span) or 4 (gap).
pub fn time_opts(
    min_span: RangeInclusive<u64>,
    min_gap: RangeInclusive<u64>,
) -> impl Strategy<Value = TimeOptions> {
    (
        min_span,
        0u64..=6,
        min_gap,
        0u64..=4,
        any::<bool>(),
        any::<bool>(),
    )
        .prop_map(
            |(min_span, dspan, min_gap, dgap, inf_span, inf_gap)| TimeOptions {
                min_span,
                max_span: if inf_span { u64::MAX } else { min_span + dspan },
                min_gap,
                max_gap: if inf_gap { u64::MAX } else { min_gap + dgap },
            },
        )
}

/// Time options in OscaR's order with the minimum span in `0..=span`, the
/// minimum gap in `0..=gap` and each maximum in `0..=bound` or unbounded
/// (independently of the minima).
pub fn time_opts_free(span: u64, bound: u64, gap: u64) -> impl Strategy<Value = TimeOptions> {
    let bound = prop_oneof![0u64..=bound, Just(u64::MAX)];
    (0u64..=span, bound.clone(), 0u64..=gap, bound)
        .prop_map(|(a, b, c, d)| TimeOptions::new(a, b, c, d))
}

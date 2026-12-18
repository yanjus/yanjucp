// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Property-based tests for `Domain::next_value` / `Domain::prev_value`
//! against a `BTreeSet` model.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::domain::Domain;

/// Build a domain over `[lo, hi]` and remove `removed` from it, returning the
/// domain and the matching `BTreeSet` model.
fn build(lo: i64, width: i64, removed: &[i64]) -> (Domain, BTreeSet<i64>) {
    let hi = lo + width;
    let mut d = Domain::from_range(lo, hi);
    let mut model: BTreeSet<i64> = (lo..=hi).collect();
    for &r in removed {
        let v = lo + r.rem_euclid(width + 1);
        let _ = d.remove(v);
        model.remove(&v);
    }
    (d, model)
}

proptest! {
    #[test]
    fn prop_next_prev_value_match_btreeset(
        lo in -1000i64..1000,
        width in 0i64..600,
        removed in prop::collection::vec(any::<i64>(), 0..400),
        probes in prop::collection::vec(-1700i64..1700, 1..40),
    ) {
        let (d, model) = build(lo, width, &removed);
        for p in probes {
            prop_assert_eq!(d.next_value(p), model.range(p..).next().copied());
            prop_assert_eq!(d.prev_value(p), model.range(..=p).next_back().copied());
        }
        prop_assert_eq!(d.next_value(i64::MIN), model.first().copied());
        prop_assert_eq!(d.prev_value(i64::MAX), model.last().copied());
        prop_assert_eq!(d.next_value(i64::MAX), model.range(i64::MAX..).next().copied());
        prop_assert_eq!(d.prev_value(i64::MIN), model.range(..=i64::MIN).next_back().copied());
    }

    #[test]
    fn prop_next_value_walk_equals_iter(
        lo in -300i64..300,
        width in 0i64..300,
        removed in prop::collection::vec(any::<i64>(), 0..300),
    ) {
        let (d, model) = build(lo, width, &removed);
        let mut fwd = Vec::new();
        let mut v = d.next_value(i64::MIN);
        while let Some(x) = v {
            fwd.push(x);
            v = d.next_value(x + 1);
        }
        prop_assert_eq!(&fwd, &model.iter().copied().collect::<Vec<_>>());
        let mut bwd = Vec::new();
        let mut v = d.prev_value(i64::MAX);
        while let Some(x) = v {
            bwd.push(x);
            v = d.prev_value(x - 1);
        }
        bwd.reverse();
        prop_assert_eq!(fwd, bwd);
    }
}

/// Map a small "slot" to a value of a universe with the given spacing, so
/// the same draw yields a dense (spacing 1) or a very wide set.
fn spread(slot: i64, spacing: i64) -> i64 {
    slot * spacing
}

proptest! {
    /// Bitset, Discrete and Auto storages agree with a `BTreeSet` model on
    /// every operation of a random walk (results, contents, bounds, size,
    /// `next_value`/`prev_value`), dense or spread out.
    #[test]
    fn prop_storages_agree_with_btreeset(
        slots in prop::collection::vec(-200i64..200, 1..120),
        ops in prop::collection::vec((0u8..9, -230i64..230), 1..80),
        spacing in prop::sample::select(vec![1i64, 3, 1_000, 1_000_000_000_000]),
    ) {
        use yanju_core::{DomainStorage, PropagResult};
        let vals: Vec<i64> = slots.iter().map(|&s| spread(s, spacing)).collect();
        let mut model: BTreeSet<i64> = vals.iter().copied().collect();
        let mut doms: Vec<Domain> = [DomainStorage::Bitset, DomainStorage::Discrete, DomainStorage::Auto]
            .into_iter()
            .filter_map(|s| Domain::try_from_values_with_storage(&vals, s))
            .collect();
        // Bitset is only refused when the span is too wide.
        prop_assert!(doms.len() == 3 || spacing == 1_000_000_000_000);
        for (op, slot) in ops {
            let x = spread(slot, spacing) + i64::from(op % 2 == 1 && spacing > 1);
            let before = model.len();
            match op {
                0..=3 => { model.remove(&x); }
                4 => model.retain(|&v| v >= x),
                5 => model.retain(|&v| v <= x),
                6 => model.retain(|&v| v == x),
                _ => {}
            }
            let expected = if model.is_empty() {
                PropagResult::Failure
            } else if model.len() != before {
                PropagResult::Changed
            } else {
                PropagResult::NoChange
            };
            for d in &mut doms {
                let got = match op {
                    0..=3 => d.remove(x),
                    4 => d.update_min(x),
                    5 => d.update_max(x),
                    6 => d.assign(x),
                    _ => PropagResult::NoChange,
                };
                if op <= 6 && before > 0 {
                    prop_assert_eq!(got, expected);
                }
                prop_assert!(d.iter().eq(model.iter().copied()));
                prop_assert_eq!(d.size(), model.len());
                prop_assert_eq!(d.next_value(x), model.range(x..).next().copied());
                prop_assert_eq!(d.prev_value(x), model.range(..=x).next_back().copied());
                prop_assert_eq!(d.contains(x), model.contains(&x));
            }
            if model.is_empty() {
                break;
            }
        }
    }
}

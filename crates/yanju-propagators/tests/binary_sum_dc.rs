// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two-term `WeightedSum` is domain consistent: the root fix-point equals the
//! projections of the brute-force solution set, for unit weights over
//! hole-free domains (the O(1) interval fast path), domains with holes and
//! non-unit weights (the value walk); and the objective channel under
//! search-time bound changes.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::domain::Domain;
use yanju_core::solver::Solver;
use yanju_core::state::TrailingStateManager;
use yanju_core::variables::{PropId, VarId};
use yanju_core::PropagResult;
use yanju_propagators::WeightedSum;

fn values(s: &Solver<TrailingStateManager>, x: VarId) -> Vec<i64> {
    s.store().get_int_var(x).domain().iter().collect()
}

fn check(dx: Vec<i64>, dy: Vec<i64>, wx: i64, wy: i64, total: i64) {
    let mut s = Solver::<TrailingStateManager>::new();
    let x = s.add_int_var(Domain::from_values(&dx));
    let y = s.add_int_var(Domain::from_values(&dy));
    s.add_constraint(WeightedSum::new(PropId(0), vec![x, y], vec![wx, wy], total));
    let dx: BTreeSet<i64> = dx.into_iter().collect();
    let dy: BTreeSet<i64> = dy.into_iter().collect();
    let r = s.propagate();
    let sols: Vec<(i64, i64)> = dx
        .iter()
        .flat_map(|&a| dy.iter().map(move |&b| (a, b)))
        .filter(|&(a, b)| {
            i128::from(wx) * i128::from(a) + i128::from(wy) * i128::from(b) == i128::from(total)
        })
        .collect();
    if sols.is_empty() {
        assert_eq!(r, PropagResult::Failure, "no solution but no failure");
        return;
    }
    assert_ne!(r, PropagResult::Failure, "failure with solutions {sols:?}");
    let px: Vec<i64> = sols
        .iter()
        .map(|p| p.0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let py: Vec<i64> = sols
        .iter()
        .map(|p| p.1)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(values(&s, x), px, "x");
    assert_eq!(values(&s, y), py, "y");
}

fn dom() -> impl Strategy<Value = Vec<i64>> {
    prop_oneof![
        (-60i64..60, 1i64..50).prop_map(|(lo, w)| (lo..lo + w).collect()),
        proptest::collection::btree_set(-60i64..60, 1..30).prop_map(|s| s.into_iter().collect()),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]
    #[test]
    fn two_term_sum_is_domain_consistent(
        dx in dom(), dy in dom(),
        wx in prop_oneof![Just(1i64), Just(-1), Just(2), Just(-3)],
        wy in prop_oneof![Just(1i64), Just(-1), Just(2), Just(-1)],
        total in -80i64..80,
    ) {
        check(dx, dy, wx, wy, total);
    }
}

#[test]
fn unit_channel_over_a_wide_interval() {
    // score + neg = 0 over 0..=10^6: the objective channel of `pvbench disc`.
    let mut s = Solver::<TrailingStateManager>::new();
    let score = s.add_int_var(Domain::from_range(0, 1_000_000));
    let neg = s.add_int_var(Domain::from_range(-1_000_000, 0));
    s.add_constraint(WeightedSum::new(PropId(0), vec![score, neg], vec![1, 1], 0));
    assert_ne!(s.propagate(), PropagResult::Failure);
    for k in 1..2000i64 {
        s.push_node();
        let (sm, st) = s.parts_mut();
        let r = st.get_int_var_mut(neg).update_max(-k * 100, sm);
        assert_eq!(r, PropagResult::Changed);
        assert_ne!(s.propagate(), PropagResult::Failure);
        let d = s.store().get_int_var(score).domain();
        assert_eq!(
            (d.min(), d.max(), d.size()),
            (k * 100, 1_000_000, (1_000_001 - k * 100) as usize)
        );
    }
    for _ in 1..2000 {
        s.pop_node();
    }
    let d = s.store().get_int_var(score).domain();
    assert_eq!((d.min(), d.max()), (0, 1_000_000));
}

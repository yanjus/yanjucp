// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! StaticOrder (OscaR `binaryStatic`): order, value selector, solution counts.

use yanju_core::{
    domain::Domain,
    solver::{SolveStatus, Solver},
    state::TrailingStateManager,
    variables::{PropId, VarId},
    BranchingHeuristic, Decision, DecisionKind,
};
use yanju_search::{StaticOrder, ValueOrder};

mod common;
use common::NotEqual;

/// `n` vars over `lo..=hi` with a != b for each listed pair.
fn model(n: u32, lo: i64, hi: i64, pairs: &[(u32, u32)]) -> Solver<TrailingStateManager> {
    let mut s = Solver::<TrailingStateManager>::new();
    for _ in 0..n {
        s.add_int_var(Domain::from_range(lo, hi));
    }
    for (k, &(a, b)) in pairs.iter().enumerate() {
        s.add_constraint(NotEqual {
            a: VarId(a),
            b: VarId(b),
            id: PropId(k as u32),
            scope: [VarId(a), VarId(b)],
        });
    }
    s
}

fn count_all(s: &mut Solver<TrailingStateManager>) -> usize {
    let mut n = 0;
    s.solve_all(|_| n += 1);
    n
}

fn assign(var: u32, value: i64) -> Decision {
    Decision {
        var_id: VarId(var),
        value,
        kind: DecisionKind::Assign,
    }
}

#[test]
fn order_respected_and_values() {
    let mut s = model(3, 2, 7, &[]);
    let mut h = StaticOrder::new(vec![VarId(2), VarId(0), VarId(1)], ValueOrder::Min);
    let d = h.next_decision(s.store(), s.state_manager()).unwrap();
    assert_eq!(d, assign(2, 2));
    let mut h = StaticOrder::new(vec![VarId(2), VarId(0)], ValueOrder::Max);
    let d = h.next_decision(s.store(), s.state_manager()).unwrap();
    assert_eq!(d, assign(2, 7));
    s.push_node();
    s.apply(&assign(2, 4));
    let d = h.next_decision(s.store(), s.state_manager()).unwrap();
    assert_eq!(d.var_id, VarId(0));
    s.apply(&assign(0, 3));
    // Listed vars all fixed: None, even though var 1 is not.
    assert!(h.next_decision(s.store(), s.state_manager()).is_none());
    s.pop_node();
    // After backtracking the scan is correct again.
    let d = h.next_decision(s.store(), s.state_manager()).unwrap();
    assert_eq!(d.var_id, VarId(2));
}

#[test]
fn custom_value_order() {
    let s = model(2, 0, 9, &[]);
    let mut h = StaticOrder::new(
        vec![VarId(1)],
        ValueOrder::Custom(|_, lo, hi| (lo + hi) / 2),
    );
    let d = h.next_decision(s.store(), s.state_manager()).unwrap();
    assert_eq!(d, assign(1, 4));
}

#[test]
fn first_solution_is_lexicographic_min_and_max() {
    let pairs = [(0, 1), (1, 2), (0, 2)];
    let ids: Vec<VarId> = (0..3).map(VarId).collect();
    let mut s = model(3, 1, 3, &pairs);
    s.set_branching(StaticOrder::new(ids.clone(), ValueOrder::Min));
    let r = s.solve();
    assert_eq!(r.status, SolveStatus::Sat);
    let a = r.solution.unwrap();
    assert_eq!([a[&VarId(0)], a[&VarId(1)], a[&VarId(2)]], [1, 2, 3]);
    let mut s = model(3, 1, 3, &pairs);
    s.set_branching(StaticOrder::new(ids, ValueOrder::Max));
    let a = s.solve().solution.unwrap();
    assert_eq!([a[&VarId(0)], a[&VarId(1)], a[&VarId(2)]], [3, 2, 1]);
}

#[test]
fn all_solution_counts_match_default_on_random_models() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for _ in 0..40 {
        let n = 2 + rnd(4) as u32;
        let hi = 1 + rnd(3) as i64;
        let mut pairs = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rnd(2) == 0 {
                    pairs.push((i, j));
                }
            }
        }
        let expected = count_all(&mut model(n, 0, hi, &pairs));
        let mut order: Vec<VarId> = (0..n).map(VarId).collect();
        order.reverse();
        for vo in [ValueOrder::Min, ValueOrder::Max] {
            let mut s = model(n, 0, hi, &pairs);
            s.set_branching(StaticOrder::new(order.clone(), vo));
            assert_eq!(
                count_all(&mut s),
                expected,
                "n={n} hi={hi} {pairs:?} {vo:?}"
            );
        }
    }
}

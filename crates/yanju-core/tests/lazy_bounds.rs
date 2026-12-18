// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lazy bounds (domain bits outside `[min, max]` are stale; bound updates
//! and `assign` write no word and trail only `(min, max, size)`): random
//! walks of `remove` / `assign` / `update_min` / `update_max` and set-variable
//! `include` / `exclude` with `push` / `pop`, under both state managers and
//! both storages, against a `BTreeSet` model.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::domain::Domain;
use yanju_core::state::{CopyingStateManager, StateManager, TrailingStateManager};
use yanju_core::variables::VariableStore;
use yanju_core::PropagResult;

#[derive(Clone, Debug)]
enum Op {
    Push,
    Pop,
    Remove(u16),
    Assign(u16),
    Min(u16),
    Max(u16),
    Include(u16),
    Exclude(u16),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        2 => Just(Op::Push),
        2 => Just(Op::Pop),
        3 => any::<u16>().prop_map(Op::Remove),
        1 => any::<u16>().prop_map(Op::Assign),
        3 => any::<u16>().prop_map(Op::Min),
        3 => any::<u16>().prop_map(Op::Max),
        2 => any::<u16>().prop_map(Op::Include),
        2 => any::<u16>().prop_map(Op::Exclude),
    ]
}

/// Every observable of `d` agrees with the set `m`.
fn check(d: &Domain, m: &BTreeSet<i64>, probe: &[i64], what: &str) {
    let got: Vec<i64> = d.iter().collect();
    let want: Vec<i64> = m.iter().copied().collect();
    assert_eq!(got, want, "{what}: values");
    assert_eq!(d.size(), m.len(), "{what}: size");
    if let (Some(&lo), Some(&hi)) = (m.first(), m.last()) {
        assert_eq!((d.min(), d.max()), (lo, hi), "{what}: bounds");
    }
    for &v in probe {
        assert_eq!(d.contains(v), m.contains(&v), "{what}: contains {v}");
        if !m.is_empty() {
            assert_eq!(
                d.next_value(v),
                m.range(v..).next().copied(),
                "{what}: next {v}"
            );
            assert_eq!(
                d.prev_value(v),
                m.range(..=v).next_back().copied(),
                "{what}: prev {v}"
            );
        }
    }
    // Wire format is canonical (stale bits cleared): equal sets, equal JSON.
    let rebuilt = Domain::from_values(&want);
    if d.storage() == rebuilt.storage() && !m.is_empty() {
        assert_eq!(d, &rebuilt, "{what}: eq");
    }
    let back: Domain = serde_json::from_str(&serde_json::to_string(d).unwrap()).unwrap();
    assert_eq!(back.iter().collect::<Vec<_>>(), want, "{what}: serde");
}

fn walk<S: StateManager + Default>(universe: &[i64], ops: &[Op]) {
    let mut sm = S::default();
    let mut st = VariableStore::<S>::new();
    let x = st.add_int_var(Domain::from_values(universe));
    let y = st.add_set_var(Domain::from_values(universe));
    let all: BTreeSet<i64> = universe.iter().copied().collect();
    // (x, lower bound of y, upper bound of y) per level.
    let mut stack = vec![(all.clone(), BTreeSet::new(), all.clone())];
    let pick = |k: u16| universe[k as usize % universe.len()];
    let lo = *universe.iter().min().unwrap();
    let hi = *universe.iter().max().unwrap();
    let mut probe: Vec<i64> = universe.to_vec();
    probe.extend([lo - 1, hi + 1, (lo + hi) / 2]);
    for (step, o) in ops.iter().enumerate() {
        let what = format!("step {step} {o:?}");
        let (mx, ml, mu) = stack.last_mut().unwrap();
        let r = match *o {
            Op::Push => {
                sm.push();
                let top = stack.last().unwrap().clone();
                stack.push(top);
                continue;
            }
            Op::Pop => {
                if stack.len() > 1 {
                    sm.pop();
                    stack.pop();
                }
                PropagResult::NoChange
            }
            Op::Remove(k) => {
                let v = pick(k);
                mx.remove(&v);
                st.get_int_var_mut(x).remove(v, &mut sm)
            }
            Op::Assign(k) => {
                let v = pick(k) + (k % 7 == 0) as i64;
                let keep = mx.contains(&v);
                mx.clear();
                if keep {
                    mx.insert(v);
                }
                st.get_int_var_mut(x).assign(v, &mut sm)
            }
            Op::Min(k) => {
                let v = pick(k) + (k % 5 == 0) as i64;
                mx.retain(|&a| a >= v);
                st.get_int_var_mut(x).update_min(v, &mut sm)
            }
            Op::Max(k) => {
                let v = pick(k) - (k % 5 == 0) as i64;
                mx.retain(|&a| a <= v);
                st.get_int_var_mut(x).update_max(v, &mut sm)
            }
            Op::Include(k) => {
                let v = pick(k);
                if mu.contains(&v) {
                    ml.insert(v);
                }
                let _ = st.get_set_var_mut(y).include(v, &mut sm);
                PropagResult::NoChange
            }
            Op::Exclude(k) => {
                let v = pick(k);
                if !ml.contains(&v) {
                    mu.remove(&v);
                }
                let _ = st.get_set_var_mut(y).exclude(v, &mut sm);
                PropagResult::NoChange
            }
        };
        let (mx, ml, mu) = stack.last().unwrap();
        check(st.get_int_var(x).domain(), mx, &probe, &format!("{what} x"));
        check(
            st.get_set_var_mut(y).lower_bound(),
            ml,
            &probe,
            &format!("{what} lb"),
        );
        check(
            st.get_set_var_mut(y).upper_bound(),
            mu,
            &probe,
            &format!("{what} ub"),
        );
        if r == PropagResult::Failure || mx.is_empty() {
            // The solver backtracks on a wipe-out.
            if stack.len() == 1 {
                return;
            }
            sm.pop();
            stack.pop();
            let (mx, ml, mu) = stack.last().unwrap();
            check(
                st.get_int_var(x).domain(),
                mx,
                &probe,
                &format!("{what} x after pop"),
            );
            check(
                st.get_set_var_mut(y).lower_bound(),
                ml,
                &probe,
                &format!("{what} lb after pop"),
            );
            check(
                st.get_set_var_mut(y).upper_bound(),
                mu,
                &probe,
                &format!("{what} ub after pop"),
            );
        }
    }
}

fn universe() -> impl Strategy<Value = Vec<i64>> {
    prop_oneof![
        // Dense ranges over several words (Bitset), offset anywhere.
        (-500i64..500, 1usize..400).prop_map(|(lo, w)| (lo..lo + w as i64).collect()),
        // Ranges with holes (Bitset).
        (
            -200i64..200,
            proptest::collection::btree_set(0i64..300, 1..120)
        )
            .prop_map(|(lo, s)| s.into_iter().map(|v| v + lo).collect()),
        // Wide and sparse (Discrete).
        proptest::collection::btree_set(any::<i32>(), 1..90)
            .prop_map(|s| s.into_iter().map(|v| v as i64 * 100_003).collect()),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]
    #[test]
    fn lazy_bounds_match_a_set_model(u in universe(), ops in proptest::collection::vec(op(), 1..120)) {
        walk::<TrailingStateManager>(&u, &ops);
        walk::<CopyingStateManager>(&u, &ops);
    }
}

/// The point of lazy bounds: a bound change on a wide interval domain writes
/// no word and is undone exactly.
#[test]
fn wide_interval_bound_changes_restore() {
    let mut sm = TrailingStateManager::default();
    let mut st = VariableStore::<TrailingStateManager>::new();
    let x = st.add_int_var(Domain::from_range(0, 1_000_000));
    for k in 1..=1000i64 {
        sm.push();
        assert_eq!(
            st.get_int_var_mut(x).update_max(1_000_000 - k * 7, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(
            st.get_int_var_mut(x).update_min(k * 3, &mut sm),
            PropagResult::Changed
        );
        let d = st.get_int_var(x).domain();
        assert_eq!(d.size() as i64, 1_000_000 - k * 7 - k * 3 + 1);
    }
    for _ in 0..1000 {
        sm.pop();
    }
    let d = st.get_int_var(x).domain();
    assert_eq!((d.min(), d.max(), d.size()), (0, 1_000_000, 1_000_001));
    assert!(d.contains(999_999) && d.contains(1));
}

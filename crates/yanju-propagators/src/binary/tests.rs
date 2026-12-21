// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Unit tests of `binary` (the integration tests are in
//! `tests/binary_ac.rs`).

use super::*;
use yanju_core::domain::{Domain, PropagResult};
use yanju_core::state::{StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VariableStore};
use yanju_core::Propagator;

type SM = TrailingStateManager;

fn doms(store: &VariableStore<SM>, v: [VarId; 2]) -> [Vec<i64>; 2] {
    v.map(|x| store.get_int_var(x).domain().iter().collect())
}

#[test]
fn test_pred_op_codes_round_trip() {
    for (k, op) in PredOp::ALL.into_iter().enumerate() {
        assert_eq!(op.code() as usize, k);
        assert_eq!(PredOp::from_code(k as i64), Some(op));
    }
    assert_eq!(PredOp::from_code(6), None);
    assert_eq!(PredOp::from_code(-1), None);
}

#[test]
fn test_predicate_is_exact_at_the_i64_limits() {
    let (x, y) = (VarId(0), VarId(1));
    let p = Predicate::new(x, y, PredOp::Lt, 1);
    assert!(p.check(i64::MAX, i64::MAX));
    let p = Predicate::new(x, y, PredOp::AbsEq, i64::MAX);
    assert!(!p.check(i64::MIN, i64::MAX));
    assert!(p.check(i64::MAX, 0));
    let p = Predicate::new(x, y, PredOp::Eq, i64::MIN);
    assert!(p.check(i64::MIN, 0));
}

#[test]
fn test_extension_matrix_and_sorted_forms_agree() {
    let (x, y) = (VarId(0), VarId(1));
    let small = [(1, 2), (3, -1), (1, 2)];
    let wide = [(0, 0), (1 << 40, 5), (-7, 1 << 41)];
    for pairs in [&small[..], &wide[..]] {
        let al = Extension::allowed(x, y, pairs);
        let fb = Extension::forbidden(x, y, pairs);
        for &(a, b) in pairs {
            assert!(al.check(a, b));
            assert!(!fb.check(a, b));
        }
        for (a, b) in [(2, 2), (1, 3), (-100, 100), (1 << 40, 4)] {
            assert!(!al.check(a, b));
            assert!(fb.check(a, b));
        }
    }
    let none = Extension::allowed(x, y, &[]);
    assert!(!none.check(0, 0));
    assert!(Extension::forbidden(x, y, &[]).check(0, 0));
}

#[test]
fn test_ac_algo_from_str_ignores_case_and_separators() {
    assert_eq!("ac-2001".parse::<AcAlgo>(), Ok(AcAlgo::Ac2001));
    assert_eq!("Ac_6".parse::<AcAlgo>(), Ok(AcAlgo::Ac6));
    assert_eq!("AC-3".parse::<AcAlgo>(), Ok(AcAlgo::Ac3));
    assert!("AC".parse::<AcAlgo>().is_err());
    assert!("".parse::<AcAlgo>().is_err());
}

#[test]
fn test_try_new_refuses_same_variable_and_empty_domain() {
    let mut sm = SM::new();
    let mut store = VariableStore::<SM>::new();
    let x = store.add_int_var(Domain::from_range(0, 3));
    let r = BinaryAc::try_new(
        PropId(0),
        Predicate::new(x, x, PredOp::Ne, 0),
        AcAlgo::Ac3,
        &store,
        &mut sm,
    );
    assert!(matches!(r.err(), Some(BinaryAcError::SameVariable(v)) if v == x));
}

#[test]
#[should_panic(expected = "MAX_PAIRS")]
fn test_new_panics_at_first_propagate_above_max_pairs() {
    let mut sm = SM::new();
    let mut store = VariableStore::<SM>::new();
    let x = store.add_int_var(Domain::from_range(0, (1 << 13) - 1));
    let y = store.add_int_var(Domain::from_range(0, (1 << 12) - 1));
    let mut p = BinaryAc::new(
        PropId(0),
        Predicate::new(x, y, PredOp::Ne, 0),
        AcAlgo::Ac2001,
        &mut sm,
    );
    let _ = p.propagate(&mut sm, &mut store);
}

/// Structures built below the root are rebuilt after a `pop` above that
/// level (the domains grew back), and give the closure of the restored
/// domains.
#[test]
fn test_first_call_below_root_then_pop_rebuilds() {
    for algo in AcAlgo::ALL {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 5));
        let y = store.add_int_var(Domain::from_range(0, 5));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Lt, 0),
            algo,
            &mut sm,
        );
        sm.push();
        let _ = store.get_int_var_mut(x).update_min(2, &mut sm);
        let _ = store.get_int_var_mut(y).update_max(4, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(doms(&store, [x, y]), [vec![2, 3], vec![3, 4]], "{algo}");
        sm.pop();
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(
            doms(&store, [x, y]),
            [vec![0, 1, 2, 3, 4], vec![1, 2, 3, 4, 5]],
            "{algo}"
        );
        // A later decision is propagated by the rebuilt structures.
        sm.push();
        let _ = store.get_int_var_mut(y).update_max(2, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(doms(&store, [x, y]), [vec![0, 1], vec![1, 2]], "{algo}");
    }
}

/// AC-6 lists survive nested levels: supports handed over at level 2 are
/// undone at the `pop`, and the level-1 supports are used again.
#[test]
fn test_ac6_and_ac4_nested_levels() {
    for algo in [AcAlgo::Ac4, AcAlgo::Ac6, AcAlgo::Ac2001] {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 6));
        let y = store.add_int_var(Domain::from_range(0, 6));
        // |x - y| = 2
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::AbsEq, 2),
            algo,
            &mut sm,
        );
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
        sm.push();
        let _ = store.get_int_var_mut(y).remove(2, &mut sm);
        let _ = store.get_int_var_mut(y).remove(6, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(doms(&store, [x, y])[0], vec![1, 2, 3, 5, 6], "{algo}");
        sm.push();
        let _ = store.get_int_var_mut(y).update_max(1, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(doms(&store, [x, y]), [vec![2, 3], vec![0, 1]], "{algo}");
        sm.pop();
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
        sm.push();
        let _ = store.get_int_var_mut(x).remove(3, &mut sm);
        let _ = store.get_int_var_mut(x).remove(5, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(
            doms(&store, [x, y]),
            [vec![1, 2, 6], vec![0, 3, 4]],
            "{algo}"
        );
        sm.pop();
        sm.pop();
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
        assert_eq!(doms(&store, [x, y])[1], (0..=6).collect::<Vec<_>>());
    }
}

/// A call that fails in the middle of its cascade leaves nothing behind:
/// after the `pop`, the next call sees only the new removals.
#[test]
fn test_failed_call_then_pop_leaves_no_pending_removals() {
    for algo in AcAlgo::ALL {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(0, 3));
        let y = store.add_int_var(Domain::from_range(0, 3));
        let mut p = BinaryAc::new(
            PropId(0),
            Predicate::new(x, y, PredOp::Eq, 0),
            algo,
            &mut sm,
        );
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
        sm.push();
        for v in 0..3 {
            let _ = store.get_int_var_mut(x).remove(v, &mut sm);
        }
        let _ = store.get_int_var_mut(y).remove(3, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Failure);
        sm.pop();
        sm.push();
        let _ = store.get_int_var_mut(x).remove(0, &mut sm);
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(
            doms(&store, [x, y]),
            [vec![1, 2, 3], vec![1, 2, 3]],
            "{algo}"
        );
    }
}

/// The `Extension` matrix is built over the variables' hulls, not over the
/// hull of the pairs: pairs at the `i64` limits cost nothing.
#[test]
fn test_extension_matrix_is_bounded_by_the_hull_product() {
    let mut sm = SM::new();
    let mut store = VariableStore::<SM>::new();
    let x = store.add_int_var(Domain::from_range(0, 9));
    let y = store.add_int_var(Domain::from_range(-3, 3));
    let pairs = [(i64::MIN, i64::MIN), (i64::MAX, i64::MAX), (0, 0), (9, 3)];
    let e = Extension::allowed(x, y, &pairs);
    assert_eq!(e.matrix_bits(), 0, "no matrix before the layout");
    for algo in AcAlgo::ALL {
        let mut p = BinaryAc::try_new(PropId(0), e.clone(), algo, &store, &mut sm).unwrap();
        sm.push();
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
        let hull = 10 * 7;
        let bits = p.relation().matrix_bits();
        assert!(bits >= hull && bits < hull + 64, "{algo}: {bits} bits");
        assert_eq!(doms(&store, [x, y]), [vec![0, 9], vec![0, 3]], "{algo}");
        sm.pop();
    }
}

/// Arc revisions (`ArcRevise`) mixed with whole `propagate` calls and
/// backtracking: every algorithm gives the AC-3 domains. Random relations
/// and walks (xorshift, fixed seeds).
#[test]
fn test_arc_revisions_mixed_with_propagate_and_pop_match_ac3() {
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300 {
        let dx: Vec<i64> = (0..6).filter(|_| next() % 4 != 0).collect();
        let dy: Vec<i64> = (0..6).filter(|_| next() % 4 != 0).collect();
        if dx.is_empty() || dy.is_empty() {
            continue;
        }
        let pairs: Vec<(i64, i64)> = (0..6)
            .flat_map(|a| (0..6).map(move |b| (a, b)))
            .filter(|_| next() % 2 == 0)
            .collect();
        // One script of steps: 0/1 = revise side, 2 = propagate,
        // 3 = push + remove a value, 4 = pop.
        let script: Vec<u64> = (0..30).map(|_| next()).collect();
        let mut reference: Option<Vec<[Vec<i64>; 2]>> = None;
        for algo in AcAlgo::ALL {
            let mut sm = SM::new();
            let mut st = VariableStore::<SM>::new();
            let x = st.add_int_var(Domain::from_values(&dx));
            let y = st.add_int_var(Domain::from_values(&dy));
            let mut c = BinaryAc::new(PropId(0), Extension::allowed(x, y, &pairs), algo, &mut sm);
            let mut out = Vec::new();
            let mut depth = 0;
            let mut dead = false;
            for &r in &script {
                match r % 5 {
                    k @ (0 | 1) if !dead => {
                        let arcs = c.arcs().unwrap();
                        dead = arcs.revise(k as usize, &mut sm, &mut st) == PropagResult::Failure;
                    }
                    2 if !dead => {
                        dead = c.propagate(&mut sm, &mut st) == PropagResult::Failure;
                    }
                    3 if !dead && depth < 4 => {
                        sm.push();
                        depth += 1;
                        let v = [x, y][(r >> 8) as usize % 2];
                        let vals: Vec<i64> = st.get_int_var(v).domain().iter().collect();
                        let a = vals[(r >> 16) as usize % vals.len()];
                        dead = st.get_int_var_mut(v).remove(a, &mut sm) == PropagResult::Failure;
                    }
                    4 if depth > 0 => {
                        sm.pop();
                        depth -= 1;
                        dead = false;
                    }
                    _ => {}
                }
                // After two revisions in a row (or a propagate), the
                // closure is reached: compare with a fresh AC-3 run.
                if !dead {
                    let a = c.arcs().unwrap().revise(0, &mut sm, &mut st);
                    let b = c.arcs().unwrap().revise(1, &mut sm, &mut st);
                    dead = a == PropagResult::Failure || b == PropagResult::Failure;
                    if !dead {
                        assert_eq!(
                            c.propagate(&mut sm, &mut st),
                            PropagResult::NoChange,
                            "{algo:?}: arcs left work to propagate"
                        );
                    }
                }
                out.push(if dead {
                    [Vec::new(), Vec::new()]
                } else {
                    doms(&st, [x, y])
                });
            }
            match &reference {
                None => reference = Some(out),
                Some(want) => assert_eq!(&out, want, "{algo:?}"),
            }
        }
    }
}

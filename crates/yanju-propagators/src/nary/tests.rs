// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Unit tests of `nary` (the integration tests are in `tests/nary_ac.rs`).

use super::*;
use yanju_core::domain::{Domain, PropagResult};
use yanju_core::state::{StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VariableStore};
use yanju_core::Propagator;

type SM = TrailingStateManager;

#[test]
fn test_gac_algo_names_round_trip_and_normalise() {
    for a in GacAlgo::ALL {
        assert_eq!(a.as_str().parse::<GacAlgo>(), Ok(a));
        assert_eq!(a.to_string(), a.as_str());
    }
    assert_eq!("gac-2001".parse(), Ok(GacAlgo::Gac2001));
    assert_eq!("Gac_Schema".parse(), Ok(GacAlgo::GacSchema));
    assert_eq!("str2".parse(), Ok(GacAlgo::Str2));
    assert!("GAC4".parse::<GacAlgo>().is_err());
    assert_eq!(GacAlgo::default(), GacAlgo::Str2);
}

#[test]
fn test_extension_sorts_dedups_and_checks() {
    let vars = [VarId(0), VarId(1), VarId(2)];
    let t = vec![vec![2, 0, 1], vec![0, 0, 0], vec![2, 0, 1]];
    let al = NaryExtension::allowed(&vars, &t);
    assert_eq!(al.num_tuples(), 2);
    assert!(al.check(&[2, 0, 1]) && al.check(&[0, 0, 0]));
    assert!(!al.check(&[1, 0, 0]));
    let fb = NaryExtension::forbidden(&vars, &t);
    assert!(!fb.check(&[2, 0, 1]) && fb.check(&[1, 1, 1]));
    match al.table() {
        Some(NaryTable::Allowed(f)) => assert_eq!(f, &[0, 0, 0, 2, 0, 1]),
        _ => panic!("allowed table"),
    }
    let mut al = al;
    al.on_hulls(&[0, 0, 0], &[1, 1, 1]);
    assert_eq!(al.num_tuples(), 1);
}

#[test]
fn test_scope_errors() {
    let mut sm = SM::new();
    let mut st = VariableStore::<SM>::new();
    let x = st.add_int_var(Domain::from_range(0, 2));
    let y = st.add_int_var(Domain::from_range(0, 2));
    let r = NaryAc::try_new(
        PropId(0),
        NaryExtension::allowed(&[x], &[vec![0]]),
        GacAlgo::Str2,
        &st,
        &mut sm,
    );
    assert!(matches!(r, Err(NaryAcError::BadArity(1))));
    let r = NaryAc::try_new(
        PropId(0),
        NaryExtension::allowed(&[x, y, x], &[vec![0, 0, 0]]),
        GacAlgo::Gac3,
        &st,
        &mut sm,
    );
    assert!(matches!(r, Err(NaryAcError::RepeatedVariable(v)) if v == x));
}

/// `GacSchema` over a forbidden table builds the allowed complement over
/// the domains; above `MAX_TUPLES` it is refused.
#[test]
fn test_gac_schema_forbidden_complement() {
    let mut sm = SM::new();
    let mut st = VariableStore::<SM>::new();
    let x = st.add_int_var(Domain::from_range(0, 2));
    let y = st.add_int_var(Domain::from_range(0, 2));
    // Forbid every tuple with x = 0, and (1, 1), (1, 2).
    let t = vec![vec![0, 0], vec![0, 1], vec![0, 2], vec![1, 1], vec![1, 2]];
    let mut p = NaryAc::new(
        PropId(0),
        NaryExtension::forbidden(&[x, y], &t),
        GacAlgo::GacSchema,
        &mut sm,
    );
    assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::Changed);
    let d = |v| st.get_int_var(v).domain().iter().collect::<Vec<_>>();
    assert_eq!(d(x), [1, 2]);
    assert_eq!(d(y), [0, 1, 2]);
    let wide: Vec<_> = (0..3)
        .map(|_| st.add_int_var(Domain::from_range(0, 299)))
        .collect();
    let r = NaryAc::try_new(
        PropId(1),
        NaryExtension::forbidden(&wide, &[vec![0, 0, 0]]),
        GacAlgo::GacSchema,
        &st,
        &mut sm,
    );
    assert!(matches!(r, Err(NaryAcError::TooLarge { .. })));
}

/// STR-N removes a value exactly when every valid tuple containing it is
/// forbidden, also after domain reductions and a `pop`.
#[test]
fn test_str_n_counts_against_the_product() {
    let mut sm = SM::new();
    let mut st = VariableStore::<SM>::new();
    let x = st.add_int_var(Domain::from_range(0, 1));
    let y = st.add_int_var(Domain::from_range(0, 1));
    let z = st.add_int_var(Domain::from_range(0, 1));
    // x = 0 is forbidden with (y, z) in {(0,0), (0,1), (1,0)}: supported by
    // (0, 1, 1) only.
    let t = vec![vec![0, 0, 0], vec![0, 0, 1], vec![0, 1, 0]];
    let mut p = NaryAc::new(
        PropId(0),
        NaryExtension::forbidden(&[x, y, z], &t),
        GacAlgo::Str2,
        &mut sm,
    );
    assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::NoChange);
    sm.push();
    let _ = st.get_int_var_mut(y).remove(1, &mut sm);
    assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::Changed);
    let d = |st: &VariableStore<SM>, v| st.get_int_var(v).domain().iter().collect::<Vec<_>>();
    assert_eq!(d(&st, x), [1]);
    assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::NoChange);
    sm.pop();
    assert_eq!(d(&st, x), [0, 1]);
    sm.push();
    let _ = st.get_int_var_mut(z).remove(1, &mut sm);
    assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::Changed);
    assert_eq!(d(&st, x), [1]);
    sm.pop();
}

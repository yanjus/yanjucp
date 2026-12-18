// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Edge cases of the propagators used by the pattern-variable models
//! (`regular::Regular`, `LexLessBool`, `lex_filter`, `BoolSumReif`,
//! `RegularDfa`):
//! * a repeated or shared variable must not break `is_idempotent()`;
//! * `lex_filter` is linear, also on a long equal prefix;
//! * `BoolSumReif` documents a 0/1 precondition and never prunes unsoundly;
//! * `RegularDfa::new` rejects a transition table whose size overflows.

use std::sync::Arc;
use yanju_core::domain::Domain;
use yanju_core::state::TrailingStateManager;
use yanju_core::variables::{PropId, VarId, VariableStore};
use yanju_core::{PropagResult, Propagator};
use yanju_propagators::regular::Regular as DfaRegular;
use yanju_propagators::{BoolSumReif, LexLessBool, RegularDfa};

type SM = TrailingStateManager;

fn doms(store: &VariableStore<SM>, xs: &[VarId]) -> Vec<Vec<i64>> {
    xs.iter()
        .map(|&x| store.get_int_var(x).domain().iter().collect())
        .collect()
}

/// `Regular([x, x])` over `L = {01, 13, 33}`: one pass leaves `x` in
/// `{1, 3}` (each value is supported by the other position), the next one
/// keeps only 3. The propagator iterates to its fix-point itself.
#[test]
fn regular_repeated_var_is_idempotent() {
    let t = [
        (0, 0, 1),
        (1, 1, 3),
        (0, 1, 2),
        (2, 3, 3),
        (0, 3, 4),
        (4, 3, 3),
    ];
    let dfa = Arc::new(RegularDfa::new(5, 4, 0, &[3], &t).unwrap());
    let mut store = VariableStore::<SM>::new();
    let mut sm = SM::default();
    let x = store.add_int_var(Domain::from_values(&[0, 1, 3]));
    let mut p = DfaRegular::<SM>::new(PropId(0), vec![x, x], dfa);
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
    assert_eq!(doms(&store, &[x]), vec![vec![3]]);
    assert!(p.is_idempotent());
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
}

/// Every `LexLessBool` over up to 3 + 3 positions drawn from a pool of three
/// 0/1 variables (so variables repeat inside and across the vectors), every
/// initial domain: after a successful call a second call changes nothing.
#[test]
fn lex_shared_vars_second_call_changes_nothing() {
    for n in 1..=3usize {
        let slots = 2 * n;
        let pool = 3usize;
        for code in 0..pool.pow(slots as u32) {
            let mut c = code;
            let assign: Vec<usize> = (0..slots)
                .map(|_| {
                    let a = c % pool;
                    c /= pool;
                    a
                })
                .collect();
            for init in 0..3usize.pow(pool as u32) {
                for strict in [false, true] {
                    let mut store = VariableStore::<SM>::new();
                    let mut sm = SM::default();
                    let mut c = init;
                    let vars: Vec<VarId> = (0..pool)
                        .map(|_| {
                            let d = match c % 3 {
                                0 => vec![0],
                                1 => vec![1],
                                _ => vec![0, 1],
                            };
                            c /= 3;
                            store.add_int_var(Domain::from_values(&d))
                        })
                        .collect();
                    let xs: Vec<VarId> = assign[..n].iter().map(|&i| vars[i]).collect();
                    let ys: Vec<VarId> = assign[n..].iter().map(|&i| vars[i]).collect();
                    let mut p = LexLessBool::<SM>::new(PropId(0), xs, ys, strict);
                    if p.propagate(&mut sm, &mut store) == PropagResult::Failure {
                        continue;
                    }
                    assert!(p.is_idempotent());
                    let d1 = doms(&store, &vars);
                    let r2 = p.propagate(&mut sm, &mut store);
                    assert_eq!(
                        r2,
                        PropagResult::NoChange,
                        "n={n} strict={strict} slots={assign:?} init={init} {d1:?} -> {:?}",
                        doms(&store, &vars)
                    );
                }
            }
        }
    }
}

/// `x = 1..1`, `y` free: every position is decided one after the other
/// (`y_i = 1`); rescanning the suffix at each one would be quadratic.
#[test]
fn lex_long_equal_prefix_is_linear() {
    let n = 200_000;
    let mut store = VariableStore::<SM>::new();
    let mut sm = SM::default();
    let xs: Vec<VarId> = (0..n)
        .map(|_| store.add_int_var(Domain::from_values(&[1])))
        .collect();
    let ys: Vec<VarId> = (0..n)
        .map(|_| store.add_int_var(Domain::from_values(&[0, 1])))
        .collect();
    let mut p = LexLessBool::<SM>::new(PropId(0), xs, ys.clone(), false);
    let t = std::time::Instant::now();
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::Changed);
    // Quadratic: ~2·10^10 steps (minutes); linear: milliseconds.
    assert!(
        t.elapsed() < std::time::Duration::from_secs(10),
        "lex filtering took {:?}",
        t.elapsed()
    );
    assert!(ys.iter().all(|&y| store.get_int_var(y).min() == 1));
}

/// `x ∈ {0, 2}` violates the 0/1 precondition of `BoolSumReif`: a
/// programming error caught in dev builds.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "not a 0/1 variable")]
fn bool_sum_reif_non_01_is_caught() {
    let mut store = VariableStore::<SM>::new();
    let mut sm = SM::default();
    let x = store.add_int_var(Domain::from_values(&[0, 2]));
    let b = store.add_bool_var();
    let mut p = BoolSumReif::<SM>::new(
        PropId(0),
        b,
        false,
        vec![x],
        1,
        yanju_propagators::Reif::Equiv,
    );
    let _ = p.propagate(&mut sm, &mut store);
}

/// In release the same call prunes nothing: `x = 2` satisfies `Σ x >= 1`,
/// so `b = 1` must stay (reading `{0, 2}` as `{0, 1}` would remove it).
#[test]
#[cfg(not(debug_assertions))]
fn bool_sum_reif_non_01_prunes_nothing() {
    let mut store = VariableStore::<SM>::new();
    let mut sm = SM::default();
    let x = store.add_int_var(Domain::from_values(&[0, 2]));
    let b = store.add_bool_var();
    let mut p = BoolSumReif::<SM>::new(
        PropId(0),
        b,
        false,
        vec![x],
        1,
        yanju_propagators::Reif::Equiv,
    );
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    assert!(store.get_int_var(b).contains(1));
}

/// `checked` on a non-0/1 domain keeps the per-call check: same outcome as
/// the unchecked propagator (panic in dev, no pruning in release).
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "not a 0/1 variable"))]
fn bool_sum_reif_checked_non_01_keeps_the_call_check() {
    let mut store = VariableStore::<SM>::new();
    let mut sm = SM::default();
    let x = store.add_int_var(Domain::from_values(&[0, 2]));
    let b = store.add_bool_var();
    let mut p = BoolSumReif::<SM>::new(
        PropId(0),
        b,
        false,
        vec![x],
        1,
        yanju_propagators::Reif::Equiv,
    )
    .checked(&store);
    assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    assert!(store.get_int_var(b).contains(1));
}

/// `checked` on 0/1 domains filters as the unchecked propagator: every
/// state of three 0/1 variables and `b`, both reifications, k in 0..=4.
#[test]
fn bool_sum_reif_checked_filters_as_unchecked() {
    for reif in [
        yanju_propagators::Reif::Equiv,
        yanju_propagators::Reif::Implies,
    ] {
        for k in 0..=4i64 {
            for code in 0..3u32.pow(4) {
                let run = |checked: bool| {
                    let mut store = VariableStore::<SM>::new();
                    let mut sm = SM::default();
                    let vs: Vec<_> = (0..4)
                        .map(|i| {
                            let d = (code / 3u32.pow(i)) % 3;
                            let (lo, hi) = [(0, 1), (0, 0), (1, 1)][d as usize];
                            store.add_int_var(Domain::from_range(lo, hi))
                        })
                        .collect();
                    let mut p =
                        BoolSumReif::<SM>::new(PropId(0), vs[3], false, vs[..3].to_vec(), k, reif);
                    if checked {
                        p = p.checked(&store);
                    }
                    let r = p.propagate(&mut sm, &mut store);
                    let doms: Vec<_> = vs
                        .iter()
                        .map(|&v| (store.get_int_var(v).min(), store.get_int_var(v).max()))
                        .collect();
                    (r, doms)
                };
                assert_eq!(run(true), run(false), "reif {reif:?} k {k} code {code}");
            }
        }
    }
}

#[test]
fn regular_dfa_size_overflow_is_an_error() {
    let r = RegularDfa::new(3, usize::MAX / 2, 0, &[], &[]);
    assert!(r.is_err());
}

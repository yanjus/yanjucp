// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The n-ary table kinds `GacTable` and `GacNegativeTable` (specs.md Feature 4
//! and Feature 2 `NaryAc`): layouts `[algo, t1.., t2.., ..]` of length
//! `1 + k * arity`, the algorithm codes 0..=4, code 3 refused by
//! `GacNegativeTable`, the `max_table_tuples` charge, native solutions equal to
//! brute force for every code, and the registry (`ALL_KINDS`, `KNOWN_ENGINES`
//! with `ArcNetwork`).
//!
//! Code meaning (specs.md): `0` = Compact-Table (`Table` / `NegativeTable`),
//! `1` = GAC3, `2` = GAC2001, `3` = GACSCHEMA (allowed only), `4` = STR2 (for
//! `GacNegativeTable`: STR-N). Anything else is `InvalidModel`.
//!
//! This file was written before the implementation: it is expected not to
//! compile or pass until `GacTable` / `GacNegativeTable` and `ArcNetwork`
//! exist. The external-solver lowering is not covered here.
//!
//! ## Assumed API (not implemented yet; the tester chose these)
//!
//! - `backend::ALL_KINDS` has 33 entries (the 31 of today plus the two kinds).
//! - `model::KNOWN_ENGINES` has 8 entries, with `"ArcNetwork"`;
//!   `model::engine_name("arc_network") == Some("ArcNetwork")` (normalised like
//!   the other names).
//! - `ModelLimits::{max_table_tuples: usize, max_constraint_entries}` as in
//!   `model.rs`. `check_limits` and `check_limits_lowered` both charge the
//!   tuples of the GAC kinds, and both return `BridgeError::ResourceLimit`
//!   when over the limit.
//! - Layout errors come out of `CpModel::validate` as `BridgeError::InvalidModel`.

use yanju_bridges::backend::ALL_KINDS;
use yanju_bridges::model::{
    engine_name, ConstraintSpec, CpModel, ModelLimits, SearchSpec, VarSpec, KNOWN_ENGINES,
};
use yanju_bridges::{BridgeError, NativeBackend, SolverBackend};
use yanju_core::SolveConfig;

use std::collections::BTreeSet;

fn vars(n: usize, lo: i64, hi: i64) -> Vec<VarSpec> {
    (0..n)
        .map(|i| VarSpec {
            name: format!("x{i}"),
            min: lo,
            max: hi,
        })
        .collect()
}

fn con(kind: &str, vs: &[u32], params: &[i64]) -> ConstraintSpec {
    ConstraintSpec {
        kind: kind.into(),
        vars: vs.to_vec(),
        params: params.to_vec(),
    }
}

/// `arity` variables over `[lo, hi]` and one constraint.
fn model_of(arity: usize, lo: i64, hi: i64, c: ConstraintSpec) -> CpModel {
    CpModel {
        vars: vars(arity, lo, hi),
        constraints: vec![c],
        objective: None,
        search: SearchSpec::default(),
    }
}

/// `params = [algo, tuples flattened]`.
fn params_of(algo: i64, tuples: &[Vec<i64>]) -> Vec<i64> {
    let mut p = vec![algo];
    for t in tuples {
        p.extend_from_slice(t);
    }
    p
}

fn scope(arity: usize) -> Vec<u32> {
    (0..arity as u32).collect()
}

fn is_invalid(m: &CpModel) -> bool {
    matches!(m.validate(), Err(BridgeError::InvalidModel(_)))
}

fn assert_valid(m: &CpModel) {
    if let Err(e) = m.validate() {
        panic!("expected a valid model, got {e:?}");
    }
}

/// All solutions of a model on the native backend, sorted.
fn native_solutions(m: &CpModel) -> Vec<Vec<i64>> {
    let mut b = NativeBackend::new();
    b.load_model(m).expect("model loads");
    let (mut sols, _) = b.solve_all(&SolveConfig::default()).expect("solve_all");
    sols.sort();
    sols
}

/// Every assignment of `arity` variables over `[lo, hi]` (lexicographic).
fn grid(arity: usize, lo: i64, hi: i64) -> Vec<Vec<i64>> {
    let mut out: Vec<Vec<i64>> = vec![vec![]];
    for _ in 0..arity {
        let mut next = Vec::new();
        for t in &out {
            for v in lo..=hi {
                let mut u = t.clone();
                u.push(v);
                next.push(u);
            }
        }
        out = next;
    }
    out
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

#[test]
fn test_all_kinds_has_gac_table_and_gac_negative_table() {
    assert_eq!(ALL_KINDS.len(), 33);
    let distinct: BTreeSet<&str> = ALL_KINDS.iter().copied().collect();
    assert_eq!(distinct.len(), 33);
    assert!(ALL_KINDS.contains(&"GacTable"));
    assert!(ALL_KINDS.contains(&"GacNegativeTable"));
}

#[test]
fn test_known_engines_includes_arc_network() {
    assert_eq!(KNOWN_ENGINES.len(), 8);
    assert!(KNOWN_ENGINES.contains(&"ArcNetwork"));
    assert_eq!(engine_name("arc_network"), Some("ArcNetwork"));
    assert_eq!(engine_name("ARC-NETWORK"), Some("ArcNetwork"));
}

// ---------------------------------------------------------------------------
// Layouts and codes
// ---------------------------------------------------------------------------

/// Every code 0..=4 is valid for `GacTable`, for arities 2 to 4 and 0 to 3
/// tuples. The layout is `[algo, t1.., ..]` of length `1 + k * arity`.
#[test]
fn test_gac_table_valid_layouts_for_every_code() {
    assert!(
        ALL_KINDS.contains(&"GacTable"),
        "the kind must exist, not just validate"
    );
    for algo in 0..=4 {
        for arity in 2..=4 {
            for k in 0..=3usize {
                let tuples: Vec<Vec<i64>> = (0..k).map(|i| vec![i as i64; arity]).collect();
                let p = params_of(algo, &tuples);
                assert_eq!(p.len(), 1 + k * arity, "layout length");
                assert_valid(&model_of(arity, 0, 3, con("GacTable", &scope(arity), &p)));
            }
        }
    }
}

#[test]
fn test_gac_negative_table_valid_layouts_for_codes_0_1_2_4() {
    assert!(
        ALL_KINDS.contains(&"GacNegativeTable"),
        "the kind must exist"
    );
    for algo in [0, 1, 2, 4] {
        for arity in 2..=4 {
            for k in 0..=3usize {
                let tuples: Vec<Vec<i64>> = (0..k).map(|i| vec![i as i64; arity]).collect();
                let p = params_of(algo, &tuples);
                assert_valid(&model_of(
                    arity,
                    0,
                    3,
                    con("GacNegativeTable", &scope(arity), &p),
                ));
            }
        }
    }
}

/// Code 3 (GACSCHEMA) is for allowed tuples only: `GacNegativeTable` refuses it.
#[test]
fn test_gac_negative_table_code_3_is_invalid_model() {
    let p = params_of(3, &[vec![0, 1, 2]]);
    assert!(is_invalid(&model_of(
        3,
        0,
        3,
        con("GacNegativeTable", &scope(3), &p)
    )));
    // The same code is fine for the positive table.
    assert_valid(&model_of(3, 0, 3, con("GacTable", &scope(3), &p)));
}

#[test]
fn test_gac_codes_outside_0_to_4_are_invalid_model() {
    for kind in ["GacTable", "GacNegativeTable"] {
        for algo in [-1i64, 5, 7, 100] {
            let p = params_of(algo, &[vec![0, 1, 2]]);
            assert!(
                is_invalid(&model_of(3, 0, 3, con(kind, &scope(3), &p))),
                "{kind} code {algo}"
            );
        }
    }
}

/// Length must be exactly `1 + k * arity`: no code at all, or a tuple missing
/// or carrying one extra value, is `InvalidModel`.
#[test]
fn test_gac_wrong_parameter_length_is_invalid_model() {
    let bad: [Vec<i64>; 3] = [
        vec![],              // no code at all
        vec![1, 0, 1],       // arity 3 tuple with one value missing (length 3, not 4)
        vec![1, 0, 1, 2, 3], // arity 3 tuple with one extra value (length 5, not 4)
    ];
    for kind in ["GacTable", "GacNegativeTable"] {
        for p in &bad {
            assert!(
                is_invalid(&model_of(3, 0, 3, con(kind, &scope(3), p))),
                "{kind}: {p:?}"
            );
        }
    }
}

#[test]
fn test_gac_arity_below_two_or_repeated_variable_is_invalid_model() {
    for kind in ["GacTable", "GacNegativeTable"] {
        let p = params_of(1, &[vec![0]]);
        assert!(
            is_invalid(&CpModel {
                vars: vars(1, 0, 3),
                constraints: vec![con(kind, &[0], &p)],
                objective: None,
                search: SearchSpec::default(),
            }),
            "{kind}: arity 1"
        );
        let p2 = params_of(1, &[vec![0, 0]]);
        assert!(
            is_invalid(&model_of(2, 0, 3, con(kind, &[0, 0], &p2))),
            "{kind}: repeated"
        );
    }
}

/// `1 + k * arity` for every arity, and the length of the table tells the
/// number of tuples: `k = (len - 1) / arity`.
#[test]
fn test_gac_layout_length_is_one_plus_k_times_arity() {
    assert!(ALL_KINDS.contains(&"GacTable"), "the kind must exist");
    for arity in 2..=5usize {
        for k in [0usize, 1, 4] {
            let tuples: Vec<Vec<i64>> = (0..k).map(|i| vec![(i % 4) as i64; arity]).collect();
            let p = params_of(2, &tuples);
            assert_eq!(p.len(), 1 + k * arity);
            assert_eq!((p.len() - 1) / arity, k);
            assert_valid(&model_of(arity, 0, 3, con("GacTable", &scope(arity), &p)));
        }
    }
}

// ---------------------------------------------------------------------------
// max_table_tuples charging
// ---------------------------------------------------------------------------

/// The tuples of a GAC kind are charged against `max_table_tuples` on the
/// native path and on the lowered path: exactly `k` is accepted, `k - 1` is a
/// `ResourceLimit`.
#[test]
fn test_gac_tuples_are_charged_against_max_table_tuples() {
    for kind in ["GacTable", "GacNegativeTable"] {
        for algo in [0i64, 1, 2, 4] {
            let tuples = vec![vec![0, 1, 2], vec![1, 1, 1], vec![2, 0, 0]];
            let m = model_of(3, 0, 3, con(kind, &scope(3), &params_of(algo, &tuples)));
            let at = limits_with_tuples(3);
            let under = limits_with_tuples(2);
            assert!(
                m.check_limits(&at).is_ok(),
                "{kind} algo {algo}: at the limit"
            );
            assert!(
                matches!(m.check_limits(&under), Err(BridgeError::ResourceLimit(_))),
                "{kind} algo {algo}: over the limit"
            );
            assert!(
                m.check_limits_lowered(&at).is_ok(),
                "{kind} algo {algo}: lowered at"
            );
            assert!(
                matches!(
                    m.check_limits_lowered(&under),
                    Err(BridgeError::ResourceLimit(_))
                ),
                "{kind} algo {algo}: lowered over"
            );
        }
    }
}

/// The default limits, with the tuple limit set and the entry limit lifted.
fn limits_with_tuples(t: usize) -> ModelLimits {
    ModelLimits {
        max_table_tuples: t,
        max_constraint_entries: 1 << 40,
        ..ModelLimits::default()
    }
}

#[test]
fn test_gac_empty_table_charges_nothing() {
    assert!(ALL_KINDS.contains(&"GacTable"), "the kind must exist");
    let m = model_of(3, 0, 3, con("GacTable", &scope(3), &params_of(1, &[])));
    assert!(m.check_limits(&limits_with_tuples(0)).is_ok());
}

// ---------------------------------------------------------------------------
// Native solutions equal brute force, every code
// ---------------------------------------------------------------------------

/// Fixed tuple sets, arities 2 to 3, over `[0, 3]`.
fn tuple_sets() -> Vec<(usize, Vec<Vec<i64>>)> {
    vec![
        (
            3,
            vec![vec![0, 1, 2], vec![2, 2, 0], vec![3, 3, 3], vec![1, 0, 1]],
        ),
        (
            3,
            vec![vec![0, 0, 0], vec![1, 1, 1], vec![2, 2, 2], vec![3, 3, 3]],
        ),
        (2, vec![vec![0, 3], vec![3, 0], vec![1, 1], vec![2, 2]]),
        (2, vec![vec![3, 3]]),
    ]
}

#[test]
fn test_gac_table_native_solutions_match_brute_force_every_code() {
    for (arity, tuples) in tuple_sets() {
        let want: BTreeSet<Vec<i64>> = tuples.iter().cloned().collect();
        let all = grid(arity, 0, 3);
        let expect: Vec<Vec<i64>> = all.iter().filter(|t| want.contains(*t)).cloned().collect();
        for algo in 0..=4 {
            let m = model_of(
                arity,
                0,
                3,
                con("GacTable", &scope(arity), &params_of(algo, &tuples)),
            );
            assert_eq!(
                native_solutions(&m),
                expect,
                "GacTable code {algo} arity {arity}"
            );
        }
    }
}

#[test]
fn test_gac_negative_table_native_solutions_match_brute_force_codes() {
    for (arity, tuples) in tuple_sets() {
        let forbidden: BTreeSet<Vec<i64>> = tuples.iter().cloned().collect();
        let all = grid(arity, 0, 3);
        let expect: Vec<Vec<i64>> = all
            .iter()
            .filter(|t| !forbidden.contains(*t))
            .cloned()
            .collect();
        // Code 3 is refused for the negative table (tested above).
        for algo in [0, 1, 2, 4] {
            let m = model_of(
                arity,
                0,
                3,
                con("GacNegativeTable", &scope(arity), &params_of(algo, &tuples)),
            );
            assert_eq!(
                native_solutions(&m),
                expect,
                "GacNegativeTable code {algo} arity {arity}"
            );
        }
    }
}

/// With no tuple, a positive table has no solution and a negative one all of
/// them, for every code.
#[test]
fn test_gac_empty_tables_for_every_code() {
    for algo in 0..=4 {
        let pos = model_of(3, 0, 1, con("GacTable", &scope(3), &params_of(algo, &[])));
        assert!(native_solutions(&pos).is_empty(), "GacTable code {algo}");
    }
    for algo in [0, 1, 2, 4] {
        let neg = model_of(
            3,
            0,
            1,
            con("GacNegativeTable", &scope(3), &params_of(algo, &[])),
        );
        assert_eq!(
            native_solutions(&neg).len(),
            8,
            "GacNegativeTable code {algo}"
        );
    }
}

/// On arity 2 the GAC table and the binary table of the same relation give the
/// same solutions (both are the arc-consistent relation; search is the same).
#[test]
fn test_gac_table_arity_two_same_solutions_as_binary_table() {
    let pairs = vec![vec![0i64, 1], vec![1, 2], vec![2, 0], vec![3, 3]];
    let flat: Vec<i64> = pairs.iter().flatten().copied().collect();
    let gac = model_of(2, 0, 3, con("GacTable", &[0, 1], &params_of(1, &pairs)));
    let mut bin_params = vec![1i64];
    bin_params.extend_from_slice(&flat);
    let bin = model_of(2, 0, 3, con("BinaryTable", &[0, 1], &bin_params));
    assert_eq!(native_solutions(&gac), native_solutions(&bin));
}

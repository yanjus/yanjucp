// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Binary relation kinds (`BinaryTable`, `BinaryNegativeTable`,
//! `BinaryPredicate`), the engine names (`SearchSpec::engine`,
//! `KNOWN_ENGINES`) and the `max_binary_pairs` limit (specs.md Feature 4).
//!
//! Assumed API (not implemented yet): `SearchSpec::engine: Option<String>`
//! (optional in JSON, skipped when `None` like `consistency`),
//! `model::KNOWN_ENGINES: &[&str]`, `ModelLimits::max_binary_pairs` (its
//! integer type is inferred from the literals used here).

use std::collections::BTreeSet;

use yanju_bridges::backend::{Backend, ALL_KINDS};
use yanju_bridges::model::{
    ConstraintSpec, CpModel, ModelLimits, SearchSpec, VarSpec, KNOWN_CONSISTENCY, KNOWN_ENGINES,
};
use yanju_bridges::{BridgeError, NativeBackend, SolverBackend};

const BINARY_KINDS: [&str; 3] = ["BinaryTable", "BinaryNegativeTable", "BinaryPredicate"];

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

/// Two variables over `[0, 3]` with one constraint.
fn pair_model(c: ConstraintSpec) -> CpModel {
    CpModel {
        vars: vars(2, 0, 3),
        constraints: vec![c],
        objective: None,
        search: SearchSpec::default(),
    }
}

fn is_invalid(m: &CpModel) -> bool {
    matches!(m.validate(), Err(BridgeError::InvalidModel(_)))
}

fn assert_valid(m: &CpModel) {
    if let Err(e) = m.validate() {
        panic!("expected a valid model, got {e:?}");
    }
}

// ---------------------------------------------------------------------------
// Kinds
// ---------------------------------------------------------------------------

#[test]
fn test_all_kinds_has_33_distinct_entries() {
    assert_eq!(ALL_KINDS.len(), 33);
    let distinct: BTreeSet<&str> = ALL_KINDS.iter().copied().collect();
    assert_eq!(distinct.len(), 33);
    for k in BINARY_KINDS {
        assert!(ALL_KINDS.contains(&k), "{k} missing from ALL_KINDS");
    }
}

#[test]
fn test_every_backend_supports_every_kind_including_binary() {
    for backend in [
        Backend::MaxiCp,
        Backend::Oscar,
        Backend::Gecode,
        Backend::Native,
    ] {
        for k in ALL_KINDS {
            assert!(backend.supports(k), "{backend:?} does not support {k}");
        }
    }
}

// ---------------------------------------------------------------------------
// BinaryTable / BinaryNegativeTable layouts: [algo, a1, b1, a2, b2, ...]
// ---------------------------------------------------------------------------

#[test]
fn test_binary_tables_valid_layouts_and_every_algo_code() {
    for kind in ["BinaryTable", "BinaryNegativeTable"] {
        for algo in 0..=4 {
            // Empty pair list (valid) and one or two pairs.
            assert_valid(&pair_model(con(kind, &[0, 1], &[algo])));
            assert_valid(&pair_model(con(kind, &[0, 1], &[algo, 1, 2])));
            assert_valid(&pair_model(con(kind, &[0, 1], &[algo, 1, 2, 2, 3])));
        }
    }
}

#[test]
fn test_binary_tables_invalid_layouts_are_invalid_model() {
    for kind in ["BinaryTable", "BinaryNegativeTable"] {
        let bad_params: [&[i64]; 6] = [
            &[],           // no algo code
            &[0, 1],       // even length: a dangling value
            &[0, 1, 2, 3], // even length
            &[5, 1, 2],    // algo code 5
            &[-1, 1, 2],   // negative algo code
            &[2, 1, 2, 3], // even length with a valid algo
        ];
        for params in bad_params {
            assert!(
                is_invalid(&pair_model(con(kind, &[0, 1], params))),
                "{kind} {params:?} must be InvalidModel"
            );
        }
    }
}

#[test]
fn test_binary_kinds_need_exactly_two_distinct_variables() {
    for kind in BINARY_KINDS {
        let params: &[i64] = if kind == "BinaryPredicate" {
            &[0, 0, 1]
        } else {
            &[0, 1, 2]
        };
        // x == y
        assert!(
            is_invalid(&pair_model(con(kind, &[0, 0], params))),
            "{kind} x == y"
        );
        // one or three variables
        assert!(
            is_invalid(&pair_model(con(kind, &[0], params))),
            "{kind} arity 1"
        );
        assert!(
            is_invalid(&pair_model(con(kind, &[0, 1, 0], params))),
            "{kind} arity 3"
        );
        // unknown variable index
        assert!(
            is_invalid(&pair_model(con(kind, &[0, 9], params))),
            "{kind} index 9"
        );
        // the valid form is accepted
        assert_valid(&pair_model(con(kind, &[0, 1], params)));
    }
}

// ---------------------------------------------------------------------------
// BinaryPredicate layout: [algo, op, k]
// ---------------------------------------------------------------------------

#[test]
fn test_binary_predicate_valid_ops_and_algos() {
    for algo in 0..=4 {
        for op in 0..=5 {
            for k in [-2, 0, 1, 3] {
                assert_valid(&pair_model(con("BinaryPredicate", &[0, 1], &[algo, op, k])));
            }
        }
    }
}

#[test]
fn test_binary_predicate_invalid_layouts() {
    let bad: [&[i64]; 8] = [
        &[],           // empty
        &[0, 0],       // k missing
        &[0, 0, 0, 0], // extra value
        &[0, 6, 0],    // op 6
        &[0, -1, 0],   // negative op
        &[5, 0, 0],    // algo 5
        &[-1, 0, 0],   // negative algo
        &[0, 2, 1, 0], // four params
    ];
    for params in bad {
        assert!(
            is_invalid(&pair_model(con("BinaryPredicate", &[0, 1], params))),
            "BinaryPredicate {params:?} must be InvalidModel"
        );
    }
}

// ---------------------------------------------------------------------------
// Engine names
// ---------------------------------------------------------------------------

#[test]
fn test_known_engines_is_the_documented_list() {
    let want: BTreeSet<&str> = [
        "Queue",
        "Simple",
        "Event",
        "PropFifo",
        "VarFifoStamped",
        "PropCounterLifo",
        "PropCyclicSweep",
        "ArcNetwork",
    ]
    .into_iter()
    .collect();
    let got: BTreeSet<&str> = KNOWN_ENGINES.iter().copied().collect();
    assert_eq!(got, want);
    assert_eq!(KNOWN_ENGINES.len(), 8);
}

fn with_engine(name: &str) -> CpModel {
    let mut m = CpModel {
        vars: vars(1, 0, 2),
        ..Default::default()
    };
    m.search = SearchSpec {
        engine: Some(name.into()),
        ..Default::default()
    };
    m
}

#[test]
fn test_engine_names_case_and_separators_are_normalised() {
    for name in [
        "Queue",
        "queue",
        "Simple",
        "EVENT",
        "PropFifo",
        "prop-fifo",
        "PROP_FIFO",
        "var_fifo_stamped",
        "VarFifoStamped",
        "prop-counter-lifo",
        "PropCounterLifo",
        "prop_cyclic_sweep",
        "PROPCYCLICSWEEP",
    ] {
        assert_valid(&with_engine(name));
    }
}

#[test]
fn test_unknown_engine_is_invalid_model() {
    // "AC3" names an algorithm, not an engine (the old `Ac3` engine is now
    // `PropFifo`): it is no longer an engine name.
    for name in ["Bogus", "AC3", "Ac3", "PropFifo2", "Ac2001"] {
        assert!(is_invalid(&with_engine(name)), "engine {name:?}");
    }
}

#[test]
fn test_unknown_engine_is_rejected_by_native_load() {
    let mut b = NativeBackend::new();
    let err = b.load_model(&with_engine("Bogus")).unwrap_err();
    assert!(matches!(err, BridgeError::InvalidModel(_)), "{err:?}");
}

#[test]
fn test_consistency_names_are_still_algorithms() {
    assert_eq!(KNOWN_CONSISTENCY, &["AC3", "AC4", "AC6", "AC2001"]);
    let mut m = pair_model(con("BinaryPredicate", &[0, 1], &[0, 1, 0]));
    for name in ["AC3", "ac-3", "ac_4", "AC6", "AC2001"] {
        m.search.consistency = Some(name.into());
        assert_valid(&m);
    }
    m.search.consistency = Some("PropFifo".into());
    assert!(is_invalid(&m), "an engine name is not a consistency");
}

#[test]
fn test_engine_field_json_round_trip() {
    let json = r#"{
        "vars": [{"name": "x", "min": 0, "max": 3}, {"name": "y", "min": 0, "max": 3}],
        "constraints": [{"kind": "BinaryPredicate", "vars": [0, 1], "params": [0, 1, 0]}],
        "objective": null,
        "search": {"branching": [], "heuristic": null, "engine": "PropFifo"}
    }"#;
    let m: CpModel = serde_json::from_str(json).expect("valid JSON");
    assert_eq!(m.search.engine.as_deref(), Some("PropFifo"));
    assert_valid(&m);
    let back = serde_json::to_string(&m).unwrap();
    let again: CpModel = serde_json::from_str(&back).unwrap();
    assert_eq!(again, m);
}

#[test]
fn test_engine_absent_in_json_is_none_and_not_serialised() {
    let json = r#"{"vars": [], "constraints": [], "objective": null,
        "search": {"branching": [], "heuristic": null}}"#;
    let m: CpModel = serde_json::from_str(json).expect("valid JSON");
    assert_eq!(m.search.engine, None);
    let out = serde_json::to_string(&m).unwrap();
    assert!(!out.contains("\"engine\""), "{out}");
}

// ---------------------------------------------------------------------------
// max_binary_pairs
// ---------------------------------------------------------------------------

#[test]
fn test_max_binary_pairs_default_is_two_to_the_26() {
    assert_eq!(ModelLimits::default().max_binary_pairs, 1 << 26);
    assert_eq!(ModelLimits::UNLIMITED.max_binary_pairs, u128::MAX);
}

/// Charge is `|hull(x)| * |hull(y)|` = 4 * 4 = 16 for one constraint.
#[test]
fn test_max_binary_pairs_single_constraint_boundary() {
    let m = pair_model(con("BinaryPredicate", &[0, 1], &[0, 1, 0]));
    let over = ModelLimits {
        max_binary_pairs: 15,
        ..ModelLimits::default()
    };
    assert!(matches!(
        m.check_limits(&over),
        Err(BridgeError::ResourceLimit(_))
    ));
    let exact = ModelLimits {
        max_binary_pairs: 16,
        ..ModelLimits::default()
    };
    assert!(m.check_limits(&exact).is_ok());
}

/// The charge is summed over the binary constraints: 16 + 16 = 32.
#[test]
fn test_max_binary_pairs_is_summed_over_constraints_and_kinds() {
    let m = CpModel {
        vars: vars(2, 0, 3),
        constraints: vec![
            con("BinaryPredicate", &[0, 1], &[0, 1, 0]),
            con("BinaryTable", &[0, 1], &[0, 1, 1]),
        ],
        objective: None,
        search: SearchSpec::default(),
    };
    let over = ModelLimits {
        max_binary_pairs: 31,
        ..ModelLimits::default()
    };
    assert!(matches!(
        m.check_limits(&over),
        Err(BridgeError::ResourceLimit(_))
    ));
    let exact = ModelLimits {
        max_binary_pairs: 32,
        ..ModelLimits::default()
    };
    assert!(m.check_limits(&exact).is_ok());
}

/// Non-binary kinds do not count: a `Sum` on the same variables costs nothing.
#[test]
fn test_max_binary_pairs_ignores_other_kinds() {
    let m = pair_model(con("Sum", &[0, 1], &[0]));
    let none = ModelLimits {
        max_binary_pairs: 0,
        ..ModelLimits::default()
    };
    assert!(m.check_limits(&none).is_ok());
}

/// A single constraint above `BinaryAc::MAX_PAIRS` (2^24) is a ResourceLimit
/// even when the total limit allows it. Here 4096 * 8192 = 2^25.
#[test]
fn test_single_binary_constraint_above_max_pairs_is_resource_limit() {
    let m = CpModel {
        vars: vec![
            VarSpec {
                name: "x".into(),
                min: 0,
                max: 4095,
            },
            VarSpec {
                name: "y".into(),
                min: 0,
                max: 8191,
            },
        ],
        constraints: vec![con("BinaryPredicate", &[0, 1], &[0, 1, 0])],
        objective: None,
        search: SearchSpec::default(),
    };
    let mut b = NativeBackend::new().with_limits(ModelLimits {
        max_binary_pairs: 1 << 40,
        ..ModelLimits::default()
    });
    let err = b.load_model(&m).unwrap_err();
    assert!(matches!(err, BridgeError::ResourceLimit(_)), "{err:?}");
}

/// Exactly 2^24 pairs for one constraint is allowed by the same path.
#[test]
fn test_single_binary_constraint_at_max_pairs_loads() {
    let m = CpModel {
        vars: vec![
            VarSpec {
                name: "x".into(),
                min: 0,
                max: 4095,
            },
            VarSpec {
                name: "y".into(),
                min: 0,
                max: 4095,
            },
        ],
        constraints: vec![con("BinaryPredicate", &[0, 1], &[0, 1, 0])],
        objective: None,
        search: SearchSpec::default(),
    };
    let mut b = NativeBackend::new().with_limits(ModelLimits {
        max_binary_pairs: 1 << 40,
        ..ModelLimits::default()
    });
    assert!(b.load_model(&m).is_ok());
}

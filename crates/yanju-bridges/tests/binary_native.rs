// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The binary relation kinds solved by `NativeBackend` (specs.md Feature 4):
//! n-queens(8) with `BinaryPredicate` has 92 solutions under every engine name
//! and every `AcAlgo` code; tables and predicate ops match brute force.
//!
//! The external-solver tests are ignored by default and compile only with the
//! matching feature (`jvm-bridge` or `gecode-bridge`); they run in the
//! `bridges-solvers` job with `--include-ignored`.

use yanju_bridges::model::{
    ConstraintSpec, CpModel, SearchSpec, VarSpec, KNOWN_CONSISTENCY, KNOWN_ENGINES,
};
use yanju_bridges::{NativeBackend, SolverBackend};
use yanju_core::{SolveConfig, SolveStatus};

fn var(i: usize, lo: i64, hi: i64) -> VarSpec {
    VarSpec {
        name: format!("x{i}"),
        min: lo,
        max: hi,
    }
}

fn con(kind: &str, vs: &[u32], params: &[i64]) -> ConstraintSpec {
    ConstraintSpec {
        kind: kind.into(),
        vars: vs.to_vec(),
        params: params.to_vec(),
    }
}

fn search(engine: Option<&str>, consistency: Option<&str>) -> SearchSpec {
    SearchSpec {
        engine: engine.map(String::from),
        consistency: consistency.map(String::from),
        ..Default::default()
    }
}

/// n-queens with `BinaryPredicate`: `x_i != x_j` (`[algo, 1, 0]`) and
/// `|x_i - x_j| != j - i` (`[algo, 5, j - i]`).
fn queens_model(n: usize, algo: i64, search: SearchSpec) -> CpModel {
    let vars: Vec<VarSpec> = (0..n).map(|i| var(i, 0, n as i64 - 1)).collect();
    let mut cs = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (i as u32, j as u32);
            cs.push(con("BinaryPredicate", &[a, b], &[algo, 1, 0]));
            cs.push(con("BinaryPredicate", &[a, b], &[algo, 5, (j - i) as i64]));
        }
    }
    CpModel {
        vars,
        constraints: cs,
        objective: None,
        search,
    }
}

fn queens_ok(s: &[i64]) -> bool {
    let n = s.len();
    (0..n).all(|i| (0..i).all(|j| s[i] != s[j] && (s[i] - s[j]).abs() != (i - j) as i64))
}

/// All solutions of a model on the native backend, sorted.
fn native_solutions(m: &CpModel) -> (Vec<Vec<i64>>, SolveStatus) {
    let mut b = NativeBackend::new();
    b.load_model(m).expect("model loads");
    let (mut sols, res) = b.solve_all(&SolveConfig::default()).expect("solve_all");
    sols.sort();
    (sols, res.status)
}

// ---------------------------------------------------------------------------
// n-queens(8) = 92 under every engine and every algorithm
// ---------------------------------------------------------------------------

#[test]
fn test_queens8_binary_predicate_92_under_every_engine_and_algo() {
    assert_eq!(KNOWN_ENGINES.len(), 7);
    for &engine in KNOWN_ENGINES {
        for algo in 0..=4 {
            let m = queens_model(8, algo, search(Some(engine), None));
            let (sols, _) = native_solutions(&m);
            assert_eq!(sols.len(), 92, "engine {engine} algo {algo}");
            assert!(
                sols.iter().all(|s| queens_ok(s)),
                "engine {engine} algo {algo}"
            );
            let distinct: std::collections::BTreeSet<_> = sols.iter().collect();
            assert_eq!(
                distinct.len(),
                92,
                "engine {engine} algo {algo}: duplicates"
            );
        }
    }
}

/// `consistency` is the model default for `algo` 0: every name gives 92.
#[test]
fn test_queens8_model_default_consistency_every_name() {
    for &consistency in KNOWN_CONSISTENCY {
        let m = queens_model(8, 0, search(None, Some(consistency)));
        let (sols, _) = native_solutions(&m);
        assert_eq!(sols.len(), 92, "consistency {consistency}");
    }
}

/// Engine and algorithm choices do not change the search: the node count is
/// the same for every algorithm under one engine.
#[test]
fn test_queens8_same_search_tree_for_every_algo() {
    let mut nodes = None;
    for algo in 0..=4 {
        let m = queens_model(8, algo, search(Some("PropFifo"), None));
        let mut b = NativeBackend::new();
        b.load_model(&m).unwrap();
        let (_, res) = b.solve_all(&SolveConfig::default()).unwrap();
        let n = res.stats.nodes;
        assert_eq!(*nodes.get_or_insert(n), n, "algo {algo}");
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

fn two_vars_model(c: ConstraintSpec) -> CpModel {
    CpModel {
        vars: vec![var(0, 0, 3), var(1, 0, 3)],
        constraints: vec![c],
        objective: None,
        search: SearchSpec::default(),
    }
}

#[test]
fn test_binary_table_solutions_exact_every_algo() {
    for algo in 0..=4 {
        let m = two_vars_model(con("BinaryTable", &[0, 1], &[algo, 0, 1, 2, 3, 3, 3]));
        let (sols, status) = native_solutions(&m);
        assert_eq!(status, SolveStatus::Sat, "algo {algo}");
        assert_eq!(
            sols,
            vec![vec![0, 1], vec![2, 3], vec![3, 3]],
            "algo {algo}"
        );
    }
}

#[test]
fn test_binary_negative_table_solutions_exact_every_algo() {
    for algo in 0..=4 {
        let m = two_vars_model(con(
            "BinaryNegativeTable",
            &[0, 1],
            &[algo, 0, 1, 2, 3, 3, 3],
        ));
        let (sols, _) = native_solutions(&m);
        assert_eq!(sols.len(), 13, "algo {algo}");
        assert!(!sols.contains(&vec![0, 1]), "algo {algo}");
        assert!(!sols.contains(&vec![3, 3]), "algo {algo}");
    }
}

/// No pairs: `BinaryTable` is infeasible, `BinaryNegativeTable` restricts nothing.
#[test]
fn test_binary_tables_with_no_pairs() {
    for algo in 0..=4 {
        let (sols, status) =
            native_solutions(&two_vars_model(con("BinaryTable", &[0, 1], &[algo])));
        assert!(sols.is_empty(), "algo {algo}");
        assert_eq!(status, SolveStatus::Unsat, "algo {algo}");
        let (sols, _) = native_solutions(&two_vars_model(con(
            "BinaryNegativeTable",
            &[0, 1],
            &[algo],
        )));
        assert_eq!(sols.len(), 16, "algo {algo}");
    }
}

// ---------------------------------------------------------------------------
// BinaryPredicate: every op against an independent check
// ---------------------------------------------------------------------------

/// Meaning of the op codes (specs.md Feature 4): `x = y + k`, `x != y + k`,
/// `x < y + k`, `x <= y + k`, `|x - y| = k`, `|x - y| != k`.
fn pred(op: i64, k: i64, x: i64, y: i64) -> bool {
    match op {
        0 => x == y + k,
        1 => x != y + k,
        2 => x < y + k,
        3 => x <= y + k,
        4 => (x - y).abs() == k,
        _ => (x - y).abs() != k,
    }
}

#[test]
fn test_binary_predicate_every_op_matches_brute_force() {
    for algo in 0..=4 {
        for op in 0..=5 {
            for k in [-1, 0, 2] {
                let m = two_vars_model(con("BinaryPredicate", &[0, 1], &[algo, op, k]));
                let (sols, _) = native_solutions(&m);
                let mut want = Vec::new();
                for x in 0..=3 {
                    for y in 0..=3 {
                        if pred(op, k, x, y) {
                            want.push(vec![x, y]);
                        }
                    }
                }
                assert_eq!(sols, want, "algo {algo} op {op} k {k}");
            }
        }
    }
}

/// `x = y + 1` over `[0, 3]`: `(1, 0)`, `(2, 1)`, `(3, 2)`.
#[test]
fn test_binary_predicate_equal_with_offset_example() {
    let m = two_vars_model(con("BinaryPredicate", &[0, 1], &[0, 0, 1]));
    let (sols, _) = native_solutions(&m);
    assert_eq!(sols, vec![vec![1, 0], vec![2, 1], vec![3, 2]]);
}

/// The binary kinds inside a larger model, with the default search and the
/// `engine` field set: the solution satisfies every constraint.
/// The binary kinds inside a larger model, with `engine` and `consistency` set:
/// every solution satisfies every constraint and the set is exactly the
/// brute-force one.
#[test]
fn test_binary_kinds_mixed_with_alldifferent_solve_sat() {
    let m = CpModel {
        vars: vec![var(0, 0, 3), var(1, 0, 3), var(2, 0, 3)],
        constraints: vec![
            con("AllDifferent", &[0, 1, 2], &[]),
            con("BinaryPredicate", &[0, 1], &[4, 4, 2]),
            con("BinaryTable", &[1, 2], &[3, 0, 3, 1, 2, 3, 0]),
        ],
        objective: None,
        search: search(Some("VarFifoStamped"), Some("AC6")),
    };
    let (sols, status) = native_solutions(&m);
    assert_eq!(status, SolveStatus::Sat);
    let allowed = [(0, 3), (1, 2), (3, 0)];
    let mut want = Vec::new();
    for a in 0i64..4 {
        for b in 0i64..4 {
            for c in 0i64..4 {
                let distinct = a != b && b != c && a != c;
                if distinct && (a - b).abs() == 2 && allowed.contains(&(b, c)) {
                    want.push(vec![a, b, c]);
                }
            }
        }
    }
    assert!(!want.is_empty());
    assert_eq!(sols, want);
}

// ---------------------------------------------------------------------------
// External solvers (ignored by default)
// ---------------------------------------------------------------------------

#[cfg(feature = "jvm-bridge")]
#[test]
#[ignore = "needs a JDK and MAXICP_JAR (or network)"]
fn test_maxicp_binary_predicate_queens8_has_92_solutions() {
    let mut b = yanju_bridges::MaxiCpBridge::new().expect("MaxiCP bridge");
    b.load_model(&queens_model(8, 0, SearchSpec::default()))
        .unwrap();
    let (sols, _) = b.solve_all(&SolveConfig::default()).unwrap();
    assert_eq!(sols.len(), 92);
}

#[cfg(feature = "jvm-bridge")]
#[test]
#[ignore = "needs a JDK and OSCAR_JAR (or network)"]
fn test_oscar_binary_predicate_queens8_has_92_solutions() {
    let mut b = yanju_bridges::OscarBridge::new().expect("OscaR bridge");
    b.load_model(&queens_model(8, 0, SearchSpec::default()))
        .unwrap();
    let (sols, _) = b.solve_all(&SolveConfig::default()).unwrap();
    assert_eq!(sols.len(), 92);
}

#[cfg(feature = "gecode-bridge")]
#[test]
#[ignore = "needs libgecode (GECODE_DIR or system headers)"]
fn test_gecode_binary_predicate_queens8_has_92_solutions() {
    let mut b = yanju_bridges::GecodeBridge::new().expect("Gecode bridge");
    b.load_model(&queens_model(8, 0, SearchSpec::default()))
        .unwrap();
    let (sols, _) = b.solve_all(&SolveConfig::default()).unwrap();
    assert_eq!(sols.len(), 92);
}

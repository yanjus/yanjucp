// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Test support shared by the external-bridge tests (compiled for tests only):
//! models, an independent constraint checker, and a cross-check of a bridge
//! against [`NativeBackend`] on random small models.

use crate::model::{ConstraintSpec, CpModel, ObjectiveSpec, VarSpec};
use crate::native::NativeBackend;
use crate::{BridgeError, SolverBackend};
use yanju_core::{SolveConfig, SolveResult, SolveStatus, VarId};

pub fn var(i: usize, lo: i64, hi: i64) -> VarSpec {
    VarSpec {
        name: format!("x{i}"),
        min: lo,
        max: hi,
    }
}

pub fn con(kind: &str, vs: &[u32], params: &[i64]) -> ConstraintSpec {
    ConstraintSpec {
        kind: kind.into(),
        vars: vs.to_vec(),
        params: params.to_vec(),
    }
}

/// n-queens: `q_i` plus helper `d_i = q_i + i`, `e_i = q_i - i + n`.
pub fn queens(n: usize) -> CpModel {
    let mut vars: Vec<VarSpec> = (0..n).map(|i| var(i, 0, n as i64 - 1)).collect();
    let q: Vec<u32> = (0..n as u32).collect();
    let mut cs = vec![con("AllDifferent", &q, &[])];
    let (mut d, mut e) = (vec![], vec![]);
    for i in 0..n {
        let di = vars.len() as u32;
        vars.push(var(vars.len(), 0, 2 * n as i64));
        let ei = vars.len() as u32;
        vars.push(var(vars.len(), 0, 2 * n as i64));
        cs.push(con("Linear", &[i as u32, di], &[1, -1, -(i as i64)]));
        cs.push(con(
            "Linear",
            &[i as u32, ei],
            &[1, -1, i as i64 - n as i64],
        ));
        d.push(di);
        e.push(ei);
    }
    cs.push(con("AllDifferent", &d, &[]));
    cs.push(con("AllDifferent", &e, &[]));
    let mut m = CpModel {
        vars,
        constraints: cs,
        ..Default::default()
    };
    m.search.heuristic = Some("FirstFail".into());
    m
}

pub fn queens_ok(s: &[i64], n: usize) -> bool {
    (0..n).all(|i| (0..i).all(|j| s[i] != s[j] && (s[i] - s[j]).abs() != (i - j) as i64))
}

/// Independent checker for one constraint on a full assignment.
pub fn holds(c: &ConstraintSpec, x: &[i64]) -> bool {
    let v: Vec<i64> = c.vars.iter().map(|&i| x[i as usize]).collect();
    let p = &c.params;
    let n = v.len();
    match c.kind.as_str() {
        "AllDifferent" => (0..n).all(|i| (0..i).all(|j| v[i] != v[j])),
        "Sum" => v.iter().sum::<i64>() == p.first().copied().unwrap_or(0),
        "Linear" => v.iter().zip(p).map(|(a, b)| a * b).sum::<i64>() == p[n],
        "Element" => usize::try_from(v[0]).ok().and_then(|i| p.get(i)) == Some(&v[1]),
        "Table" => p.chunks(n).any(|t| t == v.as_slice()),
        "Circuit" => {
            let (mut cur, mut seen) = (0usize, 0);
            loop {
                let Some(&nx) = v.get(cur).filter(|&&k| k >= 0) else {
                    return false;
                };
                cur = nx as usize;
                seen += 1;
                if cur == 0 || seen > n {
                    break;
                }
            }
            seen == n
        }
        "Cumulative" | "Disjunctive" => {
            let (cap, d, r): (i64, Vec<i64>, Vec<i64>) = if c.kind == "Cumulative" {
                (p[0], p[1..=n].to_vec(), p[n + 1..].to_vec())
            } else {
                (1, p.clone(), vec![1; n])
            };
            let lo = *v.iter().min().unwrap();
            let hi = v.iter().zip(&d).map(|(s, d)| s + d).max().unwrap();
            (lo..=hi).all(|t| {
                (0..n)
                    .filter(|&i| v[i] <= t && t < v[i] + d[i])
                    .map(|i| r[i])
                    .sum::<i64>()
                    <= cap
            })
        }
        "SlidingSequence" => {
            let q = p[0] as usize;
            v.windows(q).all(|w| {
                let k = w.iter().filter(|a| p[3..].contains(a)).count() as i64;
                p[1] <= k && k <= p[2]
            })
        }
        "LessOrEqual" => v[0] <= v[1] + p.first().copied().unwrap_or(0),
        "Equal" => v[0] == v[1] + p.first().copied().unwrap_or(0),
        "NotEqual" => v[0] != v[1] + p.first().copied().unwrap_or(0),
        "Absolute" => v[1] == v[0].abs(),
        "Mul" => i128::from(v[2]) == i128::from(v[0]) * i128::from(v[1]),
        "Maximum" => v[n - 1] == *v[..n - 1].iter().max().unwrap(),
        "Minimum" => v[n - 1] == *v[..n - 1].iter().min().unwrap(),
        "IsEqual" => bool01(v[0]) && (v[0] == 1) == (v[1] == p[0]),
        "IsLessOrEqual" => bool01(v[0]) && (v[0] == 1) == (v[1] <= p[0]),
        "IsEqualVar" => bool01(v[0]) && (v[0] == 1) == (v[1] == v[2]),
        "IsLessOrEqualVar" => bool01(v[0]) && (v[0] == 1) == (v[1] <= v[2]),
        "Or" => v.iter().all(|&b| bool01(b)) && v.contains(&1),
        "IsOr" => v.iter().all(|&b| bool01(b)) && (v[0] == 1) == v[1..].contains(&1),
        "NegativeTable" => !p.chunks(n).any(|t| t == v.as_slice()),
        "BinaryTable" | "BinaryNegativeTable" => {
            p[1..].chunks(2).any(|t| t == [v[0], v[1]]) == (c.kind == "BinaryTable")
        }
        "GacTable" | "GacNegativeTable" => {
            p[1..].chunks(n).any(|t| t == v.as_slice()) == (c.kind == "GacTable")
        }
        "BinaryPredicate" => {
            let (a, b, k) = (i128::from(v[0]), i128::from(v[1]), i128::from(p[2]));
            match p[1] {
                0 => a == b + k,
                1 => a != b + k,
                2 => a < b + k,
                3 => a <= b + k,
                4 => (a - b).abs() == k,
                _ => (a - b).abs() != k,
            }
        }
        "Element2D" => {
            let (rows, cols) = (p[0], p[1]);
            (0..rows).contains(&v[0])
                && (0..cols).contains(&v[1])
                && p[2 + (v[0] * cols + v[1]) as usize] == v[2]
        }
        "LexLeq" => v[..n / 2] <= v[n / 2..],
        "Inverse" => {
            let h = n / 2;
            let (f, g) = (&v[..h], &v[h..]);
            let ok = |a: i64| (0..h as i64).contains(&a);
            f.iter().chain(g).all(|&a| ok(a))
                && (0..h).all(|i| g[f[i] as usize] == i as i64 && f[g[i] as usize] == i as i64)
        }
        "Regular" => crate::native::automaton(p).accepts(&v),
        "BinPacking" => {
            let k = p.len();
            let m = (n - k) as i64;
            (0..k).all(|i| (0..m).contains(&v[i]))
                && (0..m).all(|b| {
                    let load: i64 = (0..k).filter(|&i| v[i] == b).map(|i| p[i]).sum();
                    v[k + b as usize] == load
                })
        }
        k => panic!("checker: {k}"),
    }
}

fn bool01(b: i64) -> bool {
    b == 0 || b == 1
}

pub fn values(r: &SolveResult, n: usize) -> Vec<i64> {
    let s = r.solution.as_ref().expect("solution");
    (0..n).map(|i| s[&VarId(i as u32)]).collect()
}

pub fn check_solution(m: &CpModel, x: &[i64]) {
    for (v, s) in x.iter().zip(&m.vars) {
        assert!(
            s.min <= *v && *v <= s.max,
            "{v} outside [{}, {}]",
            s.min,
            s.max
        );
    }
    for c in &m.constraints {
        assert!(holds(c, x), "{} violated by {x:?}", c.kind);
    }
}

/// One small model per supported kind (all satisfiable).
pub fn each_kind() -> Vec<CpModel> {
    let m = |vars: Vec<VarSpec>, cs: Vec<ConstraintSpec>| CpModel {
        vars,
        constraints: cs,
        ..Default::default()
    };
    let vs = |n: usize, lo: i64, hi: i64| (0..n).map(|i| var(i, lo, hi)).collect::<Vec<_>>();
    vec![
        m(vs(4, 1, 4), vec![con("AllDifferent", &[0, 1, 2, 3], &[])]),
        m(vs(3, 0, 5), vec![con("Sum", &[0, 1, 2], &[11])]),
        m(vs(3, 0, 5), vec![con("Sum", &[0, 1, 2], &[])]),
        m(
            vs(3, -3, 5),
            vec![con("Linear", &[0, 1, 2], &[2, -1, 3, 7])],
        ),
        m(vs(2, -2, 9), vec![con("Element", &[0, 1], &[5, 8, 2, 9])]),
        m(
            vs(3, 0, 5),
            vec![con("Table", &[0, 1, 2], &[1, 2, 3, 4, 5, 0, 2, 2, 2])],
        ),
        m(vs(5, 0, 4), vec![con("Circuit", &[0, 1, 2, 3, 4], &[])]),
        m(
            vs(3, 0, 6),
            vec![con("Cumulative", &[0, 1, 2], &[2, 3, 3, 3, 1, 1, 2])],
        ),
        m(
            vs(3, -2, 8),
            vec![con("Disjunctive", &[0, 1, 2], &[3, 2, 3])],
        ),
        m(
            vs(6, 0, 1),
            vec![con("SlidingSequence", &[0, 1, 2, 3, 4, 5], &[3, 1, 1, 1])],
        ),
        m(vs(2, 0, 5), vec![con("LessOrEqual", &[0, 1], &[-3])]),
        m(vs(2, 0, 5), vec![con("Equal", &[0, 1], &[2])]),
        m(vs(2, 0, 1), vec![con("NotEqual", &[0, 1], &[])]),
        m(
            vec![var(0, -4, -3), var(1, 0, 5)],
            vec![con("Absolute", &[0, 1], &[])],
        ),
        m(
            vec![var(0, 2, 3), var(1, -3, -2), var(2, -9, -9)],
            vec![con("Mul", &[0, 1, 2], &[])],
        ),
        m(vs(4, 0, 3), vec![con("Maximum", &[0, 1, 2, 3], &[])]),
        m(
            vec![var(0, 1, 4), var(1, 2, 5), var(2, 0, 2)],
            vec![con("Minimum", &[0, 1, 2], &[])],
        ),
        m(
            vec![var(0, 1, 1), var(1, 0, 5)],
            vec![con("IsEqual", &[0, 1], &[3])],
        ),
        m(
            vec![var(0, 0, 0), var(1, 0, 5)],
            vec![con("IsLessOrEqual", &[0, 1], &[3])],
        ),
        m(
            vec![var(0, 1, 1), var(1, 0, 3), var(2, 2, 5)],
            vec![con("IsEqualVar", &[0, 1, 2], &[])],
        ),
        m(
            vec![var(0, 0, 0), var(1, 0, 3), var(2, 2, 5)],
            vec![con("IsLessOrEqualVar", &[0, 1, 2], &[])],
        ),
        m(
            vec![var(0, 0, 0), var(1, 0, 1), var(2, 0, 0)],
            vec![con("Or", &[0, 1, 2], &[])],
        ),
        m(
            vec![var(0, 1, 1), var(1, 0, 0), var(2, 0, 1)],
            vec![con("IsOr", &[0, 1, 2], &[])],
        ),
        m(
            vs(2, 0, 1),
            vec![con("NegativeTable", &[0, 1], &[0, 0, 0, 1, 1, 0])],
        ),
        m(
            vec![var(0, -1, 3), var(1, -1, 3), var(2, 7, 7)],
            vec![con("Element2D", &[0, 1, 2], &[2, 3, 1, 2, 3, 4, 7, 6])],
        ),
        m(
            vec![var(0, 2, 2), var(1, 0, 3), var(2, 2, 2), var(3, 1, 1)],
            vec![con("LexLeq", &[0, 1, 2, 3], &[])],
        ),
        m(vs(6, 0, 2), vec![con("Inverse", &[0, 1, 2, 3, 4, 5], &[])]),
        // No two consecutive 1s, ending with 1.
        m(
            vs(4, 0, 1),
            vec![con(
                "Regular",
                &[0, 1, 2, 3],
                &[2, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            )],
        ),
        m(
            vec![
                var(0, 0, 1),
                var(1, 0, 1),
                var(2, 0, 1),
                var(3, 4, 4),
                var(4, 0, 9),
            ],
            vec![con("BinPacking", &[0, 1, 2, 3, 4], &[3, 2, 2])],
        ),
    ]
}

/// Solve each [`each_kind`] model with `mk()` and check the solution.
pub fn solves_each_kind<B: SolverBackend>(mut mk: impl FnMut() -> B) {
    for m in each_kind() {
        let mut b = mk();
        b.load_model(&m).unwrap();
        let r = b.solve(&SolveConfig::default()).unwrap();
        assert_eq!(r.status, SolveStatus::Sat, "{:?}", m.constraints[0].kind);
        check_solution(&m, &values(&r, m.vars.len()));
    }
}

/// Deterministic LCG.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
}

/// A random small model over `kinds` with an objective on a random variable.
pub fn random_model(rng: &mut Rng, kinds: &[&str]) -> CpModel {
    let n = 3 + rng.below(3) as usize;
    let vars: Vec<VarSpec> = (0..n)
        .map(|i| {
            let lo = rng.range(-2, 2);
            var(i, lo, lo + rng.range(2, 5))
        })
        .collect();
    let mut cs = vec![];
    for _ in 0..1 + rng.below(3) {
        let kind = kinds[rng.below(kinds.len() as u64) as usize];
        let k = 2 + rng.below((n - 1) as u64) as usize;
        let mut scope: Vec<u32> = (0..n as u32).collect();
        for i in (1..scope.len()).rev() {
            scope.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let full = scope.clone();
        scope.truncate(k);
        let p: Vec<i64> = match kind {
            "AllDifferent" => match rng.below(3) {
                0 => vec![],
                1 => vec![0],
                _ => vec![1],
            },
            "Circuit" => vec![],
            "Sum" => vec![rng.range(-2, 8)],
            "Linear" => {
                let mut p: Vec<i64> = (0..k).map(|_| rng.range(-3, 3)).collect();
                p.push(rng.range(-5, 5));
                p
            }
            "Element" => {
                scope.truncate(2);
                (0..3 + rng.below(3)).map(|_| rng.range(-2, 6)).collect()
            }
            "Table" => (0..k * (1 + rng.below(6) as usize))
                .map(|_| rng.range(-2, 5))
                .collect(),
            "Cumulative" => {
                let mut p = vec![rng.range(1, 3)];
                p.extend((0..k).map(|_| rng.range(0, 3)));
                p.extend((0..k).map(|_| rng.range(0, 2)));
                p
            }
            "Disjunctive" => (0..k).map(|_| rng.range(0, 3)).collect(),
            "SlidingSequence" => {
                let q = 1 + rng.below(k as u64) as i64;
                let lo = rng.range(0, q);
                vec![q, lo, rng.range(lo, q), rng.range(-1, 2), rng.range(0, 3)]
            }
            "LessOrEqual" | "Equal" | "NotEqual" => {
                scope.truncate(2);
                vec![rng.range(-2, 2)]
            }
            "Absolute" => {
                scope.truncate(2);
                vec![]
            }
            "Mul" => {
                scope = full[..3].to_vec();
                vec![]
            }
            "Maximum" | "Minimum" | "Or" | "IsOr" | "LexLeq" | "Inverse" => {
                if matches!(kind, "LexLeq" | "Inverse") {
                    scope.truncate(k & !1);
                }
                vec![]
            }
            "IsEqual" | "IsLessOrEqual" => {
                scope.truncate(2);
                vec![rng.range(-1, 4)]
            }
            "IsEqualVar" | "IsLessOrEqualVar" | "Element2D" => {
                scope = full[..3].to_vec();
                if kind == "Element2D" {
                    let (r, c) = (1 + rng.below(3) as i64, 1 + rng.below(3) as i64);
                    let mut p = vec![r, c];
                    p.extend((0..r * c).map(|_| rng.range(-2, 5)));
                    p
                } else {
                    vec![]
                }
            }
            "NegativeTable" => (0..k * rng.below(5) as usize)
                .map(|_| rng.range(-2, 3))
                .collect(),
            "BinaryTable" | "BinaryNegativeTable" => {
                scope.truncate(2);
                let mut p = vec![rng.range(0, 4)];
                for _ in 0..rng.below(5) {
                    p.extend([rng.range(-2, 5), rng.range(-2, 5)]);
                }
                p
            }
            "GacTable" | "GacNegativeTable" => {
                let mut a = rng.range(0, 4);
                if kind == "GacNegativeTable" && a == 3 {
                    a = 4;
                }
                let mut p = vec![a];
                p.extend((0..k * rng.below(6) as usize).map(|_| rng.range(-2, 5)));
                p
            }
            "BinaryPredicate" => {
                scope.truncate(2);
                vec![rng.range(0, 4), rng.range(0, 5), rng.range(-3, 3)]
            }
            "Regular" => {
                let q = 1 + rng.below(3) as i64;
                let mut p = vec![q, rng.below(q as u64) as i64];
                let acc: Vec<i64> = (0..q).filter(|_| rng.below(2) == 0).collect();
                p.push(acc.len() as i64);
                p.extend(acc);
                for _ in 0..rng.below(8) {
                    p.extend([rng.range(0, q - 1), rng.range(-1, 3), rng.range(0, q - 1)]);
                }
                p
            }
            "BinPacking" => {
                // At least one item and one load.
                let items = 1 + rng.below(k as u64 - 1) as usize;
                (0..items).map(|_| rng.range(0, 3)).collect()
            }
            k => panic!("{k}"),
        };
        if kind == "Circuit" {
            // Circuit over all vars with successor domains [0, n-1].
            cs.push(con(kind, &(0..n as u32).collect::<Vec<_>>(), &[]));
            continue;
        }
        cs.push(con(kind, &scope, &p));
    }
    let mut m = CpModel {
        vars,
        constraints: cs,
        objective: Some(ObjectiveSpec {
            var: rng.below(n as u64) as u32,
            minimize: rng.below(2) == 0,
        }),
        ..Default::default()
    };
    if m.constraints.iter().any(|c| c.kind == "Circuit") {
        for v in &mut m.vars {
            v.min = 0;
            v.max = n as i64 - 1;
        }
    }
    m
}

/// Optimise `rounds` random models with `mk()` and the native backend; the
/// status and optimum must agree and the bridge solution must be valid.
pub fn cross_check_with_native<B: SolverBackend>(
    seed: u64,
    rounds: usize,
    kinds: &[&str],
    mut mk: impl FnMut() -> B,
) -> (usize, usize) {
    let (mut sat, mut unsat) = (0, 0);
    let mut rng = Rng::new(seed);
    for round in 0..rounds {
        let m = random_model(&mut rng, kinds);
        let mut nb = NativeBackend::new();
        nb.load_model(&m).unwrap();
        let want = nb.solve(&SolveConfig::default()).unwrap();
        let mut b = mk();
        b.load_model(&m).unwrap();
        let got: Result<SolveResult, BridgeError> = b.solve(&SolveConfig::default());
        let got = got.unwrap_or_else(|e| panic!("round {round}: {e} on {m:?}"));
        assert_eq!(got.status, want.status, "round {round}: {m:?}");
        assert_eq!(
            got.objective_value, want.objective_value,
            "round {round}: {m:?}"
        );
        if got.status == SolveStatus::Sat {
            check_solution(&m, &values(&got, m.vars.len()));
            sat += 1;
        } else {
            unsat += 1;
        }
    }
    (sat, unsat)
}

/// For every kind in `kinds`, `rounds` random models without an objective
/// (a quarter with a variable repeated in the scope): the solutions found by
/// `solve_all` equal the native backend's. Returns the number of models with
/// and without solutions.
#[cfg_attr(
    not(any(feature = "jvm-bridge", feature = "gecode-bridge")),
    allow(dead_code)
)]
pub fn all_solutions_match_native(
    seed: u64,
    rounds: usize,
    kinds: &[&str],
    mut solve_all: impl FnMut(&CpModel) -> Vec<Vec<i64>>,
) -> (usize, usize) {
    let (mut sat, mut unsat) = (0, 0);
    let mut rng = Rng::new(seed);
    for &kind in kinds {
        for round in 0..rounds {
            let mut m = random_model(&mut rng, &[kind]);
            m.objective = None;
            if rng.below(4) == 0 {
                let c = &mut m.constraints[0];
                let k = c.vars.len();
                if k >= 2 {
                    let (i, j) = (rng.below(k as u64) as usize, rng.below(k as u64) as usize);
                    c.vars[j] = c.vars[i];
                }
            }
            let mut nb = NativeBackend::new();
            nb.load_model(&m).unwrap();
            let (mut want, _) = nb.solve_all(&SolveConfig::default()).unwrap();
            want.sort();
            let mut got = solve_all(&m);
            got.sort();
            assert_eq!(got, want, "{kind} round {round}: {m:?}");
            if want.is_empty() {
                unsat += 1;
            } else {
                sat += 1;
            }
        }
    }
    (sat, unsat)
}

/// Relations, arithmetic, reified, Boolean and further global kinds (all but
/// the core globals), plus `Disjunctive`.
#[cfg_attr(
    not(any(feature = "jvm-bridge", feature = "gecode-bridge")),
    allow(dead_code)
)]
pub const NEW_KINDS: &[&str] = &[
    "LessOrEqual",
    "Equal",
    "NotEqual",
    "Absolute",
    "Mul",
    "Maximum",
    "Minimum",
    "IsEqual",
    "IsLessOrEqual",
    "IsEqualVar",
    "IsLessOrEqualVar",
    "Or",
    "IsOr",
    "NegativeTable",
    "Element2D",
    "LexLeq",
    "Inverse",
    "Regular",
    "BinPacking",
    "BinaryTable",
    "BinaryNegativeTable",
    "BinaryPredicate",
    "GacTable",
    "GacNegativeTable",
    "Disjunctive",
];

/// Edge-case models: repeated variables in global scopes, OscaR Circuit
/// with n = 1 or successor domains beyond [0, n-1] / negative, large start
/// offsets for the scheduling globals, and the ±2^30 boundary for sums.
/// Every model must give the native backend's status and optimum, with a
/// valid solution.
pub fn edge_case_models() -> Vec<(&'static str, CpModel)> {
    let m = |vars: Vec<VarSpec>, cs: Vec<ConstraintSpec>| CpModel {
        vars,
        constraints: cs,
        ..Default::default()
    };
    let t = 1i64 << 30;
    let big = 1i64 << 29;
    let mut out = vec![
        // Repeated variables.
        (
            "table dup unsat",
            m(
                vec![var(0, 1, 5)],
                vec![con("Table", &[0, 0], &[1, 5, 0, 2, 5, 3])],
            ),
        ),
        (
            "table dup sat",
            m(
                vec![var(0, 1, 5)],
                vec![con("Table", &[0, 0], &[1, 5, 4, 4, 5, 3])],
            ),
        ),
        (
            "table dup x23 round 1265",
            m(
                vec![var(0, 0, 5), var(1, 0, 5)],
                vec![con("Table", &[0, 1, 0], &[5, 2, 4, 1, 1, 1])],
            ),
        ),
        (
            "sliding dup",
            m(
                vec![var(0, -3, 0)],
                vec![con("SlidingSequence", &[0, 0], &[2, 1, 2, -1, 0])],
            ),
        ),
        (
            "sliding dup q<n",
            m(
                vec![var(0, 0, 3), var(1, 0, 3)],
                vec![con("SlidingSequence", &[0, 1, 0], &[2, 1, 1, 0])],
            ),
        ),
        (
            "sliding dup unsat",
            m(
                vec![var(0, 0, 3), var(1, 0, 3)],
                vec![con("SlidingSequence", &[0, 0, 1], &[2, 1, 1, 0])],
            ),
        ),
        (
            "cumulative dup",
            m(
                vec![var(0, 0, 3)],
                vec![con("Cumulative", &[0, 0], &[1, 1, 1, 1, 1])],
            ),
        ),
        (
            "cumulative dup cap 2",
            m(
                vec![var(0, 0, 3), var(1, 0, 1)],
                vec![con("Cumulative", &[0, 0, 1], &[2, 2, 2, 2, 1, 1, 1])],
            ),
        ),
        (
            "disjunctive dup",
            m(
                vec![var(0, 0, 3)],
                vec![con("Disjunctive", &[0, 0], &[1, 1])],
            ),
        ),
        (
            "element dup",
            m(
                vec![var(0, 0, 3)],
                vec![con("Element", &[0, 0], &[2, 0, 1, 3])],
            ),
        ),
        (
            "element dup unsat",
            m(
                vec![var(0, 0, 3)],
                vec![con("Element", &[0, 0], &[1, 2, 3, 0])],
            ),
        ),
        // Circuit edge cases.
        (
            "circuit n=1",
            m(vec![var(0, 0, 0)], vec![con("Circuit", &[0], &[])]),
        ),
        (
            "circuit n=1 wide",
            m(vec![var(0, -2, 4)], vec![con("Circuit", &[0], &[])]),
        ),
        (
            "circuit n=1 unsat",
            m(vec![var(0, 1, 2)], vec![con("Circuit", &[0], &[])]),
        ),
        (
            "circuit dom beyond n",
            m(
                vec![var(0, 0, 5), var(1, 0, 5)],
                vec![con("Circuit", &[0, 1], &[])],
            ),
        ),
        (
            "circuit negative dom (x23 round 2797)",
            m(
                vec![var(0, -1, 2), var(1, 0, 1)],
                vec![
                    con("SlidingSequence", &[0], &[1, 1, 2, 2, 2]),
                    con("Circuit", &[0, 1], &[]),
                    con("Linear", &[0, 1], &[-2, 0, 3]),
                ],
            ),
        ),
        (
            "circuit domain empties",
            m(
                vec![var(0, 3, 5), var(1, 0, 1)],
                vec![con("Circuit", &[0, 1], &[])],
            ),
        ),
        // Large offsets for scheduling (MaxiCP horizon is 1e8).
        (
            "disjunctive large positive starts",
            m(
                vec![var(0, big, big + 5), var(1, big, big + 5)],
                vec![con("Disjunctive", &[0, 1], &[2, 3])],
            ),
        ),
        (
            "disjunctive large negative starts",
            m(
                vec![var(0, -big, -big + 5), var(1, -big, -big + 2)],
                vec![con("Disjunctive", &[0, 1], &[3, 3])],
            ),
        ),
        (
            "cumulative large starts",
            m(
                vec![
                    var(0, big, big + 3),
                    var(1, big + 1, big + 3),
                    var(2, big, big + 6),
                ],
                vec![con("Cumulative", &[0, 1, 2], &[2, 3, 2, 2, 1, 2, 1])],
            ),
        ),
        // Representable sums at the ±2^30 boundary.
        (
            "max x, x+y=0 near ±2^30",
            CpModel {
                objective: Some(ObjectiveSpec {
                    var: 0,
                    minimize: false,
                }),
                ..m(
                    vec![var(0, t - 3, t), var(1, -t, -t + 3)],
                    vec![con("Linear", &[0, 1], &[1, 1, 0])],
                )
            },
        ),
        (
            "sum x+y=0 near ±2^30",
            m(
                vec![var(0, t - 3, t), var(1, -t, -t + 3)],
                vec![con("Sum", &[0, 1], &[0])],
            ),
        ),
    ];
    // Each with an objective too (optimum must match).
    let with_obj: Vec<_> = out
        .iter()
        .filter(|(_, m)| m.objective.is_none())
        .map(|(n, m)| {
            let mut m = m.clone();
            m.objective = Some(ObjectiveSpec {
                var: 0,
                minimize: true,
            });
            (*n, m)
        })
        .collect();
    out.extend(with_obj);
    out
}

/// Models every bridge must reject with `InvalidModel` at load time
/// (32-bit overflow cases, task ends beyond ±2^30).
pub fn overflow_models() -> Vec<(&'static str, CpModel)> {
    let m = |vars: Vec<VarSpec>, cs: Vec<ConstraintSpec>| CpModel {
        vars,
        constraints: cs,
        ..Default::default()
    };
    let t = 1i64 << 30;
    vec![
        (
            "sum rhs=-2^30 big positives",
            m(
                vec![var(0, t - 3, t - 1), var(1, t - 3, t - 1)],
                vec![con("Sum", &[0, 1], &[-t])],
            ),
        ),
        (
            "linear rhs=-2^30 big positives",
            m(
                vec![var(0, t - 3, t - 1), var(1, t - 3, t - 1)],
                vec![con("Linear", &[0, 1], &[1, 1, -t])],
            ),
        ),
        (
            "sum rhs=2^30 big negatives",
            m(
                vec![var(0, -t + 1, -t + 3), var(1, -t + 1, -t + 3)],
                vec![con("Sum", &[0, 1], &[t])],
            ),
        ),
        (
            "linear 3 terms near limit, rhs -2^30",
            m(
                (0..3).map(|i| var(i, 715827880, 715827882)).collect(),
                vec![con("Linear", &[0, 1, 2], &[1, 1, 1, -t])],
            ),
        ),
        (
            "disjunctive end beyond 2^30",
            m(
                vec![var(0, t - 5, t), var(1, 0, 3)],
                vec![con("Disjunctive", &[0, 1], &[2, 2])],
            ),
        ),
        (
            "cumulative end beyond 2^30",
            m(
                vec![var(0, t - 5, t - 1), var(1, 0, 3)],
                vec![con("Cumulative", &[0, 1], &[1, 2, 2, 1, 1])],
            ),
        ),
    ]
}

/// Run [`edge_case_models`] on `mk()` against the native backend, and check
/// that [`overflow_models`] are rejected.
#[cfg_attr(
    not(any(feature = "jvm-bridge", feature = "gecode-bridge")),
    allow(dead_code)
)]
pub fn edge_cases_match_native<B: SolverBackend>(mut mk: impl FnMut() -> B) {
    for (name, m) in edge_case_models() {
        let mut nb = NativeBackend::new();
        nb.load_model(&m).unwrap();
        let want = nb.solve(&SolveConfig::default()).unwrap();
        let mut b = mk();
        b.load_model(&m)
            .unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let got = b
            .solve(&SolveConfig::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got.status, want.status, "{name}: {m:?}");
        assert_eq!(got.objective_value, want.objective_value, "{name}");
        if got.status == SolveStatus::Sat {
            check_solution(&m, &values(&got, m.vars.len()));
        }
    }
    for (name, m) in overflow_models() {
        let mut b = mk();
        assert!(
            matches!(b.load_model(&m), Err(BridgeError::InvalidModel(_))),
            "{name}"
        );
    }
}

/// A model whose search takes long (queens(n) enumeration).
#[cfg_attr(
    not(any(feature = "jvm-bridge", feature = "gecode-bridge")),
    allow(dead_code)
)]
pub fn long_search() -> CpModel {
    queens(13)
}

/// Cancel flag and time limit on a long enumeration (`set` installs the
/// flag, `all` is the bridge's `solve_all`): a pre-raised flag stops at once
/// (`Unknown`), a flag raised mid-search stops it, and a time limit returns
/// close to the deadline.
#[cfg_attr(
    not(any(feature = "jvm-bridge", feature = "gecode-bridge")),
    allow(dead_code)
)]
pub fn cancel_and_time_limit<B>(
    mut mk: impl FnMut() -> B,
    set: impl Fn(&mut B, Option<std::sync::Arc<std::sync::atomic::AtomicBool>>),
    all: impl Fn(&mut B, &SolveConfig) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError>,
) where
    B: SolverBackend,
{
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    let m = long_search();
    let total = 73_712; // solutions of 13-queens
                        // Warm-up (JVM start / glue compilation are outside the solve clock).
    let mut b = mk();
    b.load_model(&queens(4)).unwrap();
    b.solve(&SolveConfig::default()).unwrap();

    let mut b = mk();
    b.load_model(&m).unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    set(&mut b, Some(Arc::clone(&flag)));
    let t0 = Instant::now();
    let r = b.solve(&SolveConfig::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Unknown, "pre-raised cancel");
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());

    flag.store(false, Ordering::SeqCst);
    let f2 = Arc::clone(&flag);
    let h = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        f2.store(true, Ordering::SeqCst);
    });
    let t0 = Instant::now();
    let (sols, r) = all(&mut b, &SolveConfig::default()).unwrap();
    h.join().unwrap();
    let el = t0.elapsed();
    assert!(
        sols.len() < total,
        "cancel ignored: {} solutions",
        sols.len()
    );
    assert!(
        matches!(r.status, SolveStatus::Sat | SolveStatus::Unknown),
        "{:?}",
        r.status
    );
    assert!(el < Duration::from_secs(3), "{el:?}");

    set(&mut b, None);
    let cfg = SolveConfig {
        time_limit_ms: Some(200),
        ..Default::default()
    };
    let t0 = Instant::now();
    let (sols, r) = all(&mut b, &cfg).unwrap();
    let el = t0.elapsed();
    assert!(sols.len() < total);
    assert!(
        matches!(r.status, SolveStatus::Sat | SolveStatus::Timeout),
        "{:?}",
        r.status
    );
    assert!(
        el < Duration::from_millis(200 + crate::backend::WATCHDOG_GRACE_MS + 300),
        "{el:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every solution of `m` by exhaustive enumeration.
    fn brute(m: &CpModel) -> Vec<Vec<i64>> {
        let mut out = Vec::new();
        let mut x: Vec<i64> = m.vars.iter().map(|v| v.min).collect();
        loop {
            if m.constraints.iter().all(|c| holds(c, &x)) {
                out.push(x.clone());
            }
            let mut i = 0;
            loop {
                if i == x.len() {
                    return out;
                }
                if x[i] < m.vars[i].max {
                    x[i] += 1;
                    break;
                }
                x[i] = m.vars[i].min;
                i += 1;
            }
        }
    }

    /// All solutions of random models, one kind at a time plus mixes, equal
    /// the brute-force ones on the native backend.
    #[test]
    fn native_matches_brute_force_on_every_kind() {
        let kinds = crate::backend::ALL_KINDS;
        let mut rng = Rng::new(77);
        let mut seen = vec![(0usize, 0usize); kinds.len()];
        for round in 0..2_400 {
            let k = round % (kinds.len() + 1);
            let pick: Vec<&str> = if k < kinds.len() {
                vec![kinds[k]]
            } else {
                kinds.to_vec()
            };
            let mut m = random_model(&mut rng, &pick);
            m.objective = None;
            let mut b = NativeBackend::new();
            b.load_model(&m).unwrap();
            let (mut got, _) = b.solve_all(&SolveConfig::default()).unwrap();
            got.sort();
            let mut want = brute(&m);
            want.sort();
            assert_eq!(got, want, "round {round}: {m:?}");
            if k < kinds.len() {
                if want.is_empty() {
                    seen[k].1 += 1;
                } else {
                    seen[k].0 += 1;
                }
            }
        }
        let report: Vec<String> = kinds
            .iter()
            .zip(&seen)
            .map(|(k, (s, u))| format!("{k} {s}/{u}"))
            .collect();
        println!("sat/unsat: {}", report.join(", "));
        // These are never infeasible alone with the generator's domains.
        let always = [
            "AllDifferent",
            "Circuit",
            "NotEqual",
            "NegativeTable",
            "BinaryNegativeTable",
            "GacNegativeTable",
        ];
        for (k, &(sat, unsat)) in seen.iter().enumerate() {
            let need_unsat = usize::from(!always.contains(&kinds[k]));
            assert!(
                sat >= 5 && unsat >= need_unsat,
                "{}: sat {sat} unsat {unsat}",
                kinds[k]
            );
        }
    }

    /// `NEW_KINDS` is `ALL_KINDS` without the core globals.
    #[test]
    fn new_kinds_are_all_kinds_but_the_core_globals() {
        let core = [
            "AllDifferent",
            "Element",
            "Table",
            "Circuit",
            "Cumulative",
            "Linear",
            "Sum",
            "SlidingSequence",
        ];
        let mut want: Vec<&str> = crate::backend::ALL_KINDS
            .iter()
            .copied()
            .filter(|k| !core.contains(k))
            .collect();
        let mut got = NEW_KINDS.to_vec();
        want.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, want);
    }

    // The kit validated on the native backend (always available).
    #[test]
    fn kit_on_native() {
        solves_each_kind(NativeBackend::new);
        let m = queens(8);
        let mut b = NativeBackend::new();
        b.load_model(&m).unwrap();
        let (all, _) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(all.len(), 92);
        assert!(all.iter().all(|s| queens_ok(&s[..8], 8)));
        for s in &all {
            check_solution(&m, s);
        }
        let kinds = crate::Backend::Native.supported_constraints();
        let (sat, unsat) = cross_check_with_native(3, 60, kinds, NativeBackend::new);
        assert!(sat > 10 && unsat > 0, "sat {sat} unsat {unsat}");
        // The edge-case models are well-formed and the checker agrees with
        // the native solutions.
        for (_, m) in edge_case_models() {
            let mut b = NativeBackend::new();
            b.load_model(&m).unwrap();
            let r = b.solve(&SolveConfig::default()).unwrap();
            if r.status == SolveStatus::Sat {
                check_solution(&m, &values(&r, m.vars.len()));
            }
        }
        for (_, m) in overflow_models() {
            m.validate().unwrap();
        }
    }
}

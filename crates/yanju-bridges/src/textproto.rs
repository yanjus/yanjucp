// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Line-based wire format between the Rust side and the external-solver glue
//! (`java/MaxiCpGlue.java` / `java/OscarGlue.java` via j4rs,
//! `gecode-shim/gecode_shim.cpp` via `extern "C"`). Always compiled so it is
//! unit-tested without any solver installed.
//!
//! Model (whitespace-separated tokens, one record per line):
//! ```text
//! V <n> <lo_0> <hi_0> ... <lo_n-1> <hi_n-1>
//! C <kind> <k> <var..k> <m> <param..m>        (one per constraint, kind has no spaces)
//! O <var> <1 = minimize | 0 = maximize>       (optional)
//! H <heuristic>                               (always present)
//! ```
//! Result:
//! ```text
//! R <SAT|UNSAT|TIMEOUT|UNKNOWN> <nodes> <failures> <solutions> <completed 0|1>
//! S <v_0> ... <v_n-1>                         (one or more iff SAT)
//! ```
//! or a single `E <message>` line when the glue raised an error
//! (`BridgeError::FfiPanic`), or `I <message>` when the solver rejected the
//! model as out of its numeric limits (`BridgeError::InvalidModel`, e.g.
//! Gecode's `Int::OutOfLimits`).
//!
//! Both external solvers use 32-bit `int` domains, so [`encode_model`]
//! rejects (as `InvalidModel`) any bound or parameter outside
//! `[-MAX_ABS, MAX_ABS]`, any `Sum`/`Linear` whose positive or negative
//! terms (rhs included) could overflow an `i32`, and any
//! `Cumulative`/`Disjunctive` task whose end `start + duration` could exceed
//! `MAX_ABS`, any `LessOrEqual`/`Equal`/`NotEqual` whose `y + c` or `x - y`
//! could overflow, any `Mul` whose products could exceed `MAX_ABS`, and any
//! `BinPacking` whose sizes sum beyond `MAX_ABS`.

use crate::error::BridgeError;
use crate::model::CpModel;
use yanju_core::{Assignment, SolveResult, SolveStats, SolveStatus, VarId};

/// Largest magnitude accepted for a bound / parameter (fits Gecode's
/// `Int::Limits` and MaxiCP's `int` with headroom for offsets).
pub const MAX_ABS: i64 = 1 << 30;

/// `Sum`/`Linear` overflow guard. The solvers accumulate term bounds in
/// 32-bit `int` in an order of their choosing, so every partial sum must fit:
/// the sum of the positive parts of all term upper bounds and the sum of the
/// negative parts of all term lower bounds (the rhs counts as the constant
/// term `-rhs`) must stay within `±i32::MAX`. This is exact per term (a
/// model like `x ∈ [2^30-3, 2^30]`, `y ∈ [-2^30, -2^30+3]`, `x + y = 0` is
/// accepted) and independent of the summation order.
pub(crate) fn linear_fits(
    terms: impl Iterator<Item = (i64, i64, i64)>,
    rhs: i64,
) -> Result<(), String> {
    let (mut pos, mut neg) = (0i128, 0i128);
    let mut add = |lo: i128, hi: i128| {
        pos += hi.max(0);
        neg += lo.min(0);
    };
    for (a, lo, hi) in terms {
        let (p, q) = (a as i128 * lo as i128, a as i128 * hi as i128);
        add(p.min(q), p.max(q));
    }
    add(-(rhs as i128), -(rhs as i128));
    let lim = i32::MAX as i128;
    if pos > lim || neg < -lim {
        return Err(format!(
            "partial sums may reach [{neg}, {pos}], beyond 32-bit arithmetic"
        ));
    }
    Ok(())
}

/// Encode `model` (already validated) for the glue. `heuristic` is the
/// backend-specific heuristic token.
pub fn encode_model(model: &CpModel, heuristic: &str) -> Result<String, BridgeError> {
    let bad = |m: String| Err(BridgeError::InvalidModel(m));
    let fits = |v: i64| (-MAX_ABS..=MAX_ABS).contains(&v);
    let mut s = String::new();
    s.push_str(&format!("V {}", model.vars.len()));
    for v in &model.vars {
        if !fits(v.min) || !fits(v.max) {
            return bad(format!(
                "variable `{}` domain [{}, {}] exceeds the 32-bit solver range ±2^30",
                v.name, v.min, v.max
            ));
        }
        s.push_str(&format!(" {} {}", v.min, v.max));
    }
    s.push('\n');
    for (i, c) in model.constraints.iter().enumerate() {
        if let Some(p) = c.params.iter().find(|&&p| !fits(p)) {
            return bad(format!(
                "constraint #{i} ({}): parameter {p} exceeds the 32-bit solver range ±2^30",
                c.kind
            ));
        }
        let dom = |x: u32| &model.vars[x as usize];
        if c.kind == "Sum" || c.kind == "Linear" {
            let n = c.vars.len();
            let coef = |k: usize| if c.kind == "Linear" { c.params[k] } else { 1 };
            let rhs = if c.kind == "Linear" {
                c.params[n]
            } else {
                c.params.first().copied().unwrap_or(0)
            };
            let terms = c
                .vars
                .iter()
                .enumerate()
                .map(|(k, &x)| (coef(k), dom(x).min, dom(x).max));
            if let Err(m) = linear_fits(terms, rhs) {
                return bad(format!("constraint #{i} ({}): {m}", c.kind));
            }
        }
        if matches!(c.kind.as_str(), "LessOrEqual" | "Equal" | "NotEqual") {
            // x - y op c: the glues build the view y + c.
            let (x, y) = (dom(c.vars[0]), dom(c.vars[1]));
            let off = c.params.first().copied().unwrap_or(0);
            let terms = [(1, x.min, x.max), (-1, y.min, y.max)].into_iter();
            if let Err(m) = linear_fits(terms, off) {
                return bad(format!("constraint #{i} ({}): {m}", c.kind));
            }
        }
        if c.kind == "Mul" {
            let (x, y) = (dom(c.vars[0]), dom(c.vars[1]));
            let big = [x.min, x.max]
                .iter()
                .flat_map(|&a| [y.min, y.max].map(|b| (a as i128 * b as i128).abs()))
                .max()
                .unwrap_or(0);
            if big > MAX_ABS as i128 {
                return bad(format!(
                    "constraint #{i} (Mul): products reach {big}, beyond the 32-bit solver range ±2^30"
                ));
            }
        }
        if c.kind == "BinPacking" {
            let total: i128 = c.params.iter().map(|&s| s as i128).sum();
            if total > MAX_ABS as i128 {
                return bad(format!(
                    "constraint #{i} (BinPacking): total size {total} exceeds the 32-bit solver range ±2^30"
                ));
            }
        }
        if c.kind == "Cumulative" || c.kind == "Disjunctive" {
            let off = usize::from(c.kind == "Cumulative");
            for (k, &x) in c.vars.iter().enumerate() {
                let end = dom(x).max + c.params[off + k];
                if end > MAX_ABS {
                    return bad(format!(
                        "constraint #{i} ({}): task {k} may end at {end}, beyond the 32-bit solver range ±2^30",
                        c.kind
                    ));
                }
            }
        }
        s.push_str(&format!("C {} {}", c.kind, c.vars.len()));
        for v in &c.vars {
            s.push_str(&format!(" {v}"));
        }
        s.push_str(&format!(" {}", c.params.len()));
        for p in &c.params {
            s.push_str(&format!(" {p}"));
        }
        s.push('\n');
    }
    if let Some(o) = &model.objective {
        s.push_str(&format!("O {} {}\n", o.var, u8::from(o.minimize)));
    }
    s.push_str(&format!("H {heuristic}\n"));
    Ok(s)
}

/// A decoded glue result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoded {
    pub status: SolveStatus,
    pub nodes: u64,
    pub failures: u64,
    pub solutions_found: u64,
    /// The search space was fully explored (for an objective: proven optimal).
    pub completed: bool,
    /// Solutions in model-variable order (with an objective: the best only).
    pub solutions: Vec<Vec<i64>>,
}

/// Parse the glue output; `n_vars` is the model variable count. An `E` line
/// becomes `BridgeError::FfiPanic(<backend>: <message>)`, an `I` line
/// `BridgeError::InvalidModel(<backend>: <message>)`. Strict: `completed` must
/// be `0` or `1`, and solution lines must be present iff the status is `SAT`.
pub fn decode_result(text: &str, n_vars: usize, backend: &str) -> Result<Decoded, BridgeError> {
    let err = |m: &str| BridgeError::FfiPanic(format!("{backend}: {m}"));
    let mut lines = text.lines();
    let head = lines.next().ok_or_else(|| err("empty result"))?;
    if let Some(msg) = head.strip_prefix("E ") {
        return Err(err(msg));
    }
    if let Some(msg) = head.strip_prefix("I ") {
        return Err(BridgeError::InvalidModel(format!("{backend}: {msg}")));
    }
    let f: Vec<&str> = head.split_whitespace().collect();
    if f.len() != 6 || f[0] != "R" {
        return Err(err(&format!("malformed result header `{head}`")));
    }
    let status = match f[1] {
        "SAT" => SolveStatus::Sat,
        "UNSAT" => SolveStatus::Unsat,
        "TIMEOUT" => SolveStatus::Timeout,
        "UNKNOWN" => SolveStatus::Unknown,
        s => return Err(err(&format!("unknown status `{s}`"))),
    };
    let num = |s: &str| {
        s.parse::<u64>()
            .map_err(|_| err(&format!("bad number `{s}`")))
    };
    let mut solutions = Vec::new();
    for l in lines {
        let Some(rest) = l.strip_prefix('S') else {
            return Err(err(&format!("unexpected line `{l}`")));
        };
        let sol = rest
            .split_whitespace()
            .map(|t| t.parse::<i64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| err(&format!("bad solution line `{l}`")))?;
        if sol.len() != n_vars {
            return Err(err(&format!(
                "solution has {} values, expected {n_vars}",
                sol.len()
            )));
        }
        solutions.push(sol);
    }
    let completed = match f[5] {
        "0" => false,
        "1" => true,
        s => return Err(err(&format!("bad completed flag `{s}`"))),
    };
    if (status == SolveStatus::Sat) != !solutions.is_empty() {
        return Err(err(&format!(
            "status {} with {} solution line(s)",
            f[1],
            solutions.len()
        )));
    }
    Ok(Decoded {
        status,
        nodes: num(f[2])?,
        failures: num(f[3])?,
        solutions_found: num(f[4])?,
        completed,
        solutions,
    })
}

impl Decoded {
    /// The result of a solve abandoned by the Rust-side watchdog: `Timeout`,
    /// no solution, no statistics.
    pub fn abandoned() -> Self {
        Decoded {
            status: SolveStatus::Timeout,
            nodes: 0,
            failures: 0,
            solutions_found: 0,
            completed: false,
            solutions: Vec::new(),
        }
    }

    /// Convert to a [`SolveResult`]: `solution` = the last solution,
    /// `objective_value` = its value of `objective` (when `Sat`).
    pub fn into_result(self, objective: Option<u32>, wall_time_ms: u64) -> SolveResult {
        let last = self.solutions.last();
        let solution: Option<Assignment> = last.map(|s| {
            s.iter()
                .enumerate()
                .map(|(i, &v)| (VarId(i as u32), v))
                .collect()
        });
        let objective_value = match (objective, last, &self.status) {
            (Some(o), Some(s), SolveStatus::Sat) => Some(s[o as usize]),
            _ => None,
        };
        SolveResult {
            status: self.status,
            solution,
            objective_value,
            stats: SolveStats {
                nodes: self.nodes,
                backtracks: self.failures,
                solutions_found: self.solutions_found,
                wall_time_ms,
                propagation_calls: 0,
                interrupted: false,
            },
        }
    }
}

/// `SolveConfig` limits as the glue expects them (`-1` = none).
pub fn limits(cfg: &yanju_core::SolveConfig) -> (i64, i64) {
    let c = |v: Option<u64>| v.map_or(-1, |x| i64::try_from(x).unwrap_or(i64::MAX));
    (c(cfg.time_limit_ms), c(cfg.node_limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ConstraintSpec, ObjectiveSpec, VarSpec};

    fn m() -> CpModel {
        CpModel {
            vars: vec![
                VarSpec {
                    name: "a".into(),
                    min: -2,
                    max: 3,
                },
                VarSpec {
                    name: "b".into(),
                    min: 0,
                    max: 9,
                },
            ],
            constraints: vec![ConstraintSpec {
                kind: "Linear".into(),
                vars: vec![0, 1],
                params: vec![2, -1, 1],
            }],
            objective: Some(ObjectiveSpec {
                var: 1,
                minimize: false,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn encode_layout() {
        assert_eq!(
            encode_model(&m(), "FirstFail").unwrap(),
            "V 2 -2 3 0 9\nC Linear 2 0 1 3 2 -1 1\nO 1 0\nH FirstFail\n"
        );
    }

    #[test]
    fn encode_rejects_wide_values_and_overflowing_sums() {
        let mut x = m();
        x.vars[1].max = 1 << 31;
        assert!(matches!(
            encode_model(&x, "InputOrder"),
            Err(BridgeError::InvalidModel(_))
        ));
        let mut x = m();
        x.constraints[0].params = vec![1 << 29, 1 << 29, 0];
        assert!(matches!(
            encode_model(&x, "InputOrder"),
            Err(BridgeError::InvalidModel(_))
        ));
        let mut x = m();
        x.constraints[0].params[2] = -(1 << 31);
        assert!(encode_model(&x, "InputOrder").is_err());
    }

    #[test]
    fn decode_roundtrip_and_errors() {
        let d = decode_result("R SAT 10 3 2 1\nS 1 1\nS 3 5\n", 2, "x").unwrap();
        assert_eq!(d.status, SolveStatus::Sat);
        assert_eq!(d.solutions, vec![vec![1, 1], vec![3, 5]]);
        assert!(d.completed);
        let r = d.into_result(Some(1), 7);
        assert_eq!(r.objective_value, Some(5));
        assert_eq!(r.solution.unwrap()[&VarId(0)], 3);
        assert_eq!(r.stats.nodes, 10);
        assert_eq!(r.stats.backtracks, 3);
        let d = decode_result("R UNSAT 1 1 0 1\n", 2, "x").unwrap();
        assert_eq!(d.into_result(Some(0), 0).objective_value, None);
        assert_eq!(
            decode_result("E boom", 2, "gecode"),
            Err(BridgeError::FfiPanic("gecode: boom".into()))
        );
        assert!(decode_result("R SAT 1 1 1 1\nS 1\n", 2, "x").is_err());
        assert!(decode_result("R MAYBE 1 1 1 1\n", 2, "x").is_err());
        assert!(decode_result("", 2, "x").is_err());
    }

    fn two(a: (i64, i64), b: (i64, i64), kind: &str, params: Vec<i64>) -> CpModel {
        CpModel {
            vars: vec![
                VarSpec {
                    name: "x".into(),
                    min: a.0,
                    max: a.1,
                },
                VarSpec {
                    name: "y".into(),
                    min: b.0,
                    max: b.1,
                },
            ],
            constraints: vec![ConstraintSpec {
                kind: kind.into(),
                vars: vec![0, 1],
                params,
            }],
            ..Default::default()
        }
    }

    fn invalid(m: &CpModel) -> bool {
        matches!(
            encode_model(m, "InputOrder"),
            Err(BridgeError::InvalidModel(_))
        )
    }

    // A guard on the sum of max |term| would reject representable models and
    // accept overflowing ones (rhs ignored); the per-sign guard does neither.
    #[test]
    fn linear_guard_is_exact_per_term_and_counts_the_rhs() {
        let t = 1i64 << 30;
        // x ∈ [2^30-3, 2^30], y ∈ [-2^30, -2^30+3], x + y = 0: representable.
        let m = two((t - 3, t), (-t, -t + 3), "Linear", vec![1, 1, 0]);
        assert!(encode_model(&m, "InputOrder").is_ok());
        let m = two((t - 3, t), (-t, -t + 3), "Sum", vec![0]);
        assert!(encode_model(&m, "InputOrder").is_ok());
        // Big positives with rhs = -2^30 overflow once -rhs is added.
        assert!(invalid(&two(
            (t - 3, t - 1),
            (t - 3, t - 1),
            "Sum",
            vec![-t]
        )));
        assert!(invalid(&two(
            (t - 3, t - 1),
            (t - 3, t - 1),
            "Linear",
            vec![1, 1, -t]
        )));
        assert!(invalid(&two(
            (-t + 1, -t + 3),
            (-t + 1, -t + 3),
            "Sum",
            vec![t]
        )));
        // Negative coefficients flip the bounds.
        assert!(invalid(&two((0, t), (0, t), "Linear", vec![-2, -1, 0])));
        assert!(encode_model(&two((0, t), (0, 5), "Linear", vec![-1, 1, 0]), "x").is_ok());
        // 3 terms near 2^31/3 with rhs -2^30.
        let k = 715_827_882;
        let mut m = two((k - 2, k), (k - 2, k), "Linear", vec![1, 1, 1, -t]);
        m.vars.push(VarSpec {
            name: "z".into(),
            min: k - 2,
            max: k,
        });
        m.constraints[0].vars.push(2);
        assert!(invalid(&m));
        assert_eq!(
            linear_fits([(1, 0, i32::MAX as i64)].into_iter(), 0),
            Ok(())
        );
        assert!(linear_fits([(1, 0, i32::MAX as i64)].into_iter(), -1).is_err());
    }

    // Task ends beyond the 32-bit range.
    #[test]
    fn scheduling_task_ends_must_fit() {
        let t = 1i64 << 30;
        assert!(invalid(&two((0, t - 1), (0, 5), "Disjunctive", vec![2, 1])));
        assert!(encode_model(&two((0, t - 2), (0, 5), "Disjunctive", vec![2, 1]), "x").is_ok());
        assert!(invalid(&two(
            (0, 5),
            (t - 2, t),
            "Cumulative",
            vec![1, 0, 1, 1, 1]
        )));
        assert!(encode_model(
            &two((0, 5), (t - 2, t), "Cumulative", vec![1, 1, 0, 1, 1]),
            "x"
        )
        .is_ok());
    }

    // Strict result decoding.
    #[test]
    fn decode_is_strict() {
        assert!(decode_result("R UNSAT 1 1 0 1\nS 1 2\n", 2, "x").is_err());
        assert!(decode_result("R TIMEOUT 1 1 0 0\nS 1 2\n", 2, "x").is_err());
        assert!(decode_result("R SAT 1 1 1 1\n", 2, "x").is_err());
        assert!(decode_result("R SAT 1 1 1 2\nS 1 2\n", 2, "x").is_err());
        assert!(decode_result("R SAT 1 1 1 yes\nS 1 2\n", 2, "x").is_err());
        assert!(decode_result("R UNKNOWN 1 1 0 0\n", 2, "x").is_ok());
        assert_eq!(
            decode_result("I Int::OutOfLimits", 2, "gecode"),
            Err(BridgeError::InvalidModel("gecode: Int::OutOfLimits".into()))
        );
        let d = Decoded::abandoned();
        assert_eq!(d.status, SolveStatus::Timeout);
        assert!(d.into_result(Some(0), 3).solution.is_none());
    }

    #[test]
    fn limits_map() {
        let cfg = yanju_core::SolveConfig {
            time_limit_ms: Some(5),
            ..Default::default()
        };
        assert_eq!(limits(&cfg), (5, -1));
    }
}

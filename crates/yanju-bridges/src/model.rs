// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `CpModel`: serializable IR shared by all backends, plus validation.

use crate::error::BridgeError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarSpec {
    pub name: String,
    pub min: i64,
    pub max: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintSpec {
    /// Constraint kind, e.g. `"AllDifferent"`, `"Cumulative"`.
    pub kind: String,
    /// Indices into `CpModel::vars`.
    pub vars: Vec<u32>,
    pub params: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveSpec {
    pub var: u32,
    pub minimize: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchSpec {
    pub branching: Vec<u32>,
    pub heuristic: Option<String>,
    /// Consistency algorithm (honoured by the native backend only): one of
    /// [`KNOWN_CONSISTENCY`]; `None` means `AC3`. Optional in JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consistency: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpModel {
    pub vars: Vec<VarSpec>,
    pub constraints: Vec<ConstraintSpec>,
    pub objective: Option<ObjectiveSpec>,
    pub search: SearchSpec,
}

/// Resource limits checked before a model is built (guards against memory
/// amplification: a few hundred bytes of JSON can ask for gigabytes).
/// Exceeding one is [`BridgeError::ResourceLimit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// Max model variables.
    pub max_vars: usize,
    /// Max sum over all variables (helpers included) of the domain width
    /// `max - min + 1`, i.e. the total bits of the bitset domains. Each
    /// `Regular` adds `(n + 1) * states` (its layered graph). Exact for
    /// the native backend: a `CpModel` variable is a `[min, max]` range, which
    /// yanju-core always stores as a Bitset (`Domain::try_from_range`; a range
    /// never becomes a sparse Discrete domain), so width is the true cost.
    pub max_total_domain_bits: u128,
    /// Max constraints.
    pub max_constraints: usize,
    /// Max tuples summed over all `Table` and `NegativeTable` constraints.
    pub max_table_tuples: usize,
    /// Max total `vars` + `params` entries over all constraints.
    pub max_constraint_entries: usize,
    /// Max value-graph size summed over the domain-consistent (Régin)
    /// `AllDifferent` constraints (`params` `[1]`). Each one holds ~32 bytes
    /// per distinct value of its scope for the whole solve, and one call
    /// walks every value (not interruptible). It is counted per constraint as
    /// `min(sum of scope domain widths, width of the scope's value span)`.
    /// The default of 2^20 is about 32 MiB.
    pub max_gac_alldiff_values: u128,
}

impl Default for ModelLimits {
    fn default() -> Self {
        ModelLimits {
            max_vars: 100_000,
            max_total_domain_bits: 1 << 26,
            max_constraints: 100_000,
            max_table_tuples: 1_000_000,
            max_constraint_entries: 4_000_000,
            max_gac_alldiff_values: 1 << 20,
        }
    }
}

impl ModelLimits {
    /// No limits at all (trusted callers only).
    pub const UNLIMITED: ModelLimits = ModelLimits {
        max_vars: usize::MAX,
        max_total_domain_bits: u128::MAX,
        max_constraints: usize::MAX,
        max_table_tuples: usize::MAX,
        max_constraint_entries: usize::MAX,
        max_gac_alldiff_values: u128::MAX,
    };
}

/// Number of values in `[lo, hi]` (0 if empty).
pub fn domain_width(lo: i64, hi: i64) -> u128 {
    if lo > hi {
        0
    } else {
        (hi as i128 - lo as i128 + 1) as u128
    }
}

/// Heuristic names accepted in `SearchSpec::heuristic`.
pub const KNOWN_HEURISTICS: &[&str] = &[
    "InputOrder",
    "FirstFail",
    "DomDeg",
    "DomWDeg",
    "RandomVar",
    "RandomVal",
    "ImpactBased",
];

/// Consistency algorithm names accepted in `SearchSpec::consistency`
/// (case-insensitive, `-`/`_` ignored: `"AC-3"` == `"ac3"`).
pub const KNOWN_CONSISTENCY: &[&str] = &["AC3", "AC4", "AC6", "AC2001"];

/// Canonical (upper-case, no separators) form of a consistency name.
pub fn normalize_consistency(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '-' && *c != '_')
        .flat_map(char::to_uppercase)
        .collect()
}

impl CpModel {
    /// Upper bound on the distinct values of an `AllDifferent` scope:
    /// `min(sum of widths, max - min + 1)`. Indices past `vars` are skipped
    /// (`validate` reports them).
    fn alldiff_value_graph_size(&self, scope: &[u32]) -> u128 {
        let (mut sum, mut lo, mut hi) = (0u128, i64::MAX, i64::MIN);
        for v in scope.iter().filter_map(|&i| self.vars.get(i as usize)) {
            sum = sum.saturating_add(domain_width(v.min, v.max));
            lo = lo.min(v.min);
            hi = hi.max(v.max);
        }
        sum.min(domain_width(lo, hi))
    }

    /// Check the model against `limits` (cheap, no allocation); run it before
    /// building a solver.
    pub fn check_limits(&self, limits: &ModelLimits) -> Result<(), BridgeError> {
        let over = |m: String| Err(BridgeError::ResourceLimit(m));
        if self.vars.len() > limits.max_vars {
            return over(format!(
                "{} variables (max {})",
                self.vars.len(),
                limits.max_vars
            ));
        }
        if self.constraints.len() > limits.max_constraints {
            return over(format!(
                "{} constraints (max {})",
                self.constraints.len(),
                limits.max_constraints
            ));
        }
        let mut bits: u128 = self.vars.iter().map(|v| domain_width(v.min, v.max)).sum();
        // A `Regular` holds (n + 1) * states flags per direction, and the
        // external solvers decompose it into n + 1 state variables.
        for c in self.constraints.iter().filter(|c| c.kind == "Regular") {
            let states = c.params.first().map_or(0, |&q| q.max(0) as u128);
            let cost = (c.vars.len() as u128 + 1).saturating_mul(states);
            bits = bits.saturating_add(cost);
        }
        if bits > limits.max_total_domain_bits {
            return over(format!(
                "total domain width {bits} (max {})",
                limits.max_total_domain_bits
            ));
        }
        let (mut tuples, mut entries, mut gac) = (0usize, 0usize, 0u128);
        for c in &self.constraints {
            if c.kind == "AllDifferent" && c.params.first() == Some(&1) {
                gac = gac.saturating_add(self.alldiff_value_graph_size(&c.vars));
            }
            entries = entries.saturating_add(c.vars.len() + c.params.len());
            if (c.kind == "Table" || c.kind == "NegativeTable") && !c.vars.is_empty() {
                tuples = tuples.saturating_add(c.params.len() / c.vars.len());
            }
        }
        if gac > limits.max_gac_alldiff_values {
            return over(format!(
                "domain-consistent AllDifferent ([1]) value graphs of {gac} values \
                 (max {}); use value elimination ([] or [0]) for wide domains",
                limits.max_gac_alldiff_values
            ));
        }
        if tuples > limits.max_table_tuples {
            return over(format!(
                "{tuples} table tuples (max {})",
                limits.max_table_tuples
            ));
        }
        if entries > limits.max_constraint_entries {
            return over(format!(
                "{entries} constraint entries (max {})",
                limits.max_constraint_entries
            ));
        }
        Ok(())
    }

    /// Structural validation (backend independent).
    ///
    /// Per-kind layout of `vars` / `params` (unknown kinds are left to the
    /// backend capability check; every scope must be non-empty):
    /// - `AllDifferent`: >= 1 var; `params` = `[]` or `[0]` (value
    ///   elimination, the default) or `[1]` (domain consistency, Régin).
    ///   External backends ignore the level (they post their own DC/strong
    ///   AllDifferent).
    /// - `Circuit`, `SequenceVar`: >= 1 var.
    /// - `Element`: 2 vars `[index, result]`, `params` = the array (non-empty).
    /// - `Table`: `params` = flattened tuples (possibly none: always false), multiple of `vars.len()`.
    /// - `Linear`: `params` = one coefficient per var, then the rhs.
    /// - `Sum`: `params` empty or `[rhs]`.
    /// - `Cumulative`: `vars` = starts (n), `params` = `[capacity, d_1..d_n, r_1..r_n]`,
    ///   all non-negative.
    /// - `Disjunctive`: `vars` = starts (n), `params` = n non-negative durations.
    /// - `SlidingSequence`: `params` = `[q, min, max, values..]`, `1 <= q <= n`, `min <= max`.
    /// - `LessOrEqual`, `Equal`, `NotEqual`: 2 vars `[x, y]`, `params` empty
    ///   or `[c]` (default 0): `x <= y + c`, `x = y + c`, `x != y + c`.
    /// - `Absolute`: 2 vars `[x, y]`: `y = |x|`. `Mul`: 3 vars `[x, y, z]`:
    ///   `z = x * y`. No params.
    /// - `Maximum`, `Minimum`: >= 2 vars `[x_1.., y]`: `y = max(x)` / `min(x)`.
    /// - `IsEqual`, `IsLessOrEqual`: 2 vars `[b, x]`, `params` = `[c]`:
    ///   `b = 1` iff `x = c` / `x <= c`, and `b` is 0 or 1.
    /// - `IsEqualVar`, `IsLessOrEqualVar`: 3 vars `[b, x, y]`: `b = 1` iff
    ///   `x = y` / `x <= y`.
    /// - `Or`: Booleans `[b_1..]`, at least one is 1. `IsOr`: `[b, b_1..]`
    ///   (>= 2 vars): `b = 1` iff one of the `b_i` is 1. All 0 or 1.
    /// - `NegativeTable`: `params` = flattened forbidden tuples.
    /// - `Element2D`: 3 vars `[i, j, z]`, `params` = `[rows, cols, m_00..]`
    ///   (row-major, `rows * cols >= 1` entries): `z = m[i][j]`.
    /// - `LexLeq`: `[x_1..x_n, y_1..y_n]` (even, >= 2): `x <=lex y`.
    /// - `Inverse`: `[f_1..f_n, g_1..g_n]` (even, >= 2), 0-based:
    ///   `f[i] = j` iff `g[j] = i`.
    /// - `Regular`: the word `vars`, `params` = `[states, initial, k,
    ///   accepting_1..k, (from, symbol, to)..]`, states in `0..states`; the
    ///   automaton may be non-deterministic.
    /// - `BinPacking`: `[items_1..items_n, loads_1..loads_m]`, `params` = the
    ///   n non-negative sizes, `m >= 1`: item `i` goes to bin `items_i` in
    ///   `0..m`, and `loads_b` is the total size in bin `b`.
    pub fn validate(&self) -> Result<(), BridgeError> {
        let n = self.vars.len();
        let bad = |m: String| Err(BridgeError::InvalidModel(m));
        for v in &self.vars {
            if v.min > v.max {
                return bad(format!(
                    "variable `{}` has empty domain [{}, {}]",
                    v.name, v.min, v.max
                ));
            }
        }
        for (i, c) in self.constraints.iter().enumerate() {
            if let Some(&x) = c.vars.iter().find(|&&x| x as usize >= n) {
                return bad(format!(
                    "constraint #{i} ({}) references unknown variable {x}",
                    c.kind
                ));
            }
            if let Some(m) = check_shape(c) {
                return bad(format!("constraint #{i} ({}): {m}", c.kind));
            }
        }
        if let Some(o) = &self.objective {
            if o.var as usize >= n {
                return bad(format!("objective references unknown variable {}", o.var));
            }
        }
        if let Some(&x) = self.search.branching.iter().find(|&&x| x as usize >= n) {
            return bad(format!("search references unknown variable {x}"));
        }
        if let Some(h) = &self.search.heuristic {
            if !KNOWN_HEURISTICS.contains(&h.as_str()) {
                return bad(format!(
                    "unknown heuristic `{h}` (known: {})",
                    KNOWN_HEURISTICS.join(", ")
                ));
            }
        }
        if let Some(c) = &self.search.consistency {
            if !KNOWN_CONSISTENCY.contains(&normalize_consistency(c).as_str()) {
                return bad(format!(
                    "unknown consistency algorithm `{c}` (known: {})",
                    KNOWN_CONSISTENCY.join(", ")
                ));
            }
        }
        Ok(())
    }
}

/// The layout of a `Regular` automaton (see [`CpModel::validate`]).
fn check_automaton(p: &[i64]) -> Option<&'static str> {
    if p.len() < 3 {
        return Some("params must be [states, initial, k, accepting.., (from, symbol, to)..]");
    }
    let (q, k) = (p[0], p[2]);
    if q < 1 || p[1] < 0 || p[1] >= q {
        return Some("needs states >= 1 and 0 <= initial < states");
    }
    if k < 0 || k as u128 > (p.len() - 3) as u128 {
        return Some("accepting state count out of range");
    }
    let (acc, ts) = p[3..].split_at(k as usize);
    if acc.iter().any(|&a| a < 0 || a >= q) {
        return Some("accepting state out of range");
    }
    if ts.len() % 3 != 0 {
        return Some("transitions must be (from, symbol, to) triples");
    }
    if ts
        .chunks(3)
        .any(|t| t[0] < 0 || t[0] >= q || t[2] < 0 || t[2] >= q)
    {
        return Some("transition state out of range");
    }
    None
}

/// Returns a message when the constraint's scope/params are malformed.
// `is_multiple_of` needs Rust 1.87; keep `%` for MSRV.
#[allow(clippy::manual_is_multiple_of)]
fn check_shape(c: &ConstraintSpec) -> Option<&'static str> {
    let n = c.vars.len();
    let p = &c.params;
    if n == 0 {
        return Some("empty variable scope");
    }
    match c.kind.as_str() {
        "AllDifferent" if !matches!(p.as_slice(), [] | [0] | [1]) => {
            Some("params must be empty or [level]: 0 = value elimination, 1 = domain consistency")
        }
        "Element" if n != 2 => Some("needs exactly 2 vars [index, result]"),
        "Element" if p.is_empty() => Some("needs a non-empty array in params"),
        "Table" if p.len() % n != 0 => Some("params must be flattened tuples (multiple of arity)"),
        "Linear" if p.len() != n + 1 => Some("params must be one coefficient per var plus rhs"),
        "Sum" if p.len() > 1 => Some("params must be empty or [rhs]"),
        "Cumulative" if p.len() != 1 + 2 * n => {
            Some("params must be [capacity, durations.., demands..] for each start")
        }
        "Cumulative" if p.iter().any(|&x| x < 0) => {
            Some("capacity, durations and demands must be non-negative")
        }
        "Disjunctive" if p.len() != n => Some("params must hold one duration per start"),
        "Disjunctive" if p.iter().any(|&x| x < 0) => Some("durations must be non-negative"),
        "SlidingSequence" if p.len() < 3 => Some("params must be [q, min, max, values..]"),
        "SlidingSequence" if p[0] < 1 || p[0] as u64 > n as u64 || p[1] > p[2] => {
            Some("need 1 <= q <= vars and min <= max")
        }
        "LessOrEqual" | "Equal" | "NotEqual" if n != 2 => Some("needs exactly 2 vars [x, y]"),
        "LessOrEqual" | "Equal" | "NotEqual" if p.len() > 1 => Some("params must be empty or [c]"),
        "Absolute" if n != 2 => Some("needs exactly 2 vars [x, y]"),
        "Mul" if n != 3 => Some("needs exactly 3 vars [x, y, z]"),
        "Absolute" | "Mul" | "Maximum" | "Minimum" | "IsEqualVar" | "IsLessOrEqualVar" | "Or"
        | "IsOr" | "LexLeq" | "Inverse"
            if !p.is_empty() =>
        {
            Some("takes no params")
        }
        "Maximum" | "Minimum" if n < 2 => Some("needs >= 2 vars [x_1.., y]"),
        "IsEqual" | "IsLessOrEqual" if n != 2 || p.len() != 1 => {
            Some("needs 2 vars [b, x] and params [c]")
        }
        "IsEqualVar" | "IsLessOrEqualVar" if n != 3 => Some("needs exactly 3 vars [b, x, y]"),
        "IsOr" if n < 2 => Some("needs >= 2 vars [b, b_1..]"),
        "NegativeTable" if p.len() % n != 0 => {
            Some("params must be flattened tuples (multiple of arity)")
        }
        "Element2D" if n != 3 => Some("needs exactly 3 vars [i, j, z]"),
        "Element2D"
            if p.len() < 2
                || p[0] < 1
                || p[1] < 1
                || (p[0] as u128) * (p[1] as u128) != (p.len() - 2) as u128 =>
        {
            Some("params must be [rows, cols, rows * cols entries], rows and cols >= 1")
        }
        "LexLeq" | "Inverse" if n % 2 != 0 => Some("needs an even number of vars [xs.., ys..]"),
        "Regular" => check_automaton(p),
        "BinPacking" if p.len() >= n => Some("needs [items.., loads..] with at least one load"),
        "BinPacking" if p.iter().any(|&s| s < 0) => Some("sizes must be non-negative"),
        _ => None,
    }
}

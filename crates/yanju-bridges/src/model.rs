// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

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
    /// Default `AcAlgo` of the binary relation kinds (native backend only):
    /// one of [`KNOWN_CONSISTENCY`]; `None` means `AC2001`. Optional in JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consistency: Option<String>,
    /// Propagation engine (native backend only): one of [`KNOWN_ENGINES`];
    /// `None` means `Queue`. Optional in JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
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
    /// Max tuples summed over all `Table`, `NegativeTable`, `GacTable` and
    /// `GacNegativeTable` constraints.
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
    /// Max `Σ |hull(x)| · |hull(y)|` over the binary relation kinds
    /// (`BinaryTable`, `BinaryNegativeTable`, `BinaryPredicate`).
    pub max_binary_pairs: u128,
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
            max_binary_pairs: 1 << 26,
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
        max_binary_pairs: u128::MAX,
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
/// (case-insensitive, `-`/`_` ignored: `"AC-3"` == `"ac3"`). `AC2001` is the
/// default.
pub const KNOWN_CONSISTENCY: &[&str] = &["AC3", "AC4", "AC6", "AC2001"];

/// Engine names accepted in `SearchSpec::engine` (normalised like the
/// consistency names, so `"prop-fifo"` == `"PropFifo"`). `Queue` is the default.
pub const KNOWN_ENGINES: &[&str] = &[
    "Queue",
    "Simple",
    "Event",
    "PropFifo",
    "VarFifoStamped",
    "PropCounterLifo",
    "PropCyclicSweep",
    "ArcNetwork",
];

/// The binary relation kinds (`vars = [x, y]`, `params[0]` = algorithm code).
pub const BINARY_KINDS: [&str; 3] = ["BinaryTable", "BinaryNegativeTable", "BinaryPredicate"];

/// The n-ary table kinds (`params[0]` = algorithm code, 0 = Compact-Table).
pub const GAC_KINDS: [&str; 2] = ["GacTable", "GacNegativeTable"];

/// Canonical (upper-case, no separators) form of a consistency name.
pub fn normalize_consistency(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '-' && *c != '_')
        .flat_map(char::to_uppercase)
        .collect()
}

/// The entry of [`KNOWN_ENGINES`] named `s` (case-insensitive, `-`/`_` ignored).
pub fn engine_name(s: &str) -> Option<&'static str> {
    let n = normalize_consistency(s);
    KNOWN_ENGINES
        .iter()
        .copied()
        .find(|e| normalize_consistency(e) == n)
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

    /// `|hull(x)| · |hull(y)|` of a binary constraint (0 if malformed: indices
    /// past `vars` or not two variables; `validate` reports them).
    fn hull_pairs(&self, c: &ConstraintSpec) -> u128 {
        match c
            .vars
            .iter()
            .map(|&i| self.vars.get(i as usize))
            .collect::<Vec<_>>()[..]
        {
            [Some(x), Some(y)] => {
                domain_width(x.min, x.max).saturating_mul(domain_width(y.min, y.max))
            }
            _ => 0,
        }
    }

    /// The model with the binary relation kinds rewritten for the external
    /// bridges, which have none of them: `BinaryTable` becomes `Table`,
    /// `BinaryNegativeTable` `NegativeTable`, `BinaryPredicate` a `Table` of
    /// the pairs of the two variables' hulls that satisfy it. Borrowed when
    /// the model has none. Call after `validate` and `check_limits_lowered`
    /// (which bounds the size of the tables).
    pub fn lower_binary(&self) -> std::borrow::Cow<'_, CpModel> {
        use std::borrow::Cow;
        if !self.constraints.iter().any(|c| {
            BINARY_KINDS.contains(&c.kind.as_str()) || GAC_KINDS.contains(&c.kind.as_str())
        }) {
            return Cow::Borrowed(self);
        }
        let mut m = self.clone();
        for c in &mut m.constraints {
            match c.kind.as_str() {
                "BinaryTable" | "BinaryNegativeTable" => {
                    c.kind = c.kind[6..].to_string();
                    c.params.remove(0);
                }
                "GacTable" | "GacNegativeTable" => {
                    c.kind = c.kind[3..].to_string();
                    c.params.remove(0);
                }
                "BinaryPredicate" => {
                    let (op, k) = (c.params[1], i128::from(c.params[2]));
                    let (x, y) = (
                        &self.vars[c.vars[0] as usize],
                        &self.vars[c.vars[1] as usize],
                    );
                    let mut t = Vec::new();
                    for a in x.min..=x.max {
                        for b in y.min..=y.max {
                            let (a, b) = (i128::from(a), i128::from(b));
                            let ok = match op {
                                0 => a == b + k,
                                1 => a != b + k,
                                2 => a < b + k,
                                3 => a <= b + k,
                                4 => (a - b).abs() == k,
                                _ => (a - b).abs() != k,
                            };
                            if ok {
                                t.extend([a as i64, b as i64]);
                            }
                        }
                    }
                    c.kind = "Table".into();
                    c.params = t;
                }
                _ => {}
            }
        }
        Cow::Owned(m)
    }

    /// Check the model against `limits` (cheap, no allocation); run it before
    /// building a solver.
    pub fn check_limits(&self, limits: &ModelLimits) -> Result<(), BridgeError> {
        self.check_limits_for(limits, false)
    }

    /// [`check_limits`](Self::check_limits) for the external bridges: also
    /// charges each `BinaryPredicate` its hull product as table tuples (2
    /// entries each), the most [`lower_binary`](Self::lower_binary) can build.
    pub fn check_limits_lowered(&self, limits: &ModelLimits) -> Result<(), BridgeError> {
        self.check_limits_for(limits, true)
    }

    fn check_limits_for(&self, limits: &ModelLimits, lowered: bool) -> Result<(), BridgeError> {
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
        let (mut tuples, mut entries, mut gac, mut pairs) = (0usize, 0usize, 0u128, 0u128);
        for c in &self.constraints {
            if BINARY_KINDS.contains(&c.kind.as_str()) {
                let p = self.hull_pairs(c);
                pairs = pairs.saturating_add(p);
                if lowered && c.kind == "BinaryPredicate" {
                    let p = usize::try_from(p).unwrap_or(usize::MAX);
                    tuples = tuples.saturating_add(p);
                    entries = entries.saturating_add(p.saturating_mul(2));
                }
            }
            if c.kind == "AllDifferent" && c.params.first() == Some(&1) {
                gac = gac.saturating_add(self.alldiff_value_graph_size(&c.vars));
            }
            entries = entries.saturating_add(c.vars.len() + c.params.len());
            let table = matches!(c.kind.as_str(), "Table" | "NegativeTable");
            let gac_table = GAC_KINDS.contains(&c.kind.as_str());
            if (table || gac_table) && !c.vars.is_empty() {
                let k = c.params.len().saturating_sub(usize::from(gac_table)) / c.vars.len();
                tuples = tuples.saturating_add(k);
            }
        }
        if gac > limits.max_gac_alldiff_values {
            return over(format!(
                "domain-consistent AllDifferent ([1]) value graphs of {gac} values \
                 (max {}); use value elimination ([] or [0]) for wide domains",
                limits.max_gac_alldiff_values
            ));
        }
        if pairs > limits.max_binary_pairs {
            return over(format!(
                "binary relations over {pairs} hull pairs (max {})",
                limits.max_binary_pairs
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
    /// - `BinaryTable`, `BinaryNegativeTable`: 2 distinct vars `[x, y]`,
    ///   `params` = `[algo, a1, b1, a2, b2, ..]` (odd length): `(x, y)` is
    ///   (not) one of the pairs. `algo`: 0 = the model default, 1 = AC3, 2 =
    ///   AC4, 3 = AC6, 4 = AC2001.
    /// - `GacTable`, `GacNegativeTable`: >= 2 distinct vars, `params` =
    ///   `[algo, t1.., t2.., ..]` (length `1 + k * arity`): the tuple is
    ///   (not) one of the `k` tuples. `algo`: 0 = Compact-Table, 1 = GAC3, 2 =
    ///   GAC2001, 3 = GACSCHEMA (`GacTable` only), 4 = STR2 (STR-N for
    ///   `GacNegativeTable`).
    /// - `BinaryPredicate`: 2 distinct vars, `params` = `[algo, op, k]`, `op`
    ///   0..=5: `x = y + k`, `x != y + k`, `x < y + k`, `x <= y + k`,
    ///   `|x - y| = k`, `|x - y| != k`.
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
        if let Some(e) = &self.search.engine {
            if engine_name(e).is_none() {
                return bad(format!(
                    "unknown engine `{e}` (known: {})",
                    KNOWN_ENGINES.join(", ")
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
        "BinaryTable" | "BinaryNegativeTable" | "BinaryPredicate"
            if n != 2 || c.vars[0] == c.vars[1] =>
        {
            Some("needs exactly 2 distinct vars [x, y]")
        }
        "BinaryTable" | "BinaryNegativeTable" if p.len() % 2 == 0 => {
            Some("params must be [algo, a1, b1, a2, b2, ..]")
        }
        "BinaryPredicate" if p.len() != 3 || !(0..=5).contains(&p[1]) => {
            Some("params must be [algo, op, k] with op in 0..=5")
        }
        "BinaryTable" | "BinaryNegativeTable" | "BinaryPredicate" if !(0..=4).contains(&p[0]) => {
            Some("algo code must be 0 (model default), 1 (AC3), 2 (AC4), 3 (AC6) or 4 (AC2001)")
        }
        "GacTable" | "GacNegativeTable" if n < 2 || has_repeat(&c.vars) => {
            Some("needs >= 2 distinct vars")
        }
        "GacTable" | "GacNegativeTable" if p.is_empty() || (p.len() - 1) % n != 0 => {
            Some("params must be [algo, t1.., t2.., ..] (1 + k * arity values)")
        }
        "GacTable" | "GacNegativeTable"
            if !(0..=4).contains(&p[0]) || (p[0] == 3 && c.kind == "GacNegativeTable") =>
        {
            Some("algo code must be 0 (CT), 1 (GAC3), 2 (GAC2001), 3 (GACSCHEMA, GacTable only) or 4 (STR2)")
        }
        "Regular" => check_automaton(p),
        "BinPacking" if p.len() >= n => Some("needs [items.., loads..] with at least one load"),
        "BinPacking" if p.iter().any(|&s| s < 0) => Some("sizes must be non-negative"),
        _ => None,
    }
}

/// Whether a variable index appears twice (sort of a copy: O(n log n)).
fn has_repeat(vars: &[u32]) -> bool {
    let mut v = vars.to_vec();
    v.sort_unstable();
    v.windows(2).any(|w| w[0] == w[1])
}

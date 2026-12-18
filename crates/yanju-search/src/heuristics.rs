// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Branching heuristics: FirstFail, DomDeg, DomWDeg, RandomVar, RandomVal, ImpactBased.
//! See specs.md § Feature 3 — Built-in heuristics.
//! Unit tests: #[cfg(test)] at bottom.
//!
//! All heuristics branch on integer variables only and return `None` exactly
//! when every integer variable is fixed. (If a heuristic ever returned `None`
//! with unfixed variables, `Solver::solve` panics in debug builds and reports
//! `SolveStatus::Unknown` in release builds.)

use std::collections::HashMap;

use yanju_core::{
    state::StateManager,
    variables::{IntVar, PropId, VarId, Variable, VariableStore},
    {BranchingHeuristic, Decision, DecisionImpact, DecisionKind},
};

/// splitmix64 stream (G. L. Steele, D. Lea, C. H. Flood, "Fast splittable
/// pseudorandom number generators", OOPSLA 2014) with an unbiased bounded
/// draw (D. Lemire, "Fast random integer generation in an interval", ACM
/// TOMACS 29(1), 2019). Deterministic for a seed; used by the randomised heuristics and by LNS
/// (also handed to custom [`crate::lns::Neighbourhood`]s).
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// A stream starting from `seed`.
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `0..n`, without modulo bias.
    ///
    /// # Panics
    ///
    /// In debug builds if `n == 0` (release builds return 0).
    pub fn below(&mut self, n: u64) -> u64 {
        debug_assert!(n > 0);
        let mut m = u128::from(self.next_u64()) * u128::from(n);
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = u128::from(self.next_u64()) * u128::from(n);
            }
        }
        (m >> 64) as u64
    }

    /// Uniform `f64` in `[0, 1)` (53 random bits).
    pub fn unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Unfixed, non-empty integer variables in VarId order.
fn unfixed<S: StateManager>(vars: &VariableStore<S>) -> impl Iterator<Item = &IntVar<S>> + '_ {
    vars.int_vars()
        .filter(|v| !v.is_fixed() && !v.domain().is_empty())
}

fn assign_min<S: StateManager>(v: &IntVar<S>) -> Decision {
    Decision::assign(v.id(), v.min())
}

/// Pick the unfixed variable minimising `score` (ties: lowest VarId) and
/// assign its minimum value.
fn select_min_score<S: StateManager>(
    vars: &VariableStore<S>,
    mut score: impl FnMut(&IntVar<S>) -> f64,
) -> Option<Decision> {
    let mut best: Option<(f64, &IntVar<S>)> = None;
    for v in unfixed(vars) {
        let s = score(v);
        // Strict `<` keeps the lowest VarId on ties (iteration is in id order).
        if best.is_none_or(|(b, _)| s < b) {
            best = Some((s, v));
        }
    }
    best.map(|(_, v)| assign_min(v))
}

// ---- FirstFail ----------------------------------------------------------

/// Select the unfixed variable with the smallest domain. Break ties by VarId.
///
/// The first-fail principle of R. M. Haralick, G. L. Elliott, "Increasing
/// tree search efficiency for constraint satisfaction problems", Artificial
/// Intelligence 14(3), 1980, <https://doi.org/10.1016/0004-3702(80)90051-X>.
pub struct FirstFail;

impl<S: StateManager> BranchingHeuristic<S> for FirstFail {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        unfixed(vars)
            .min_by_key(|v| (v.domain().size(), v.id().0))
            .map(assign_min)
    }
}

// ---- DomDeg -------------------------------------------------------------

/// Domain / Degree: smallest domain size divided by constraint degree.
///
/// The dom/deg ratio of C. Bessière, J.-C. Régin, "MAC and combined
/// heuristics: two reasons to forsake FC (and CBJ?) on hard problems",
/// CP 1996.
pub struct DomDeg {
    /// degree[var_id] = number of constraints involving this variable
    degrees: HashMap<VarId, usize>,
    /// `degrees` as a vector indexed by `VarId.0` over the integer
    /// variables (unknown / zero degree stored as 1), built on the first
    /// decision and rebuilt when the number of integer variables changes.
    dense: Vec<usize>,
}

impl DomDeg {
    pub fn new(degrees: HashMap<VarId, usize>) -> Self {
        DomDeg {
            degrees,
            dense: Vec::new(),
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for DomDeg {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let n = vars.num_int_vars();
        if self.dense.len() != n {
            // Unknown / zero degree counts as 1 to avoid division by zero.
            self.dense = (0..n)
                .map(|i| {
                    let id = VarId(i as u32);
                    self.degrees.get(&id).copied().unwrap_or(1).max(1)
                })
                .collect();
        }
        let dense = &self.dense;
        select_min_score(vars, |v| {
            v.domain().size() as f64 / dense[v.id().0 as usize] as f64
        })
    }
}

// ---- DomWDeg ------------------------------------------------------------

/// Weighted degree: weight of a constraint increases each time it causes a failure.
///
/// dom/wdeg of F. Boussemart, F. Hemery, C. Lecoutre, L. Saïs, "Boosting
/// systematic search by weighting constraints", ECAI 2004,
/// <https://dblp.org/rec/conf/ecai/BoussemartHLS04>.
///
/// Every constraint implicitly starts at weight 1.0. Register which variables
/// a constraint touches with [`DomWDeg::register`]; variables with no
/// registered constraint have weighted degree 1.0 (so the heuristic degrades
/// to first-fail).
pub struct DomWDeg {
    /// Dense index of every propagator registered or reported failing.
    prop_index: HashMap<PropId, u32>,
    /// Weight per dense propagator index (1.0 until it causes a failure).
    weights: Vec<f64>,
    /// Dense indices of the propagators of each variable, in registration order.
    scopes: HashMap<VarId, Vec<u32>>,
    /// `scopes` as a vector indexed by `VarId.0` over the integer variables,
    /// built on the first decision and rebuilt after a registration or when
    /// the number of integer variables changes.
    var_props: Vec<Vec<u32>>,
    /// `var_props` matches `scopes` (for `var_props.len()` integer variables).
    var_props_valid: bool,
}

impl DomWDeg {
    pub fn new() -> Self {
        DomWDeg {
            prop_index: HashMap::new(),
            weights: Vec::new(),
            scopes: HashMap::new(),
            var_props: Vec::new(),
            var_props_valid: false,
        }
    }

    /// Build from `Solver::constraint_scopes()`; together with the solver's
    /// `on_failure` feedback this gives a fully automatic dom/wdeg.
    pub fn from_scopes<'a>(scopes: impl IntoIterator<Item = (PropId, &'a [VarId])>) -> Self {
        let mut h = Self::new();
        for (p, scope) in scopes {
            h.register(p, scope);
        }
        h
    }

    /// Dense index of `prop`, interned with weight 1.0 on first use.
    fn index_of(&mut self, prop: PropId) -> u32 {
        let next = self.weights.len() as u32;
        let k = *self.prop_index.entry(prop).or_insert(next);
        if k == next {
            self.weights.push(1.0);
        }
        k
    }

    /// Declare that propagator `prop` constrains `scope`.
    pub fn register(&mut self, prop: PropId, scope: &[VarId]) {
        let k = self.index_of(prop);
        for &v in scope {
            let props = self.scopes.entry(v).or_default();
            if !props.contains(&k) {
                props.push(k);
            }
        }
        self.var_props_valid = false;
    }

    /// Current weight of `prop` (1.0 until it has caused a failure).
    pub fn weight(&self, prop: PropId) -> f64 {
        self.prop_index
            .get(&prop)
            .map_or(1.0, |&k| self.weights[k as usize])
    }

    /// Call when a propagator causes a failure — increments its weight.
    pub fn record_failure(&mut self, prop: PropId) {
        let k = self.index_of(prop);
        self.weights[k as usize] += 1.0;
    }

    /// Bring `var_props` in line with `scopes` for `n` integer variables.
    fn sync_var_props(&mut self, n: usize) {
        if self.var_props_valid && self.var_props.len() == n {
            return;
        }
        self.var_props = (0..n)
            .map(|i| {
                self.scopes
                    .get(&VarId(i as u32))
                    .cloned()
                    .unwrap_or_default()
            })
            .collect();
        self.var_props_valid = true;
    }

    /// Weighted degree of the integer variable `v` (`var_props` in sync):
    /// the weights of its propagators summed in registration order, 1.0
    /// without any.
    #[inline]
    fn wdeg(&self, v: VarId) -> f64 {
        let props = &self.var_props[v.0 as usize];
        if props.is_empty() {
            1.0
        } else {
            props.iter().map(|&k| self.weights[k as usize]).sum()
        }
    }
}

impl Default for DomWDeg {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> BranchingHeuristic<S> for DomWDeg {
    fn on_failure(&mut self, prop: Option<PropId>, _decision: Option<&Decision>) {
        if let Some(p) = prop {
            self.record_failure(p);
        }
    }

    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        self.sync_var_props(vars.num_int_vars());
        let this = &*self;
        select_min_score(vars, |v| v.domain().size() as f64 / this.wdeg(v.id()))
    }
}

// ---- RandomVar ----------------------------------------------------------

/// Select a random unfixed variable and assign its minimum value.
/// Deterministic for a given seed (splitmix64 stream).
pub struct RandomVar {
    rng: SplitMix64,
}

impl RandomVar {
    pub fn new(seed: u64) -> Self {
        RandomVar {
            rng: SplitMix64::new(seed),
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for RandomVar {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        // Single pass, reservoir sampling: the i-th unfixed var wins with prob 1/i.
        let mut pick = None;
        for (i, v) in unfixed(vars).enumerate() {
            if self.rng.below(i as u64 + 1) == 0 {
                pick = Some(v);
            }
        }
        pick.map(assign_min)
    }
}

// ---- RandomVal ----------------------------------------------------------

/// Value-selection wrapper: the inner heuristic picks the variable, then a
/// uniformly random value of its domain is assigned (seeded, deterministic).
/// All feedback hooks are forwarded to the inner heuristic.
pub struct RandomVal<H> {
    inner: H,
    rng: SplitMix64,
}

impl<H> RandomVal<H> {
    pub fn new(inner: H, seed: u64) -> Self {
        RandomVal {
            inner,
            rng: SplitMix64::new(seed),
        }
    }
}

impl<S: StateManager, H: BranchingHeuristic<S>> BranchingHeuristic<S> for RandomVal<H> {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        let mut d = self.inner.next_decision(vars, sm)?;
        // Only an integer assignment has a value to randomise (a structured
        // variable's decision is passed through untouched).
        if d.kind != DecisionKind::Assign {
            return Some(d);
        }
        let dom = vars.get_int_var(d.var_id).domain();
        let size = dom.size();
        if size > 0 {
            let k = self.rng.below(size as u64) as usize;
            if let Some(x) = dom.iter().nth(k) {
                d.value = x;
            }
        }
        Some(d)
    }
    fn on_failure(&mut self, prop: Option<PropId>, decision: Option<&Decision>) {
        self.inner.on_failure(prop, decision);
    }
    fn wants_impacts(&self) -> bool {
        self.inner.wants_impacts()
    }
    fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {
        self.inner.on_decision_impact(decision, impact);
    }
    fn on_restart(&mut self) {
        self.inner.on_restart();
    }
}

// ---- ImpactBased --------------------------------------------------------

/// Impact-based: select variable whose assignment causes the largest domain reduction.
///
/// After P. Refalo, "Impact-based search strategies for constraint
/// programming", CP 2004, <https://doi.org/10.1007/978-3-540-30201-8_41>.
/// Refalo ranks variables by an aggregate of the impacts over the whole
/// domain; this ranks them by the largest recorded impact of a value still
/// in the domain.
///
/// Impacts (fraction of the search space removed, in `[0, 1]`) are learned
/// as a running average, either manually via [`ImpactBased::record_impact`]
/// or automatically from the solver's `on_decision_impact` feedback; unseen
/// (variable, value) pairs have impact 0. The variable with the highest
/// maximum impact is chosen (ties: smaller domain, then lowest VarId) and
/// assigned its least-impact value (ties: smallest value).
pub struct ImpactBased {
    /// Recorded impacts per variable. Unrecorded values have impact 0 (the
    /// minimum), so selection only scans recorded entries, never the whole domain.
    impacts: HashMap<VarId, HashMap<i64, f64>>,
}

impl ImpactBased {
    /// Weight of the newest observation in the running average.
    const ALPHA: f64 = 0.1;

    pub fn new() -> Self {
        ImpactBased {
            impacts: HashMap::new(),
        }
    }

    /// Record that assigning `var = val` removed `reduction` (clamped to
    /// `[0, 1]`) of the search space.
    pub fn record_impact(&mut self, var: VarId, val: i64, reduction: f64) {
        let r = if reduction.is_nan() {
            0.0
        } else {
            reduction.clamp(0.0, 1.0)
        };
        self.impacts
            .entry(var)
            .or_default()
            .entry(val)
            .and_modify(|i| *i = (1.0 - Self::ALPHA) * *i + Self::ALPHA * r)
            .or_insert(r);
    }

    /// Current impact estimate of `var = val` (0 if never observed).
    pub fn impact(&self, var: VarId, val: i64) -> f64 {
        self.impacts
            .get(&var)
            .and_then(|m| m.get(&val))
            .copied()
            .unwrap_or(0.0)
    }
}

impl Default for ImpactBased {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> BranchingHeuristic<S> for ImpactBased {
    fn wants_impacts(&self) -> bool {
        true
    }

    fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {
        if decision.kind == DecisionKind::Assign {
            self.record_impact(decision.var_id, decision.value, impact.reduction());
        }
    }

    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let mut best: Option<(f64, usize, &IntVar<S>)> = None;
        for v in unfixed(vars) {
            let dom = v.domain();
            let score = self.impacts.get(&v.id()).map_or(0.0, |m| {
                m.iter()
                    .filter(|&(&x, _)| dom.contains(x))
                    .map(|(_, &i)| i)
                    .fold(0.0, f64::max)
            });
            let size = dom.size();
            let better = best.is_none_or(|(bs, bz, _)| score > bs || (score == bs && size < bz));
            if better {
                best = Some((score, size, v));
            }
        }
        let (_, _, v) = best?;
        // Least-impact value (ties: smallest). Impact 0 is the floor, so the
        // scan stops at the first unrecorded/zero value: O(#recorded + 1).
        let mut value = v.min();
        let mut lowest = f64::INFINITY;
        for x in v.domain().iter() {
            let i = self.impact(v.id(), x);
            if i < lowest {
                lowest = i;
                value = x;
                if i == 0.0 {
                    break;
                }
            }
        }
        Some(Decision::assign(v.id(), value))
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{
        domain::Domain,
        state::TrailingStateManager,
        variables::{VarId, VariableStore},
    };

    type SM = TrailingStateManager;

    #[test]
    fn test_first_fail_selects_smallest_domain_variable() {
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        let _x = store.add_int_var(Domain::from_range(1, 10)); // size 10
        let _y = store.add_int_var(Domain::from_range(1, 3)); // size 3  ← FirstFail should pick
        let _z = store.add_int_var(Domain::from_range(1, 7)); // size 7
        let mut h = FirstFail;
        let decision = h.next_decision(&store, &sm);
        assert!(decision.is_some());
        // The selected variable should be the one with size 3 (y)
        // (VarId for y is the second one added, so VarId(1) if 0-indexed)
        let d = decision.unwrap();
        assert_eq!(d.var_id, VarId(1));
    }

    #[test]
    fn test_first_fail_returns_none_when_all_fixed() {
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        store.add_int_var(Domain::from_values(&[1]));
        store.add_int_var(Domain::from_values(&[2]));
        let mut h = FirstFail;
        let decision = h.next_decision(&store, &sm);
        assert!(decision.is_none());
    }

    #[test]
    fn test_first_fail_decision_assigns_min_value() {
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        let _x = store.add_int_var(Domain::from_values(&[3, 7, 9]));
        let mut h = FirstFail;
        let decision = h.next_decision(&store, &sm).unwrap();
        assert_eq!(decision.kind, DecisionKind::Assign);
        assert_eq!(decision.value, 3); // min value in domain
    }

    #[test]
    fn test_random_var_covers_variables_across_multiple_calls() {
        // With enough calls and different seeds, all variables should be selected at least once.
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        for _ in 0..5 {
            store.add_int_var(Domain::from_range(1, 5));
        }
        let mut selected = std::collections::HashSet::new();
        for seed in 0..100u64 {
            let mut h = RandomVar::new(seed);
            if let Some(d) = h.next_decision(&store, &sm) {
                selected.insert(d.var_id);
            }
        }
        assert_eq!(
            selected.len(),
            5,
            "RandomVar should cover all 5 variables across 100 seeds"
        );
    }

    #[test]
    fn test_dom_wdeg_weight_increases_on_failure() {
        use yanju_core::variables::PropId;
        let mut h = DomWDeg::new();
        h.record_failure(PropId(0));
        h.record_failure(PropId(0));
        // Weight for PropId(0) must be > 1.0 after two failures
        // (exact value is implementation-defined, but it must have increased)
        let weight = h.weight(PropId(0));
        assert!(
            weight > 1.0,
            "weight should increase after two failures, got {weight}"
        );
    }

    #[test]
    fn test_dom_wdeg_unregistered_and_registered_weights() {
        use yanju_core::variables::PropId;
        let (x, y) = (VarId(0), VarId(1));
        let mut h = DomWDeg::from_scopes([(PropId(5), &[x, y][..])]);
        assert_eq!(h.weight(PropId(5)), 1.0);
        assert_eq!(h.weight(PropId(9)), 1.0); // never seen
        h.record_failure(PropId(9)); // failing before (or without) registration
        h.record_failure(PropId(5));
        assert_eq!(h.weight(PropId(9)), 2.0);
        assert_eq!(h.weight(PropId(5)), 2.0);
        h.register(PropId(9), &[y]);
        h.sync_var_props(3);
        assert_eq!(h.wdeg(x), 2.0);
        assert_eq!(h.wdeg(y), 4.0);
        assert_eq!(h.wdeg(VarId(2)), 1.0); // no constraint
    }

    #[test]
    fn test_dom_wdeg_picks_variable_of_heaviest_constraint() {
        use yanju_core::variables::PropId;
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        let x = store.add_int_var(Domain::from_range(1, 8));
        let y = store.add_int_var(Domain::from_range(1, 8));
        let mut h = DomWDeg::from_scopes([(PropId(0), &[x][..]), (PropId(1), &[y][..])]);
        // Equal scores: lowest id.
        assert_eq!(h.next_decision(&store, &sm).map(|d| d.var_id), Some(x));
        // A failure of y's constraint after the first decision is seen.
        BranchingHeuristic::<SM>::on_failure(&mut h, Some(PropId(1)), None);
        assert_eq!(h.next_decision(&store, &sm).map(|d| d.var_id), Some(y));
        // A variable added later is scored with weighted degree 1.
        let z = store.add_int_var(Domain::from_range(1, 2));
        assert_eq!(h.next_decision(&store, &sm).map(|d| d.var_id), Some(z));
    }

    #[test]
    fn test_dom_deg_divides_by_degree_and_defaults_to_one() {
        let mut store = VariableStore::<SM>::new();
        let sm = SM::new();
        let x = store.add_int_var(Domain::from_range(1, 6)); // 6 / 3 = 2
        let y = store.add_int_var(Domain::from_range(1, 3)); // 3 / 1 (unknown)
        let mut h = DomDeg::new(HashMap::from([(x, 3)]));
        assert_eq!(h.next_decision(&store, &sm).map(|d| d.var_id), Some(x));
        let mut h = DomDeg::new(HashMap::from([(x, 0)])); // zero counts as 1
        assert_eq!(h.next_decision(&store, &sm).map(|d| d.var_id), Some(y));
    }

    /// A heuristic that returns `None` although variables are unfixed.
    struct BrokenHeuristic;
    impl<S: StateManager> BranchingHeuristic<S> for BrokenHeuristic {
        fn next_decision(&mut self, _vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
            None
        }
    }

    #[test]
    fn test_solver_rejects_none_with_unfixed_vars() {
        // The solver's `debug_assert!` panics in debug builds; release
        // builds stop the search with `Unknown`.
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use yanju_core::solver::{SolveStatus, Solver};
        let mut solver = Solver::<SM>::new();
        solver.add_int_var(Domain::from_range(1, 3));
        solver.set_branching(BrokenHeuristic);
        let run = catch_unwind(AssertUnwindSafe(|| solver.solve()));
        if cfg!(debug_assertions) {
            assert!(run.is_err(), "debug build must panic");
        } else {
            let res = run.expect("release build must not panic");
            assert_eq!(res.status, SolveStatus::Unknown);
            assert!(res.stats.interrupted);
        }
        assert_eq!(solver.state_manager().level(), 0);
    }
}

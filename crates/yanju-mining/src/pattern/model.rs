// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Posting helpers for pattern-variable models.

use super::{
    ClassSupport, ClassSupports, ClosedItemset, ClosedOptions, ConceptError, Coverage, Dfa,
    Disjoint, ItemMembership, ItemsetPatternVar, ItemsetSize, ItemsetWeight, JointMinSupport,
    LexLess, MaxOverlap, MinAverage, MinConfidence, MinSpanBound, MinSupport, NonEmpty,
    PatternSupport, PatternVar, PrefixAutomaton, SeqClassSupports, SequenceLength,
    SequencePatternVar, SequencePositions, SymbolCount, UnitAppend,
};
use crate::data::{EventSequence, SequenceDb, TransactionDb};
use crate::spm::TimeOptions;
use crate::MiningError;
use yanju_core::variables::VariableStore;
use yanju_core::{Domain, Solver, StateManager, VarId};
use yanju_propagators::bitset::BitSet;

/// Create an [`ItemsetPatternVar`] over `db`; returns its id. Call at
/// depth 0.
pub fn add_itemset_var<S: StateManager>(solver: &mut Solver<S>, db: &TransactionDb) -> VarId {
    let var = ItemsetPatternVar::new(db, solver.state_manager_mut());
    solver.store_mut().add_struct_var(Box::new(var))
}

/// Two [`ItemsetPatternVar`]s `(X, Y)` over `db` sharing one set of
/// columns (the tidset store of an association rule `X → Y`). Call at
/// depth 0.
pub fn add_rule_vars<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
) -> (VarId, VarId) {
    let cols = ItemsetPatternVar::<S>::columns_of(db);
    let x = ItemsetPatternVar::with_columns(cols.clone(), db.n_trans(), solver.state_manager_mut());
    let y = ItemsetPatternVar::with_columns(cols, db.n_trans(), solver.state_manager_mut());
    let x = solver.store_mut().add_struct_var(Box::new(x));
    let y = solver.store_mut().add_struct_var(Box::new(y));
    (x, y)
}

/// The association rule `X → Y` (the CP model of M.-B. Belaid,
/// C. Bessiere, N. Lazaar, "Constraint programming for association rules",
/// SDM 2019, <https://doi.org/10.1137/1.9781611975673.15>): `X`, `Y`
/// non-empty and disjoint, support of `X ∪ Y` at least `minsup`,
/// confidence at least `num / den` (`num == 0`: no confidence constraint;
/// `num > den` leaves only rules whose `X` covers no transaction).
/// Posts [`NonEmpty`]
/// twice, [`Disjoint`], [`JointMinSupport`] and [`MinConfidence`]. Call at
/// depth 0. Errors when `num > 0` and `den == 0`.
pub fn post_association_rule<S: StateManager>(
    solver: &mut Solver<S>,
    x: VarId,
    y: VarId,
    minsup: usize,
    num: u64,
    den: u64,
) -> Result<(), MiningError> {
    if num > 0 && den == 0 {
        return Err(MiningError::InvalidParameter(format!(
            "association rule: confidence {num}/0"
        )));
    }
    let n_trans = itemset_var(solver, x, "post_association_rule").n_trans();
    let _ = itemset_var(solver, y, "post_association_rule");
    for v in [x, y] {
        let id = solver.next_prop_id();
        solver.add_constraint(NonEmpty::new(id, v));
    }
    let id = solver.next_prop_id();
    let c = Disjoint::new(id, x, y, solver.state_manager_mut());
    solver.add_constraint(c);
    let id = solver.next_prop_id();
    let c = JointMinSupport::new(id, x, y, minsup, n_trans, solver.state_manager_mut());
    solver.add_constraint(c);
    if num > 0 {
        let id = solver.next_prop_id();
        let c = MinConfidence::new(id, x, y, num, den, n_trans, solver.state_manager_mut());
        solver.add_constraint(c);
    }
    Ok(())
}

/// Post [`MinAverage`] (`avg_{i ∈ P} w_i >= v` when `P` is non-empty;
/// the empty itemset satisfies it, as the empty pattern satisfies every
/// (convertible) anti-monotone constraint: exclude it with a size or
/// support constraint) on the itemset variable `var`. Call at depth 0.
pub fn post_min_average<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    weights: &[i64],
    v: i64,
) {
    let _ = itemset_var(solver, var, "post_min_average");
    let id = solver.next_prop_id();
    let c = MinAverage::new(id, var, weights, v, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// `k` itemset variables over the same columns forming a pattern set:
/// each non-empty with support `>= minsup`, `|∪ cover| >= coverage`, every
/// pair overlapping on at most `max_overlap` transactions, and
/// `P_1 <lex P_2 <lex ..` (each set of distinct patterns once). Returns the
/// variables. Call at depth 0.
pub fn post_pattern_set<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    k: usize,
    minsup: usize,
    coverage: usize,
    max_overlap: Option<usize>,
) -> Vec<VarId> {
    pattern_set(solver, db, k, minsup, coverage, max_overlap, true)
}

fn pattern_set<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    k: usize,
    minsup: usize,
    coverage: usize,
    max_overlap: Option<usize>,
    strict: bool,
) -> Vec<VarId> {
    let cols = ItemsetPatternVar::<S>::columns_of(db);
    let n = db.n_trans();
    let vars: Vec<VarId> = (0..k)
        .map(|_| {
            let v = ItemsetPatternVar::with_columns(cols.clone(), n, solver.state_manager_mut());
            solver.store_mut().add_struct_var(Box::new(v))
        })
        .collect();
    for &v in &vars {
        post_min_support::<S, ItemsetPatternVar<S>>(solver, v, minsup);
        let id = solver.next_prop_id();
        solver.add_constraint(NonEmpty::new(id, v));
    }
    for w in vars.windows(2) {
        let id = solver.next_prop_id();
        solver.add_constraint(LexLess::new(id, w[0], w[1], strict));
    }
    if coverage > 0 {
        let id = solver.next_prop_id();
        solver.add_constraint(Coverage::new(id, vars.clone(), coverage, n));
    }
    if let Some(m) = max_overlap {
        for i in 0..k {
            for j in i + 1..k {
                let id = solver.next_prop_id();
                solver.add_constraint(MaxOverlap::new(id, vars[i], vars[j], m, n));
            }
        }
    }
    vars
}

/// Concept learning with `k` itemset variables over the same columns
/// (each non-empty with support `>= minsup`, `P_1 <=lex P_2 <=lex ..`: a
/// repeated pattern stands for a smaller set, so at most `k` patterns):
/// returns the variables and the error variable `err` (to minimise), linked
/// by [`ConceptError`]. `db` must be labelled (1: positive). Call at depth
/// 0.
pub fn post_concept_learning<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    k: usize,
    minsup: usize,
) -> Result<(Vec<VarId>, VarId), MiningError> {
    let pos = class_mask(db, 1)?;
    let vars = pattern_set(solver, db, k, minsup, 0, None, false);
    let err = solver.add_int_var(Domain::from_range(0, db.n_trans() as i64));
    let id = solver.next_prop_id();
    solver.add_constraint(ConceptError::new(id, vars.clone(), err, pos));
    Ok((vars, err))
}

/// Post [`MinSupport`] (`support >= theta`) on the pattern variable `var`
/// of type `P`. Call at depth 0.
pub fn post_min_support<S: StateManager, P: PatternVar<S>>(
    solver: &mut Solver<S>,
    var: VarId,
    theta: usize,
) {
    debug_assert!(
        solver.store().struct_var::<P>(var).is_some(),
        "post_min_support: {var:?} is not a variable of this type"
    );
    let id = solver.next_prop_id();
    let c = MinSupport::<S, P>::new(id, var, theta, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// Post [`ClosedItemset`] on the itemset variable `var`. Call at depth 0.
pub fn post_closed_itemset<S: StateManager>(solver: &mut Solver<S>, var: VarId) {
    let _ = itemset_var(solver, var, "post_closed_itemset");
    let id = solver.next_prop_id();
    let c = ClosedItemset::new(id, var, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// [`post_closed_itemset`] with the private-cover / DC variants
/// ([`ClosedOptions`]).
pub fn post_closed_itemset_with<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    opts: ClosedOptions,
) {
    let n_trans = itemset_var(solver, var, "post_closed_itemset_with").n_trans();
    let id = solver.next_prop_id();
    let c = ClosedItemset::with_options(id, var, n_trans, opts, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// The support of the pattern variable `var` (of type `P`) as a new integer
/// variable in `0..=support()`, linked by [`PatternSupport`] (the support
/// view). Call at depth 0.
pub fn add_support_var<S: StateManager, P: PatternVar<S>>(
    solver: &mut Solver<S>,
    var: VarId,
) -> VarId {
    let hi = solver
        .store()
        .struct_var::<P>(var)
        .expect("add_support_var: the variable has another type")
        .support();
    let sup = solver.add_int_var(Domain::from_range(0, hi as i64));
    let id = solver.next_prop_id();
    let c = PatternSupport::<S, P>::new(id, var, sup, solver.state_manager_mut());
    solver.add_constraint(c);
    sup
}

/// The number of items of the itemset variable `var` as a new integer
/// variable, linked by [`ItemsetSize`] (the size view). Call at depth 0.
pub fn add_size_var<S: StateManager>(solver: &mut Solver<S>, var: VarId) -> VarId {
    let (m, mo) = {
        let v = itemset_var(solver, var, "add_size_var");
        (v.required().len(), v.required().len() + v.possible().len())
    };
    let size = solver.add_int_var(Domain::from_range(m as i64, mo as i64));
    let id = solver.next_prop_id();
    solver.add_constraint(ItemsetSize::new(id, var, size));
    size
}

/// The support of the itemset variable `var` in the class `mask` (a set of
/// its transaction ids, see [`class_mask`]) as a new integer variable in
/// `0..=|mask|`, linked by [`ClassSupport`]. Errors if `mask` is not over
/// the variable's transactions. Call at depth 0.
pub fn add_class_support_var<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    mask: BitSet,
) -> Result<VarId, MiningError> {
    let columns = {
        let v = itemset_var(solver, var, "add_class_support_var");
        if mask.universe() != v.n_trans() {
            return Err(MiningError::InvalidParameter(format!(
                "class mask over {} transactions for a variable over {}",
                mask.universe(),
                v.n_trans()
            )));
        }
        v.columns().clone()
    };
    let sup = solver.add_int_var(Domain::from_range(0, mask.count() as i64));
    let id = solver.next_prop_id();
    let c = ClassSupport::new(id, var, sup, &columns, mask, solver.state_manager_mut());
    solver.add_constraint(c);
    Ok(sup)
}

/// The supports of the itemset variable `var` in several classes (sets of
/// its transaction ids, see [`class_mask`]) as new integer variables in
/// `0..=|mask|`, linked by one [`ClassSupports`] (one scan of the cover for
/// all the classes; filters as one [`add_class_support_var`] per class).
/// Errors if a mask is not over the variable's transactions or `masks` is
/// empty. Call at depth 0.
pub fn add_class_support_vars<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    masks: Vec<BitSet>,
) -> Result<Vec<VarId>, MiningError> {
    let columns = {
        let v = itemset_var(solver, var, "add_class_support_vars");
        if masks.is_empty() {
            return Err(MiningError::InvalidParameter(
                "add_class_support_vars: no class".into(),
            ));
        }
        if let Some(m) = masks.iter().find(|m| m.universe() != v.n_trans()) {
            return Err(MiningError::InvalidParameter(format!(
                "class mask over {} transactions for a variable over {}",
                m.universe(),
                v.n_trans()
            )));
        }
        v.columns().clone()
    };
    let sups: Vec<VarId> = masks
        .iter()
        .map(|m| solver.add_int_var(Domain::from_range(0, m.count() as i64)))
        .collect();
    let id = solver.next_prop_id();
    let c = ClassSupports::new(id, var, &sups, columns, masks, solver.state_manager_mut());
    solver.add_constraint(c);
    Ok(sups)
}

/// The transactions of `db` labelled `label`, as a mask for
/// [`add_class_support_var`]. Errors if `db` has no labels.
pub fn class_mask(db: &TransactionDb, label: i32) -> Result<BitSet, MiningError> {
    let labels = db.labels().ok_or_else(|| {
        MiningError::InvalidParameter("class_mask: the database has no labels".into())
    })?;
    Ok(BitSet::from_positions(
        db.n_trans(),
        labels
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l == label)
            .map(|(t, _)| t),
    ))
}

fn itemset_var<'a, S: StateManager>(
    solver: &'a Solver<S>,
    var: VarId,
    who: &str,
) -> &'a ItemsetPatternVar<S> {
    solver
        .store()
        .struct_var::<ItemsetPatternVar<S>>(var)
        .unwrap_or_else(|| panic!("{who}: {var:?} is not an ItemsetPatternVar"))
}

/// The required items of the itemset variable `var`, sorted (the itemset
/// once the variable is fixed). Panics if `var` is not an
/// [`ItemsetPatternVar`].
pub fn itemset_of<S: StateManager>(store: &VariableStore<S>, var: VarId) -> Vec<u32> {
    let v = store
        .struct_var::<ItemsetPatternVar<S>>(var)
        .expect("itemset_of: not an ItemsetPatternVar");
    let mut items = v.required().to_vec();
    items.sort_unstable();
    items
}

/// Create a [`SequencePatternVar`] (empty prefix) over `db`; returns its
/// id. Call at depth 0.
pub fn add_sequence_var<S: StateManager>(solver: &mut Solver<S>, db: &SequenceDb) -> VarId {
    let var = SequencePatternVar::new(db, solver.state_manager_mut());
    solver.store_mut().add_struct_var(Box::new(var))
}

/// Create a time-constrained [`SequencePatternVar`] over `db`
/// ([`SequencePatternVar::timed`]); returns its id. Errors if a sequence
/// has decreasing timestamps. Call at depth 0.
pub fn add_timed_sequence_var<S: StateManager>(
    solver: &mut Solver<S>,
    db: &SequenceDb,
    opts: TimeOptions,
) -> Result<VarId, MiningError> {
    let var = SequencePatternVar::timed(db, opts, solver.state_manager_mut())?;
    Ok(solver.store_mut().add_struct_var(Box::new(var)))
}

/// Create an episode [`SequencePatternVar`] over the long event sequence
/// `seq` ([`SequencePatternVar::episode`]); returns its id. Call at depth 0.
pub fn add_episode_var<S: StateManager>(solver: &mut Solver<S>, seq: &EventSequence) -> VarId {
    let var = SequencePatternVar::episode(seq, solver.state_manager_mut());
    solver.store_mut().add_struct_var(Box::new(var))
}

/// Create a time-constrained episode [`SequencePatternVar`] over `seq`
/// ([`SequencePatternVar::timed_episode`]); returns its id. Call at depth 0.
pub fn add_timed_episode_var<S: StateManager>(
    solver: &mut Solver<S>,
    seq: &EventSequence,
    opts: TimeOptions,
) -> VarId {
    let var = SequencePatternVar::timed_episode(seq, opts, solver.state_manager_mut());
    solver.store_mut().add_struct_var(Box::new(var))
}

/// Post [`SequenceLength`] (`min_len <= |P| <= max_len`) on the sequence
/// variable `var`. Call at depth 0.
pub fn post_sequence_length<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    min_len: usize,
    max_len: usize,
) {
    let _ = sequence_var(solver, var, "post_sequence_length");
    let id = solver.next_prop_id();
    solver.add_constraint(SequenceLength::new(id, var, min_len, max_len));
}

/// Post [`PrefixAutomaton`] (the pattern is accepted by `dfa`) on the
/// sequence variable `var`. Call at depth 0.
pub fn post_prefix_automaton<S: StateManager>(solver: &mut Solver<S>, var: VarId, dfa: Dfa) {
    let _ = sequence_var(solver, var, "post_prefix_automaton");
    let id = solver.next_prop_id();
    let c = PrefixAutomaton::new(id, var, dfa, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// Post [`SymbolCount`] (`lo <= occurrences of symbol <= hi`) on the
/// sequence variable `var`. Call at depth 0.
pub fn post_symbol_count<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    symbol: u32,
    lo: usize,
    hi: usize,
) {
    let _ = sequence_var(solver, var, "post_symbol_count");
    let id = solver.next_prop_id();
    let c = SymbolCount::new(id, var, symbol, lo, hi, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// Post [`UnitAppend`] (append the only next symbol of a prefix that may
/// not end) on the sequence variable `var`. Call at depth 0.
pub fn post_unit_append<S: StateManager>(solver: &mut Solver<S>, var: VarId) {
    let _ = sequence_var(solver, var, "post_unit_append");
    let id = solver.next_prop_id();
    solver.add_constraint(UnitAppend::new(id, var));
}

/// Post [`MinSpanBound`] (refute the extensions whose span-feasible
/// support is below `theta`) on the timed sequence variable `var`, turning
/// its span counting on. Errors if `var` is not a timed variable over a
/// database of sequences. Call at depth 0, before any append.
pub fn post_min_span_bound<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    theta: usize,
) -> Result<(), MiningError> {
    let ok = solver
        .store_mut()
        .struct_var_mut::<SequencePatternVar<S>>(var)
        .map(|v| v.enable_span_counts())
        .unwrap_or(false);
    if !ok {
        return Err(MiningError::InvalidParameter(
            "post_min_span_bound: not a timed sequence variable".into(),
        ));
    }
    let id = solver.next_prop_id();
    let c = MinSpanBound::new(id, var, theta, solver.state_manager_mut());
    solver.add_constraint(c);
    Ok(())
}

/// The class supports `(p, n)` of the sequence variable `var` over a
/// labelled database (`labels[sid] == 1`: class 1), as two new integer
/// variables linked by [`SeqClassSupports`]. Errors if `var` is not a plain
/// sequence variable or `labels` has the wrong length. Call at depth 0,
/// before any append.
pub fn add_seq_class_support_vars<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    labels: &[u8],
) -> Result<(VarId, VarId), MiningError> {
    let ok = solver
        .store_mut()
        .struct_var_mut::<SequencePatternVar<S>>(var)
        .map(|v| v.enable_class_counts(labels))
        .unwrap_or(false);
    if !ok {
        return Err(MiningError::InvalidParameter(
            "add_seq_class_support_vars: not a plain sequence variable, or labels of another length"
                .into(),
        ));
    }
    let np = labels.iter().filter(|&&l| l == 1).count() as i64;
    let nn = labels.len() as i64 - np;
    let p = solver.add_int_var(Domain::from_range(0, np));
    let n = solver.add_int_var(Domain::from_range(0, nn));
    let id = solver.next_prop_id();
    solver.add_constraint(SeqClassSupports::new(id, var, p, n));
    Ok((p, n))
}

/// The prefix of the sequence variable `var` (the pattern once it is
/// fixed). Panics if `var` is not a [`SequencePatternVar`].
pub fn sequence_of<S: StateManager>(store: &VariableStore<S>, var: VarId) -> Vec<u32> {
    store
        .struct_var::<SequencePatternVar<S>>(var)
        .expect("sequence_of: not a SequencePatternVar")
        .prefix()
        .to_vec()
}

fn sequence_var<'a, S: StateManager>(
    solver: &'a Solver<S>,
    var: VarId,
    who: &str,
) -> &'a SequencePatternVar<S> {
    solver
        .store()
        .struct_var::<SequencePatternVar<S>>(var)
        .unwrap_or_else(|| panic!("{who}: {var:?} is not a SequencePatternVar"))
}

/// `Σ_{i ∈ X} weights[i]` of the itemset variable `var` as a new integer
/// variable in `0..=Σ weights`, linked by [`ItemsetWeight`] (cost of the
/// itemset; with 0/1 weights, the number of its items in a category).
/// Call at depth 0.
pub fn add_weight_var<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    weights: Vec<u64>,
) -> VarId {
    let _ = itemset_var(solver, var, "add_weight_var");
    let hi: u64 = weights.iter().sum();
    let total = solver.add_int_var(Domain::from_range(0, hi as i64));
    let id = solver.next_prop_id();
    solver.add_constraint(ItemsetWeight::new(id, var, total, weights.into()));
    total
}

/// Membership views of `items` (`b_k = 1 ⇔ items[k] ∈ X`) as new 0/1
/// variables, linked by one [`ItemMembership`]. Call at depth 0.
pub fn add_membership_vars<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    items: &[u32],
) -> Vec<VarId> {
    let _ = itemset_var(solver, var, "add_membership_vars");
    let views: Vec<VarId> = items.iter().map(|_| solver.add_bool_var()).collect();
    let id = solver.next_prop_id();
    solver.add_constraint(ItemMembership::new(id, var, items.to_vec(), views.clone()));
    views
}

/// The bounded symbol view `P[0..len)` of the sequence variable `var`
/// (report §5.10 `symbolView`): new integer variables over
/// `{0} ∪ symbols` (0 = epsilon past the end of the pattern), linked by
/// [`SequencePositions`]; the pattern then has at most `len` symbols.
/// Call at depth 0.
pub fn add_symbol_view<S: StateManager>(
    solver: &mut Solver<S>,
    var: VarId,
    len: usize,
) -> Vec<VarId> {
    let n = sequence_var(solver, var, "add_symbol_view").n_symbols();
    let ps: Vec<VarId> = (0..len)
        .map(|_| solver.add_int_var(Domain::from_range(0, n as i64)))
        .collect();
    let id = solver.next_prop_id();
    solver.add_constraint(SequencePositions::new(id, var, ps.clone()));
    ps
}

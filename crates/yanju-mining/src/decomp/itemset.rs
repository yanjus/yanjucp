// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Decomposed (STD) itemset models: the CP4IM formulation of T. Guns,
//! S. Nijssen, L. De Raedt, "Itemset mining: a constraint programming
//! perspective", Artificial Intelligence 175(12–13), 2011,
//! <https://doi.org/10.1016/j.artint.2011.05.002>, with generic reified sums
//! only.
//!
//! Variables: one 0/1 variable `I_i` per item (`I_0`, epsilon, fixed to 0,
//! as in the native-variable models) and one 0/1 variable `T_t` per
//! transaction.
//!
//! * coverage: `T_t ⇔ Σ_{i ∉ t} I_i = 0` for every transaction `t`;
//! * frequency: `I_i ⇒ Σ_{t ∋ i} T_t ≥ θ` for every item `i`, and
//!   `Σ_t T_t ≥ θ` (so that the empty itemset is frequent only when the
//!   database is, as with the native globals);
//! * closedness: `I_i ⇔ Σ_{t ∌ i} T_t = 0` for every item `i`;
//! * support / class supports: `sup = Σ_t T_t` (linear equality).
//!
//! The model is quadratic in the database size (the coverage constraints
//! hold `Σ_t (|I| − |t|)` entries); [`std_itemset_entries`] gives the count
//! so that callers can refuse instances that cannot fit in memory.

use crate::data::TransactionDb;
use crate::fim::add_item_vars;
use crate::MiningError;
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{Domain, Solver, VarId};
use yanju_propagators::{BoolSumReif, Reif, WeightedSum};

/// Number of variable occurrences in the constraints of a CP4IM model of
/// `db` (coverage + frequency, plus closedness when `closed`): a proxy for
/// its memory (about 8 bytes each, twice: scope and scheduler index).
pub fn std_itemset_entries(db: &TransactionDb, closed: bool) -> u64 {
    let n_items = db.n_items().saturating_sub(1) as u64; // without epsilon
    let n = db.n_trans() as u64;
    let cover: u64 = db
        .transactions()
        .iter()
        .map(|t| n_items - t.iter().filter(|&&i| i > 0).count() as u64)
        .sum();
    let freq: u64 = db.item_supports().iter().skip(1).map(|&s| s as u64).sum();
    let clos = if closed { n * n_items - freq } else { 0 };
    cover + freq + clos
}

/// Options of a CP4IM itemset model.
#[derive(Clone, Debug, Default)]
pub struct StdItemsetOptions {
    /// Minimum support θ (reified per item). 0 disables the constraint.
    pub minsup: usize,
    /// Post the closedness constraints.
    pub closed: bool,
    /// Create `sup = Σ_t T_t` with this domain.
    pub support: Option<(usize, usize)>,
    /// Create one class-support variable per class mask: `p_c = Σ_{t ∈ c}
    /// T_t` (`mask[t]` true for the transactions of the class).
    pub class_masks: Vec<Vec<bool>>,
}

/// A posted CP4IM model.
#[derive(Clone, Debug)]
pub struct StdItemsetModel {
    pub items: Vec<VarId>,
    pub trans: Vec<VarId>,
    pub support: Option<VarId>,
    pub class_supports: Vec<VarId>,
}

impl StdItemsetModel {
    /// The selected items of a solution (ascending ids).
    pub fn itemset<S: StateManager>(&self, store: &VariableStore<S>) -> Vec<u32> {
        crate::fim::itemset(store, &self.items)
    }
}

/// Post a CP4IM model of `db`. Must be called at depth 0.
pub fn post_std_itemset<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    opts: &StdItemsetOptions,
) -> Result<StdItemsetModel, MiningError> {
    let n_items = db.n_items();
    let n = db.n_trans();
    for m in &opts.class_masks {
        if m.len() != n {
            return Err(MiningError::InvalidParameter(format!(
                "class mask of length {} for {n} transactions",
                m.len()
            )));
        }
    }
    let items = add_item_vars(solver, db);
    let trans: Vec<VarId> = (0..n).map(|_| solver.add_bool_var()).collect();

    // coverage: T_t ⇔ ¬(Σ_{i ∉ t} I_i ≥ 1)
    let mut in_t = vec![false; n_items];
    for (t, row) in db.transactions().iter().enumerate() {
        for &i in row.iter() {
            in_t[i as usize] = true;
        }
        let absent: Vec<VarId> = (1..n_items)
            .filter(|&i| !in_t[i])
            .map(|i| items[i])
            .collect();
        for &i in row.iter() {
            in_t[i as usize] = false;
        }
        let id = solver.next_prop_id();
        solver.add_constraint(
            BoolSumReif::new(id, trans[t], true, absent, 1, Reif::Equiv).checked(solver.store()),
        );
    }

    let vertical = db.vertical(); // vertical[i] = tids containing i
    if opts.minsup > 0 {
        // frequency of the empty itemset too (as the native globals): Σ_t T_t ≥ θ
        let one = solver.add_int_var(Domain::from_range(1, 1));
        let id = solver.next_prop_id();
        solver.add_constraint(
            BoolSumReif::new(
                id,
                one,
                false,
                trans.clone(),
                opts.minsup as i64,
                Reif::Implies,
            )
            .checked(solver.store()),
        );
        // frequency: I_i ⇒ Σ_{t ∋ i} T_t ≥ θ
        for i in 1..n_items {
            let xs: Vec<VarId> = vertical[i].iter().map(|&t| trans[t as usize]).collect();
            let id = solver.next_prop_id();
            solver.add_constraint(
                BoolSumReif::new(id, items[i], false, xs, opts.minsup as i64, Reif::Implies)
                    .checked(solver.store()),
            );
        }
    }
    if opts.closed {
        // closedness: I_i ⇔ ¬(Σ_{t ∌ i} T_t ≥ 1)
        let mut has = vec![false; n];
        for i in 1..n_items {
            for &t in &vertical[i] {
                has[t as usize] = true;
            }
            let xs: Vec<VarId> = (0..n).filter(|&t| !has[t]).map(|t| trans[t]).collect();
            for &t in &vertical[i] {
                has[t as usize] = false;
            }
            let id = solver.next_prop_id();
            solver.add_constraint(
                BoolSumReif::new(id, items[i], true, xs, 1, Reif::Equiv).checked(solver.store()),
            );
        }
    }

    let sum_var = |solver: &mut Solver<S>, members: Vec<VarId>, lo: usize, hi: usize| {
        let v = solver.add_int_var(Domain::from_range(lo as i64, hi as i64));
        let mut vars = members;
        let mut w = vec![1i64; vars.len()];
        vars.push(v);
        w.push(-1);
        let id = solver.next_prop_id();
        solver.add_constraint(WeightedSum::new(id, vars, w, 0));
        v
    };
    let support = opts
        .support
        .map(|(lo, hi)| sum_var(solver, trans.clone(), lo, hi.min(n)));
    let class_supports = opts
        .class_masks
        .iter()
        .map(|m| {
            let members: Vec<VarId> = (0..n).filter(|&t| m[t]).map(|t| trans[t]).collect();
            let hi = members.len();
            sum_var(solver, members, 0, hi)
        })
        .collect();
    Ok(StdItemsetModel {
        items,
        trans,
        support,
        class_supports,
    })
}

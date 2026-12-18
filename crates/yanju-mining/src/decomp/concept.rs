// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Decomposed (STD) concept learning with a k-pattern set: the one-step
//! k-pattern set model of T. Guns, S. Nijssen, L. De Raedt, "k-Pattern set
//! mining under constraints", IEEE TKDE 2013, with generic constraints only
//! (the declarative baseline of the pattern-variable model).
//!
//! * `k` copies of the CP4IM itemset model ([`post_std_itemset`]): item
//!   variables `I^j_i`, transaction variables `T^j_t`, coverage and
//!   frequency `>= minsup`;
//! * each pattern non-empty: `Σ_i I^j_i >= 1`;
//! * symmetry breaking: `I^1 <=lex I^2 <=lex ..` ([`LexLessBool`]; a
//!   repeated pattern stands for a smaller set: at most `k` patterns);
//! * the concept covers `t`: `Z_t ⇔ Σ_j T^j_t >= 1`;
//! * error: `err = Σ_{t ∈ Pos} (1 − Z_t) + Σ_{t ∈ Neg} Z_t` (linear).

use super::itemset::{post_std_itemset, StdItemsetModel, StdItemsetOptions};
use crate::data::TransactionDb;
use crate::MiningError;
use yanju_core::state::StateManager;
use yanju_core::{Domain, Solver, VarId};
use yanju_propagators::{BoolSumReif, LexLessBool, Reif, WeightedSum};

/// A posted STD concept-learning model.
#[derive(Clone, Debug)]
pub struct StdConceptModel {
    pub patterns: Vec<StdItemsetModel>,
    /// `Z_t`: transaction `t` is predicted positive.
    pub covered: Vec<VarId>,
    pub err: VarId,
}

/// Post the model on a labelled `db` (label 1: positive). Call at depth 0.
pub fn post_std_concept_learning<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    k: usize,
    minsup: usize,
) -> Result<StdConceptModel, MiningError> {
    let labels = db
        .labels()
        .ok_or_else(|| MiningError::InvalidParameter("concept: unlabelled data".into()))?
        .to_vec();
    let n = db.n_trans();
    let opts = StdItemsetOptions {
        minsup,
        ..Default::default()
    };
    let one = solver.add_int_var(Domain::from_range(1, 1));
    let mut patterns = Vec::with_capacity(k);
    for _ in 0..k {
        let m = post_std_itemset(solver, db, &opts)?;
        let id = solver.next_prop_id();
        solver.add_constraint(
            BoolSumReif::new(id, one, false, m.items[1..].to_vec(), 1, Reif::Implies)
                .checked(solver.store()),
        );
        patterns.push(m);
    }
    for w in patterns.windows(2) {
        let id = solver.next_prop_id();
        solver.add_constraint(LexLessBool::new(
            id,
            w[0].items[1..].to_vec(),
            w[1].items[1..].to_vec(),
            false,
        ));
    }
    let covered: Vec<VarId> = (0..n)
        .map(|t| {
            let z = solver.add_bool_var();
            let xs = patterns.iter().map(|m| m.trans[t]).collect();
            let id = solver.next_prop_id();
            solver.add_constraint(
                BoolSumReif::new(id, z, false, xs, 1, Reif::Equiv).checked(solver.store()),
            );
            z
        })
        .collect();
    // err − Σ_Neg Z + Σ_Pos Z = |Pos|
    let n_pos = labels.iter().filter(|&&l| l == 1).count() as i64;
    let err = solver.add_int_var(Domain::from_range(0, n as i64));
    let mut vars = covered.clone();
    let mut w: Vec<i64> = labels
        .iter()
        .map(|&l| if l == 1 { 1 } else { -1 })
        .collect();
    vars.push(err);
    w.push(1);
    let id = solver.next_prop_id();
    solver.add_constraint(WeightedSum::new(id, vars, w, n_pos));
    Ok(StdConceptModel {
        patterns,
        covered,
        err,
    })
}

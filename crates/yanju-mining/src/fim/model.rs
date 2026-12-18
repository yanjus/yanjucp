// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Posting helpers and a small model builder for itemset mining.

use super::cover::check_items;
use super::{ClosedFim, ClosedFimOptions, Closure, CoverClosure, CoverSize, Fim, Zdc, ZdcFunction};
use crate::data::{ItemOrder, TransactionDb};
use crate::MiningError;
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{Domain, PropId, PropagResult, Solver, VarId};

/// Restrict the item variables to `{0, 1}` and fix epsilon (`items[0]`) to
/// 0, at the root.
fn prepare_items<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    db: &TransactionDb,
) -> Result<(), MiningError> {
    check_items(items, db)?;
    let (sm, store) = solver.parts_mut();
    let mut ok = true;
    for (i, &v) in items.iter().enumerate() {
        let x = store.get_int_var_mut(v);
        let hi = if i == 0 { 0 } else { 1 };
        ok &= x.update_min(0, sm) != PropagResult::Failure;
        ok &= x.update_max(hi, sm) != PropagResult::Failure;
    }
    if !ok {
        return Err(MiningError::InvalidParameter(
            "item variables must allow 0 (epsilon) and 0/1 (other items)".into(),
        ));
    }
    Ok(())
}

/// One 0/1 variable per item id of `db` (`len == db.n_items()`); the
/// variable of epsilon (index 0) is fixed to 0.
pub fn add_item_vars<S: StateManager>(solver: &mut Solver<S>, db: &TransactionDb) -> Vec<VarId> {
    (0..db.n_items())
        .map(|i| {
            if i == 0 {
                solver.add_int_var(Domain::from_range(0, 0))
            } else {
                solver.add_bool_var()
            }
        })
        .collect()
}

/// Post [`Fim`]: `{i : items[i] = 1}` has support `>= minsup` in `db`.
/// `items[i]` is the variable of item id `i` (`items.len() ==
/// db.n_items()`); their domains are restricted to `{0, 1}` (`{0}` for
/// epsilon). Must be called at depth 0.
pub fn post_fim<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    minsup: usize,
    db: &TransactionDb,
) -> Result<PropId, MiningError> {
    prepare_items(solver, items, db)?;
    let id = solver.next_prop_id();
    let p = Fim::new(id, items.to_vec(), minsup, db, solver.state_manager_mut())?;
    solver.add_constraint(p);
    Ok(id)
}

/// Post [`ClosedFim`] (closed itemsets with support `>= minsup`); same
/// conventions as [`post_fim`].
pub fn post_closed_fim<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    minsup: usize,
    db: &TransactionDb,
) -> Result<PropId, MiningError> {
    post_closed_fim_with(solver, items, minsup, db, ClosedFimOptions::default())
}

/// [`post_closed_fim`] with the ClosedFim+ shortcuts of `opts`.
pub fn post_closed_fim_with<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    minsup: usize,
    db: &TransactionDb,
    opts: ClosedFimOptions,
) -> Result<PropId, MiningError> {
    prepare_items(solver, items, db)?;
    let id = solver.next_prop_id();
    let p = ClosedFim::with_options(
        id,
        items.to_vec(),
        minsup,
        db,
        opts,
        solver.state_manager_mut(),
    )?;
    solver.add_constraint(p);
    Ok(id)
}

/// Post [`CoverSize`] (`sup` = support of the itemset in `db`); same
/// conventions as [`post_fim`].
pub fn post_cover_size<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    sup: VarId,
    db: &TransactionDb,
) -> Result<PropId, MiningError> {
    prepare_items(solver, items, db)?;
    let id = solver.next_prop_id();
    let p = CoverSize::new(id, items.to_vec(), sup, db, solver.state_manager_mut())?;
    solver.add_constraint(p);
    Ok(id)
}

/// Post [`CoverClosure`] (`sup` = support, itemset closed in `db`); same
/// conventions as [`post_fim`].
pub fn post_cover_closure<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    sup: VarId,
    db: &TransactionDb,
) -> Result<PropId, MiningError> {
    prepare_items(solver, items, db)?;
    let id = solver.next_prop_id();
    let p = CoverClosure::new(id, items.to_vec(), sup, db, solver.state_manager_mut())?;
    solver.add_constraint(p);
    Ok(id)
}

/// Post [`Closure`] (the itemset is closed in `db`, no frequency); same
/// conventions as [`post_fim`].
pub fn post_closure<S: StateManager>(
    solver: &mut Solver<S>,
    items: &[VarId],
    db: &TransactionDb,
) -> Result<PropId, MiningError> {
    prepare_items(solver, items, db)?;
    let id = solver.next_prop_id();
    let p = Closure::new(id, items.to_vec(), db, solver.state_manager_mut())?;
    solver.add_constraint(p);
    Ok(id)
}

/// Post [`Zdc`]: `score = floor(f(p, n, n_pos, n_neg))`.
pub fn post_zdc<S: StateManager, F: ZdcFunction + 'static>(
    solver: &mut Solver<S>,
    p: VarId,
    n: VarId,
    n_pos: usize,
    n_neg: usize,
    f: F,
    score: VarId,
) -> Result<PropId, MiningError> {
    let id = solver.next_prop_id();
    let z: Zdc<S, F> = Zdc::new(id, p, n, n_pos, n_neg, f, score)?;
    solver.add_constraint(z);
    Ok(id)
}

/// Item ids `1..n_items` by ascending support, ties by id: the branching
/// order of OscaR's itemset runners (`binaryStatic` over items sorted by
/// cover size).
pub fn support_order(db: &TransactionDb) -> Vec<u32> {
    db.item_order(ItemOrder::SupportAscending)
}

/// The variables of [`support_order`] (`items` indexed by item id).
pub fn support_order_vars(items: &[VarId], db: &TransactionDb) -> Vec<VarId> {
    support_order(db)
        .into_iter()
        .filter_map(|i| items.get(i as usize).copied())
        .collect()
}

/// The items fixed to 1 (ascending ids `>= 1`). Meant for solutions (all
/// item variables fixed).
pub fn itemset<S: StateManager>(store: &VariableStore<S>, items: &[VarId]) -> Vec<u32> {
    // Item ids fit in u32 (`items.len() == n_items <= MAX_ITEM_ID + 1`).
    (1..items.len())
        .filter(|&i| store.get_int_var(items[i]).min() == 1)
        .map(|i| i as u32)
        .collect()
}

/// Item variables (and optionally a support variable) of an itemset
/// mining model, created and constrained in one call.
///
/// ```
/// use yanju_core::{SearchControl, Solver, TrailingStateManager};
/// use yanju_mining::data::TransactionDb;
/// use yanju_mining::fim::ItemsetModel;
///
/// let db = TransactionDb::new(vec![vec![1, 2], vec![1, 3], vec![1, 2, 3]]).unwrap();
/// let mut s = Solver::<TrailingStateManager>::new();
/// let m = ItemsetModel::frequent(&mut s, &db, 2).unwrap();
/// let mut found = Vec::new();
/// s.solve_all_with(|store| {
///     found.push(m.itemset(store));
///     SearchControl::Continue
/// });
/// found.sort();
/// assert_eq!(found, vec![vec![], vec![1], vec![1, 2], vec![1, 3], vec![2], vec![3]]);
/// ```
#[derive(Clone, Debug)]
pub struct ItemsetModel {
    items: Vec<VarId>,
    support: Option<VarId>,
}

impl ItemsetModel {
    /// Frequent itemsets ([`Fim`]).
    pub fn frequent<S: StateManager>(
        solver: &mut Solver<S>,
        db: &TransactionDb,
        minsup: usize,
    ) -> Result<Self, MiningError> {
        let items = add_item_vars(solver, db);
        post_fim(solver, &items, minsup, db)?;
        Ok(ItemsetModel {
            items,
            support: None,
        })
    }

    /// Closed frequent itemsets ([`ClosedFim`]).
    pub fn closed<S: StateManager>(
        solver: &mut Solver<S>,
        db: &TransactionDb,
        minsup: usize,
    ) -> Result<Self, MiningError> {
        let items = add_item_vars(solver, db);
        post_closed_fim(solver, &items, minsup, db)?;
        Ok(ItemsetModel {
            items,
            support: None,
        })
    }

    /// Itemsets with support in `min_sup..=max_sup`, the support being a
    /// variable ([`CoverSize`]).
    pub fn cover_size<S: StateManager>(
        solver: &mut Solver<S>,
        db: &TransactionDb,
        min_sup: usize,
        max_sup: usize,
    ) -> Result<Self, MiningError> {
        let (items, sup) = Self::vars_with_support(solver, db, min_sup, max_sup)?;
        post_cover_size(solver, &items, sup, db)?;
        Ok(ItemsetModel {
            items,
            support: Some(sup),
        })
    }

    /// Closed itemsets with support in `min_sup..=max_sup`
    /// ([`CoverClosure`]).
    pub fn cover_closure<S: StateManager>(
        solver: &mut Solver<S>,
        db: &TransactionDb,
        min_sup: usize,
        max_sup: usize,
    ) -> Result<Self, MiningError> {
        let (items, sup) = Self::vars_with_support(solver, db, min_sup, max_sup)?;
        post_cover_closure(solver, &items, sup, db)?;
        Ok(ItemsetModel {
            items,
            support: Some(sup),
        })
    }

    fn vars_with_support<S: StateManager>(
        solver: &mut Solver<S>,
        db: &TransactionDb,
        min_sup: usize,
        max_sup: usize,
    ) -> Result<(Vec<VarId>, VarId), MiningError> {
        let hi = max_sup.min(db.n_trans());
        if min_sup > hi {
            return Err(MiningError::InvalidParameter(format!(
                "empty support range {min_sup}..={max_sup} (n_trans = {})",
                db.n_trans()
            )));
        }
        let items = add_item_vars(solver, db);
        let sup = solver.add_int_var(Domain::from_range(min_sup as i64, hi as i64));
        Ok((items, sup))
    }

    /// The item variables, indexed by item id (`[0]` is epsilon, fixed to 0).
    pub fn items(&self) -> &[VarId] {
        &self.items
    }

    /// The support variable (`cover_size` / `cover_closure` models).
    pub fn support(&self) -> Option<VarId> {
        self.support
    }

    /// The selected items of a solution (ascending ids).
    pub fn itemset<S: StateManager>(&self, store: &VariableStore<S>) -> Vec<u32> {
        itemset(store, &self.items)
    }

    /// The support of a solution, if the model has a support variable.
    pub fn support_value<S: StateManager>(&self, store: &VariableStore<S>) -> Option<usize> {
        self.support
            .map(|s| store.get_int_var(s).min().max(0) as usize)
    }

    /// The item variables in [`support_order`].
    pub fn branching_order(&self, db: &TransactionDb) -> Vec<VarId> {
        support_order_vars(&self.items, db)
    }
}

/// The native-variable model of an association rule `X → Y` (the
/// decomposed CP model of M.-B. Belaid, C. Bessiere, N. Lazaar, "Constraint
/// programming for association rules", SDM 2019,
/// <https://doi.org/10.1137/1.9781611975673.15>, with `CoverSize` for both
/// covers; their Thm 1: domain consistency on
/// `Confident` is NP-hard, and their released code posts this
/// decomposition): 0/1 item variables `x`, `y` and `z = x + y`
/// (so `X ∩ Y = ∅`), `CoverSize(z, s_xy)` with `s_xy >= minsup`,
/// `CoverSize(x, s_x)`, `den · s_xy - num · s_x >= 0` (confidence; omitted
/// when `num == 0`), and `Σ x >= 1`, `Σ y >= 1`. Returns `(x, y)`. Call at
/// depth 0.
pub fn post_association_rule_nv<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    minsup: usize,
    num: u64,
    den: u64,
) -> Result<(Vec<VarId>, Vec<VarId>), MiningError> {
    post_association_rule_nv_xyz(solver, db, minsup, num, den).map(|(x, y, _)| (x, y))
}

/// Weights `(a, b)` and slack bound `b · n` of the confidence row
/// `b · s_xy - a · s_x >= 0`, equivalent to `den · s_xy >= num · s_x` for
/// all supports in `0..=n` (`num > 0`): `a / b` is the smallest fraction
/// with `1 <= b <= n` that is at least `num / den` (every ratio
/// `s_xy / s_x` is such a fraction, so both rows accept the same pairs),
/// or `(n + 1) / 1` when `num / den > n` (only `s_x = 0` passes). The
/// weights are then at most `n + 1` whatever the size of `num` and `den`
/// (a fixed-point confidence such as `den = 2^62` posts small weights).
/// `den == 0` reads as an infinite ratio. Errors when `b · n` overflows
/// `i64`.
fn confidence_weights(num: u64, den: u64, n: i64) -> Result<(i64, i64, i64), MiningError> {
    let n_u = n.max(1) as u128;
    let (num, den) = (u128::from(num), u128::from(den));
    // Best (a, b) so far, compared as fractions (cross products < 2^128).
    let mut best: Option<(u128, u128)> = None;
    for b in (1..=n_u).take_while(|_| den > 0) {
        let a = (num * b).div_ceil(den);
        if a > n_u * b {
            continue; // above every ratio s_xy / s_x <= n
        }
        if best.is_none_or(|(ba, bb)| a * bb < ba * b) {
            best = Some((a, b));
        }
    }
    let (a, b) = best.unwrap_or((n_u + 1, 1));
    let too_big = || MiningError::InvalidParameter(format!("association rule: {n} transactions"));
    let a = i64::try_from(a).map_err(|_| too_big())?;
    let b = i64::try_from(b).map_err(|_| too_big())?;
    let hi = b.checked_mul(n).ok_or_else(too_big)?;
    Ok((a, b, hi))
}

/// The `(x, y, z)` item variables of [`post_association_rule_nv_xyz`].
pub type RuleXyzVars = (Vec<VarId>, Vec<VarId>, Vec<VarId>);

/// [`post_association_rule_nv`], also returning `z = x ∪ y` (to branch on
/// `x ++ y ++ z` as Belaid et al.'s CP4AR does).
pub fn post_association_rule_nv_xyz<S: StateManager>(
    solver: &mut Solver<S>,
    db: &TransactionDb,
    minsup: usize,
    num: u64,
    den: u64,
) -> Result<RuleXyzVars, MiningError> {
    use yanju_propagators::WeightedSum;
    let n = i64::try_from(db.n_trans())
        .map_err(|_| MiningError::InvalidParameter(format!("{} transactions", db.n_trans())))?;
    let minsup_i = i64::try_from(minsup)
        .map_err(|_| MiningError::InvalidParameter(format!("minsup {minsup}")))?;
    let conf = if num > 0 {
        Some(confidence_weights(num, den, n)?)
    } else {
        None
    };
    let x = add_item_vars(solver, db);
    let y = add_item_vars(solver, db);
    let z = add_item_vars(solver, db);
    for i in 1..db.n_items() {
        let id = solver.next_prop_id();
        solver.add_constraint(WeightedSum::new(
            id,
            vec![x[i], y[i], z[i]],
            vec![1, 1, -1],
            0,
        ));
    }
    let s_xy = solver.add_int_var(Domain::from_range(minsup_i, n.max(minsup_i)));
    post_cover_size(solver, &z, s_xy, db)?;
    if let Some((a, b, hi)) = conf {
        let s_x = solver.add_int_var(Domain::from_range(0, n));
        post_cover_size(solver, &x, s_x, db)?;
        let slack = solver.add_int_var(Domain::from_range(0, hi));
        let id = solver.next_prop_id();
        solver.add_constraint(WeightedSum::new(
            id,
            vec![s_xy, s_x, slack],
            vec![b, -a, -1],
            0,
        ));
    }
    for v in [&x, &y] {
        let m = db.n_items() as i64 - 1;
        let size = solver.add_int_var(Domain::from_range(1, m.max(1)));
        let mut vars: Vec<VarId> = v[1..].to_vec();
        let mut ws = vec![1i64; vars.len()];
        vars.push(size);
        ws.push(-1);
        let id = solver.next_prop_id();
        solver.add_constraint(WeightedSum::new(id, vars, ws, 0));
    }
    Ok((x, y, z))
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Shared prefix-projection driver of the sequence (`spm`) and episode
//! (`fem`) globals.
//!
//! Every constraint of these modules works on a pattern `P[0..L)` of integer
//! variables over `{0 (epsilon)} ∪ items`, read as the pattern
//! `P[0] P[1] .. P[k-1]` followed by an epsilon tail (`P[k..] = 0`). The
//! driver walks the bound prefix left to right (OscaR's `curPosInP`), asks the
//! engine to project the database on each newly bound item and prunes the
//! next position with the supports of the one-item extensions. What
//! "projection" and "support" mean is the engine's business.

use yanju_core::{
    variables::{VarId, VariableStore},
    PropagResult, ReversiblePrimitive, StateManager,
};

/// The database side of a prefix-projection constraint.
///
/// `depth` is always the length of the prefix the call is about. The driver
/// guarantees that `project(depth, ..)` is called only when the projection of
/// the prefix of length `depth` is the engine's current (reversible) state.
pub(crate) trait PrefixEngine<S: StateManager> {
    /// Minimum support of a solution.
    fn minsup(&self) -> usize;

    /// Extend the current prefix (length `depth`) by `item` and make the
    /// projected database of the extended prefix the current one (reversible
    /// state, written through `sm`). Returns the support of the extended
    /// prefix as counted for pruning (anti-monotone). `item` may be any
    /// `u32` (ids outside the database have support 0).
    fn project(&mut self, sm: &mut S, depth: usize, item: u32) -> usize;

    /// Support of `current prefix + item` (the prefix has length `depth`).
    /// Only called for `depth == 0` or right after `project(depth - 1, ..)`
    /// returned a support `>= minsup` (engines may keep these counts in
    /// non-reversible scratch).
    fn ext_support(&self, depth: usize, item: u32) -> usize;

    /// The value the driver compares with `minsup` to prune `item` at
    /// position `depth >= 1`: an upper bound of the final support of every
    /// pattern extending `current prefix + item`. Same call contract as
    /// [`ext_support`](Self::ext_support), which it defaults to; an engine
    /// may tighten it (PPICt's minimum-span bound).
    fn ext_bound(&self, depth: usize, item: u32) -> usize {
        self.ext_support(depth, item)
    }

    /// True if the current prefix (length `depth >= 1`) may end here, i.e.
    /// its *final* support (e.g. with a minimum span) reaches `minsup`.
    /// Called right after `project(depth - 1, ..)`. Default: always.
    fn accepts_end(&self, depth: usize) -> bool {
        let _ = depth;
        true
    }
}

/// `item` id of a (non-negative) pattern value; values above `u32::MAX` map to
/// `u32::MAX`, which no database contains.
#[inline]
pub(crate) fn item_of(v: i64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Fold `r` into `res`; false on failure.
#[inline]
fn absorb(res: &mut PropagResult, r: PropagResult) -> bool {
    match r {
        PropagResult::Failure => false,
        PropagResult::Changed => {
            *res = PropagResult::Changed;
            true
        }
        PropagResult::NoChange => true,
    }
}

/// Remove every value `v` of `x` with `!keep(v)`. Allocation-free walk with
/// `next_value`.
pub(crate) fn retain_values<S: StateManager>(
    sm: &mut S,
    store: &mut VariableStore<S>,
    x: VarId,
    mut keep: impl FnMut(i64) -> bool,
) -> PropagResult {
    let mut res = PropagResult::NoChange;
    let d = store.get_int_var(x).domain();
    if d.is_empty() {
        return PropagResult::Failure;
    }
    let mut v = d.min();
    loop {
        let next = v
            .checked_add(1)
            .and_then(|n| store.get_int_var(x).domain().next_value(n));
        if !keep(v) && !absorb(&mut res, store.get_int_var_mut(x).remove(v, sm)) {
            return PropagResult::Failure;
        }
        match next {
            Some(n) => v = n,
            None => return res,
        }
    }
}

/// Epsilon-tail normal form, one pass: `P[0] != 0`, no negative value, an
/// epsilon at `j >= 1` forces epsilon on `j+1..`, a position that cannot be
/// epsilon forbids epsilon on `1..j`.
fn normalize<S: StateManager>(
    sm: &mut S,
    store: &mut VariableStore<S>,
    vars: &[VarId],
    res: &mut PropagResult,
) -> bool {
    let l = vars.len();
    // Negative values are not item ids.
    for &x in vars {
        let d = store.get_int_var(x).domain();
        if d.is_empty() {
            return false;
        }
        if d.min() < 0 && !absorb(res, store.get_int_var_mut(x).update_min(0, sm)) {
            return false;
        }
    }
    if !absorb(res, store.get_int_var_mut(vars[0]).remove(0, sm)) {
        return false;
    }
    let mut first_eps = l;
    let mut last_non_eps = 0;
    for (j, &x) in vars.iter().enumerate() {
        let d = store.get_int_var(x).domain();
        if first_eps == l && d.is_fixed() && d.min() == 0 {
            first_eps = j;
        }
        if !d.contains(0) {
            last_non_eps = j;
        }
    }
    if last_non_eps >= first_eps {
        return false;
    }
    for &x in &vars[first_eps.min(l)..] {
        if !absorb(res, store.get_int_var_mut(x).assign(0, sm)) {
            return false;
        }
    }
    for &x in &vars[1..last_non_eps.max(1)] {
        if !absorb(res, store.get_int_var_mut(x).remove(0, sm)) {
            return false;
        }
    }
    true
}

/// The whole propagation of a prefix-projection constraint, run to its own
/// fix-point (so the propagators are idempotent). `cur` is the reversible
/// length of the prefix already projected.
pub(crate) fn propagate<S: StateManager, E: PrefixEngine<S>>(
    engine: &mut E,
    cur: &mut S::ReversibleUsize,
    vars: &[VarId],
    sm: &mut S,
    store: &mut VariableStore<S>,
) -> PropagResult {
    let l = vars.len();
    let minsup = engine.minsup();
    let mut changed = false;
    loop {
        let mut res = PropagResult::NoChange;
        if !normalize(sm, store, vars, &mut res) {
            return PropagResult::Failure;
        }
        let mut c = cur.get();
        if c == 0 {
            let r = retain_values(sm, store, vars[0], |v| {
                engine.ext_support(0, item_of(v)) >= minsup
            });
            if !absorb(&mut res, r) {
                return PropagResult::Failure;
            }
        }
        while c < l {
            let d = store.get_int_var(vars[c]).domain();
            if !d.is_fixed() || d.min() == 0 {
                break;
            }
            let item = item_of(d.min());
            if engine.project(sm, c, item) < minsup {
                return PropagResult::Failure;
            }
            c += 1;
            cur.set(c, sm);
            let accepts = engine.accepts_end(c);
            if c == l {
                if !accepts {
                    return PropagResult::Failure;
                }
                break;
            }
            let r = retain_values(sm, store, vars[c], |v| {
                if v == 0 {
                    accepts
                } else {
                    engine.ext_bound(c, item_of(v)) >= minsup
                }
            });
            if !absorb(&mut res, r) {
                return PropagResult::Failure;
            }
        }
        if res == PropagResult::NoChange {
            return if changed {
                PropagResult::Changed
            } else {
                PropagResult::NoChange
            };
        }
        // A pass that changed domains may have bound more positions or
        // broken the normal form: run another one.
        changed = true;
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `AllDifferent`: value elimination or Régin's domain consistency.

use crate::regin::Regin;
use crate::util::op;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// All variables must take distinct values.
/// Value-elimination or domain level.
///
/// Strength: value elimination (forward checking: every fixed value is
/// removed from all other variables) iterated until no new variable becomes
/// fixed, plus a pigeonhole check on the union of bounds. Idempotent: a
/// second call finds no fixed value left to remove and repeats the same
/// (non-pruning) pigeonhole test. Two singletons with the same value fail
/// immediately (removing the value wipes out the second singleton).
///
/// [`AllDifferent::new`] gives this value-elimination strength
/// ([`AllDiffLevel::ValueElim`]); [`AllDifferent::with_level`] with
/// [`AllDiffLevel::Domain`] selects Régin's domain-consistent filtering.
pub struct AllDifferent<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    level: AllDiffLevel,
    regin: Option<Regin>,
    _marker: std::marker::PhantomData<S>,
}

/// Filtering strength of [`AllDifferent`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllDiffLevel {
    /// Value elimination (forward checking) + pigeonhole check on the union
    /// of bounds; what [`AllDifferent::new`] builds. Cheap, weak.
    #[default]
    ValueElim,
    /// Domain consistency (GAC), the matching + SCC algorithm of
    /// J.-C. Régin, "A filtering algorithm for constraints of difference in
    /// CSPs", AAAI-94, pp. 362–367, 1994,
    /// <https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf>: after
    /// propagation every remaining value of every variable belongs to a
    /// solution of the constraint, and it fails iff there is none (a
    /// repeated variable in `vars` always fails). Allocation-free after the
    /// first call; O(n·E) worst case per call for the matching (greedy +
    /// augmenting paths), O(n + V + E) for the SCC filtering (`E = Σ|D|`,
    /// `V` = number of distinct values). Stateless (no warm start).
    /// Memory O(n + V) (the value graph is read from the domains), but every
    /// call walks all `E` edges: meant for moderate domains, prefer
    /// `ValueElim` for very wide ones (millions of values per variable).
    Domain,
}

impl<S: StateManager> AllDifferent<S> {
    pub fn new(id: PropId, vars: Vec<VarId>) -> Self {
        Self::with_level(id, vars, AllDiffLevel::ValueElim)
    }

    /// `AllDifferent` with an explicit filtering strength.
    pub fn with_level(id: PropId, vars: Vec<VarId>, level: AllDiffLevel) -> Self {
        let regin = (level == AllDiffLevel::Domain).then(|| Regin::new(&vars));
        AllDifferent {
            id,
            vars,
            level,
            regin,
            _marker: std::marker::PhantomData,
        }
    }

    /// The filtering strength chosen at construction.
    pub fn level(&self) -> AllDiffLevel {
        self.level
    }
}

impl<S: StateManager> Propagator<S> for AllDifferent<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if let Some(regin) = &mut self.regin {
            return regin.propagate(sm, store, &self.vars);
        }
        let n = self.vars.len();
        let mut res = PropagResult::NoChange;
        for &x in &self.vars {
            if store.get_int_var(x).domain().is_empty() {
                return PropagResult::Failure;
            }
        }
        loop {
            let mut new_fixed = false;
            for i in 0..n {
                let xi = store.get_int_var(self.vars[i]);
                if !xi.is_fixed() {
                    continue;
                }
                let val = xi.min();
                for (j, &y) in self.vars.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let xj = store.get_int_var_mut(y);
                    let r = xj.remove(val, sm);
                    op!(res, r);
                    if r == PropagResult::Changed && xj.is_fixed() {
                        new_fixed = true;
                    }
                }
            }
            if !new_fixed {
                break;
            }
        }
        // Pigeonhole: n distinct values need a span of at least n values.
        if n > 1 {
            let (mut lo, mut hi) = (i64::MAX, i64::MIN);
            for &x in &self.vars {
                let d = store.get_int_var(x).domain();
                lo = lo.min(d.min());
                hi = hi.max(d.max());
            }
            if let Some(span) = hi.checked_sub(lo).and_then(|s| s.checked_add(1)) {
                if u64::try_from(span).unwrap_or(0) < n as u64 {
                    return PropagResult::Failure;
                }
            }
        }
        res
    }

    fn name(&self) -> &'static str {
        match self.level {
            AllDiffLevel::ValueElim => "AllDifferent",
            AllDiffLevel::Domain => "AllDifferentGac",
        }
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    /// Both levels: the domain level rebuilds its matching from scratch on
    /// every call (its buffers are scratch space, not state), so the result
    /// depends only on the domains of `vars`.
    fn is_stateless(&self) -> bool {
        true
    }
}

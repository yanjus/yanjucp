// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `PatternSupport`: the support of a pattern variable as an integer variable
//! (Java `ItemsetSupport`, the support view of `CPItemsetVar`; generic over
//! the pattern language).

use super::PatternVar;
use crate::util::try_prop;
use std::marker::PhantomData;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `sup = support(P)` for the pattern variable `var` of type `P`.
///
/// Filtering (the `CoverSize` rules of the author's paper: P. Schaus,
/// J. O. R. Aoga, T. Guns, "CoverSize: a global constraint for
/// frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>; read off the variable's
/// kernel):
/// * refute every candidate `e` with
///   [`support_after`](PatternVar::support_after)`(e) < min(sup)`;
/// * `max(sup) <= support()`, `min(sup) >=`
///   [`support_lower_bound`](PatternVar::support_lower_bound)`()`;
/// * once the pattern is fixed, `max(sup) <=`
///   [`complete_support`](PatternVar::complete_support)`()` (the sequence
///   variables report it as their lower bound once terminated, so `sup` is
///   fixed).
///
/// `CoverSize` (and the Java constraint) also refute, when `support() ==
/// min(sup)`, every candidate that would reduce the support. That rule is
/// implied by the first one: such a candidate has `support_after <
/// support() = min(sup)`, and the lower bound can raise `min(sup)` to
/// `support()` only when no candidate reduces the support.
///
/// A frequency threshold is then the domain of `sup` (or any constraint on
/// it); [`MinSupport`](super::MinSupport) is the dedicated form that skips
/// the lower bound.
///
/// Not idempotent (refuting raises the lower bound). Not stateless.
pub struct PatternSupport<S: StateManager, P> {
    id: PropId,
    /// `[var, sup]`.
    scope: [VarId; 2],
    /// `kernel_len` and `min(sup)` of the last candidate scan on this branch
    /// (`usize::MAX`: never scanned). The scan is skipped when both are
    /// unchanged, as in [`MinSupport`](super::MinSupport).
    scanned_at: S::ReversibleUsize,
    scanned_theta: S::ReversibleUsize,
    buf: Vec<u32>,
    /// Coarse-events ablation: never skip the candidate scan.
    coarse: bool,
    _p: PhantomData<fn() -> P>,
}

impl<S: StateManager, P> PatternSupport<S, P> {
    /// `var` must be a structured variable of type `P` when propagating.
    /// Create it at depth 0.
    pub fn new(id: PropId, var: VarId, sup: VarId, sm: &mut S) -> Self {
        PatternSupport {
            id,
            scope: [var, sup],
            scanned_at: sm.make_reversible_usize(usize::MAX),
            scanned_theta: sm.make_reversible_usize(usize::MAX),
            buf: Vec::new(),
            coarse: super::ablation::ablation().coarse_events,
            _p: PhantomData,
        }
    }

    /// The support variable.
    pub fn sup(&self) -> VarId {
        self.scope[1]
    }
}

impl<S: StateManager, P: PatternVar<S>> Propagator<S> for PatternSupport<S, P> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [var, sup] = self.scope;
        let mut changed = false;
        let sup_min = store.get_int_var(sup).min().max(0);
        let v = or_fail!(store.struct_var_mut::<P>(var));
        let support = v.support();
        if (support as i64) < sup_min {
            return PropagResult::Failure;
        }
        let theta = sup_min as usize;
        let fresh = self.coarse
            || v.kernel_len() != self.scanned_at.get()
            || theta != self.scanned_theta.get();
        if theta > 0 && fresh {
            self.buf.clear();
            self.buf.extend_from_slice(v.candidates());
            for &e in &self.buf {
                if v.support_after(e, theta) < theta {
                    try_prop!(v.refute(e, sm), changed);
                }
            }
        }
        if fresh {
            self.scanned_at.set(v.kernel_len(), sm);
            self.scanned_theta.set(theta, sm);
        }
        let lb = v.support_lower_bound();
        // A fixed pattern has its complete support (below `support()` under
        // a minimum span).
        let ub = if v.is_fixed() {
            v.complete_support()
        } else {
            support
        };
        let x = store.get_int_var_mut(sup);
        try_prop!(x.update_max(ub as i64, sm), changed);
        try_prop!(x.update_min(lb as i64, sm), changed);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("PatternSupport", scope: scope, idempotent: false);

    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else {
            // FIX: terminating a sequence fixes its support.
            yanju_core::events::KERNEL | yanju_core::events::SUPPORT | yanju_core::events::FIX
        }
    }
}

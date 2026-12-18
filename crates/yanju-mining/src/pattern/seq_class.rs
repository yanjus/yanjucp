// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `SeqClassSupports`: the class supports of a sequential pattern, read
//! off the one shared projected database.

use super::SequencePatternVar;
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `p = |{s ∈ D_1 : P ⊑ s}|` and `n = |{s ∈ D_0 : P ⊑ s}|` for the
/// sequence variable `P` over a labelled database (class counts on,
/// [`SequencePatternVar::enable_class_counts`]).
///
/// Filtering: `max(p)` and `max(n)` are the class supports of the prefix
/// (anti-monotone along appends); once `P` is terminated they are exact
/// (`min` too). A frontier symbol `a` is refuted when the class-1 support
/// of `prefix · a` is below `min(p)` or its class-0 support is below
/// `min(n)` — extension consistency for both lower bounds, the same rule as
/// one PPIC per class with the class support as its threshold. Both counts
/// come from the single projection of the variable; no per-class kernel.
///
/// Idempotent (refutations change no support).
pub struct SeqClassSupports {
    id: PropId,
    /// `[var, p, n]`.
    scope: [VarId; 3],
    buf: Vec<u32>,
}

impl SeqClassSupports {
    pub fn new(id: PropId, var: VarId, p: VarId, n: VarId) -> Self {
        SeqClassSupports {
            id,
            scope: [var, p, n],
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for SeqClassSupports {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [var, p, n] = self.scope;
        let mut changed = false;
        let (pos, tot, done) = {
            let v = store
                .struct_var::<SequencePatternVar<S>>(var)
                .expect("SeqClassSupports: not a SequencePatternVar");
            let (pos, tot) = v.class_supports();
            (pos, tot, v.is_terminated())
        };
        let neg = tot - pos;
        try_prop!(store.get_int_var_mut(p).update_max(pos as i64, sm), changed);
        try_prop!(store.get_int_var_mut(n).update_max(neg as i64, sm), changed);
        if done {
            try_prop!(store.get_int_var_mut(p).update_min(pos as i64, sm), changed);
            try_prop!(store.get_int_var_mut(n).update_min(neg as i64, sm), changed);
        }
        let tp = store.get_int_var(p).min().max(0) as usize;
        let tn = store.get_int_var(n).min().max(0) as usize;
        if !done && (tp > 0 || tn > 0) {
            let v = store
                .struct_var_mut::<SequencePatternVar<S>>(var)
                .expect("SeqClassSupports: not a SequencePatternVar");
            self.buf.clear();
            self.buf.extend_from_slice(v.frontier());
            for &a in &self.buf {
                let (ep, et) = v.ext_class_support(a);
                if ep < tp || et - ep < tn {
                    try_prop!(v.exclude_next(a, sm), changed);
                }
            }
            if v.is_terminated() {
                // The last refutation ended the pattern: its supports are exact.
                let (pos, tot) = v.class_supports();
                try_prop!(store.get_int_var_mut(p).update_min(pos as i64, sm), changed);
                try_prop!(
                    store.get_int_var_mut(n).update_min((tot - pos) as i64, sm),
                    changed
                );
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("SeqClassSupports", scope: scope, idempotent: false);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::FIX
    }
}

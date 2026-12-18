// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `SymbolCount`: bounds on the number of occurrences of one symbol in a
//! sequence pattern (the report's `SequenceCardinality`, §11.2).

use super::{PatternVar, SequencePatternVar};
use crate::util::try_prop;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `lo <= #{j : P[j] == symbol} <= hi` for the sequence variable `var`.
///
/// With `c` the occurrences in the prefix (counted incrementally) and `r`
/// the remaining length (longest sequence minus the prefix length): fail if
/// `c > hi` or `c + r < lo` (or terminated with `c < lo`); at `c == hi`
/// refute `symbol`; while `c < lo` forbid termination, and when
/// `lo - c == r` refute every other candidate. The future occurrences are
/// bounded by the remaining length, not by the frontier size, which is not
/// a length bound (a frontier symbol can be appended several times).
///
/// Idempotent. Not stateless.
pub struct SymbolCount<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    symbol: u32,
    lo: usize,
    hi: usize,
    count: S::ReversibleUsize,
    processed: S::ReversibleUsize,
    buf: Vec<u32>,
}

impl<S: StateManager> SymbolCount<S> {
    /// `var` must be a [`SequencePatternVar`] when propagating. Create it
    /// at depth 0.
    pub fn new(id: PropId, var: VarId, symbol: u32, lo: usize, hi: usize, sm: &mut S) -> Self {
        SymbolCount {
            id,
            scope: [var],
            symbol,
            lo,
            hi,
            count: sm.make_reversible_usize(0),
            processed: sm.make_reversible_usize(0),
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for SymbolCount<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<SequencePatternVar<S>>(self.scope[0])
            .expect("SymbolCount: not a SequencePatternVar");
        let len = v.prefix().len();
        let sym = self.symbol;
        let c = self.count.get()
            + v.prefix()[self.processed.get()..]
                .iter()
                .filter(|&&a| a == sym)
                .count();
        self.count.set(c, sm);
        self.processed.set(len, sm);
        let r = v.max_len() - len;
        if c > self.hi || c + r < self.lo || self.lo > self.hi {
            return PropagResult::Failure;
        }
        if v.is_terminated() {
            return if c < self.lo {
                PropagResult::Failure
            } else {
                PropagResult::NoChange
            };
        }
        let mut changed = false;
        if c == self.hi {
            try_prop!(v.refute(sym, sm), changed);
        } else if c < self.lo {
            try_prop!(v.forbid_terminate(sm), changed);
            if self.lo - c == r {
                self.buf.clear();
                self.buf
                    .extend(v.frontier().iter().copied().filter(|&a| a != sym));
                for &a in &self.buf {
                    try_prop!(v.refute(a, sm), changed);
                }
            }
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("SymbolCount", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::FIX
    }
}

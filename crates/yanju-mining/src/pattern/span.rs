// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `MinSpanBound`: bounded extension consistency (report Def. 7.2) for the
//! minimum span of a time-constrained sequential pattern.

use super::SequencePatternVar;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `support_min_span(P) >= θ` on a timed [`SequencePatternVar`]: refute
/// every frontier symbol `a` (prefix non-empty) whose span-feasible
/// extension support
/// ([`span_ext_support`](SequencePatternVar::span_ext_support)) is below
/// `θ`.
///
/// The minimum span is monotone under prefix extension (a longer pattern
/// can only have a larger span), so the support restricted to occurrences
/// of span `>= min_span` is not anti-monotone and [`MinSupport`](super::MinSupport)
/// only checks it when the pattern ends. The span-feasible support of
/// `prefix · a` counts the sequences that support `prefix · a` and have an
/// embedding of the prefix starting at least `min_span` before their last
/// time: every occurrence of a completion `p` of `prefix · a` (two symbols
/// or more) starts at such an embedding's first position or later, and
/// ends at the latest at the sequence's last time, so it bounds the
/// minimum-span support of `p` from above (report Def. 7.2 with this upper
/// bound). It never increases along appends, so a refutation is never
/// revisited.
///
/// The variable must have span counting on
/// ([`SequencePatternVar::enable_span_counts`]); `post_min_span_bound` does
/// it. Requiring termination exactness is `MinSupport`'s job.
///
/// The scan runs when the prefix grew since the last scan on this branch.
/// Idempotent.
///
/// Original technique of J. O. R. Aoga (YAnJu), from the author's report
/// (PatternVar, Def. 7.2).
pub struct MinSpanBound<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    theta: usize,
    scanned_at: S::ReversibleUsize,
    buf: Vec<u32>,
    coarse: bool,
}

impl<S: StateManager> MinSpanBound<S> {
    /// Create it at depth 0.
    pub fn new(id: PropId, var: VarId, theta: usize, sm: &mut S) -> Self {
        MinSpanBound {
            id,
            scope: [var],
            theta,
            scanned_at: sm.make_reversible_usize(usize::MAX),
            buf: Vec::new(),
            coarse: super::ablation::ablation().coarse_events,
        }
    }
}

impl<S: StateManager> Propagator<S> for MinSpanBound<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<SequencePatternVar<S>>(self.scope[0])
            .expect("MinSpanBound: not a SequencePatternVar");
        let d = v.prefix().len();
        if !self.coarse && d == self.scanned_at.get() {
            return PropagResult::NoChange;
        }
        let mut changed = false;
        if d > 0 && !v.is_terminated() {
            self.buf.clear();
            self.buf.extend_from_slice(v.frontier());
            for &a in &self.buf {
                if v.span_ext_support(a) < self.theta {
                    match v.exclude_next(a, sm) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => changed = true,
                        PropagResult::NoChange => {}
                    }
                }
            }
        }
        self.scanned_at.set(d, sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("MinSpanBound", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else {
            yanju_core::events::KERNEL
        }
    }
}

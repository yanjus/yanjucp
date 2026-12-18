// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fine-grained events of structured variables and an event-driven
//! fix-point (experiment AB2 of `docs/dev/design/patternvar.md`; §5.8 of the
//! author's research report: J. O. R. Aoga, "Pattern Variables: A Constraint
//! Programming Computational Domain for Constrained Pattern Mining",
//! research report, 2026). Original technique of J. O. R. Aoga (YAnJu),
//! published in that report.
//!
//! A structured variable counts, per event kind, how many events of that
//! kind it raised ([`StructVar::event_count`](crate::StructVar::event_count),
//! monotone, never restored); a propagator declares the kinds it depends on
//! ([`Propagator::subscriptions`]).
//! [`EventFixPoint`] revises a propagator only when, since its last
//! revision, a subscribed event was raised on a structured variable of its
//! scope or an integer variable of its scope changed ([`VarStamp`]).
//!
//! Soundness. Invariant: if the signature recorded for `P` (subscribed
//! event counts and integer stamps of its scope) equals the current one, `P`
//! is at its fix-point for the current domains. After a revision of an
//! idempotent `P` it holds by definition. Any change `P` depends on raises a
//! subscribed event or bumps a stamp (the subscription contract), so it
//! breaks the equality. A backtrack restores the state of an ancestor node
//! without raising events; that node ended a complete fix-point, where every
//! propagator was at its fix-point, and the equality means no event `P`
//! depends on was raised since `P`'s last revision, so the relevant part of
//! the restored state is the one `P` was consistent with. Integer stamps
//! change on restores (their epoch), so integer changes are always seen.
//! Non-idempotent propagators record the signature from before their
//! revision, so their own changes wake them again.
//!
//! The first fix-point revises every propagator. Propagators with an empty
//! scope are revised in every pass, as in [`SimpleFixPoint`](crate::solver).

use crate::counters::{bump, Counter};
use crate::interrupt::{Interrupt, InterruptPoll, InterruptReason};
use crate::variables::{PropId, VarId, VarStamp, VariableStore};
use crate::{ConsistencyAlgorithm, PropagResult, Propagator, StateManager};

/// A pattern element was committed (the kernel grew).
pub const KERNEL: u32 = 1;
/// A refinement was removed (refuted / excluded).
pub const REMOVAL: u32 = 2;
/// The candidate set changed (removal, new frontier, termination status).
pub const FRONTIER: u32 = 4;
/// The occurrence information changed (cover, projection).
pub const COVER: u32 = 8;
/// A support bound changed (upper: the kernel; lower: the possible items).
pub const SUPPORT: u32 = 16;
/// The variable became fixed.
pub const FIX: u32 = 32;
/// Number of event kinds.
pub const N_KINDS: usize = 6;
/// Every event (the default subscription: woken by any change).
pub const ALL: u32 = (1 << N_KINDS) - 1;

/// Per-kind event counters for a structured variable.
#[derive(Clone, Debug, Default)]
pub struct EventCounts([u64; N_KINDS]);

impl EventCounts {
    /// Record one event of every kind in `mask`.
    #[inline]
    pub fn raise(&mut self, mask: u32) {
        for (k, count) in self.0.iter_mut().enumerate() {
            if mask >> k & 1 != 0 {
                *count += 1;
            }
        }
    }

    /// Sum of the counts of the kinds in `mask` (monotone).
    #[inline]
    pub fn sum(&self, mask: u32) -> u64 {
        (0..N_KINDS)
            .filter(|k| mask >> k & 1 != 0)
            .map(|k| self.0[k])
            .sum()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sig {
    Int(VarStamp),
    Struct(u64),
}

struct Entry<S: StateManager> {
    p: Box<dyn Propagator<S>>,
    scope: Vec<VarId>,
    mask: u32,
    sig: Vec<Sig>,
    /// `sig` is valid (the propagator was revised at least once).
    seen: bool,
}

/// Event-driven fix-point (see the module docs). Same answers and same
/// fix-points as the default loop; fewer revisions.
pub struct EventFixPoint<S: StateManager> {
    entries: Vec<Entry<S>>,
    last_failure: Option<PropId>,
    interrupt: InterruptPoll,
    /// Current signature of the entry being tested (reused buffer).
    now: Vec<Sig>,
}

impl<S: StateManager> Default for EventFixPoint<S> {
    fn default() -> Self {
        EventFixPoint {
            entries: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
            now: Vec::new(),
        }
    }
}

impl<S: StateManager> EventFixPoint<S> {
    pub fn new() -> Self {
        Self::default()
    }
}

fn signature<S: StateManager>(
    scope: &[VarId],
    mask: u32,
    store: &VariableStore<S>,
    out: &mut Vec<Sig>,
) {
    out.clear();
    for &v in scope {
        if v.is_structured() {
            out.push(Sig::Struct(store.struct_var_dyn(v).event_count(mask)));
        } else if (v.0 as usize) < store.num_int_vars() {
            out.push(Sig::Int(store.var_stamp(v)));
        }
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for EventFixPoint<S> {
    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        let scope = p.scope().to_vec();
        let mask = p.subscriptions();
        self.entries.push(Entry {
            p,
            scope,
            mask,
            sig: Vec::new(),
            seen: false,
        });
    }

    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> {
        Some(
            std::mem::take(&mut self.entries)
                .into_iter()
                .map(|e| e.p)
                .collect(),
        )
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut overall = PropagResult::NoChange;
        self.last_failure = None;
        self.interrupt.begin();
        let now = &mut self.now;
        loop {
            let mut changed = false;
            for e in self.entries.iter_mut() {
                let unknown = e.scope.is_empty();
                if !unknown {
                    signature(&e.scope, e.mask, store, now);
                    if e.seen && *now == e.sig {
                        bump(Counter::PropagatorSkips, 1);
                        continue;
                    }
                }
                if self.interrupt.tick() {
                    return PropagResult::Failure;
                }
                bump(Counter::PropagatorCalls, 1);
                let r = e.p.propagate(sm, store);
                match r {
                    PropagResult::Failure => {
                        self.last_failure = Some(e.p.id());
                        e.seen = false;
                        return PropagResult::Failure;
                    }
                    PropagResult::Changed => changed = true,
                    PropagResult::NoChange => bump(Counter::PropagatorIdle, 1),
                }
                if unknown {
                    continue;
                }
                if e.p.is_idempotent() {
                    signature(&e.scope, e.mask, store, &mut e.sig);
                } else {
                    std::mem::swap(&mut e.sig, now);
                }
                e.seen = true;
            }
            if !changed {
                return overall;
            }
            overall = PropagResult::Changed;
        }
    }

    fn last_failure(&self) -> Option<PropId> {
        self.last_failure
    }

    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.interrupt.set(interrupt);
    }

    fn interrupted(&self) -> Option<InterruptReason> {
        self.interrupt.fired()
    }
}

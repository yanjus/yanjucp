// YAnJu CP Solver (Yet ANother JUstified) - yanju-trace
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`TraceObserver`]: records a `yanju_core::Solver` search into a
//! [`SharedTracer`] (ring buffer, broadcast, optional `.cptrace` file).
//!
//! `yanju-core` cannot depend on this crate (it is the other way round), so the
//! solver exposes the [`SearchObserver`] trait and this observer maps its
//! hooks to [`TraceEvent`]s:
//!
//! | hook | event |
//! |---|---|
//! | `on_push(d, decision)` | `SearchPush { depth: d, decision_var, decision_value }` for `DecisionKind::Assign`, `SearchPushRemove { .. }` for `DecisionKind::Remove` (e.g. a refutation); `Refine`/`Refute` of a structured variable map to these two as well |
//! | `on_pop(d)` | `SearchPop { depth: d }` |
//! | `on_var_fixed(_, x, v)` | `VarAssigned { var: x, value: v }` (domain events) |
//! | `on_domain_pruned(_, x, v)` | `DomainPruned { var: x, value: v }` (domain events) |
//! | `on_propagation_start` | `PropagationStarted { propagator_name: "fix_point" }` (propagation events) |
//! | `on_propagation_end(_, Changed/NoChange)` | `PropagationFinished { "fix_point", Changed/NoChange }` (propagation events) |
//! | `on_failure(_, cause)` | `PropagationFinished { name, Failure }` (always), `name` = the failing propagator's [`Propagator::name`](yanju_core::Propagator::name), `"fix_point"` if unknown, `"decision"` or `"objective_cut"` |
//! | `on_solution(_, obj, _)` | `SolutionFound { objective: obj }` |
//! | `on_search_start` | `SearchStarted` |
//! | `on_search_end(_, status, _)` | `SearchEnded { status: format!("{status:?}") }` |
//! | `on_snapshot(..)` | `SnapshotTaken` / `SnapshotSkipped` via [`Tracer::take_replay_snapshot`] |
//!
//! `SearchPush` is an assignment decision (`x = v`), `SearchPushRemove` a
//! removal (`x != v`); with domain events they are followed by
//! `VarAssigned { x, v }` or `DomainPruned { x, v }` respectively (unless
//! the node failed while applying it). Trace files without
//! `SearchPushRemove` use `SearchPush` for both. No `SearchPop` is emitted for the
//! solver's cleanup unwind after the search stops, so replaying a trace ends
//! in the state the search stopped in (e.g. the solution of `solve()`).
//!
//! **Replayability**: with domain events on (the default) the event stream
//! replays from the root with [`ReplayCursor`](crate::ReplayCursor) without
//! `StateMismatch`, and snapshots carry per-variable depths, so
//! [`replay_from`](crate::replay_from) can continue past the snapshot's
//! subtree. Every search call is bracketed by `SearchStarted` / `SearchEnded`.
//! A call may end at depth > 0 (the solver stops where it found a solution)
//! and root-level assignments are never undone, so [`ReplayCursor`](crate::ReplayCursor)
//! resets to its starting state at `SearchStarted`: a trace spanning several
//! calls (restarts, LNS, solve then minimize) replays as one stream, and
//! [`replay_from`](crate::replay_from) stops at the end of the snapshot's call.
//!
//! **Locking**: events are buffered in the observer and handed to the tracer
//! in batches (one lock per [`DEFAULT_FLUSH_EVERY`] events by default, see
//! [`TraceObserver::with_flush_every`]), and always at a solution, before a
//! snapshot (so snapshot steps stay ordered), at the end of each search call
//! (which also flushes the tracer's `.cptrace` sink, so the file is complete
//! when the solve call returns),
//! on [`TraceObserver::flush`] and on drop. The tracer stamps steps when it
//! receives a batch, so steps are consecutive; events from other producers
//! sharing the tracer interleave at batch granularity. Live subscribers
//! therefore see events with up to one batch of delay.

use crate::{events::PropagResultTag, ReplayState, SharedTracer, TraceEvent, Tracer};
use std::borrow::Cow;
use std::sync::MutexGuard;
use yanju_core::{
    solver::{SolveConfig, SolveStats, SolveStatus},
    variables::{Assignment, VariableStore},
    Decision, DecisionKind, FailureCause, FixedVar, PropagResult, SearchObserver, StateManager,
    VarId,
};

/// Default number of buffered events after which they are flushed to the
/// tracer (one lock per batch).
pub const DEFAULT_FLUSH_EVERY: usize = 256;

/// Name used for node-level propagation events.
const FIX_POINT: &str = "fix_point";

/// A [`SearchObserver`] recording the search into a [`SharedTracer`].
/// Install it with `solver.set_observer(Box::new(TraceObserver::new(t)))`.
/// See the module documentation for the event mapping and locking.
pub struct TraceObserver {
    tracer: SharedTracer,
    buf: Vec<TraceEvent>,
    flush_every: usize,
    domain_events: bool,
    propagation_events: bool,
    /// Snapshot every this many nodes (0 = never).
    snapshot_interval: u64,
    /// Node count from which the next snapshot is due.
    next_snapshot: u64,
}

impl TraceObserver {
    /// Record everything (domain and propagation events), no snapshots,
    /// flushing every [`DEFAULT_FLUSH_EVERY`] events.
    pub fn new(tracer: SharedTracer) -> Self {
        TraceObserver {
            tracer,
            buf: Vec::with_capacity(DEFAULT_FLUSH_EVERY),
            flush_every: DEFAULT_FLUSH_EVERY,
            domain_events: true,
            propagation_events: true,
            snapshot_interval: 0,
            next_snapshot: 0,
        }
    }

    /// Like [`TraceObserver::new`], with the snapshot settings of `config`:
    /// a snapshot every `snapshot_interval` nodes (0 = never), and the
    /// tracer's snapshot ring buffer resized to `snapshot_buffer_size`
    /// (when non-zero). `trace_enabled` is not consulted: it is the
    /// runner's cue to construct this observer at all.
    pub fn from_config(tracer: SharedTracer, config: &SolveConfig) -> Self {
        if config.snapshot_buffer_size > 0 {
            lock(&tracer).set_snapshot_capacity(config.snapshot_buffer_size as usize);
        }
        Self::new(tracer).with_snapshot_interval(u64::from(config.snapshot_interval))
    }

    /// Per-value `DomainPruned` / `VarAssigned` events (default on). They
    /// are what makes a trace replayable and what snapshots need: with them
    /// off, only the search skeleton (push/pop/propagation/solutions) is
    /// recorded, no snapshot is taken, and the solver does no per-node
    /// domain bookkeeping.
    pub fn with_domain_events(mut self, on: bool) -> Self {
        self.domain_events = on;
        self
    }

    /// `PropagationStarted` / successful `PropagationFinished` per node
    /// (default on). Failures are always recorded.
    pub fn with_propagation_events(mut self, on: bool) -> Self {
        self.propagation_events = on;
        self
    }

    /// Take a depth-aware replay snapshot at the first successful node
    /// once every `nodes` nodes (0 = never; requires domain events).
    pub fn with_snapshot_interval(mut self, nodes: u64) -> Self {
        self.snapshot_interval = nodes;
        self.next_snapshot = nodes;
        self
    }

    /// Flush buffered events to the tracer every `events` events (min 1).
    pub fn with_flush_every(mut self, events: usize) -> Self {
        self.flush_every = events.max(1);
        self
    }

    /// The tracer events are recorded into.
    pub fn tracer(&self) -> &SharedTracer {
        &self.tracer
    }

    /// Number of events buffered but not yet handed to the tracer.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    /// Hand every buffered event to the tracer (one lock).
    pub fn flush(&mut self) {
        if !self.buf.is_empty() {
            let mut t = lock(&self.tracer);
            Self::drain_into(&mut self.buf, &mut t);
        }
    }

    fn drain_into(buf: &mut Vec<TraceEvent>, t: &mut Tracer) {
        for ev in buf.drain(..) {
            t.record(ev);
        }
    }

    fn emit(&mut self, ev: TraceEvent) {
        self.buf.push(ev);
        if self.buf.len() >= self.flush_every {
            self.flush();
        }
    }
}

/// Poison-tolerant lock (a panicking producer must not stop tracing).
fn lock(t: &SharedTracer) -> MutexGuard<'_, Tracer> {
    t.lock().unwrap_or_else(|e| e.into_inner())
}

impl Drop for TraceObserver {
    fn drop(&mut self) {
        self.flush();
    }
}

impl<S: StateManager> SearchObserver<S> for TraceObserver {
    fn wants_domain_events(&self) -> bool {
        self.domain_events
    }

    fn on_search_start(&mut self, _store: &VariableStore<S>) {
        self.next_snapshot = self.snapshot_interval;
        self.emit(TraceEvent::SearchStarted { step: 0 });
    }

    fn on_push(&mut self, depth: u32, decision: &Decision) {
        let (decision_var, decision_value) = (decision.var_id, decision.value);
        self.emit(match decision.kind {
            // A structured variable's operation (tagged `decision_var`,
            // `decision_value` = its argument) is traced like an assignment,
            // its refutation like a removal: the trace format has no
            // dedicated event for it (docs/dev/design/patternvar.md).
            DecisionKind::Assign | DecisionKind::Refine(_) => TraceEvent::SearchPush {
                depth,
                decision_var,
                decision_value,
                step: 0,
            },
            DecisionKind::Remove | DecisionKind::Refute(_) => TraceEvent::SearchPushRemove {
                depth,
                decision_var,
                decision_value,
                step: 0,
            },
        });
    }

    fn on_pop(&mut self, depth: u32) {
        self.emit(TraceEvent::SearchPop { depth, step: 0 });
    }

    fn on_var_fixed(&mut self, _depth: u32, var: VarId, value: i64) {
        self.emit(TraceEvent::VarAssigned {
            var,
            value,
            step: 0,
        });
    }

    fn on_domain_pruned(&mut self, _depth: u32, var: VarId, value: i64) {
        self.emit(TraceEvent::DomainPruned {
            var,
            value,
            step: 0,
        });
    }

    fn on_propagation_start(&mut self, _depth: u32) {
        if self.propagation_events {
            self.emit(TraceEvent::PropagationStarted {
                propagator_name: Cow::Borrowed(FIX_POINT),
                step: 0,
            });
        }
    }

    fn on_propagation_end(&mut self, _depth: u32, result: PropagResult) {
        if result == PropagResult::Failure {
            return; // reported by on_failure
        }
        if self.propagation_events {
            self.emit(TraceEvent::PropagationFinished {
                propagator_name: Cow::Borrowed(FIX_POINT),
                result: PropagResultTag::from(result),
                step: 0,
            });
        }
    }

    fn on_failure(&mut self, _depth: u32, cause: FailureCause) {
        let name = match cause {
            FailureCause::Decision => "decision",
            FailureCause::ObjectiveCut => "objective_cut",
            FailureCause::Propagation { name, .. } => name.unwrap_or(FIX_POINT),
        };
        self.emit(TraceEvent::PropagationFinished {
            propagator_name: Cow::Borrowed(name),
            result: PropagResultTag::Failure,
            step: 0,
        });
    }

    fn on_solution(&mut self, _depth: u32, objective: Option<i64>, _solution: &Assignment) {
        self.emit(TraceEvent::SolutionFound { objective, step: 0 });
        self.flush();
    }

    fn wants_snapshot(&self, node: u64, _depth: u32) -> bool {
        self.snapshot_interval > 0 && node >= self.next_snapshot
    }

    fn on_snapshot(&mut self, node: u64, depth: u32, fixed: &[FixedVar]) {
        self.next_snapshot = node.saturating_add(self.snapshot_interval);
        let mut st = ReplayState {
            depth,
            ..ReplayState::default()
        };
        for f in fixed {
            st.assigned.insert(f.var, f.value);
            st.assigned_depth.insert(f.var, f.depth);
        }
        // Buffered events first, so the snapshot's step follows them.
        let mut t = lock(&self.tracer);
        Self::drain_into(&mut self.buf, &mut t);
        t.take_replay_snapshot(&st);
    }

    fn on_search_end(&mut self, _depth: u32, status: &SolveStatus, _stats: &SolveStats) {
        self.buf.push(TraceEvent::SearchEnded {
            step: 0,
            status: format!("{status:?}"),
        });
        // Hand over the tail and flush the `.cptrace` sink, so the file is
        // complete when the solve call returns. A disk error has already
        // been handled by the tracer (it drops its file sink).
        let mut t = lock(&self.tracer);
        Self::drain_into(&mut self.buf, &mut t);
        let _ = t.flush();
    }
}

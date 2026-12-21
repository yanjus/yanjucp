// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `Solver<S>`: the main entry point for building and solving CP models.
//! See specs.md § Feature 1 — Solver struct.
//! Unit tests: #[cfg(test)] at bottom of this file.

use crate::{
    domain::{Domain, PropagResult},
    interrupt::{Interrupt, InterruptPoll, InterruptReason},
    state::StateManager,
    variables::{Assignment, PropId, VarId, VarStamp, Variable, VariableStore},
    {
        BranchingHeuristic, ConsistencyAlgorithm, Decision, DecisionImpact, DecisionKind,
        FailureCause, FixedVar, Propagator, SearchObserver,
    },
};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

// ---- Configuration ------------------------------------------------------

/// Limits and tracing settings of a search call.
///
/// The tracing fields are **requests to whoever runs the solve** (a solve
/// runner such as `yanju-web`/`yanju-bridges`, or `yanju_trace::TraceObserver::from_config`);
/// the core search never reads them. Tracing actually happens when a
/// [`SearchObserver`] is installed with [`Solver::set_observer`], whatever
/// `trace_enabled` says, so replacing the config (e.g. a restart strategy
/// changing limits) can never silently mute an installed observer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SolveConfig {
    pub time_limit_ms: Option<u64>,
    pub node_limit: Option<u64>,
    /// Ask the solve runner to attach a trace observer (advisory, see above).
    pub trace_enabled: bool,
    /// Take a trace snapshot every this many search nodes (0 = never). Used
    /// by `yanju_trace::TraceObserver::from_config`.
    pub snapshot_interval: u32,
    /// Capacity K of the snapshot ring buffer (yanju-trace). Used by
    /// `yanju_trace::TraceObserver::from_config`.
    pub snapshot_buffer_size: u32,
}

impl Default for SolveConfig {
    fn default() -> Self {
        SolveConfig {
            time_limit_ms: None,
            node_limit: None,
            trace_enabled: false,
            snapshot_interval: 100,
            snapshot_buffer_size: 1000,
        }
    }
}

// ---- Result types -------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SolveStatus {
    Sat,
    Unsat,
    Timeout,
    Unknown,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SolveStats {
    pub nodes: u64,
    pub backtracks: u64,
    pub solutions_found: u64,
    pub wall_time_ms: u64,
    pub propagation_calls: u64,
    /// The search stopped before exhausting the tree (time / node limit,
    /// cancellation). `status` is `Sat` as soon as a solution was found,
    /// even then: an enumeration or an optimisation is complete only when
    /// this is false.
    #[serde(default)]
    pub interrupted: bool,
}

impl SolveStats {
    /// Add the statistics of another run to these: the counters and
    /// `wall_time_ms` are summed (saturating), `interrupted` is OR-ed.
    /// A strategy that chains runs (restarts, LNS) merges each run once and
    /// then sets `wall_time_ms` and `interrupted` for the whole search.
    pub fn merge(&mut self, other: &SolveStats) {
        self.nodes = self.nodes.saturating_add(other.nodes);
        self.backtracks = self.backtracks.saturating_add(other.backtracks);
        self.solutions_found = self.solutions_found.saturating_add(other.solutions_found);
        self.wall_time_ms = self.wall_time_ms.saturating_add(other.wall_time_ms);
        self.propagation_calls = self
            .propagation_calls
            .saturating_add(other.propagation_calls);
        self.interrupted |= other.interrupted;
    }

    /// Set `wall_time_ms` to the time elapsed since `start` (saturating at
    /// `u64::MAX`).
    pub fn stamp_wall_time(&mut self, start: Instant) {
        self.wall_time_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SolveResult {
    pub status: SolveStatus,
    pub solution: Option<Assignment>,
    pub objective_value: Option<i64>,
    pub stats: SolveStats,
}

/// What a [`Solver::solve_all_with`] solution callback wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchControl {
    /// Keep enumerating solutions.
    Continue,
    /// Stop the search now (the result reports `Sat`).
    Stop,
}

// ---- Defaults -----------------------------------------------------------

/// A plain fix-point loop that re-runs every registered propagator until a
/// full pass reports no change. The default is
/// [`QueueFixPoint`](crate::queue::QueueFixPoint); install this one with
/// [`Solver::add_property`]. Its cost per fix-point grows with the number of
/// propagators: after any change every other propagator is revised again.
///
/// Idempotency (`Propagator::is_idempotent`): every propagator runs in the
/// first pass; on later passes an idempotent propagator is skipped unless
/// some *other* propagator reported `Changed` since its last run (`dirty`).
/// Non-idempotent propagators are re-run on every pass until the pass is
/// quiescent.
pub struct SimpleFixPoint<S: StateManager> {
    propagators: Vec<Box<dyn Propagator<S>>>,
    /// `dirty[i]`: a domain may have changed since propagator `i` last ran.
    dirty: Vec<bool>,
    /// Propagator that made the last `fix_point` call fail.
    last_failure: Option<PropId>,
    /// Time limit / cancellation, polled before every revision.
    interrupt: InterruptPoll,
}

impl<S: StateManager> Default for SimpleFixPoint<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StateManager> SimpleFixPoint<S> {
    pub fn new() -> Self {
        SimpleFixPoint {
            propagators: Vec::new(),
            dirty: Vec::new(),
            last_failure: None,
            interrupt: InterruptPoll::default(),
        }
    }
}

impl<S: StateManager> ConsistencyAlgorithm<S> for SimpleFixPoint<S> {
    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> {
        Some(std::mem::take(&mut self.propagators))
    }

    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>) {
        self.propagators.push(p);
        self.dirty.push(true);
    }

    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut overall = PropagResult::NoChange;
        // Decisions / other fix-points may have changed domains since the
        // last call: everyone is dirty at the start of a fix-point.
        self.dirty.iter_mut().for_each(|d| *d = true);
        self.last_failure = None;
        self.interrupt.begin();
        loop {
            let mut changed = false;
            for (i, p) in self.propagators.iter_mut().enumerate() {
                if !self.dirty[i] && p.is_idempotent() {
                    continue;
                }
                if self.interrupt.tick() {
                    return PropagResult::Failure;
                }
                self.dirty[i] = false;
                crate::counters::bump(crate::counters::Counter::PropagatorCalls, 1);
                match p.propagate(sm, store) {
                    PropagResult::NoChange => {
                        crate::counters::bump(crate::counters::Counter::PropagatorIdle, 1)
                    }
                    PropagResult::Failure => {
                        self.last_failure = Some(p.id());
                        return PropagResult::Failure;
                    }
                    PropagResult::Changed => {
                        changed = true;
                        for (j, d) in self.dirty.iter_mut().enumerate() {
                            *d = j != i;
                        }
                    }
                }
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

/// Default branching: first unfixed integer variable (lowest id), smallest value.
struct FirstUnfixedMinValue;

impl<S: StateManager> BranchingHeuristic<S> for FirstUnfixedMinValue {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        vars.first_unfixed_int()
            .map(|v| Decision::assign(v.id(), v.min()))
    }
}

/// What the DFS loop is looking for.
#[derive(Clone, Copy)]
enum SearchGoal {
    First,
    All,
    Minimize(VarId),
}

/// One open search level: the decision taken, and whether its refutation
/// (the opposite branch) has already been explored.
struct Frame {
    decision: Decision,
    alternative_tried: bool,
}

/// Why the search stopped early.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StopReason {
    None,
    TimeLimit,
    NodeLimit,
    NoDecision,
    Cancelled,
}

impl From<InterruptReason> for StopReason {
    fn from(r: InterruptReason) -> Self {
        match r {
            InterruptReason::Cancelled => StopReason::Cancelled,
            InterruptReason::Deadline => StopReason::TimeLimit,
        }
    }
}

/// Outcome of propagating one search node.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Node {
    /// At a fix-point: keep searching below it.
    Consistent,
    /// The node is inconsistent: backtrack.
    Failed,
    /// The fix-point was interrupted (time limit / cancel): stop the search.
    /// The node is neither consistent nor proven inconsistent.
    Interrupted(InterruptReason),
}

impl Node {
    /// `Continue(consistent)` for a consistent or failed node. `Break` for an
    /// interrupted one, after recording the reason in `interrupt`.
    #[inline]
    fn settle(self, interrupt: &mut StopReason) -> ControlFlow<(), bool> {
        match self {
            Node::Consistent => ControlFlow::Continue(true),
            Node::Failed => ControlFlow::Continue(false),
            Node::Interrupted(reason) => {
                *interrupt = reason.into();
                ControlFlow::Break(())
            }
        }
    }
}

/// What one search call is looking for and what it has counted so far,
/// shared by the node-processing steps of [`Solver::run_search`].
struct Run {
    goal: SearchGoal,
    /// Objective cut: when minimizing, every node enforces `obj < cut`.
    cut: Option<i64>,
    /// The branching heuristic wants decision impacts.
    impacts: bool,
    stats: SolveStats,
}

/// Drop guard around one search call (unwind safety). Records the state
/// manager's level on entry and, when dropped, pops every level opened above
/// it. On a normal return the search has already unwound itself and the
/// guard does nothing; on a panic (in a heuristic, propagator, consistency
/// algorithm or solution callback) it restores every domain and reversible
/// cell to its value at entry, so the solver stays usable after
/// `catch_unwind`. The rest of the search state (decision stack, incumbent,
/// statistics) is local to the call and dropped with it; consistency
/// algorithms reset their per-fix-point state (queues, dirty flags) at the
/// start of every `fix_point`.
///
/// The guard also holds the [`SearchObserver`] for the duration of the call
/// (taken out of the solver so the search can borrow it next to the solver)
/// and puts it back when dropped, on normal return and on unwind alike. The
/// observer is never called from `drop`.
struct SearchGuard<'a, S: StateManager> {
    solver: &'a mut Solver<S>,
    entry_level: usize,
    observer: Option<Box<dyn SearchObserver<S>>>,
}

impl<'a, S: StateManager> SearchGuard<'a, S> {
    fn new(solver: &'a mut Solver<S>) -> Self {
        let entry_level = solver.sm.level();
        let observer = solver
            .observer
            .take()
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()));
        SearchGuard {
            solver,
            entry_level,
            observer,
        }
    }
}

impl<S: StateManager> Drop for SearchGuard<'_, S> {
    fn drop(&mut self) {
        while self.solver.sm.level() > self.entry_level {
            self.solver.pop_level();
        }
        if let Some(o) = self.observer.take() {
            self.solver.observer = Some(Mutex::new(o));
        }
    }
}

/// Sentinel of [`ObsMirror::fix_depth`]: variable not fixed.
const NOT_FIXED: u32 = u32::MAX;

/// The search loop reads the clock (time limit) at least once every this
/// many nodes.
const CLOCK_PERIOD_NODES: u64 = 64;

/// Observer-side copy of the integer domains, used to turn "what changed at
/// this node" into per-value events (only when the observer opted into
/// domain events). Buffers live in the solver and are reused across calls.
#[derive(Default)]
struct ObsMirror {
    /// Domain events requested for the current search call.
    active: bool,
    /// Set by a pop: the mirror is ahead of the solver state and must be
    /// re-synchronised (silently) before the next node is opened.
    stale: bool,
    /// Stamp of each variable when its `doms` entry was last synchronised.
    stamps: Vec<VarStamp>,
    doms: Vec<Domain>,
    /// Search depth at which each variable became fixed, or [`NOT_FIXED`].
    fix_depth: Vec<u32>,
    /// Scratch buffer handed to `on_snapshot`.
    fixed: Vec<FixedVar>,
}

impl ObsMirror {
    /// Start of a search call: copy every domain and report the variables
    /// that are already fixed (at depth 0).
    fn init<S: StateManager>(&mut self, store: &VariableStore<S>, obs: &mut dyn SearchObserver<S>) {
        let n = store.num_int_vars();
        self.active = true;
        self.stale = false;
        self.stamps.clear();
        self.fix_depth.clear();
        self.doms.truncate(n);
        for (i, v) in store.int_vars().enumerate() {
            self.stamps.push(v.stamp());
            if i < self.doms.len() {
                self.doms[i].clone_from(v.domain());
            } else {
                self.doms.push(v.domain().clone());
            }
            if v.domain().is_fixed() {
                self.fix_depth.push(0);
                obs.on_var_fixed(0, v.id(), v.domain().min());
            } else {
                self.fix_depth.push(NOT_FIXED);
            }
        }
    }

    /// After a successful node at `depth`: report every value removed since
    /// the last synchronisation and the variables that became fixed.
    fn diff<S: StateManager>(
        &mut self,
        store: &VariableStore<S>,
        depth: u32,
        obs: &mut dyn SearchObserver<S>,
    ) {
        for (i, v) in store.int_vars().enumerate() {
            let stamp = v.stamp();
            if stamp == self.stamps[i] {
                continue;
            }
            self.stamps[i] = stamp;
            let cur = v.domain();
            let old = &mut self.doms[i];
            let mut next = old.next_value(i64::MIN);
            while let Some(val) = next {
                if !cur.contains(val) {
                    obs.on_domain_pruned(depth, v.id(), val);
                }
                next = val.checked_add(1).and_then(|n| old.next_value(n));
            }
            if cur.is_fixed() && self.fix_depth[i] == NOT_FIXED {
                self.fix_depth[i] = depth;
                obs.on_var_fixed(depth, v.id(), cur.min());
            }
            old.clone_from(cur);
        }
    }

    /// After pops, before opening the next node at `depth + 1`: bring the
    /// mirror back to the (ancestor) state the solver was restored to,
    /// without reporting anything; variables fixed deeper become unfixed.
    fn resync<S: StateManager>(&mut self, store: &VariableStore<S>, depth: u32) {
        self.stale = false;
        for (i, v) in store.int_vars().enumerate() {
            let stamp = v.stamp();
            if stamp == self.stamps[i] {
                continue;
            }
            self.stamps[i] = stamp;
            let cur = v.domain();
            if !cur.is_fixed() {
                self.fix_depth[i] = NOT_FIXED;
            } else if self.fix_depth[i] == NOT_FIXED {
                // Not reachable for a restored ancestor state; keep a sane depth.
                self.fix_depth[i] = depth;
            }
            self.doms[i].clone_from(cur);
        }
    }

    /// Fixed variables with their fixing depth, into the scratch buffer.
    fn collect_fixed<S: StateManager>(&mut self, store: &VariableStore<S>) {
        self.fixed.clear();
        for (i, v) in store.int_vars().enumerate() {
            if self.fix_depth[i] != NOT_FIXED {
                self.fixed.push(FixedVar {
                    var: v.id(),
                    value: v.domain().min(),
                    depth: self.fix_depth[i],
                });
            }
        }
    }
}

/// The observer as seen by the search loop (`None`: no observer installed).
type Obs<'o, S> = Option<&'o mut (dyn SearchObserver<S> + 'static)>;

// ---- Solver -------------------------------------------------------------

/// The main solver. Generic over the state manager — selected at model construction time.
/// See specs.md § Feature 1.
pub struct Solver<S: StateManager> {
    sm: S,
    store: VariableStore<S>,
    consistency: Box<dyn ConsistencyAlgorithm<S>>,
    branching: Box<dyn BranchingHeuristic<S>>,
    config: SolveConfig,
    constraints_posted: usize,
    /// `(id, scope)` of every posted constraint, in posting order.
    scopes: Vec<(PropId, Vec<VarId>)>,
    /// External stop request, polled once per branching node.
    cancel: Option<Arc<AtomicBool>>,
    /// `Propagator::name` of every posted constraint, by id (failure causes).
    prop_names: HashMap<PropId, &'static str>,
    /// Installed search observer. The `Mutex` only makes the solver `Sync`
    /// for a `Send`-only observer: it is never locked (moved out with
    /// `into_inner` for the duration of a search call, see [`SearchGuard`]).
    observer: Option<Mutex<Box<dyn SearchObserver<S>>>>,
    mirror: ObsMirror,
    /// Deadline of manual [`Solver::propagate`] calls.
    deadline: Option<Instant>,
    /// Interrupt reason of the last manual [`Solver::propagate`].
    node_interrupted: Option<InterruptReason>,
}

impl<S: StateManager + Default> Solver<S> {
    /// Create a new solver with default state manager.
    pub fn new() -> Self {
        Self::with_state_manager(S::default())
    }
}

impl<S: StateManager> Solver<S> {
    /// Create a solver with a specific state manager instance.
    pub fn with_state_manager(sm: S) -> Self {
        Solver {
            sm,
            store: VariableStore::new(),
            // Default: the propagation queue (per-variable watch lists, as
            // MaxiCP / OscaR). `SimpleFixPoint` stays available through
            // `add_property`.
            consistency: Box::new(crate::queue::QueueFixPoint::new()),
            branching: Box::new(FirstUnfixedMinValue),
            config: SolveConfig::default(),
            constraints_posted: 0,
            scopes: Vec::new(),
            cancel: None,
            prop_names: HashMap::new(),
            observer: None,
            mirror: ObsMirror::default(),
            deadline: None,
            node_interrupted: None,
        }
    }

    /// Add an integer variable with the given domain.
    pub fn add_int_var(&mut self, domain: impl Into<Domain>) -> VarId {
        self.store.add_int_var(domain.into())
    }

    /// Add a boolean variable (IntVar with domain {0,1}).
    pub fn add_bool_var(&mut self) -> VarId {
        self.store.add_bool_var()
    }

    /// Add a sequence variable of given capacity.
    pub fn add_seq_var(&mut self, max_size: usize) -> VarId {
        self.store.add_seq_var(max_size)
    }

    /// Post a constraint (propagator) on the solver. Must be called at
    /// depth 0, i.e. not inside a manual node (`debug_assert!`; see
    /// [`Solver::depth`]).
    pub fn add_constraint(&mut self, p: impl Propagator<S> + 'static) {
        debug_assert_eq!(
            self.sm.level(),
            0,
            "Solver::add_constraint inside a manual node (post constraints at depth 0)"
        );
        self.constraints_posted += 1;
        self.scopes.push((p.id(), p.scope().to_vec()));
        self.prop_names.insert(p.id(), p.name());
        self.consistency.add_propagator(Box::new(p));
    }

    /// Replace the consistency algorithm (e.g., Solver::add_property(VarFifoStamped::new())).
    ///
    /// May be called before or after constraints are posted: propagators
    /// already posted are moved to the new algorithm, in posting order, via
    /// [`ConsistencyAlgorithm::take_propagators`]. If the current algorithm
    /// cannot hand them back (a third-party algorithm keeping the default),
    /// this panics rather than silently dropping constraints.
    pub fn add_property(&mut self, algo: impl ConsistencyAlgorithm<S> + 'static) {
        let mut algo: Box<dyn ConsistencyAlgorithm<S>> = Box::new(algo);
        if self.constraints_posted > 0 {
            let Some(props) = self.consistency.take_propagators() else {
                panic!(
                    "Solver::add_property: the current consistency algorithm cannot hand back \
                     its {} posted constraint(s) (ConsistencyAlgorithm::take_propagators); call \
                     add_property before add_constraint",
                    self.constraints_posted
                );
            };
            assert_eq!(
                props.len(),
                self.constraints_posted,
                "Solver::add_property: ConsistencyAlgorithm::take_propagators returned {} \
                 propagator(s) but {} were posted",
                props.len(),
                self.constraints_posted
            );
            for p in props {
                algo.add_propagator(p);
            }
        }
        self.consistency = algo;
        // The write log belongs to the replaced algorithm (QueueFixPoint):
        // left on, every later write would be logged and never drained. A
        // new QueueFixPoint turns it on again (and starts with a full
        // revision).
        self.store.disable_write_log();
    }

    /// Set the branching heuristic.
    pub fn set_branching(&mut self, h: impl BranchingHeuristic<S> + 'static) {
        self.branching = Box::new(h);
    }

    /// Current solve configuration (limits, tracing).
    pub fn config(&self) -> &SolveConfig {
        &self.config
    }

    /// Replace the solve configuration (limits, tracing).
    pub fn set_config(&mut self, config: SolveConfig) {
        self.config = config;
    }

    /// Find the first solution (or prove unsatisfiability).
    pub fn solve(&mut self) -> SolveResult {
        self.search(SearchGoal::First, None, None, true, |_, _| {
            SearchControl::Continue
        })
    }

    /// Enumerate every solution, calling `on_solution` for each one.
    /// `stats.solutions_found` holds the total; `solution` is the last one.
    ///
    /// Builds one [`Assignment`] (a `HashMap`) per solution; to enumerate
    /// many solutions without allocating, use [`Solver::solve_all_with`].
    pub fn solve_all(&mut self, mut on_solution: impl FnMut(&Assignment)) -> SolveResult {
        self.search(SearchGoal::All, None, None, true, |_, a| {
            if let Some(a) = a {
                on_solution(a);
            }
            SearchControl::Continue
        })
    }

    /// Enumerate solutions without building an [`Assignment`] per solution:
    /// `on_solution` reads the (all fixed) integer variables straight from
    /// the store and returns [`SearchControl::Stop`] to end the search early.
    ///
    /// Same search, statistics, limits and observer protocol as
    /// [`Solver::solve_all`] (an installed observer still receives
    /// [`SearchObserver::on_solution`] with an `Assignment`, built only in
    /// that case). Differences: the result's `solution` is always `None`, and
    /// the status is `Sat` as soon as one solution was found (whether the
    /// enumeration completed, was stopped by the callback or hit a limit) —
    /// check `stats.solutions_found`. Without an observer nothing is
    /// allocated per solution.
    pub fn solve_all_with(
        &mut self,
        mut on_solution: impl FnMut(&VariableStore<S>) -> SearchControl,
    ) -> SolveResult {
        self.search(SearchGoal::All, None, None, false, |store, _| {
            on_solution(store)
        })
    }

    /// Find the solution minimizing the objective variable.
    pub fn minimize(&mut self, obj: VarId) -> SolveResult {
        self.search(SearchGoal::Minimize(obj), None, None, true, |_, _| {
            SearchControl::Continue
        })
    }

    /// [`Solver::minimize`], calling `on_solution` with the store at each
    /// improving solution (to read structured variables, which an
    /// `Assignment` does not hold). The result is that of `minimize`.
    pub fn minimize_with(
        &mut self,
        obj: VarId,
        mut on_solution: impl FnMut(&VariableStore<S>) -> SearchControl,
    ) -> SolveResult {
        self.search(SearchGoal::Minimize(obj), None, None, true, |store, _| {
            on_solution(store)
        })
    }

    /// LNS repair: find a first solution in which every `(var, value)` of
    /// `fixed` holds. The fixings (and everything propagated from them) live in
    /// a fresh state level that is popped before returning, so the solver is
    /// left at the level it was called from. A fixing outside the variable's
    /// current domain, two conflicting fixings of the same variable, or an
    /// unknown `VarId` yield `SolveStatus::Unsat` (no panic). Runs under the
    /// current [`SolveConfig`] limits.
    pub fn solve_with_fixed(&mut self, fixed: &[(VarId, i64)]) -> SolveResult {
        self.search(SearchGoal::First, Some(fixed), None, true, |_, _| {
            SearchControl::Continue
        })
    }

    /// LNS repair for optimisation: minimise `obj` subject to the `fixed`
    /// assignments (same semantics as [`Solver::solve_with_fixed`]) and, if
    /// `strictly_below` is `Some(ub)`, to `obj < ub` (typically the incumbent's
    /// objective, so only improving solutions are returned). `Unsat` means the
    /// neighbourhood holds no (improving) solution. Like `minimize`, a limit hit
    /// after a solution was found still reports `Sat` with the best one.
    pub fn minimize_with_fixed(
        &mut self,
        obj: VarId,
        fixed: &[(VarId, i64)],
        strictly_below: Option<i64>,
    ) -> SolveResult {
        self.search(
            SearchGoal::Minimize(obj),
            Some(fixed),
            strictly_below,
            true,
            |_, _| SearchControl::Continue,
        )
    }

    /// `(PropId, scope)` of every posted constraint, in posting order. The
    /// scope comes from [`Propagator::scope`] and is empty for propagators that
    /// do not report it. Use it to build var↔constraint maps (dom/wdeg, degree).
    pub fn constraint_scopes(&self) -> impl Iterator<Item = (PropId, &[VarId])> + '_ {
        self.scopes.iter().map(|(p, s)| (*p, s.as_slice()))
    }

    /// A fresh [`PropId`] for the next constraint to post: the number of
    /// constraints posted so far, so a model that numbers every propagator
    /// with it gets the ids `0, 1, 2, ...` in posting order. O(1). Ids chosen
    /// by hand elsewhere in the model are not looked at, so mixing both
    /// schemes can produce duplicates.
    ///
    /// # Panics
    /// If more than `u32::MAX` constraints have been posted.
    pub fn next_prop_id(&self) -> PropId {
        PropId(u32::try_from(self.scopes.len()).expect("more than u32::MAX constraints posted"))
    }

    /// Tell the branching heuristic that a restart happens
    /// ([`BranchingHeuristic::on_restart`]). Meant to be called by a restart
    /// strategy between two `solve` runs.
    pub fn notify_restart(&mut self) {
        self.branching.on_restart();
    }

    /// Mutable access to the current branching heuristic (trait object).
    pub fn branching_mut(&mut self) -> &mut dyn BranchingHeuristic<S> {
        &mut *self.branching
    }

    /// Install a cancellation flag. While set to `true`, any running or future
    /// search stops at its next branching node (one `Relaxed` load per node)
    /// or, inside a long fix-point, within one
    /// revision (for algorithms implementing
    /// [`ConsistencyAlgorithm::set_interrupt`]), with `SolveStatus::Unknown`
    /// (or `Sat` if a solution was already found, as with the node limit).
    /// The time limit is enforced the same way (`Timeout`). The solver is
    /// still unwound to its starting level. Useful to stop portfolio losers
    /// from another thread.
    pub fn set_cancel_flag(&mut self, flag: Arc<AtomicBool>) {
        self.cancel = Some(flag);
    }

    /// Remove the cancellation flag installed by [`Solver::set_cancel_flag`].
    pub fn clear_cancel_flag(&mut self) {
        self.cancel = None;
    }

    /// Install a search observer (e.g. `yanju_trace::TraceObserver`), replacing
    /// any previous one. It is called by every subsequent search call; see
    /// [`SearchObserver`] for the call protocol and its cost.
    pub fn set_observer(&mut self, observer: Box<dyn SearchObserver<S>>) {
        self.observer = Some(Mutex::new(observer));
    }

    /// Remove the installed observer and hand it back (`None` if none).
    pub fn clear_observer(&mut self) -> Option<Box<dyn SearchObserver<S>>> {
        self.observer
            .take()
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
    }

    /// Whether a search observer is installed.
    pub fn has_observer(&self) -> bool {
        self.observer.is_some()
    }

    /// Reference to the variable store (for inspecting variable domains).
    pub fn store(&self) -> &VariableStore<S> {
        &self.store
    }

    /// Mutable reference to the variable store.
    pub fn store_mut(&mut self) -> &mut VariableStore<S> {
        &mut self.store
    }

    /// Reference to the state manager.
    pub fn state_manager(&self) -> &S {
        &self.sm
    }

    /// Mutable reference to the state manager, for **creating** reversible
    /// state owned by a propagator before it is posted (e.g.
    /// `RevSparseSet::new(n, solver.state_manager_mut())`,
    /// `sm.make_reversible_usize(..)`).
    ///
    /// Do not call `push`/`pop` through it: the solver tracks search levels
    /// itself (use [`Solver::push_node`] / [`Solver::pop_node`]).
    pub fn state_manager_mut(&mut self) -> &mut S {
        &mut self.sm
    }

    /// Split borrow of the state manager and the variable store, for
    /// model-building code that needs both at once.
    pub fn parts_mut(&mut self) -> (&mut S, &mut VariableStore<S>) {
        (&mut self.sm, &mut self.store)
    }

    // ---- Manual node control --------------------------------------------

    /// Number of manual nodes currently open ([`Solver::push_node`] minus
    /// [`Solver::pop_node`]); `0` at the root. Equals the state manager's
    /// level: outside a `solve*` call, nothing else leaves levels open.
    ///
    /// # Manual node control
    ///
    /// `push_node` / `apply` / `propagate` / `pop_node` let a custom search
    /// driver (AND/OR search, LDS, beam search, ML rollouts, ...) walk the
    /// search tree itself, reusing the solver's model and consistency
    /// algorithm:
    ///
    /// ```
    /// # use yanju_core::{Decision, DecisionKind, Domain, PropagResult, Solver, TrailingStateManager};
    /// # use yanju_core::variables::Variable;
    /// let mut s = Solver::<TrailingStateManager>::new();
    /// let x = s.add_int_var(Domain::from_range(0, 3));
    /// assert_ne!(s.propagate(), PropagResult::Failure); // root fix-point
    /// s.push_node();
    /// let d = Decision { var_id: x, value: 2, kind: DecisionKind::Assign };
    /// if s.apply(&d) != PropagResult::Failure && s.propagate() != PropagResult::Failure {
    ///     assert_eq!(s.store().get_int_var(x).min(), 2);
    /// }
    /// s.pop_node(); // every domain is back to its value at push_node
    /// assert_eq!(s.store().get_int_var(x).size(), 4);
    /// ```
    ///
    /// * **Not search events**: manual nodes do not touch [`SolveStats`],
    ///   the branching heuristic's feedback hooks, or the observer — no
    ///   [`SearchObserver`] hook fires for them.
    /// * **Changes at depth 0 are permanent** (`apply`/`propagate` at the
    ///   root prune the model for good, exactly like the root fix-point of
    ///   `solve`).
    /// * **Constraints** must be posted at depth 0 ([`Solver::add_constraint`]
    ///   `debug_assert!`s it). A propagator posted after the last
    ///   `propagate` is run by the next one, like the root fix-point of a
    ///   search would.
    /// * **`solve*` inside a manual node** searches the sub-problem defined
    ///   by the current domains and returns at the same depth, with every
    ///   domain as before the call (the search unwinds to the level it was
    ///   entered at, also on a panic). The domains stay as they were at the
    ///   node, not at the solution.
    pub fn depth(&self) -> usize {
        self.sm.level()
    }

    /// Open a manual node: every later domain / reversible change is undone
    /// by the matching [`Solver::pop_node`]. See [`Solver::depth`].
    pub fn push_node(&mut self) {
        self.push_level();
    }

    /// `sm.push()`, telling the store first (the queue fix-point must know
    /// whether the saved state had writes no fix-point saw).
    #[inline]
    fn push_level(&mut self) {
        self.store.note_push();
        self.sm.push();
    }

    /// `sm.pop()`; the writes still in the store's write log were made in
    /// the popped level (undone) or flagged by `push_level`: drop them.
    #[inline]
    fn pop_level(&mut self) {
        self.sm.pop();
        self.store.note_pop();
    }

    /// Close the innermost manual node, restoring every domain and reversible
    /// cell to its value at the matching [`Solver::push_node`]. Popping at
    /// depth 0 is a programming error: `debug_assert!` in debug builds, no-op
    /// in release.
    pub fn pop_node(&mut self) {
        if self.sm.level() == 0 {
            debug_assert!(false, "Solver::pop_node() at depth 0 (no open node)");
            return;
        }
        self.pop_level();
    }

    /// Apply a decision (`Assign`: `x = v`, `Remove`: `x != v`) to an integer
    /// variable at the current node, **without** propagating. `Failure`
    /// means the variable's domain was wiped out: the node is inconsistent
    /// (pop it, or at depth 0 the model is unsatisfiable). Panics if
    /// `d.var_id` is not an integer variable of this solver.
    pub fn apply(&mut self, d: &Decision) -> PropagResult {
        self.apply_decision(d)
    }

    /// Run one fix-point of the consistency algorithm at the current node,
    /// exactly as the search does at each node (the first call also runs
    /// every propagator posted so far, i.e. the root fix-point). Returns
    /// `Failure` when the node is inconsistent **or** the fix-point was
    /// interrupted; [`Solver::interrupted`] tells them apart.
    ///
    /// Honours the cancel flag ([`Solver::set_cancel_flag`]) and the
    /// deadline set with [`Solver::set_deadline`]; `SolveConfig::time_limit_ms`
    /// is per `solve*` call and is not applied here. An interrupted
    /// fix-point leaves the domains partially (but soundly) propagated.
    pub fn propagate(&mut self) -> PropagResult {
        self.consistency
            .set_interrupt(Interrupt::new(self.cancel.clone(), self.deadline));
        let r = self.consistency.fix_point(&mut self.sm, &mut self.store);
        self.node_interrupted = if r == PropagResult::Failure {
            self.consistency.interrupted()
        } else {
            None
        };
        r
    }

    /// `Some(reason)` iff the last [`Solver::propagate`] returned `Failure`
    /// because it was interrupted (cancel flag / deadline), not because the
    /// node is inconsistent.
    pub fn interrupted(&self) -> Option<InterruptReason> {
        self.node_interrupted
    }

    /// Deadline honoured by [`Solver::propagate`] (`None`: no deadline, the
    /// default). Does not affect `solve*`, which use
    /// `SolveConfig::time_limit_ms`.
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    /// The deadline set by [`Solver::set_deadline`].
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    // ---- DFS engine ------------------------------------------------------

    /// Propagate the current node: (when minimizing) first enforce the
    /// objective cut `obj < cut`, then run ONE fix-point that already sees
    /// the cut. On failure, notifies the branching heuristic (`decision` is
    /// the decision whose node is being propagated, `None` at the root) and
    /// the observer. On success, reports the node's domain diff (domain
    /// events) and offers a snapshot.
    fn propagate_node(
        &mut self,
        run: &mut Run,
        decision: Option<&Decision>,
        depth: u32,
        mut obs: Obs<'_, S>,
    ) -> Node {
        if let Some(o) = obs.as_deref_mut() {
            o.on_propagation_start(depth);
        }
        if let (SearchGoal::Minimize(obj), Some(b)) = (run.goal, run.cut) {
            let pruned = match b.checked_sub(1) {
                None => PropagResult::Failure,
                Some(bound) => self
                    .store
                    .get_int_var_mut(obj)
                    .update_max(bound, &mut self.sm),
            };
            if pruned == PropagResult::Failure {
                self.branching.on_failure(None, decision);
                if let Some(o) = obs {
                    o.on_propagation_end(depth, PropagResult::Failure);
                    o.on_failure(depth, FailureCause::ObjectiveCut);
                }
                return Node::Failed;
            }
        }
        run.stats.propagation_calls += 1;
        let result = self.consistency.fix_point(&mut self.sm, &mut self.store);
        if result == PropagResult::Failure {
            if let Some(reason) = self.consistency.interrupted() {
                // Not a failure: no heuristic / observer failure hooks.
                return Node::Interrupted(reason);
            }
            let prop = self.consistency.last_failure();
            self.branching.on_failure(prop, decision);
            if let Some(o) = obs {
                o.on_propagation_end(depth, PropagResult::Failure);
                let name = prop.and_then(|p| self.prop_names.get(&p).copied());
                o.on_failure(depth, FailureCause::Propagation { prop, name });
            }
            return Node::Failed;
        }
        if let Some(o) = obs {
            o.on_propagation_end(depth, result);
            if self.mirror.active {
                self.mirror.diff(&self.store, depth, &mut *o);
                if o.wants_snapshot(run.stats.nodes, depth) {
                    self.mirror.collect_fixed(&self.store);
                    o.on_snapshot(run.stats.nodes, depth, &self.mirror.fixed);
                }
            }
        }
        Node::Consistent
    }

    fn apply_decision(&mut self, d: &Decision) -> PropagResult {
        match d.kind {
            DecisionKind::Assign => self
                .store
                .get_int_var_mut(d.var_id)
                .assign(d.value, &mut self.sm),
            DecisionKind::Remove => self
                .store
                .get_int_var_mut(d.var_id)
                .remove(d.value, &mut self.sm),
            DecisionKind::Refine(op) => {
                self.store
                    .struct_var_dyn_mut(d.var_id)
                    .apply(op, d.value, true, &mut self.sm)
            }
            DecisionKind::Refute(op) => {
                self.store
                    .struct_var_dyn_mut(d.var_id)
                    .apply(op, d.value, false, &mut self.sm)
            }
        }
    }

    /// Enter a new node at search depth `depth`: open a level, apply `d`,
    /// propagate. When `impacts` is set, measure the search-space reduction
    /// and report it to the heuristic.
    fn enter(&mut self, d: &Decision, depth: u32, run: &mut Run, mut obs: Obs<'_, S>) -> Node {
        let log_size_before = if run.impacts {
            self.store.log_search_space()
        } else {
            0.0
        };
        if let Some(o) = obs.as_deref_mut() {
            if self.mirror.stale {
                self.mirror.resync(&self.store, depth - 1);
            }
            o.on_push(depth, d);
        }
        self.push_level();
        run.stats.nodes += 1;
        let result = if self.apply_decision(d) == PropagResult::Failure {
            self.branching.on_failure(None, Some(d));
            if let Some(o) = obs {
                o.on_failure(depth, FailureCause::Decision);
            }
            Node::Failed
        } else {
            self.propagate_node(run, Some(d), depth, obs)
        };
        // An interrupted node has no meaningful impact: the search stops.
        if run.impacts && !matches!(result, Node::Interrupted(_)) {
            let failed = result == Node::Failed;
            let log_size_after = if failed {
                f64::NEG_INFINITY
            } else {
                self.store.log_search_space()
            };
            self.branching.on_decision_impact(
                d,
                DecisionImpact {
                    log_size_before,
                    log_size_after,
                    failed,
                },
            );
        }
        result
    }

    /// True if applying `d` cannot change the store (its variable is
    /// already fixed): only a degenerate branching returns such a decision.
    fn decision_is_noop(&self, d: &Decision) -> bool {
        match d.kind {
            DecisionKind::Assign | DecisionKind::Remove => {
                (d.var_id.0 as usize) < self.store.num_int_vars()
                    && !d.var_id.is_structured()
                    && self.store.get_int_var(d.var_id).is_fixed()
            }
            DecisionKind::Refine(_) | DecisionKind::Refute(_) => {
                d.var_id.is_structured()
                    && d.var_id.struct_index() < self.store.num_struct_vars()
                    && self.store.struct_var_dyn(d.var_id).is_fixed()
            }
        }
    }

    /// `clock_at`: node count at or after which the clock is read next
    /// (a countdown in nodes, so it is read at least every
    /// [`CLOCK_PERIOD_NODES`] nodes however many nodes a step opens).
    fn check_limits(&self, start: Instant, stats: &SolveStats, clock_at: &mut u64) -> StopReason {
        if let Some(flag) = &self.cancel {
            if flag.load(Ordering::Relaxed) {
                return StopReason::Cancelled;
            }
        }
        if self.node_budget_exhausted(stats) {
            return StopReason::NodeLimit;
        }
        // The clock at least every 64 nodes (the fix-points poll it
        // adaptively, about every millisecond): reading it costs about as
        // much as a node of a cheap model.
        if let Some(limit) = self.config.time_limit_ms {
            if stats.nodes >= *clock_at {
                *clock_at = stats.nodes.saturating_add(CLOCK_PERIOD_NODES);
                if start.elapsed().as_millis() >= u128::from(limit) {
                    return StopReason::TimeLimit;
                }
            }
        }
        StopReason::None
    }

    /// Assign every `(var, value)` of `fixed` at the current level. Unknown
    /// ids and out-of-domain / conflicting values report `Failure`.
    fn apply_fixed(&mut self, fixed: &[(VarId, i64)]) -> PropagResult {
        let n = self.store.num_int_vars();
        for &(var, value) in fixed {
            if var.0 as usize >= n {
                return PropagResult::Failure;
            }
            if self.store.get_int_var_mut(var).assign(value, &mut self.sm) == PropagResult::Failure
            {
                return PropagResult::Failure;
            }
        }
        PropagResult::NoChange
    }

    /// True when one more search node would exceed `config.node_limit`.
    fn node_budget_exhausted(&self, stats: &SolveStats) -> bool {
        self.config
            .node_limit
            .is_some_and(|limit| stats.nodes >= limit)
    }

    /// The single DFS loop behind every `solve*` / `minimize*` entry point.
    ///
    /// Unwind safety: the loop runs behind a [`SearchGuard`], so if a
    /// heuristic, propagator, observer or `on_solution` callback panics, the
    /// state manager is popped back to the level the search was entered at
    /// while the panic unwinds (and the observer is put back). A caller that
    /// catches the panic (`std::panic::catch_unwind`) gets a solver whose
    /// domains are exactly as before the call and can keep using it.
    ///
    /// `keep_solutions`: build an [`Assignment`] for every solution (handed
    /// to `on_solution` and kept as the result's `solution`). When `false`,
    /// an assignment is built only for an installed observer and the result
    /// carries no solution.
    fn search(
        &mut self,
        goal: SearchGoal,
        fixed: Option<&[(VarId, i64)]>,
        bound: Option<i64>,
        keep_solutions: bool,
        on_solution: impl FnMut(&VariableStore<S>, Option<&Assignment>) -> SearchControl,
    ) -> SolveResult {
        let mut guard = SearchGuard::new(self);
        let obs = guard.observer.as_deref_mut();
        guard
            .solver
            .run_search(goal, fixed, bound, keep_solutions, on_solution, obs)
    }

    /// Body of [`Solver::search`]. `fixed`: when `Some`, a fresh level is
    /// pushed and the fixings applied in it before root propagation (popped
    /// at the end). `bound`: initial objective cut `obj < bound` (only
    /// meaningful for `Minimize`). Returns at the level it was entered at.
    ///
    /// Node accounting: the root and every decision/refutation node count
    /// as one node each, and `config.node_limit` is checked before *every*
    /// node is opened, so `stats.nodes <= node_limit` always holds (a limit
    /// of 0 skips even the root and reports `Unknown`).
    ///
    /// Search depth (reported to the observer) is `frames.len()` for the
    /// node on top of the decision stack, 0 at the root.
    ///
    /// At every consistent node (leaves included) the limits are checked
    /// and then `BranchingHeuristic::next_decision` is called once; its
    /// `None` (or a decision that would change nothing) with every variable
    /// fixed makes the node a solution. Heuristics thus get one call per
    /// solution leaf too.
    fn run_search(
        &mut self,
        goal: SearchGoal,
        fixed: Option<&[(VarId, i64)]>,
        bound: Option<i64>,
        keep_solutions: bool,
        mut on_solution: impl FnMut(&VariableStore<S>, Option<&Assignment>) -> SearchControl,
        mut obs: Obs<'_, S>,
    ) -> SolveResult {
        let start = Instant::now();
        let mut run = Run {
            goal,
            cut: bound,
            impacts: self.branching.wants_impacts(),
            stats: SolveStats::default(),
        };
        let mut best_solution: Option<Assignment> = None;
        let mut best_obj: Option<i64> = None;
        let mut frames: Vec<Frame> = Vec::new();
        let mut interrupt = StopReason::None;
        let mut clock_at: u64 = 0;
        // Let long fix-points (the root one included) stop on the time limit
        // or the cancel flag too, not only between nodes.
        let deadline = self
            .config
            .time_limit_ms
            .and_then(|ms| start.checked_add(Duration::from_millis(ms)));
        self.consistency
            .set_interrupt(Interrupt::new(self.cancel.clone(), deadline));

        self.mirror.active = false;
        if let Some(o) = obs.as_deref_mut() {
            o.on_search_start(&self.store);
            if o.wants_domain_events() {
                self.mirror.init(&self.store, &mut *o);
            }
        }

        // Optional level holding the fixed assignments (LNS) or the bound,
        // and, inside a manual node, the root fix-point: undone on return so
        // the node's domains are left as they were (see `Solver::depth`).
        let extra_level = fixed.is_some() || bound.is_some() || self.sm.level() > 0;
        if extra_level {
            self.push_level();
        }
        let fixed_ok = match fixed {
            Some(f) => self.apply_fixed(f) != PropagResult::Failure,
            None => true,
        };

        // Root node (itself subject to the node limit).
        let root_allowed = !self.node_budget_exhausted(&run.stats);
        if !root_allowed {
            interrupt = StopReason::NodeLimit;
        } else {
            run.stats.nodes += 1;
        }
        let root = if root_allowed && fixed_ok && !self.store.any_empty() {
            self.propagate_node(&mut run, None, 0, obs.as_deref_mut())
        } else {
            Node::Failed
        };
        if let Node::Interrupted(reason) = root {
            interrupt = reason.into();
        }
        let root_ok = root == Node::Consistent;

        if root_ok {
            let mut consistent: bool;
            'search: loop {
                // `consistent` is true here: we stand at a propagated node.
                // A solution is a node where the branching has nothing left
                // to decide and every variable is fixed (OscaR / MaxiCP ask
                // the branching only; the `all_fixed` scan runs at leaves,
                // not at every node). A decision that would change nothing
                // falls back to the scan, so a degenerate branching cannot
                // descend forever. Limits are read before the branching.
                let limits = self.check_limits(start, &run.stats, &mut clock_at);
                let next = self.branching.next_decision(&self.store, &self.sm);
                let is_solution = match &next {
                    None => self.store.all_fixed(),
                    Some(d) => self.decision_is_noop(d) && self.store.all_fixed(),
                };
                if is_solution {
                    run.stats.solutions_found += 1;
                    let assignment = if keep_solutions || obs.is_some() {
                        Some(self.store.extract_assignment().unwrap_or_default())
                    } else {
                        None
                    };
                    let control = on_solution(&self.store, assignment.as_ref());
                    if let SearchGoal::Minimize(obj) = goal {
                        best_obj = Some(self.store.get_int_var(obj).min());
                        run.cut = best_obj;
                    }
                    if let (Some(o), Some(a)) = (obs.as_deref_mut(), assignment.as_ref()) {
                        o.on_solution(frames.len() as u32, best_obj, a);
                    }
                    if keep_solutions {
                        best_solution = assignment;
                    }
                    if matches!(goal, SearchGoal::First) || control == SearchControl::Stop {
                        break 'search;
                    }
                    consistent = false; // force a backtrack to look for more
                } else {
                    interrupt = limits;
                    if interrupt != StopReason::None {
                        break 'search;
                    }
                    match next {
                        Some(d) => {
                            let depth = frames.len() as u32 + 1;
                            let node = self.enter(&d, depth, &mut run, obs.as_deref_mut());
                            // The node's level is open: its frame is pushed
                            // even when interrupted (the final unwind pops it).
                            frames.push(Frame {
                                decision: d,
                                alternative_tried: false,
                            });
                            let ControlFlow::Continue(c) = node.settle(&mut interrupt) else {
                                break 'search;
                            };
                            consistent = c;
                        }
                        None => {
                            debug_assert!(
                                false,
                                "BranchingHeuristic returned None while variables are unfixed"
                            );
                            interrupt = StopReason::NoDecision;
                            break 'search;
                        }
                    }
                }

                // Backtrack until we stand at a consistent node again.
                while !consistent {
                    let depth = frames.len() as u32;
                    let Some(frame) = frames.last_mut() else {
                        break 'search; // tree exhausted
                    };
                    // Opening the refutation node must respect the node
                    // limit too (its level is still open: the final unwind
                    // below pops it with the other frames).
                    if !frame.alternative_tried && self.node_budget_exhausted(&run.stats) {
                        interrupt = StopReason::NodeLimit;
                        break 'search;
                    }
                    self.pop_level();
                    run.stats.backtracks += 1;
                    if let Some(o) = obs.as_deref_mut() {
                        o.on_pop(depth);
                        self.mirror.stale = self.mirror.active;
                    }
                    if frame.alternative_tried {
                        frames.pop();
                        continue;
                    }
                    frame.alternative_tried = true;
                    let d = frame.decision.negated();
                    let node = self.enter(&d, depth, &mut run, obs.as_deref_mut());
                    let ControlFlow::Continue(c) = node.settle(&mut interrupt) else {
                        break 'search;
                    };
                    consistent = c;
                }
            }
        }

        let stop_depth = frames.len() as u32;
        // Leave the solver at the level it was called from so it can be reused.
        for _ in 0..frames.len() {
            self.pop_level();
        }
        if extra_level {
            self.pop_level();
        }

        let mut stats = run.stats;
        stats.interrupted = interrupt != StopReason::None;
        let status = if stats.solutions_found > 0 {
            SolveStatus::Sat
        } else {
            match interrupt {
                StopReason::None => SolveStatus::Unsat,
                StopReason::TimeLimit => SolveStatus::Timeout,
                StopReason::NodeLimit | StopReason::NoDecision | StopReason::Cancelled => {
                    SolveStatus::Unknown
                }
            }
        };
        stats.stamp_wall_time(start);
        if let Some(o) = obs {
            o.on_search_end(stop_depth, &status, &stats);
        }
        self.mirror.active = false;
        SolveResult {
            status,
            solution: best_solution,
            objective_value: best_obj,
            stats,
        }
    }
}

impl<S: StateManager + Default> Default for Solver<S> {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Domain;
    use crate::state::TrailingStateManager;
    use crate::variables::Variable;

    type TSolver = Solver<TrailingStateManager>;

    #[test]
    fn test_solver_new_creates_successfully() {
        let _solver = TSolver::new();
    }

    #[test]
    fn test_solver_add_int_var_returns_valid_id() {
        let mut solver = TSolver::new();
        let id = solver.add_int_var(Domain::from_range(1, 5));
        // id is valid; domain has 5 values
        assert_eq!(solver.store().get_int_var(id).size(), 5);
    }

    #[test]
    fn test_solver_solve_trivial_sat_problem() {
        // Single variable, already fixed — immediately SAT.
        let mut solver = TSolver::new();
        solver.add_int_var(Domain::from_values(&[42]));
        let result = solver.solve();
        assert_eq!(result.status, SolveStatus::Sat);
        assert!(result.solution.is_some());
    }

    #[test]
    fn test_solver_solve_infeasible_returns_unsat() {
        // Every leaf fails: `x` may not be fixed to any value. The search has
        // to try each value of `x` before it can report Unsat.
        struct NeverFixed(VarId);
        impl<S: StateManager> Propagator<S> for NeverFixed {
            fn propagate(&mut self, _sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
                if store.get_int_var(self.0).is_fixed() {
                    PropagResult::Failure
                } else {
                    PropagResult::NoChange
                }
            }
            fn name(&self) -> &'static str {
                "NeverFixed"
            }
            fn id(&self) -> PropId {
                PropId(0)
            }
        }
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_range(1, 3));
        solver.add_constraint(NeverFixed(x));
        let result = solver.solve();
        assert_eq!(result.status, SolveStatus::Unsat);
        assert!(result.solution.is_none());
        assert!(!result.stats.interrupted);
        assert!(result.stats.backtracks > 0);
        assert_eq!(solver.state_manager().level(), 0);
    }

    #[test]
    fn test_solve_stats_merge_sums_counters_and_ors_interrupted() {
        let mut total = SolveStats {
            nodes: 3,
            backtracks: 1,
            solutions_found: 0,
            wall_time_ms: 5,
            propagation_calls: 4,
            interrupted: false,
        };
        total.merge(&SolveStats {
            nodes: u64::MAX,
            backtracks: 2,
            solutions_found: 1,
            wall_time_ms: 7,
            propagation_calls: 6,
            interrupted: true,
        });
        assert_eq!(total.nodes, u64::MAX); // saturating
        assert_eq!(total.backtracks, 3);
        assert_eq!(total.solutions_found, 1);
        assert_eq!(total.wall_time_ms, 12);
        assert_eq!(total.propagation_calls, 10);
        assert!(total.interrupted);
        total.merge(&SolveStats::default());
        assert!(
            total.interrupted,
            "a later uninterrupted run does not clear it"
        );
    }

    #[test]
    fn test_next_prop_id_counts_posted_constraints() {
        struct Noop(PropId);
        impl<S: StateManager> Propagator<S> for Noop {
            fn propagate(&mut self, _: &mut S, _: &mut VariableStore<S>) -> PropagResult {
                PropagResult::NoChange
            }
            fn name(&self) -> &'static str {
                "Noop"
            }
            fn id(&self) -> PropId {
                self.0
            }
        }
        let mut solver = TSolver::new();
        assert_eq!(solver.next_prop_id(), PropId(0));
        for k in 0..3 {
            let id = solver.next_prop_id();
            assert_eq!(id, PropId(k));
            solver.add_constraint(Noop(id));
        }
        assert_eq!(solver.next_prop_id(), PropId(3));
        let ids: Vec<PropId> = solver.constraint_scopes().map(|(p, _)| p).collect();
        assert_eq!(ids, [PropId(0), PropId(1), PropId(2)]);
    }

    #[test]
    fn test_decision_constructors_and_negation() {
        let x = VarId(4);
        let a = Decision::assign(x, 7);
        assert_eq!(
            (a.var_id, a.value, a.kind.clone()),
            (x, 7, DecisionKind::Assign)
        );
        assert_eq!(a.negated(), Decision::remove(x, 7));
        assert_eq!(a.negated().negated(), a);
        let r = Decision {
            var_id: x,
            value: 2,
            kind: DecisionKind::Refine(3),
        };
        assert_eq!(r.negated().kind, DecisionKind::Refute(3));
        assert_eq!(r.negated().negated(), r);
    }

    #[test]
    fn test_first_unfixed_int_skips_fixed_and_empty() {
        let mut solver = TSolver::new();
        let _a = solver.add_int_var(Domain::from_values(&[4]));
        let _b = solver.add_int_var(Domain::from_values(&[]));
        let c = solver.add_int_var(Domain::from_range(1, 3));
        assert_eq!(solver.store().first_unfixed_int().map(|v| v.id()), Some(c));
        let mut fixed = TSolver::new();
        fixed.add_int_var(Domain::from_values(&[1]));
        assert!(fixed.store().first_unfixed_int().is_none());
    }

    #[test]
    fn test_solver_stats_nodes_incremented_after_solve() {
        let mut solver = TSolver::new();
        solver.add_int_var(Domain::from_range(1, 3));
        let result = solver.solve();
        assert!(result.stats.nodes > 0);
    }

    #[test]
    fn test_solver_with_copying_state_manager_works() {
        use crate::state::CopyingStateManager;
        let mut solver = Solver::<CopyingStateManager>::new();
        solver.add_int_var(Domain::from_values(&[1]));
        let result = solver.solve();
        assert_eq!(result.status, SolveStatus::Sat);
    }

    #[test]
    fn test_solve_result_solution_contains_all_variables() {
        let mut solver = TSolver::new();
        let _x = solver.add_int_var(Domain::from_values(&[1]));
        let _y = solver.add_int_var(Domain::from_values(&[2]));
        let result = solver.solve();
        let assignment = result.solution.expect("should be SAT");
        assert_eq!(assignment.len(), 2);
    }

    #[test]
    fn test_solver_minimize_finds_minimum_value() {
        // x in {3,5,7} — minimize x — should find x=3
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_values(&[3, 5, 7]));
        let result = solver.minimize(x);
        assert_eq!(result.status, SolveStatus::Sat);
        assert_eq!(result.objective_value, Some(3));
    }
}

#[cfg(test)]
mod fix_point_tests {
    use super::*;
    use crate::domain::Domain;
    use crate::state::TrailingStateManager;
    use crate::{PropId, Propagator};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_solver_with_int_and_seq_var_solves_to_sat() {
        // Set/seq vars are not part of the solution criterion.
        let mut solver = Solver::<TrailingStateManager>::new();
        let x = solver.add_int_var(Domain::from_range(0, 1));
        let _q = solver.add_seq_var(3);
        let result = solver.solve();
        assert_eq!(result.status, SolveStatus::Sat);
        let a = result.solution.expect("Sat");
        assert_eq!(a.len(), 1);
        assert!(a.contains_key(&x));
        assert_eq!(solver.state_manager().level(), 0);
    }

    /// Prunes `var` to its minimum on the first call (Changed), then reports
    /// NoChange forever; counts its invocations.
    struct CountingPruner {
        var: VarId,
        idempotent: bool,
        calls: Arc<AtomicUsize>,
    }

    impl<S: StateManager> Propagator<S> for CountingPruner {
        fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let v = store.get_int_var_mut(self.var);
            let m = v.min();
            v.assign(m, sm)
        }
        fn name(&self) -> &'static str {
            "CountingPruner"
        }
        fn id(&self) -> PropId {
            PropId(7)
        }
        fn is_idempotent(&self) -> bool {
            self.idempotent
        }
    }

    fn calls_for(idempotent: bool) -> usize {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let x = store.add_int_var(Domain::from_range(0, 9));
        let y = store.add_int_var(Domain::from_range(0, 9));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut fp = SimpleFixPoint::new();
        fp.add_propagator(Box::new(CountingPruner {
            var: x,
            idempotent,
            calls: Arc::clone(&calls),
        }));
        fp.add_propagator(Box::new(CountingPruner {
            var: y,
            idempotent: false,
            calls: Arc::new(AtomicUsize::new(0)),
        }));
        assert_eq!(fp.fix_point(&mut sm, &mut store), PropagResult::Changed);
        assert!(store.get_int_var(x).is_fixed());
        assert!(store.get_int_var(y).is_fixed());
        calls.load(Ordering::Relaxed)
    }

    #[test]
    fn test_simple_fix_point_reruns_idempotent_propagator_after_external_change() {
        // Pass 1: both prune (Changed). Pass 2: x's pruner is dirty because
        // y's pruner changed a domain *after* it ran, so it must run again even
        // though it is idempotent (missing this would be a soundness bug).
        assert_eq!(calls_for(true), 2);
        assert_eq!(calls_for(false), 2);
    }

    #[test]
    fn test_simple_fix_point_idempotent_not_rerun_without_external_change() {
        // Single idempotent propagator: pass 1 Changed, then it is skipped (no
        // other propagator exists to dirty it) → exactly 1 call.
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let x = store.add_int_var(Domain::from_range(0, 9));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut fp = SimpleFixPoint::new();
        fp.add_propagator(Box::new(CountingPruner {
            var: x,
            idempotent: true,
            calls: Arc::clone(&calls),
        }));
        assert_eq!(fp.fix_point(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // Non-idempotent: re-run once more to confirm quiescence → 2 calls.
        let calls2 = Arc::new(AtomicUsize::new(0));
        let mut fp2 = SimpleFixPoint::new();
        let y = store.add_int_var(Domain::from_range(0, 9));
        fp2.add_propagator(Box::new(CountingPruner {
            var: y,
            idempotent: false,
            calls: Arc::clone(&calls2),
        }));
        assert_eq!(fp2.fix_point(&mut sm, &mut store), PropagResult::Changed);
        assert_eq!(calls2.load(Ordering::Relaxed), 2);
    }
}

#[cfg(test)]
mod search_hook_tests {
    use super::*;
    use crate::domain::Domain;
    use crate::state::{CopyingStateManager, TrailingStateManager};
    use crate::{PropId, Propagator};
    use std::sync::Mutex;

    type TSolver = Solver<TrailingStateManager>;

    /// `a != b`: prunes once either side is fixed.
    struct NotEq {
        id: PropId,
        vars: [VarId; 2],
    }

    impl<S: StateManager> Propagator<S> for NotEq {
        fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
            let mut out = PropagResult::NoChange;
            for (a, b) in [(0, 1), (1, 0)] {
                let va = store.get_int_var(self.vars[a]);
                if va.is_fixed() {
                    let v = va.min();
                    match store.get_int_var_mut(self.vars[b]).remove(v, sm) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => out = PropagResult::Changed,
                        PropagResult::NoChange => {}
                    }
                }
            }
            out
        }
        fn name(&self) -> &'static str {
            "NotEq"
        }
        fn id(&self) -> PropId {
            self.id
        }
        fn scope(&self) -> &[VarId] {
            &self.vars
        }
    }

    /// `hi >= lo` (bounds), no scope reported.
    struct Geq {
        hi: VarId,
        lo: VarId,
    }

    impl<S: StateManager> Propagator<S> for Geq {
        fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
            let lo_min = store.get_int_var(self.lo).min();
            let r1 = store.get_int_var_mut(self.hi).update_min(lo_min, sm);
            if r1 == PropagResult::Failure {
                return r1;
            }
            let hi_max = store.get_int_var(self.hi).max();
            let r2 = store.get_int_var_mut(self.lo).update_max(hi_max, sm);
            if r2 == PropagResult::Failure {
                return r2;
            }
            if r1 == PropagResult::Changed || r2 == PropagResult::Changed {
                PropagResult::Changed
            } else {
                PropagResult::NoChange
            }
        }
        fn name(&self) -> &'static str {
            "Geq"
        }
        fn id(&self) -> PropId {
            PropId(99)
        }
    }

    type FailureRecord = (Option<PropId>, Option<Decision>);

    #[derive(Default)]
    struct Log {
        failures: Vec<FailureRecord>,
        impacts: Vec<(Decision, DecisionImpact)>,
        restarts: usize,
    }

    /// First-unfixed / min-value heuristic that records every hook call.
    struct Probe {
        impacts: bool,
        log: Arc<Mutex<Log>>,
    }

    impl Probe {
        fn new(impacts: bool) -> (Self, Arc<Mutex<Log>>) {
            let log = Arc::new(Mutex::new(Log::default()));
            (
                Probe {
                    impacts,
                    log: Arc::clone(&log),
                },
                log,
            )
        }
    }

    impl<S: StateManager> BranchingHeuristic<S> for Probe {
        fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
            FirstUnfixedMinValue.next_decision(vars, sm)
        }
        fn on_failure(&mut self, prop: Option<PropId>, decision: Option<&Decision>) {
            self.log
                .lock()
                .unwrap()
                .failures
                .push((prop, decision.cloned()));
        }
        fn wants_impacts(&self) -> bool {
            self.impacts
        }
        fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {
            self.log
                .lock()
                .unwrap()
                .impacts
                .push((decision.clone(), impact));
        }
        fn on_restart(&mut self) {
            self.log.lock().unwrap().restarts += 1;
        }
    }

    /// x, y, z in {0,1}, pairwise different → unsat (pigeonhole).
    fn pigeonhole(solver: &mut TSolver) -> [VarId; 3] {
        let x = solver.add_int_var(Domain::from_range(0, 1));
        let y = solver.add_int_var(Domain::from_range(0, 1));
        let z = solver.add_int_var(Domain::from_range(0, 1));
        solver.add_constraint(NotEq {
            id: PropId(0),
            vars: [x, y],
        });
        solver.add_constraint(NotEq {
            id: PropId(1),
            vars: [x, z],
        });
        solver.add_constraint(NotEq {
            id: PropId(2),
            vars: [y, z],
        });
        [x, y, z]
    }

    fn assign(var: VarId, value: i64) -> Decision {
        Decision {
            var_id: var,
            value,
            kind: DecisionKind::Assign,
        }
    }

    fn sizes(solver: &TSolver) -> Vec<usize> {
        solver
            .store()
            .int_vars()
            .map(|v| v.domain().size())
            .collect()
    }

    // ---- solve_with_fixed / minimize_with_fixed --------------------------

    fn two_var_neq() -> (TSolver, VarId, VarId) {
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_range(0, 3));
        let y = solver.add_int_var(Domain::from_range(0, 3));
        solver.add_constraint(NotEq {
            id: PropId(0),
            vars: [x, y],
        });
        (solver, x, y)
    }

    #[test]
    fn test_solve_with_fixed_respects_fixings_and_unwinds() {
        let (mut solver, x, y) = two_var_neq();
        let res = solver.solve_with_fixed(&[(x, 2)]);
        assert_eq!(res.status, SolveStatus::Sat);
        let a = res.solution.expect("Sat");
        assert_eq!(a[&x], 2);
        assert_eq!(a[&y], 0);
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(sizes(&solver), vec![4, 4], "fixings must be undone");
        // Reusable: a plain solve now picks x = 0.
        let res = solver.solve();
        assert_eq!(res.solution.expect("Sat")[&x], 0);
    }

    #[test]
    fn test_solve_with_fixed_conflicting_fixings_is_unsat() {
        let (mut solver, x, _y) = two_var_neq();
        let res = solver.solve_with_fixed(&[(x, 1), (x, 2)]);
        assert_eq!(res.status, SolveStatus::Unsat);
        assert!(res.solution.is_none());
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(sizes(&solver), vec![4, 4]);
    }

    #[test]
    fn test_solve_with_fixed_out_of_domain_or_unknown_var_is_unsat() {
        let (mut solver, x, _y) = two_var_neq();
        assert_eq!(
            solver.solve_with_fixed(&[(x, 9)]).status,
            SolveStatus::Unsat
        );
        assert_eq!(
            solver.solve_with_fixed(&[(VarId(42), 0)]).status,
            SolveStatus::Unsat
        );
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(sizes(&solver), vec![4, 4]);
        // Duplicate consistent fixings are fine.
        assert_eq!(
            solver.solve_with_fixed(&[(x, 1), (x, 1)]).status,
            SolveStatus::Sat
        );
    }

    #[test]
    fn test_solve_with_fixed_propagation_conflict_is_unsat_then_solve_recovers() {
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_range(0, 1));
        let y = solver.add_int_var(Domain::from_values(&[1]));
        solver.add_constraint(NotEq {
            id: PropId(0),
            vars: [x, y],
        });
        assert_eq!(
            solver.solve_with_fixed(&[(x, 1)]).status,
            SolveStatus::Unsat
        );
        assert_eq!(solver.state_manager().level(), 0);
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.solution.expect("Sat")[&x], 0);
    }

    #[test]
    fn test_solve_with_fixed_empty_is_plain_solve_and_works_with_copying() {
        let mut solver = Solver::<CopyingStateManager>::new();
        let x = solver.add_int_var(Domain::from_range(3, 5));
        let res = solver.solve_with_fixed(&[]);
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.solution.expect("Sat")[&x], 3);
        let res = solver.solve_with_fixed(&[(x, 5)]);
        assert_eq!(res.solution.expect("Sat")[&x], 5);
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(solver.store().get_int_var(x).domain().size(), 3);
    }

    #[test]
    fn test_solve_with_fixed_runs_under_node_limit() {
        let mut solver = TSolver::new();
        pigeonhole(&mut solver);
        solver.set_config(SolveConfig {
            node_limit: Some(1),
            ..SolveConfig::default()
        });
        let res = solver.solve_with_fixed(&[]);
        assert_eq!(res.status, SolveStatus::Unknown);
        assert_eq!(solver.state_manager().level(), 0);
    }

    fn obj_model() -> (TSolver, VarId, VarId) {
        // o >= y, o in 0..9, y in 0..9.
        let mut solver = TSolver::new();
        let o = solver.add_int_var(Domain::from_range(0, 9));
        let y = solver.add_int_var(Domain::from_range(0, 9));
        solver.add_constraint(Geq { hi: o, lo: y });
        (solver, o, y)
    }

    #[test]
    fn test_minimize_with_fixed_finds_neighbourhood_optimum() {
        let (mut solver, o, y) = obj_model();
        let res = solver.minimize_with_fixed(o, &[(y, 3)], None);
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.objective_value, Some(3));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(sizes(&solver), vec![10, 10]);
    }

    #[test]
    fn test_minimize_with_fixed_strict_upper_bound() {
        let (mut solver, o, y) = obj_model();
        let res = solver.minimize_with_fixed(o, &[(y, 3)], Some(5));
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.objective_value, Some(3));
        // Bound equal to the neighbourhood optimum: nothing strictly better.
        let res = solver.minimize_with_fixed(o, &[(y, 3)], Some(3));
        assert_eq!(res.status, SolveStatus::Unsat);
        assert_eq!(res.objective_value, None);
        assert!(res.solution.is_none());
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(sizes(&solver), vec![10, 10], "bound cut must be undone");
        // Bound i64::MIN cannot be cut below: Unsat, no overflow panic.
        let res = solver.minimize_with_fixed(o, &[], Some(i64::MIN));
        assert_eq!(res.status, SolveStatus::Unsat);
        // Plain minimize unaffected.
        assert_eq!(solver.minimize(o).objective_value, Some(0));
    }

    // ---- heuristic feedback ----------------------------------------------

    #[test]
    fn test_on_failure_reports_failing_propagator_and_decision() {
        let mut solver = TSolver::new();
        let [x, _, _] = pigeonhole(&mut solver);
        let (probe, log) = Probe::new(false);
        solver.set_branching(probe);
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Unsat);
        let log = log.lock().unwrap();
        // x=0 fails in NotEq(y,z) (PropId 2); so does its refutation x!=0.
        assert_eq!(log.failures.len(), 2);
        assert_eq!(log.failures[0], (Some(PropId(2)), Some(assign(x, 0))));
        assert_eq!(
            log.failures[1],
            (
                Some(PropId(2)),
                Some(Decision {
                    var_id: x,
                    value: 0,
                    kind: DecisionKind::Remove
                })
            )
        );
        assert!(
            log.impacts.is_empty(),
            "impacts must not be computed when opted out"
        );
        assert_eq!(log.restarts, 0, "solver never restarts on its own");
    }

    #[test]
    fn test_on_failure_at_root() {
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_values(&[1]));
        let y = solver.add_int_var(Domain::from_values(&[1]));
        solver.add_constraint(NotEq {
            id: PropId(5),
            vars: [x, y],
        });
        let (probe, log) = Probe::new(true);
        solver.set_branching(probe);
        assert_eq!(solver.solve().status, SolveStatus::Unsat);
        let l = log.lock().unwrap();
        assert_eq!(l.failures, vec![(Some(PropId(5)), None)]);
        assert!(l.impacts.is_empty(), "no decision was taken");
    }

    #[test]
    fn test_no_hooks_on_conflict_free_sat_model() {
        let (mut solver, _x, _y) = two_var_neq();
        let (probe, log) = Probe::new(false);
        solver.set_branching(probe);
        assert_eq!(solver.solve().status, SolveStatus::Sat);
        let l = log.lock().unwrap();
        assert!(l.failures.is_empty());
        assert!(l.impacts.is_empty());
    }

    #[test]
    fn test_impacts_reported_per_node_when_opted_in() {
        let (mut solver, x, y) = two_var_neq();
        let (probe, log) = Probe::new(true);
        solver.set_branching(probe);
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Sat);
        let l = log.lock().unwrap();
        // One impact per non-root node.
        assert_eq!(l.impacts.len() as u64, res.stats.nodes - 1);
        assert_eq!(l.impacts.len(), 2);
        // x=0: |D| 4*4 → 1*3.
        let (d0, i0) = &l.impacts[0];
        assert_eq!(*d0, assign(x, 0));
        assert!(!i0.failed);
        assert!((i0.log_size_before - 16f64.ln()).abs() < 1e-12);
        assert!((i0.log_size_after - 3f64.ln()).abs() < 1e-12);
        assert!((i0.reduction() - (1.0 - 3.0 / 16.0)).abs() < 1e-12);
        // y=1: |D| 1*3 → 1*1.
        let (d1, i1) = &l.impacts[1];
        assert_eq!(*d1, assign(y, 1));
        assert!((i1.reduction() - (1.0 - 1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn test_impacts_on_failed_nodes_and_refutations() {
        let mut solver = TSolver::new();
        let [x, _, _] = pigeonhole(&mut solver);
        let (probe, log) = Probe::new(true);
        solver.set_branching(probe);
        let res = solver.solve();
        let l = log.lock().unwrap();
        assert_eq!(l.impacts.len() as u64, res.stats.nodes - 1);
        assert_eq!(l.impacts.len(), 2);
        assert_eq!(l.impacts[0].0, assign(x, 0));
        assert_eq!(l.impacts[1].0.kind, DecisionKind::Remove);
        for (_, i) in l.impacts.iter() {
            assert!(i.failed);
            assert_eq!(i.log_size_after, f64::NEG_INFINITY);
            assert_eq!(i.reduction(), 1.0);
            assert!((i.log_size_before - 8f64.ln()).abs() < 1e-12);
        }
    }

    #[test]
    fn test_notify_restart_and_branching_mut_reach_heuristic() {
        let (mut solver, _x, _y) = two_var_neq();
        let (probe, log) = Probe::new(false);
        solver.set_branching(probe);
        solver.notify_restart();
        solver.branching_mut().on_restart();
        assert_eq!(log.lock().unwrap().restarts, 2);
    }

    #[test]
    fn test_decision_impact_reduction_is_clamped() {
        let grow = DecisionImpact {
            log_size_before: 1.0,
            log_size_after: 2.0,
            failed: false,
        };
        assert_eq!(grow.reduction(), 0.0);
        let nan = DecisionImpact {
            log_size_before: f64::NAN,
            log_size_after: 0.0,
            failed: false,
        };
        assert_eq!(nan.reduction(), 0.0);
        let same = DecisionImpact {
            log_size_before: 3.0,
            log_size_after: 3.0,
            failed: false,
        };
        assert_eq!(same.reduction(), 0.0);
    }

    // ---- consistency / scopes -------------------------------------------

    #[test]
    fn test_simple_fix_point_last_failure() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let x = store.add_int_var(Domain::from_values(&[1]));
        let y = store.add_int_var(Domain::from_values(&[1]));
        let mut fp = SimpleFixPoint::new();
        assert_eq!(fp.last_failure(), None);
        fp.add_propagator(Box::new(NotEq {
            id: PropId(11),
            vars: [x, y],
        }));
        assert_eq!(fp.fix_point(&mut sm, &mut store), PropagResult::Failure);
        assert_eq!(fp.last_failure(), Some(PropId(11)));
        // Reset by the next successful fix-point.
        let mut fp2 = SimpleFixPoint::<TrailingStateManager>::new();
        fp2.last_failure = Some(PropId(3));
        assert_eq!(fp2.fix_point(&mut sm, &mut store), PropagResult::NoChange);
        assert_eq!(fp2.last_failure(), None);
    }

    #[test]
    fn test_constraint_scopes_recorded_at_post_time() {
        let mut solver = TSolver::new();
        let [x, y, z] = pigeonhole(&mut solver);
        solver.add_constraint(Geq { hi: x, lo: y });
        let scopes: Vec<(PropId, Vec<VarId>)> = solver
            .constraint_scopes()
            .map(|(p, s)| (p, s.to_vec()))
            .collect();
        assert_eq!(
            scopes,
            vec![
                (PropId(0), vec![x, y]),
                (PropId(1), vec![x, z]),
                (PropId(2), vec![y, z]),
                (PropId(99), vec![]),
            ]
        );
    }

    // ---- cancellation -----------------------------------------------------

    #[test]
    fn test_cancel_flag_stops_search_with_unknown() {
        let (mut solver, _x, _y) = two_var_neq();
        let flag = Arc::new(AtomicBool::new(true));
        solver.set_cancel_flag(Arc::clone(&flag));
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Unknown);
        assert!(res.solution.is_none());
        assert_eq!(solver.state_manager().level(), 0);
        flag.store(false, Ordering::Relaxed);
        assert_eq!(solver.solve().status, SolveStatus::Sat);
        flag.store(true, Ordering::Relaxed);
        solver.clear_cancel_flag();
        assert_eq!(solver.solve().status, SolveStatus::Sat);
    }

    /// First-unfixed heuristic that raises the cancel flag on its `after`-th
    /// decision.
    struct CancelAfter {
        after: usize,
        calls: usize,
        flag: Arc<AtomicBool>,
    }

    impl<S: StateManager> BranchingHeuristic<S> for CancelAfter {
        fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
            self.calls += 1;
            if self.calls >= self.after {
                self.flag.store(true, Ordering::Relaxed);
            }
            FirstUnfixedMinValue.next_decision(vars, sm)
        }
    }

    #[test]
    fn test_cancel_flag_mid_search_unwinds() {
        let mut solver = TSolver::new();
        for _ in 0..4 {
            solver.add_int_var(Domain::from_range(0, 5));
        }
        let flag = Arc::new(AtomicBool::new(false));
        solver.set_cancel_flag(Arc::clone(&flag));
        solver.set_branching(CancelAfter {
            after: 1,
            calls: 0,
            flag: Arc::clone(&flag),
        });
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Unknown);
        assert_eq!(res.stats.nodes, 2, "root + exactly one decision");
        assert_eq!(solver.state_manager().level(), 0);
        assert!(sizes(&solver).iter().all(|&s| s == 6));
    }

    #[test]
    fn test_cancel_after_solutions_reports_sat() {
        // x0, x1 in {0,1}; flag raised on the 2nd decision (x1=0). Solutions
        // (0,0) and (0,1) are found, then the next branching node is cancelled.
        let mut solver = TSolver::new();
        solver.add_int_var(Domain::from_range(0, 1));
        solver.add_int_var(Domain::from_range(0, 1));
        let flag = Arc::new(AtomicBool::new(false));
        solver.set_cancel_flag(Arc::clone(&flag));
        solver.set_branching(CancelAfter {
            after: 2,
            calls: 0,
            flag: Arc::clone(&flag),
        });
        let res = solver.solve_all(|_| {});
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.stats.solutions_found, 2);
        assert_eq!(solver.state_manager().level(), 0);
    }

    // ---- unwind safety ----------------------------------------------------

    /// `n` variables over `0..n`, pairwise different: n! solutions.
    fn all_diff_model<S: StateManager + Default>(n: usize) -> (Solver<S>, Vec<VarId>) {
        let mut solver = Solver::<S>::new();
        let hi = n as i64 - 1;
        let vars: Vec<VarId> = (0..n)
            .map(|_| solver.add_int_var(Domain::from_range(0, hi)))
            .collect();
        let mut id = 0;
        for i in 0..n {
            for j in i + 1..n {
                solver.add_constraint(NotEq {
                    id: PropId(id),
                    vars: [vars[i], vars[j]],
                });
                id += 1;
            }
        }
        (solver, vars)
    }

    /// First-unfixed heuristic that panics on its `at`-th call.
    struct PanicAt {
        at: usize,
        calls: usize,
    }

    impl<S: StateManager> BranchingHeuristic<S> for PanicAt {
        fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
            self.calls += 1;
            assert!(self.calls < self.at, "PanicAt: injected heuristic panic");
            FirstUnfixedMinValue.next_decision(vars, sm)
        }
    }

    /// Never prunes; panics on its `at`-th call while `armed`.
    struct PanicProp {
        at: usize,
        calls: usize,
        armed: Arc<AtomicBool>,
    }

    impl<S: StateManager> Propagator<S> for PanicProp {
        fn propagate(&mut self, _sm: &mut S, _store: &mut VariableStore<S>) -> PropagResult {
            self.calls += 1;
            if self.armed.load(Ordering::Relaxed) && self.calls >= self.at {
                panic!("PanicProp: injected propagator panic");
            }
            PropagResult::NoChange
        }
        fn name(&self) -> &'static str {
            "PanicProp"
        }
        fn id(&self) -> PropId {
            PropId(1000)
        }
    }

    fn run_caught<S: StateManager, R>(
        solver: &mut Solver<S>,
        f: impl FnOnce(&mut Solver<S>) -> R,
    ) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = f(solver);
        }))
        .is_err()
    }

    fn domain_sizes<S: StateManager>(solver: &Solver<S>) -> Vec<usize> {
        solver.store().int_vars().map(|v| v.size()).collect()
    }

    fn heuristic_panic_then_recover<S: StateManager + Default>() {
        let (mut solver, vars) = all_diff_model::<S>(6);
        let before = domain_sizes(&solver);
        // Panic deep in the tree (well after the first solution) …
        solver.set_branching(PanicAt { at: 40, calls: 0 });
        assert!(run_caught(&mut solver, |s| s.solve_all(|_| {})));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before, "domains restored on unwind");
        // … then a fresh heuristic must see the whole, uncorrupted tree.
        solver.set_branching(FirstUnfixedMinValue);
        let res = solver.solve_all(|_| {});
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.stats.solutions_found, 720);
        assert_eq!(solver.state_manager().level(), 0);

        // solve_with_fixed (extra LNS level) and minimize_with_fixed (cut level).
        solver.set_branching(PanicAt { at: 3, calls: 0 });
        assert!(run_caught(&mut solver, |s| s.solve_with_fixed(&[(vars[0], 2)])));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before);
        solver.set_branching(PanicAt { at: 3, calls: 0 });
        assert!(run_caught(&mut solver, |s| {
            s.minimize_with_fixed(vars[5], &[(vars[0], 2)], Some(5))
        }));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before);
        solver.set_branching(FirstUnfixedMinValue);
        let res = solver.minimize_with_fixed(vars[5], &[(vars[0], 0)], None);
        assert_eq!(res.objective_value, Some(1));
        assert_eq!(solver.solve_all(|_| {}).stats.solutions_found, 720);
    }

    #[test]
    fn test_heuristic_panic_unwinds_state_trailing() {
        heuristic_panic_then_recover::<TrailingStateManager>();
    }

    #[test]
    fn test_heuristic_panic_unwinds_state_copying() {
        heuristic_panic_then_recover::<CopyingStateManager>();
    }

    fn propagator_and_callback_panic_then_recover<S: StateManager + Default>() {
        let (mut solver, vars) = all_diff_model::<S>(5);
        let armed = Arc::new(AtomicBool::new(true));
        solver.add_constraint(PanicProp {
            at: 30,
            calls: 0,
            armed: Arc::clone(&armed),
        });
        let before = domain_sizes(&solver);
        assert!(run_caught(&mut solver, |s| s.solve_all(|_| {})));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before);
        armed.store(false, Ordering::Relaxed);
        // Panic in the solution callback.
        let mut seen = 0;
        assert!(run_caught(&mut solver, |s| {
            s.solve_all(|_| {
                seen += 1;
                assert!(seen < 7, "callback panic");
            })
        }));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before);
        assert_eq!(solver.solve_all(|_| {}).stats.solutions_found, 120);
        assert_eq!(solver.minimize(vars[0]).objective_value, Some(0));
    }

    #[test]
    fn test_propagator_and_callback_panic_unwind_state_trailing() {
        propagator_and_callback_panic_then_recover::<TrailingStateManager>();
    }

    #[test]
    fn test_propagator_and_callback_panic_unwind_state_copying() {
        propagator_and_callback_panic_then_recover::<CopyingStateManager>();
    }

    // ---- exact node limit -------------------------------------------------

    fn with_node_limit<S: StateManager>(solver: &mut Solver<S>, limit: Option<u64>) {
        solver.set_config(SolveConfig {
            node_limit: limit,
            ..SolveConfig::default()
        });
    }

    #[test]
    fn test_time_limit_clock_read_at_least_every_64_nodes() {
        // Node counts that jump past every multiple of 64: a test of the form
        // `nodes % 64 <= 1` would never read the clock on them.
        let mut solver = TSolver::new();
        let start = Instant::now();
        let mut clock_at = 0;
        let stats = |nodes| SolveStats {
            nodes,
            ..SolveStats::default()
        };
        solver.config.time_limit_ms = Some(u64::MAX);
        assert!(solver.check_limits(start, &stats(2), &mut clock_at) == StopReason::None);
        assert_eq!(clock_at, 2 + CLOCK_PERIOD_NODES);
        // From now on any clock read stops the search.
        solver.config.time_limit_ms = Some(0);
        assert!(solver.check_limits(start, &stats(60), &mut clock_at) == StopReason::None);
        assert!(solver.check_limits(start, &stats(66), &mut clock_at) == StopReason::TimeLimit);
        let mut clock_at = 0;
        assert!(solver.check_limits(start, &stats(130), &mut clock_at) == StopReason::TimeLimit);
    }

    #[test]
    fn test_node_limit_is_never_exceeded() {
        // 5 pairwise-different vars over 4 values: unsat, many refutations.
        let (mut solver, vars) = all_diff_model::<TrailingStateManager>(5);
        for v in &vars {
            let _ = solver
                .store_mut()
                .get_int_var_mut(*v)
                .domain_mut()
                .update_max(3);
        }
        let full = solver.solve().stats.nodes;
        assert!(full > 30, "model must be non-trivial ({full} nodes)");
        for limit in 0..=full + 2 {
            with_node_limit(&mut solver, Some(limit));
            let res = solver.solve();
            assert!(
                res.stats.nodes <= limit,
                "nodes {} > limit {limit}",
                res.stats.nodes
            );
            if limit < full {
                assert_eq!(res.status, SolveStatus::Unknown);
                assert_eq!(res.stats.nodes, limit, "stops exactly at the limit");
            } else {
                assert_eq!(res.status, SolveStatus::Unsat);
                assert_eq!(res.stats.nodes, full);
            }
            assert_eq!(solver.state_manager().level(), 0);
        }
    }

    #[test]
    fn test_node_limit_exact_for_solve_all_and_minimize() {
        let (mut solver, vars) = all_diff_model::<CopyingStateManager>(4);
        with_node_limit(&mut solver, None);
        let full_all = solver.solve_all(|_| {}).stats.nodes;
        let full_min = solver.minimize(vars[3]).stats.nodes;
        for limit in 0..=full_all.max(full_min) + 1 {
            with_node_limit(&mut solver, Some(limit));
            let all = solver.solve_all(|_| {});
            assert!(all.stats.nodes <= limit);
            if limit >= full_all {
                assert_eq!(all.stats.solutions_found, 24);
            }
            let min = solver.minimize(vars[3]);
            assert!(min.stats.nodes <= limit);
            if limit >= full_min {
                assert_eq!(min.objective_value, Some(0));
            }
            let lns = solver.solve_with_fixed(&[(vars[0], 1)]);
            assert!(lns.stats.nodes <= limit);
            assert_eq!(solver.state_manager().level(), 0);
        }
        // Limit 0: not even the root is opened.
        with_node_limit(&mut solver, Some(0));
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Unknown);
        assert_eq!(res.stats.nodes, 0);
        assert_eq!(res.stats.propagation_calls, 0);
    }

    // ---- early objective cut --------------------------------------------

    #[test]
    fn test_minimize_one_fix_point_per_node() {
        // The cut is applied before the node's fix-point: exactly one
        // fix-point per propagated node (decision application can fail
        // before propagation, hence `<=`).
        let (mut solver, vars) = all_diff_model::<TrailingStateManager>(5);
        let res = solver.minimize(vars[4]);
        assert_eq!(res.objective_value, Some(0));
        assert!(res.stats.propagation_calls <= res.stats.nodes);
        let lns = solver.minimize_with_fixed(vars[4], &[(vars[0], 0)], Some(3));
        assert_eq!(lns.objective_value, Some(1));
        assert!(lns.stats.propagation_calls <= lns.stats.nodes);
    }

    #[test]
    fn test_solver_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TSolver>();
        assert_send_sync::<Solver<CopyingStateManager>>();
    }

    // ---- search observer ----------------------------------------------------

    /// Records every observer call as a string.
    struct Recorder {
        domain_events: bool,
        snapshot_every: u64,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl Recorder {
        fn new(domain_events: bool, snapshot_every: u64) -> (Box<Self>, Arc<Mutex<Vec<String>>>) {
            let log = Arc::new(Mutex::new(Vec::new()));
            (
                Box::new(Recorder {
                    domain_events,
                    snapshot_every,
                    log: Arc::clone(&log),
                }),
                log,
            )
        }
        fn rec(&self, s: String) {
            self.log.lock().unwrap().push(s);
        }
    }

    impl<S: StateManager> SearchObserver<S> for Recorder {
        fn wants_domain_events(&self) -> bool {
            self.domain_events
        }
        fn on_search_start(&mut self, store: &VariableStore<S>) {
            self.rec(format!("start {}", store.num_int_vars()));
        }
        fn on_push(&mut self, depth: u32, d: &Decision) {
            let op = if d.kind == DecisionKind::Assign {
                "="
            } else {
                "!="
            };
            self.rec(format!("push {depth} x{}{op}{}", d.var_id.0, d.value));
        }
        fn on_pop(&mut self, depth: u32) {
            self.rec(format!("pop {depth}"));
        }
        fn on_var_fixed(&mut self, depth: u32, var: VarId, value: i64) {
            self.rec(format!("fix {depth} x{}={value}", var.0));
        }
        fn on_domain_pruned(&mut self, depth: u32, var: VarId, value: i64) {
            self.rec(format!("prune {depth} x{}-{value}", var.0));
        }
        fn on_propagation_start(&mut self, depth: u32) {
            self.rec(format!("prop {depth}"));
        }
        fn on_propagation_end(&mut self, depth: u32, r: PropagResult) {
            self.rec(format!("prop_end {depth} {r:?}"));
        }
        fn on_failure(&mut self, depth: u32, cause: FailureCause) {
            self.rec(format!("fail {depth} {cause:?}"));
        }
        fn on_solution(&mut self, depth: u32, objective: Option<i64>, sol: &Assignment) {
            self.rec(format!("sol {depth} {objective:?} {}", sol.len()));
        }
        fn wants_snapshot(&self, node: u64, _depth: u32) -> bool {
            self.snapshot_every > 0 && node % self.snapshot_every == 0
        }
        fn on_snapshot(&mut self, node: u64, depth: u32, fixed: &[FixedVar]) {
            let f: Vec<String> = fixed
                .iter()
                .map(|f| format!("x{}={}@{}", f.var.0, f.value, f.depth))
                .collect();
            self.rec(format!("snap {node} {depth} [{}]", f.join(",")));
        }
        fn on_search_end(&mut self, depth: u32, status: &SolveStatus, stats: &SolveStats) {
            self.rec(format!("end {depth} {status:?} {}", stats.nodes));
        }
    }

    fn log_of(log: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
        log.lock().unwrap().clone()
    }

    #[test]
    fn test_observer_call_protocol_without_domain_events() {
        let mut solver = TSolver::new();
        pigeonhole(&mut solver);
        let (rec, log) = Recorder::new(false, 1);
        solver.set_observer(rec);
        assert!(solver.has_observer());
        assert_eq!(solver.solve().status, SolveStatus::Unsat);
        let cause = "Propagation { prop: Some(PropId(2)), name: Some(\"NotEq\") }";
        assert_eq!(
            log_of(&log),
            vec![
                "start 3".to_string(),
                "prop 0".into(),
                "prop_end 0 NoChange".into(),
                "push 1 x0=0".into(),
                "prop 1".into(),
                "prop_end 1 Failure".into(),
                format!("fail 1 {cause}"),
                "pop 1".into(),
                "push 1 x0!=0".into(),
                "prop 1".into(),
                "prop_end 1 Failure".into(),
                format!("fail 1 {cause}"),
                "pop 1".into(),
                "end 0 Unsat 3".into(),
            ],
            "no domain events / snapshots unless opted in"
        );
        assert!(solver.clear_observer().is_some());
        assert!(!solver.has_observer());
    }

    #[test]
    fn test_observer_domain_events_and_snapshots() {
        let (mut solver, _x, _y) = two_var_neq();
        let (rec, log) = Recorder::new(true, 1);
        solver.set_observer(rec);
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(
            log_of(&log),
            vec![
                "start 2",
                "prop 0",
                "prop_end 0 NoChange",
                "snap 1 0 []",
                "push 1 x0=0",
                "prop 1",
                "prop_end 1 Changed",
                "prune 1 x0-1",
                "prune 1 x0-2",
                "prune 1 x0-3",
                "fix 1 x0=0",
                "prune 1 x1-0",
                "snap 2 1 [x0=0@1]",
                "push 2 x1=1",
                "prop 2",
                "prop_end 2 NoChange",
                "prune 2 x1-2",
                "prune 2 x1-3",
                "fix 2 x1=1",
                "snap 3 2 [x0=0@1,x1=1@2]",
                "sol 2 None 2",
                "end 2 Sat 3",
            ]
        );
    }

    #[test]
    fn test_observer_resyncs_after_backtrack_and_reports_root_fixings() {
        // y = 1 fixed at entry, x in 0..=2, x != y.
        let mut solver = TSolver::new();
        let x = solver.add_int_var(Domain::from_range(0, 2));
        let y = solver.add_int_var(Domain::from_values(&[1]));
        solver.add_constraint(NotEq {
            id: PropId(0),
            vars: [x, y],
        });
        let (rec, log) = Recorder::new(true, 0);
        solver.set_observer(rec);
        assert_eq!(solver.solve_all(|_| {}).stats.solutions_found, 2);
        assert_eq!(
            log_of(&log),
            vec![
                "start 2",
                "fix 0 x1=1",
                "prop 0",
                "prop_end 0 Changed",
                "prune 0 x0-1",
                "push 1 x0=0",
                "prop 1",
                "prop_end 1 NoChange",
                "prune 1 x0-2",
                "fix 1 x0=0",
                "sol 1 None 2",
                "pop 1",
                // resynced silently: x0 is unfixed again, prunes relative to {0,2}
                "push 1 x0!=0",
                "prop 1",
                "prop_end 1 NoChange",
                "prune 1 x0-0",
                "fix 1 x0=2",
                "sol 1 None 2",
                "pop 1",
                "end 0 Sat 3",
            ]
        );
        // LNS fixings are reported in the root diff (x0 = 1 was already
        // removed for good by the previous root fix-point, at level 0).
        let (rec, log) = Recorder::new(true, 0);
        solver.set_observer(rec);
        assert_eq!(solver.solve_with_fixed(&[(x, 2)]).status, SolveStatus::Sat);
        assert_eq!(
            log_of(&log),
            vec![
                "start 2",
                "fix 0 x1=1",
                "prop 0",
                "prop_end 0 NoChange",
                "prune 0 x0-0",
                "fix 0 x0=2",
                "sol 0 None 2",
                "end 0 Sat 1",
            ]
        );
    }

    #[test]
    fn test_observer_objective_cut_and_decision_failures() {
        let (mut solver, o, _y) = obj_model();
        let (rec, log) = Recorder::new(false, 0);
        solver.set_observer(rec);
        assert_eq!(solver.minimize(o).objective_value, Some(0));
        let l = log_of(&log);
        assert!(l.contains(&"sol 1 Some(0) 2".to_string()), "{l:?}");
        assert!(l.contains(&"fail 1 ObjectiveCut".to_string()), "{l:?}");
        assert_eq!(l.last().unwrap(), "end 0 Sat 3");

        // A decision outside the domain fails before propagation.
        let mut solver = TSolver::new();
        solver.add_int_var(Domain::from_range(0, 1));
        solver.set_branching(BadFirst { done: false });
        let (rec, log) = Recorder::new(false, 0);
        solver.set_observer(rec);
        assert_eq!(solver.solve().status, SolveStatus::Sat);
        let l = log_of(&log);
        assert_eq!(&l[3..6], &["push 1 x0=5", "fail 1 Decision", "pop 1"]);
        assert_eq!(l[6], "push 1 x0!=5");
    }

    /// Branches on `x0 = 5` (outside the domain) once, then first-unfixed.
    struct BadFirst {
        done: bool,
    }

    impl<S: StateManager> BranchingHeuristic<S> for BadFirst {
        fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
            if !self.done {
                self.done = true;
                return Some(assign(VarId(0), 5));
            }
            FirstUnfixedMinValue.next_decision(vars, sm)
        }
    }

    #[test]
    fn test_observer_does_not_change_search_and_survives_panics() {
        let (mut plain, _) = all_diff_model::<TrailingStateManager>(6);
        let (mut observed, _) = all_diff_model::<TrailingStateManager>(6);
        let (rec, log) = Recorder::new(true, 7);
        observed.set_observer(rec);
        let a = plain.solve_all(|_| {}).stats;
        let b = observed.solve_all(|_| {}).stats;
        assert_eq!(
            (
                a.nodes,
                a.backtracks,
                a.solutions_found,
                a.propagation_calls
            ),
            (
                b.nodes,
                b.backtracks,
                b.solutions_found,
                b.propagation_calls
            )
        );
        let pushes = log_of(&log)
            .iter()
            .filter(|s| s.starts_with("push"))
            .count();
        assert_eq!(pushes as u64, b.nodes - 1);
        // Node limit stays exact with an observer.
        observed.set_config(SolveConfig {
            node_limit: Some(17),
            ..SolveConfig::default()
        });
        assert_eq!(observed.solve_all(|_| {}).stats.nodes, 17);
        observed.set_config(SolveConfig::default());
        // A panicking heuristic: state restored, observer kept.
        observed.set_branching(PanicAt { at: 30, calls: 0 });
        assert!(run_caught(&mut observed, |s| s.solve_all(|_| {})));
        assert!(observed.has_observer());
        assert_eq!(observed.state_manager().level(), 0);
        observed.set_branching(FirstUnfixedMinValue);
        log.lock().unwrap().clear();
        assert_eq!(observed.solve_all(|_| {}).stats.solutions_found, 720);
        assert!(log_of(&log)[0].starts_with("start"));
    }

    /// Panics in `on_push` on the `at`-th call.
    struct PanickingObserver {
        at: usize,
        calls: usize,
    }

    impl<S: StateManager> SearchObserver<S> for PanickingObserver {
        fn wants_domain_events(&self) -> bool {
            true
        }
        fn on_push(&mut self, _depth: u32, _d: &Decision) {
            self.calls += 1;
            assert!(self.calls < self.at, "observer panic");
        }
    }

    #[test]
    fn test_observer_panic_unwinds_state() {
        let (mut solver, _) = all_diff_model::<CopyingStateManager>(5);
        let before = domain_sizes(&solver);
        solver.set_observer(Box::new(PanickingObserver { at: 9, calls: 0 }));
        assert!(run_caught(&mut solver, |s| s.solve_all(|_| {})));
        assert_eq!(solver.state_manager().level(), 0);
        assert_eq!(domain_sizes(&solver), before);
        assert!(solver.has_observer());
        solver.clear_observer();
        assert_eq!(solver.solve_all(|_| {}).stats.solutions_found, 120);
    }
}

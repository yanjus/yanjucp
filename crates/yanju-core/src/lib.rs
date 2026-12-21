// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! yanju-core: Fundamental traits, state managers, variable types, domain types.
//!
//! Every other crate in the workspace depends on this one.
//! Zero unsafe code (enforced by `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

pub mod counters;
pub mod domain;
pub mod events;
pub mod interrupt;
pub mod queue;
pub mod rev;
pub mod seqvar;
pub mod solver;
pub mod state;
pub mod variables;

pub use domain::{Domain, DomainStorage, PropagResult};
pub use interrupt::{Interrupt, InterruptPoll, InterruptReason};
pub use queue::QueueFixPoint;
pub use seqvar::{Flip, SeqStatus, SeqVar, SeqView, SeqViewMut};
pub use solver::{
    SearchControl, SimpleFixPoint, SolveConfig, SolveResult, SolveStats, SolveStatus, Solver,
};
pub use state::{
    CopyingStateManager, RevSparseSet, RevTriPartition, RevWords, ReversiblePrimitive,
    StateManager, TrailingStateManager,
};
pub use variables::{
    Assignment, BoolVar, IntVar, IntVarsMut, PropId, SequenceVar, SetVar, StructVar, VarId,
    VarStamp,
};

// ---- Core traits --------------------------------------------------------

/// A propagator filters variable domains.
/// See specs.md § Feature 1: Core Solver.
/// Unit tests: src/solver.rs #[cfg(test)]
pub trait Propagator<S: StateManager>: Send + Sync {
    fn propagate(&mut self, sm: &mut S, store: &mut variables::VariableStore<S>) -> PropagResult;
    fn name(&self) -> &'static str;
    fn id(&self) -> PropId;
    /// If true, calling propagate() twice at the same fix-point has no extra effect.
    fn is_idempotent(&self) -> bool {
        false
    }
    /// Variables this propagator constrains (its scope). Optional: the default
    /// is an empty slice ("unknown"). Read once by [`Solver::add_constraint`]
    /// (cold path) and exposed through [`Solver::constraint_scopes`] so that
    /// heuristics such as dom/wdeg can map propagators to variables.
    ///
    /// Scheduling: the queue-based algorithms (the default
    /// [`QueueFixPoint`], [`events::EventFixPoint`], the AC-x of
    /// `yanju-propagators`) wake a propagator with a non-empty scope only when
    /// a variable of its scope changes, so a non-empty scope must list
    /// every variable whose domain `propagate` reads. An empty scope means
    /// "unknown": revised at every fix-point and after every change.
    fn scope(&self) -> &[VarId] {
        &[]
    }
    /// Event kinds of the structured variables of its scope that can make
    /// this propagator prune ([`events`] bit mask: `KERNEL`, `REMOVAL`,
    /// `FRONTIER`, `COVER`, `SUPPORT`, `FIX`, or `ALL`), compared with the
    /// variables' [`StructVar::event_count`]. Used by
    /// [`events::EventFixPoint`] and by [`QueueFixPoint::with_event_skip`]
    /// (the default `QueueFixPoint` wakes every watcher of a changed
    /// structured variable); integer variables of the scope always wake
    /// it. Default: every kind ([`events::ALL`]). A mask that omits a kind
    /// the propagator depends on causes missed propagation. Read once when
    /// the propagator is added.
    fn subscriptions(&self) -> u32 {
        events::ALL
    }
    /// Opt-in (default `false`): `true` promises that what `propagate` does
    /// is a function **only of the current domains of the integer variables
    /// listed in a non-empty [`Propagator::scope`]**: no internal state that
    /// influences pruning (neither plain fields updated by `propagate` nor
    /// trailed/reversible state), and no reads of any other variable (set or
    /// sequence variables included — their ids alias integer ids).
    ///
    /// Consistency algorithms may then skip it at the start of a fix-point
    /// when no scope variable's [`VarStamp`] changed since the end of the
    /// last successful fix-point: it was consistent with exactly those
    /// domains then, so revising it again cannot prune. The AC-x of
    /// `yanju-propagators` revise every propagator that is not stateless at
    /// least once per fix-point.
    ///
    /// The default [`QueueFixPoint`] (like MiniCP / OscaR) does not read
    /// this flag: it revises a propagator with a non-empty scope only when
    /// a variable of its scope changed since its last revision (or after a
    /// backtrack restored a state where it was at its fix-point, its
    /// reversible state included), and an empty-scope propagator at least
    /// once per fix-point. A propagator with a non-empty scope must
    /// therefore not prune more because of anything else: state kept in
    /// plain (non-reversible) fields across nodes, or variables outside its
    /// scope. Such a propagator needs an empty scope, or
    /// [`SimpleFixPoint`] (which revises everyone at every fix-point).
    ///
    /// Read once when the propagator is added (cold path). A wrong `true`
    /// causes missed propagation; wrappers must forward it explicitly.
    fn is_stateless(&self) -> bool {
        false
    }
    /// Opt-in (default `None`): a binary constraint that can revise one of
    /// its two arcs at a time returns itself as an [`ArcRevise`], so an
    /// arc-oriented engine (`yanju_propagators::ArcNetwork`) can schedule
    /// its arcs `(c, side)` instead of the whole propagator. Engines that
    /// do not know about arcs keep calling `propagate`.
    fn arcs(&mut self) -> Option<&mut dyn ArcRevise<S>> {
        None
    }
}

/// The two arcs of a binary constraint, revised one side at a time (the
/// `REVISE(x_i, x_j)` of Mackworth's AC-3). See specs.md § Feature 2,
/// "Arc-oriented engine `ArcNetwork`".
pub trait ArcRevise<S: StateManager> {
    /// Variables of side 0 (x) and side 1 (y).
    fn arc_vars(&self) -> [VarId; 2];
    /// Revise one side: remove the values of `side`'s variable that have no
    /// support on the other side, with this constraint's own data
    /// structures. Only `side`'s variable is modified. Returns `Failure`,
    /// `Changed` or `NoChange`, like [`Propagator::propagate`].
    fn revise(
        &mut self,
        side: usize,
        sm: &mut S,
        store: &mut variables::VariableStore<S>,
    ) -> PropagResult;
}

/// A branching heuristic selects the next variable/value assignment.
/// See specs.md § Feature 3: Pluggable Search.
///
/// The solver calls `next_decision` once at **every** consistent node,
/// leaves included: `None` (with every variable fixed) is how a node is
/// recognised as a solution (the `all_fixed` scan runs only then, or when
/// the returned decision would change nothing). A heuristic that draws
/// random numbers or keeps statistics per call therefore also sees the
/// calls made at solution leaves.
///
/// Besides `next_decision`, the solver calls the optional feedback hooks below
/// during search so adaptive heuristics can learn. All hooks default to no-ops
/// and the solver never allocates to call them.
pub trait BranchingHeuristic<S: StateManager>: Send + Sync {
    fn next_decision(&mut self, vars: &variables::VariableStore<S>, sm: &S) -> Option<Decision>;

    /// Called by `Solver` search every time a node fails: at the root fix-point,
    /// when applying a decision empties a domain, when propagation after a
    /// decision fails, or when the objective bound cut fails.
    ///
    /// `prop` is the propagator that detected the failure when the
    /// consistency algorithm can report it ([`ConsistencyAlgorithm::last_failure`]);
    /// `None` when unknown or when no propagator was involved (decision wiped a
    /// domain, objective cut). `decision` is the decision (or refutation) whose
    /// node failed, `None` at the root.
    fn on_failure(&mut self, prop: Option<PropId>, decision: Option<&Decision>) {
        let _ = (prop, decision);
    }

    /// Opt-in for [`BranchingHeuristic::on_decision_impact`]. Measuring impacts
    /// costs O(#int vars) per node, so the solver does it only when this
    /// returns `true`. Read once at the start of each search call.
    fn wants_impacts(&self) -> bool {
        false
    }

    /// Called after every decision/refutation node has been propagated (only
    /// if [`BranchingHeuristic::wants_impacts`] returned `true`). `decision`
    /// is what was applied (check `kind`: the refutation of an `Assign`
    /// decision is reported as `DecisionKind::Remove`); `impact` measures the
    /// search-space reduction it caused.
    fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {
        let _ = (decision, impact);
    }

    /// Called by [`Solver::notify_restart`] (e.g. by a restart strategy
    /// between two runs). The solver never calls it on its own.
    fn on_restart(&mut self) {}
}

/// Why a search node failed (see [`SearchObserver::on_failure`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureCause {
    /// Applying the branching decision (or its refutation) emptied a domain;
    /// no propagation ran at this node.
    Decision,
    /// Enforcing the objective cut `obj < incumbent` failed (minimisation).
    ObjectiveCut,
    /// The node's fix-point failed. `prop` is
    /// [`ConsistencyAlgorithm::last_failure`] (`None` if the algorithm does
    /// not track it) and `name` the [`Propagator::name`] posted under that id.
    Propagation {
        prop: Option<PropId>,
        name: Option<&'static str>,
    },
}

/// One fixed integer variable of a snapshot ([`SearchObserver::on_snapshot`]):
/// `var = value`, fixed since search depth `depth` (`0` = root, never undone
/// by backtracking within the search).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedVar {
    pub var: VarId,
    pub value: i64,
    pub depth: u32,
}

/// Passive observer of the DFS search, installed with
/// [`Solver::set_observer`]. This is how `yanju-trace` records search traces
/// without `yanju-core` depending on it. All hooks default to no-ops.
///
/// **Depth**: the search depth of a node, i.e. the number of decisions /
/// refutations on the path from the root (root = 0). A refutation node has
/// the same depth as the decision node it replaces.
///
/// **Call protocol** (one search call = one `solve*` / `minimize*`):
/// 1. `on_search_start(store)` (variables as at entry).
/// 2. With [`SearchObserver::wants_domain_events`]: `on_var_fixed(0, ..)` for
///    every variable already fixed at entry.
/// 3. Root node: `on_propagation_start(0)`, `on_propagation_end(0, r)`, then
///    either `on_failure(0, cause)` or (domain events) the root's domain diff
///    (which includes the fixings of `solve_with_fixed`).
/// 4. Each decision / refutation node at depth `d`: `on_push(d, decision)`
///    (a refutation is reported as the negated decision: check
///    [`Decision::kind`]); if applying it fails, `on_failure(d, Decision)`;
///    otherwise `on_propagation_start(d)`, `on_propagation_end(d, r)` and
///    either `on_failure(d, cause)` or (domain events) the node's diff:
///    `on_domain_pruned(d, x, v)` for every value removed at this node,
///    followed, if `x` became fixed, by `on_var_fixed(d, x, value)`.
/// 5. After every successful node, with domain events only:
///    `wants_snapshot(node, d)` and, if it returns `true`,
///    `on_snapshot(node, d, fixed)`.
/// 6. `on_solution(d, objective, solution)` when every integer variable is
///    fixed (`objective` is the objective value when minimising).
/// 7. `on_pop(d)` each time the node at depth `d` is left by backtracking.
/// 8. `on_search_end(d, status, stats)` with the depth the search stopped at.
///    The solver then unwinds its remaining levels **without** `on_pop`
///    (cleanup, not search), so replaying the events ends in the state the
///    search stopped in (e.g. at the solution returned by `solve()`).
///
/// **Interrupted propagation**: when the time limit or the cancel flag
/// stops a fix-point midway (see [`ConsistencyAlgorithm::set_interrupt`]),
/// the node's `on_propagation_start(d)` is followed by neither
/// `on_propagation_end` nor `on_failure` nor domain events: the search stops
/// there and `on_search_end(d, ..)` comes next (the node is not a failure).
///
/// Root-level failures detected before propagation (a variable with an
/// empty domain, an inconsistent `solve_with_fixed` fixing) skip step 3,
/// exactly like [`BranchingHeuristic::on_failure`]. Failed nodes report no
/// domain events (their domains are inconsistent and discarded by the pop).
///
/// **Cost**: without an observer the search pays one predictable branch per
/// hook site. With one, each hook is a virtual call made on the search-loop
/// boundary (never inside `fix_point`). Domain events are opt-in
/// ([`SearchObserver::wants_domain_events`], read once per search call):
/// when off, the solver does no per-node work besides the calls and never
/// allocates for the observer; when on, it compares every integer
/// variable's [`VarStamp`] once per node, walks the previous domain of each
/// changed variable, and keeps a copy of every domain (buffers reused
/// across search calls).
///
/// A panic in a hook unwinds like any other search panic: the solver's
/// unwind guard restores the state and the observer stays installed.
pub trait SearchObserver<S: StateManager>: Send {
    /// Opt-in for per-value domain events, fixed-variable events and
    /// snapshots. Read once at the start of each search call.
    fn wants_domain_events(&self) -> bool {
        false
    }
    /// A search call starts; `store` holds the variables as at entry.
    fn on_search_start(&mut self, store: &variables::VariableStore<S>) {
        let _ = store;
    }
    /// A decision (or refutation) node is opened at `depth`.
    fn on_push(&mut self, depth: u32, decision: &Decision) {
        let _ = (depth, decision);
    }
    /// The node at `depth` is left by backtracking.
    fn on_pop(&mut self, depth: u32) {
        let _ = depth;
    }
    /// (Domain events) `var` became fixed to `value` at a node of `depth`.
    fn on_var_fixed(&mut self, depth: u32, var: VarId, value: i64) {
        let _ = (depth, var, value);
    }
    /// (Domain events) `value` was removed from `var` at a node of `depth`.
    fn on_domain_pruned(&mut self, depth: u32, var: VarId, value: i64) {
        let _ = (depth, var, value);
    }
    /// The node's propagation (objective cut, then one fix-point) starts.
    fn on_propagation_start(&mut self, depth: u32) {
        let _ = depth;
    }
    /// The node's propagation ended with `result` (`Changed` / `NoChange`
    /// as reported by the fix-point; `Failure` is followed by
    /// [`SearchObserver::on_failure`] carrying the cause).
    fn on_propagation_end(&mut self, depth: u32, result: PropagResult) {
        let _ = (depth, result);
    }
    /// The node at `depth` failed.
    fn on_failure(&mut self, depth: u32, cause: FailureCause) {
        let _ = (depth, cause);
    }
    /// A solution was found at `depth`.
    fn on_solution(
        &mut self,
        depth: u32,
        objective: Option<i64>,
        solution: &variables::Assignment,
    ) {
        let _ = (depth, objective, solution);
    }
    /// (Domain events) Asked after every successfully propagated node;
    /// `node` is the number of nodes opened so far in this search call.
    /// Return `true` to receive [`SearchObserver::on_snapshot`].
    fn wants_snapshot(&self, node: u64, depth: u32) -> bool {
        let _ = (node, depth);
        false
    }
    /// (Domain events) Snapshot of the current node: every fixed integer
    /// variable with the depth at which it became fixed, sorted by id. The
    /// slice is a buffer reused by the solver: copy what you keep.
    fn on_snapshot(&mut self, node: u64, depth: u32, fixed: &[FixedVar]) {
        let _ = (node, depth, fixed);
    }
    /// The search call ends at `depth` (before the solver's cleanup unwind).
    fn on_search_end(&mut self, depth: u32, status: &SolveStatus, stats: &SolveStats) {
        let _ = (depth, status, stats);
    }
}

/// Search-space reduction caused by one decision, measured as the log of the
/// product of integer domain sizes (`Σ ln |D(x)|`) before the decision and
/// after its fix-point. This is the impact measure of P. Refalo,
/// "Impact-based search strategies for constraint programming", CP 2004,
/// <https://doi.org/10.1007/978-3-540-30201-8_41>.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionImpact {
    /// `Σ ln |D(x)|` at the parent node (before the decision was applied).
    pub log_size_before: f64,
    /// `Σ ln |D(x)|` after the decision's fix-point; `f64::NEG_INFINITY` when
    /// the node failed.
    pub log_size_after: f64,
    /// True if applying the decision or its fix-point failed.
    pub failed: bool,
}

impl DecisionImpact {
    /// Fraction of the search space removed, in `[0, 1]`:
    /// `1 - exp(after - before)`; `1.0` on failure.
    pub fn reduction(&self) -> f64 {
        if self.failed {
            return 1.0;
        }
        let r = 1.0 - (self.log_size_after - self.log_size_before).exp();
        if r.is_nan() {
            0.0
        } else {
            r.clamp(0.0, 1.0)
        }
    }
}

/// Runs the fix-point loop over a set of propagators.
/// See specs.md § Feature 2: Pluggable Propagation.
pub trait ConsistencyAlgorithm<S: StateManager>: Send + Sync {
    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>);
    fn fix_point(&mut self, sm: &mut S, store: &mut variables::VariableStore<S>) -> PropagResult;
    /// The propagator that caused the most recent `fix_point` to return
    /// `Failure`, if the algorithm tracks it. Default: `None` (unknown).
    /// Only meaningful right after a failing `fix_point` call.
    fn last_failure(&self) -> Option<PropId> {
        None
    }

    /// Hand back every propagator added so far, in insertion order, so
    /// [`Solver::add_property`](crate::Solver::add_property) can move them to
    /// a replacement algorithm. The algorithm is discarded right after, so
    /// its internal indexes need not be reset. Default: `None` (cannot hand
    /// them back — replacing the algorithm after constraints were posted then
    /// panics instead of silently dropping them).
    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> {
        None
    }
    /// Install the stop request the fix-point should poll (the solver's
    /// cancel flag and time-limit deadline). [`Solver`] calls it at the start
    /// of every search call, before the root fix-point. Default: ignored
    /// (the fix-point is then only stopped between search nodes).
    ///
    /// An implementation polls it with an [`InterruptPoll`] (cancel flag read on
    /// every revision, the clock at an adaptive interval of at most
    /// [`InterruptPoll::PERIOD`] revisions, about 1 ms) and, when it fires, abandons the fix-point: it returns
    /// `Failure`, and [`ConsistencyAlgorithm::interrupted`] reports the
    /// reason until the next `fix_point` call. Domains are then only
    /// partially propagated (every removal made is still sound). The next
    /// `fix_point` at that node (e.g. a second `solve()` after an
    /// interrupted root fix-point) must reach the full fix-point again:
    /// [`SimpleFixPoint`] revises everyone anyway,
    /// [`events::EventFixPoint`] compares its signatures with the current
    /// domains, and [`QueueFixPoint`] revises everyone after an interrupted
    /// or failed fix-point whose frame is still open. Wrappers must forward
    /// both methods explicitly.
    fn set_interrupt(&mut self, interrupt: Interrupt) {
        let _ = interrupt;
    }
    /// `Some(reason)` iff the most recent `fix_point` returned `Failure`
    /// because it was interrupted (not because the node is inconsistent).
    /// Default: `None` (never interrupted).
    fn interrupted(&self) -> Option<InterruptReason> {
        None
    }
}

// ---- Decision -----------------------------------------------------------

/// A branching decision: assign or remove a value from an integer variable,
/// or apply / refute an operation of a structured variable.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Decision {
    pub var_id: VarId,
    /// The value (`Assign`/`Remove`) or the operation's argument
    /// (`Refine`/`Refute`).
    pub value: i64,
    pub kind: DecisionKind,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DecisionKind {
    Assign,
    Remove,
    /// Operation `op` of the structured variable `var_id`, applied with
    /// [`StructVar::apply`]`(op, value, true, ..)`. Its refutation is
    /// `Refute(op)`.
    Refine(u32),
    /// Refutation of `Refine(op)`: [`StructVar::apply`]`(op, value, false, ..)`.
    Refute(u32),
}

impl Decision {
    /// The decision `var_id = value` on an integer variable.
    #[inline]
    pub fn assign(var_id: VarId, value: i64) -> Self {
        Decision {
            var_id,
            value,
            kind: DecisionKind::Assign,
        }
    }

    /// The decision `var_id != value` on an integer variable.
    #[inline]
    pub fn remove(var_id: VarId, value: i64) -> Self {
        Decision {
            var_id,
            value,
            kind: DecisionKind::Remove,
        }
    }

    /// The opposite branch of this decision, on the same variable and value:
    /// `Assign` and `Remove` swap, and so do `Refine(op)` and `Refute(op)`.
    #[inline]
    pub fn negated(&self) -> Decision {
        Decision {
            var_id: self.var_id,
            value: self.value,
            kind: match self.kind {
                DecisionKind::Assign => DecisionKind::Remove,
                DecisionKind::Remove => DecisionKind::Assign,
                DecisionKind::Refine(op) => DecisionKind::Refute(op),
                DecisionKind::Refute(op) => DecisionKind::Refine(op),
            },
        }
    }
}

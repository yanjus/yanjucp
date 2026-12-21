# Architecture

## Crate dependency graph

```text
layer 0   yanju-core
layer 1   yanju-propagators   yanju-search   yanju-trace
layer 2   yanju-apps   yanju-mining   yanju-bridges   yanju-extensions
layer 3   yanju-web

yanju-propagators -> core
yanju-search      -> core
yanju-trace       -> core
yanju-apps        -> core, propagators, search
yanju-mining      -> core, propagators, search        (LGPL-2.1-or-later)
yanju-bridges     -> core, propagators, search, trace
yanju-extensions  -> core, trace
yanju-web         -> core, trace, bridges
```

Normal dependencies, from each `Cargo.toml`:

| Crate | Depends on |
|-------|-----------|
| yanju-core | (no workspace crate) |
| yanju-propagators | core |
| yanju-search | core (propagators only as a dev-dependency) |
| yanju-trace | core |
| yanju-extensions | core, trace |
| yanju-apps | core, propagators, search |
| yanju-mining | core, propagators, search |
| yanju-bridges | core, trace, propagators, search |
| yanju-web | core, trace, bridges |

`yanju-core` defines every trait the others implement (`Propagator`,
`ConsistencyAlgorithm`, `BranchingHeuristic`, `SearchObserver`,
`StateManager`, `StructVar`) and knows none of them. `yanju-trace` records a
search through `SearchObserver`, so the core does not depend on it.
`yanju-mining` is the only LGPL crate; the generic pieces it needs live in the
MIT/Apache crates ([licensing.md](licensing.md)).

## Solver

`Solver<S: StateManager>` ([`solver.rs`](../../crates/yanju-core/src/solver.rs))
owns:

- `sm: S`, the state manager,
- `store: VariableStore<S>`, all variables,
- `consistency: Box<dyn ConsistencyAlgorithm<S>>` (default `QueueFixPoint`),
- `branching: Box<dyn BranchingHeuristic<S>>`,
- `config: SolveConfig`, an optional cancel flag, an optional observer.

The state manager is a compile-time parameter; the consistency algorithm and
heuristic are trait objects chosen at run time. Dynamic dispatch happens once
per propagator revision and once per node (heuristic), never inside a
propagator's filtering loop.

All `solve*` / `minimize*` methods share one DFS engine
(`Solver::search`): root fix-point, then for each node ask the heuristic for
a decision, `push`, apply, run one fix-point (with the objective cut first
when minimising), recurse, `pop`, apply the refutation. A node where the
heuristic returns `None` is a solution. A `SearchGuard` pops back to the entry
level on every exit path, including panics.

## State managers: trail vs copy

[`state.rs`](../../crates/yanju-core/src/state.rs). Every reversible cell is an
`Arc`-shared, interior-mutable allocation (`Relaxed` atomics) co-owned by the
variable and the manager, so there is no `unsafe` code in yanju-core
(`#![forbid(unsafe_code)]`) and drop order never matters.

| | `TrailingStateManager` | `CopyingStateManager` |
|-|------------------------|-----------------------|
| `push` | record the trail lengths (a checkpoint) | clone every registered cell into a snapshot |
| write | save `(cell, old value)` once per level per cell (level stamp; words of `RevWords` individually) | plain write; domains are registered on their first mutation above level 0 |
| `pop` | unwind the trail to the checkpoint | write the snapshot back |
| cost | O(#modifications) per level | O(#registered cells) per level |

Reversible building blocks: `ReversibleInt/Bool/Usize` (from
`make_reversible_*`), `RevWords` (word arrays), `RevSparseSet`,
`RevTriPartition` (included / possible / excluded), and in yanju-propagators
`ReversibleSparseBitSet`. `StateManager::frame_token(level)` identifies an
open frame; heuristics (`StaticOrder`) and `QueueFixPoint` use it to cache
facts valid while a frame stays open.

Domain cells are saved by code that recovers the concrete built-in manager by
`TypeId`; a third-party `StateManager` does not get domain reversibility
(see [invariants.md](invariants.md)).

## Domains

[`domain.rs`](../../crates/yanju-core/src/domain.rs). A `Domain` is an
activity bitmap (`SmallVec<[u64; 4]>`, 256 values inline) over an immutable
universe plus a `(min, max, size)` cache:

- **Bitset** universe: the numeric span, bit `i` = `offset + i`, span at most
  2^24;
- **Discrete** universe: a sorted shared `Arc<[i64]>`, bit `i` = rank `i`, at
  most 2^20 values of any span.

`DomainStorage::Auto` (default of `from_values`) picks the cheaper one; ranges
are always Bitset. **Lazy bounds**: only the bits between the cached `min`
and `max` are meaningful, so bound updates, `assign` and emptying move the
cache without touching words, and the trail saves only the triple for them.
The Bitset hot paths are monomorphised, with the Discrete arm out of line.
The serde format of dense domains is fixed (old `.cptrace` files and
snapshots must decode).

`PropagResult { Changed, NoChange, Failure }` is the result of every domain
operation and propagator call. Failure is an ordinary outcome; it allocates
nothing.

## Variables and the store

[`variables.rs`](../../crates/yanju-core/src/variables.rs). `VariableStore<S>`
holds `IntVar`s (a `Domain` cell plus a `VarStamp`), `SetVar`s,
`SequenceVar`s and `Box<dyn StructVar<S>>`. Ids are `VarId(u32)`; structured
ids carry `VarId::STRUCT_TAG`. `VarStamp` changes on every effective domain
change, including restores on `pop`; structured variables expose a monotone
`changes()` counter and per-kind `event_count(mask)`.

`StructVar` is the extension point for variable kinds defined outside the
core: its state uses the manager's reversible primitives, decisions on it are
`DecisionKind::Refine(op)` / `Refute(op)` applied by `StructVar::apply`, and
`all_fixed()` includes it. `SeqVar` (yanju-core) and the pattern variables
(yanju-mining) are `StructVar`s. `struct_and_ints_mut` gives a split borrow
of one structured variable and the integer variables.

## Fix-point and events

`ConsistencyAlgorithm<S>`: `add_propagator`, `fix_point`, and the optional
`last_failure`, `take_propagators` (for `add_property`), `set_interrupt`,
`interrupted`.

**`QueueFixPoint`** (default, [`queue.rs`](../../crates/yanju-core/src/queue.rs)):

- The store keeps a *write log*: every mutable access to an integer or
  structured variable appends its id. It is drained at the start of a
  fix-point and after each revision, filtered by `VarStamp` / `changes()` so
  an access that wrote nothing wakes nobody.
- Each variable has a watch list built from `Propagator::scope()`; a written
  variable enqueues its watchers. An idempotent propagator is not re-queued by
  its own writes. Empty-scope propagators run at every fix-point.
- After a `pop`, the restored state is one where a complete fix-point was
  reached, so nothing is queued. A full revision of every propagator happens
  only when that does not hold (first call; popping below the lowest frame
  with a complete fix-point; after an interrupted or failed fix-point whose
  frame is still open; after writes no fix-point saw).
- Models with at most `SWEEP_MAX_PROPAGATORS` (8) propagators are swept
  instead of queued.
- Known cost: a split borrow or a set / sequence variable write triggers a
  scan of the watched counters (O(#variables)).

**`EventFixPoint`** ([`events.rs`](../../crates/yanju-core/src/events.rs)):
event kinds `KERNEL`, `REMOVAL`, `FRONTIER`, `COVER`, `SUPPORT`, `FIX`
(`ALL` = all). A propagator declares `subscriptions()`; it is revised only
when a subscribed event count of a structured variable in its scope, or the
stamp of an integer variable in its scope, changed since its last revision.
`QueueFixPoint::with_event_skip()` applies the same filter inside the queue.

**`SimpleFixPoint`**: every propagator once, then repeat while anything
changes.

**AC-3 / AC-2001 / AC-4 / AC-6** (yanju-propagators): the shared module
`sched.rs` builds the variable → propagators index from scopes and detects
changes by snapshotting domain sizes of the reviser's scope before each
revision. A `Changed` revision that shows no size change on a scope integer
variable, or an empty scope, wakes everyone. Propagators that declare
`is_stateless()` are skipped at fix-point entry when no scope `VarStamp`
changed since the last successful fix-point.

**`ArcNetwork`** (yanju-propagators, `arc_network.rs`): a propagator that
opts in through `Propagator::arcs()` (an `ArcRevise`, today only `BinaryAc`)
is scheduled as two arcs `(c, side)` in one FIFO with in-queue flags; the
other propagators are queued as by `PropFifo`, interleaved with the arcs.
`nary/` holds `NaryAc` (GAC3, GAC2001, GAC-schema, STR2 / STR-N) over a
`NaryRelation`; the `CpModel` kinds `GacTable` / `GacNegativeTable` map to it
(code 0 to `Table` / `NegativeTable`) in `yanju-bridges/src/native.rs`.

**Interruption** ([`interrupt.rs`](../../crates/yanju-core/src/interrupt.rs)):
the solver passes an `Interrupt` (cancel flag + deadline) to the algorithm
before each search call; `InterruptPoll::tick` reads the flag every revision
and the clock at an adaptive interval (≤ 1024 revisions, target 1 ms). An
interrupted fix-point returns `Failure` and reports the reason through
`interrupted()`; the solver turns that into `Timeout` / `Unknown`, never
`Unsat`.

**Counters**: with the `instrument` feature, `yanju_core::counters` counts
bitset intersections, supports, projections and similar events
(process-wide atomics, for experiments). Without the feature the calls
compile to nothing.

## Propagator lifecycle

1. **Construction** (user code): `X::new(PropId(k), ...)`. Propagators that
   own reversible state take the state manager (`Table::new(.., sm)`,
   `ReversibleSparseBitSet::new(.., sm)`) or receive it through
   `Solver::state_manager_mut()`.
2. **Posting**: `Solver::add_constraint(p)` at depth 0 reads `id()`,
   `scope()` and `name()` once (cold path: `constraint_scopes()`, failure
   names) and hands the box to the consistency algorithm, which reads
   `scope()`, `is_idempotent()`, `is_stateless()` and `subscriptions()` once
   to build its indexes.
3. **First fix-point**: the root fix-point revises every propagator once.
4. **Revisions**: `propagate(&mut sm, &mut store)` is called whenever the
   algorithm decides the propagator may prune. It reads domains, writes
   through `IntVar::{remove, assign, update_min, update_max}` (or the
   structured variable's methods) with `sm`, and returns the combined
   `PropagResult`. A `Failure` stops the fix-point; `last_failure()` reports
   the id, which reaches `BranchingHeuristic::on_failure` (dom/wdeg) and the
   observer's `FailureCause::Propagation { prop, name }`.
5. **Backtracking**: on `pop`, domains and the propagator's reversible state
   are restored by the state manager; plain fields are not, which is why a
   propagator keeping information across nodes in plain fields must not
   declare a non-empty scope under `QueueFixPoint` unless that information is
   only a cache (see [invariants.md](invariants.md)).
6. **Replacement**: `Solver::add_property` moves every posted propagator to
   the new algorithm via `take_propagators`, in posting order.

## Search-side hooks

- `BranchingHeuristic`: `next_decision`, plus feedback `on_failure`,
  `on_decision_impact` (opt-in via `wants_impacts`), `on_restart`.
- `SearchObserver`: `on_search_start`, `on_push`, `on_pop`,
  `on_propagation_start/end`, `on_failure`, `on_solution`, opt-in domain
  events (`on_var_fixed`, `on_domain_pruned`), snapshots
  (`wants_snapshot` / `on_snapshot`), `on_search_end`. Without an observer the
  search pays one branch per hook site; with one, each hook is a virtual call
  on the search-loop boundary. The full call protocol is documented on the
  trait in [`lib.rs`](../../crates/yanju-core/src/lib.rs).
- Manual node API: `push_node`, `apply`, `propagate`, `pop_node`, `depth`,
  used by `yanju_search::and_or_search` and custom drivers.

## Threads

`Solver` is `Send + Sync`; a `(StateManager, VariableStore)` pair must be
driven by one thread at a time. Parallel search gives every worker its own
solver: `PortfolioSolver` builds one per configuration on scoped threads and
stops losers with a shared `AtomicBool`. The async runtime (Tokio) is used
only by yanju-web and the trace broadcast channel; solves run on
`spawn_blocking`.

## Further reading

- [design/fixpoint-investigation.md](design/fixpoint-investigation.md): why
  `QueueFixPoint` is the default, and its soundness argument.
- [design/patternvar.md](design/patternvar.md): structured variables for
  pattern mining.
- [design/seqvar.md](design/seqvar.md): the `SeqVar` port and its differences
  from MaxiCP.
- [design/basic-constraints.md](design/basic-constraints.md): constraint
  survey against MaxiCP and OscaR.

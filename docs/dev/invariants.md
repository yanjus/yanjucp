# Invariants

Rules every change to the solver core, the propagators and the search must
keep. Breaking one usually produces wrong answers (missed propagation,
missed solutions) rather than a crash, and the tests catch it only if they
exercise the right configuration. Each rule names where it is enforced or
tested.

## Propagation hot path

- **`PropagResult`, not `Result`.** Domain operations and propagators return
  `PropagResult { Changed, NoChange, Failure }`. `Failure` is a normal
  outcome (an empty domain means backtrack) and must not allocate.
- **Failure, not panic.** An empty domain, a conflicting assignment, an
  overflowing bound or malformed constraint data (negative durations,
  mismatched lengths) yields `Failure`. A panic signals a programming error
  only.
- **No allocation inside `propagate`** in the steady state: scratch buffers
  are sized at construction or on the first call and reused. Tests pin
  allocation counts (`yanju-core/tests/observer_alloc.rs`).
- **No `Rc` / `RefCell`** in the solver: everything is
  `Send + Sync + 'static`.
- **No `Box<dyn>` dispatch inside a filtering loop.** Virtual calls happen at
  the fix-point boundary (one per revision) and at the search-loop boundary
  (heuristic, observer), never per value.
- **Overflow.** Combine bounds with `checked_*` or in `i128`, then saturate;
  never wrap.

## Domains

- **Storage is invisible to propagators.** Never assume
  `value = offset + bit index`, never use `max - min + 1` as a cardinality, never
  allocate O(max - min): a `Discrete` domain can span the whole `i64` range
  with three values. Walk values with `next_value` / `prev_value` / `iter`,
  test with `contains`. Bound updates may land in holes.
- **Lazy bounds.** Bits outside the cached `[min, max]` are stale and must not
  be read.
- **Hot paths stay monomorphic.** The Bitset paths of `domain.rs` dispatch once
  (`with_universe!`) with the Discrete arm out of line; a storage test inside
  them measurably slows dense search.
- **Wire format.** Dense encodings must stay byte-identical (old `.cptrace`
  files and snapshots decode); decoding untrusted input validates and never
  pre-allocates from an announced length.
- **Caps.** Bitset span ≤ 2^24 (`MAX_DOMAIN_WIDTH`), Discrete cardinality ≤
  2^20 (`MAX_DISCRETE_CARDINALITY`). Constructors return an empty domain or
  `None`, never a huge allocation.

## State

- **`push()` / `pop()` are exact inverses**, on both managers, for domains,
  reversible primitives, `RevWords` and every structure built on them
  (`yanju-core/tests/proptest_state.rs`).
- **`pop()` on an empty trail** is a `debug_assert!` in debug builds and a
  no-op in release (`Solver::pop_node` at depth 0 likewise).
- **Only the two built-in state managers work.** Domain cells are saved by
  code that recognises `TrailingStateManager` / `CopyingStateManager` by
  `TypeId`; another `StateManager` implementation compiles but does not undo
  domain changes. Wrap a built-in manager instead of implementing the trait.
- **One thread per `(StateManager, VariableStore)` pair** at a time. Parallel
  search gives each worker its own solver.
- **State that must survive backtracking correctly is reversible.** A
  propagator's incremental state lives in `make_reversible_*`, `RevWords`,
  `RevSparseSet`, `RevTriPartition` or `ReversibleSparseBitSet`. Plain fields
  are only caches whose content is recomputable.
- **Search unwinds.** Every `solve*` returns at the level it was entered,
  also on panic (`SearchGuard`). Constraints are posted at depth 0.
- **No `unsafe`** in yanju-core and yanju-mining (`#![forbid(unsafe_code)]`).

## Propagator contract

- **`scope()`.** Lists every variable whose domain `propagate` reads. The
  queue (`QueueFixPoint`, `EventFixPoint`) and AC-x algorithms wake a
  propagator with a non-empty scope only when a scope variable changes. A
  propagator with a non-empty scope modifies only integer variables of its
  scope (the AC-x change detection relies on it). Empty scope = "unknown":
  revised at every fix-point and woken by everything.
- **No hidden dependencies under `QueueFixPoint`.** A scoped propagator is
  revised only when a scope variable changed since its last revision. It
  must not prune more because of state kept in plain fields across nodes, or
  because of variables outside its scope. Such a propagator needs an empty
  scope (or `SimpleFixPoint`).
- **`is_idempotent()`** is `true` only if one call reaches the propagator's
  own fix-point. A wrong `true` causes missed propagation; a wrong `false`
  only costs revisions.
- **`is_stateless()`** (default `false`) is `true` only if `propagate` depends
  solely on the current domains of the integer variables of a non-empty
  scope: no internal state that influences pruning, no reads of set,
  sequence or structured variables. A wrong `true` lets the AC-x skip a
  propagator that should prune.
- **`subscriptions()`** includes every structured-variable event kind the
  propagator depends on (default: all).
- **Wrappers forward** `scope`, `is_idempotent`, `is_stateless`,
  `subscriptions`, and for consistency algorithms `set_interrupt` /
  `interrupted` / `take_propagators`, explicitly.
- **Repeated variables.** A variable may occur several times in a scope;
  filtering stays sound (the stated strength may then be weaker).
- **Ids.** `VarId` and `PropId` are `u32`. Integer, set and positional-sequence
  ids are separate index spaces; structured ids carry `VarId::STRUCT_TAG`.

## Structured variables

- All reversible state uses the store's `StateManager` primitives.
- `changes()` grows on every effective domain reduction (also one ending in
  failure) and never decreases; it is not trailed. `event_count(mask)` is
  monotone per event kind.
- A propagator reading or writing a structured variable lists it in its scope
  and is never stateless.
- `all_fixed()`, the solution test, includes structured variables.

## Search

- **`next_decision` returns `None` exactly when every variable to decide is
  fixed.** `None` with unfixed integer variables is a `debug_assert!` failure
  in debug builds and ends the search with `Unknown` in release.
- **Interruption is not inconsistency.** An interrupted fix-point returns
  `Failure` and reports the reason through `interrupted()`; the solver never
  turns it into `Unsat`, and the next fix-point at that node must reach the
  full fix-point again.
- **Limits are budgets.** Strategies treat the solver's node and time limits
  as totals across runs and restore the solver config, also on panic.
- **Observers are passive.** Installing an observer must not change the
  search (same nodes, same solutions); without one, the search loop does no
  observer work and allocates nothing for it.

## Process-wide switches

`yanju_propagators::set_dense_mode` and the pattern ablation switches of
`yanju_mining::pattern::ablation` are process-wide. They exist for experiment
binaries that build one configuration at a time; libraries and concurrent
solvers must not use them.

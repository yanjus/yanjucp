# YAnJu CP Solver

> **YAnJu** = *Yet ANother JUstified* constraint solver.
>
> This document describes the code as it is. Features that are specified but not implemented yet are kept and marked **Planned** (or "Status: planned (not implemented)"). The user and developer guides in `docs/` describe the same code in more detail; where they and this document disagree, the code decides. Agent rules in `AGENT.md`.
>
> A research-grade constraint programming platform in Rust with pluggable propagation, a model editor, a one-way GUI model builder, and a trace-based debugger.

## Overview

**Problem**: Many existing CP solvers (MaxiCP, Oscar, Gecode) excel at their core mechanisms but are isolated ecosystems. Switching between trailing-based and copy-based state management, or extending into CP×Learning territory, requires rebuilding from scratch. Researchers lack a unified platform to compare mechanisms, compose propagators, plug in ML-guided components, and inspect solver behaviour in depth — all in one environment.

**Users**:
- PhD students and researchers at AIA-UCLouvain and the broader CP community
- Practitioners building VRP, scheduling, and routing solutions who want to experiment with propagation and search
- ML+CP researchers exploring hybrid approaches (CP4Learning, data mining at model/search level)

**Success criteria**: A researcher can write a model in the Rust DSL, swap propagation algorithms with one line (`add_property`), visualize the search trace, plug in a custom ML-guided heuristic, and replay the trace from any snapshot — all in the same environment. All three user groups can reach this state without building the solver from scratch themselves.

---

## Scope

### In scope
- **Native Rust core**: trait-based state management (trailing + copy-based), generic over `StateManager`; integer, Boolean, set, positional sequence (`SequenceVar`), insertion-based sequence (`SeqVar`) and structured (`StructVar`) variables.
- **Pluggable propagation**: fix-point algorithms chosen at run time with `add_property`: `QueueFixPoint` (default), `SimpleFixPoint`, `EventFixPoint` (yanju-core) and `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` (yanju-propagators); the textbook arc-consistency algorithms AC-3, AC-4, AC-6 and AC-2001 for binary constraints, chosen per constraint; a catalogue of propagators.
- **Pluggable search**: built-in heuristics + custom heuristic injection via trait; DFS, restarts, LNS, portfolio, static order, AND/OR search.
- **Solver bridge layer**: a serializable `CpModel` IR run by the native backend and by MaxiCP 1.0.0, OscaR 4.0.0 (JVM, through `j4rs`) and Gecode 6.x (C++ shim compiled with `cc`), with validation, capability tables, limits, timeouts and panic handling.
- **Web platform**: `yanju-web` serves a single-page UI (JSON `CpModel` editor with live validation, one-way form builder generating JSON, trace debugger) plus `POST /api/solve`, `/api/validate`, `GET /api/kinds` and trace streaming. **Planned**: a Monaco editor for the Rust DSL and a drag-and-drop canvas builder (they need the sandboxing decision, open question 6).
- **Application libraries**: VRP / CVRPTW, routing, scheduling — models, `check_properties()` validators and solve helpers.
- **Constraint-based data mining**: `yanju-mining` (port of OscaR-ML: itemsets, sequences, episodes, pattern variables, optimal decision trees).
- **Python bindings**: `yanju-py` (PyO3, maturin, abi3 wheels for PyPI) over the `CpModel` IR and the native backend (Feature 11). **Planned**: Julia bindings through a C ABI.
- **Extension points**: CP4Learning interfaces in `yanju-extensions` (traits and types only; bodies are `todo!()`).
- **Parallel design**: all core types `Send + Sync`; portfolio solving on `std::thread::scope`. **Planned**: work-stealing search via Rayon.
- **GPU-friendly data representations**: `u32` ids, bitset domains, flat arrays. **Planned**: GPU kernels (design only).
- **Experiment/activity logging**: structured trace export (`.cptrace` files) for offline analysis.

### Out of scope (first implementation milestone)
- GPU kernel implementation (designed for, not built)
- Full MiniZinc compatibility (bridge possible later)
- Distributed solving across multiple machines
- Visual IDE beyond the web platform (no VS Code extension)
- Automated ML model training (extension points only)
- Cloud/multi-tenant deployment (local only)
- Sandboxed code execution security hardening (flagged as open question)

---

## Technical Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| Core solver | Rust (stable), edition 2021, MSRV 1.85 (`rust-version = "1.85"`, `resolver = "3"`, CI `msrv` job) | Memory safety, zero-cost abstractions, `Send+Sync` for parallelism, GPU-ready data layouts |
| Web backend | Rust + Axum 0.7 | Unified language, WebSocket support for live trace streaming |
| Web frontend | Vanilla JS + CSS ES modules embedded in `yanju-web` (no npm, no CDN, strict CSP). **Planned**: TypeScript + React | Zero build step, nothing external to load, works offline on lab servers |
| GUI builder | Form-based builder (vanilla JS). **Planned**: React Flow canvas | |
| Code editor | Textarea JSON editor (line numbers, live validation). **Planned**: Monaco with the Rust DSL once sandboxing is decided | |
| MaxiCP / Oscar bridge | JNI via the `j4rs` crate + an embedded Java glue class per solver | Both solvers run on the JVM; j4rs cannot pass Java lambdas, hence the glue |
| Gecode bridge | Hand-written `extern "C"` C++ shim compiled by `build.rs` with `cc` (no bindgen) | bindgen cannot usefully bind Gecode's C++ API (templates, exceptions) and needs libclang |
| CPU parallelism | `std::thread::scope` (portfolio). **Planned**: Rayon (work-stealing DFS) | Portfolio runs a few long, blocking, cancellable solver runs — scoped OS threads + a shared `AtomicBool` fit better than a pool. Rayon stays in `[workspace.dependencies]` for future work-stealing search; no crate uses it yet |
| Python bindings | PyO3 + maturin (abi3, CPython ≥ 3.10), in `bindings/python/` | Binds Rust directly (exceptions, classes, GIL release) without a C layer in between; maturin builds PyPI wheels |
| Async I/O | Tokio | WebSocket streaming, async web server |
| Property-based tests | `proptest` | Validate domain invariants, push/pop correctness |
| Benchmarks | `criterion` | Stable micro-benchmarks across consistency algorithms |
| Build system | Cargo workspace | Monorepo — one workspace, many crates |
| CI | GitHub Actions (`.github/workflows/ci.yml`) | fmt, clippy, build, test (stable and MSRV), proptest, bench compile check, bridge feature checks, real-solver bridge tests |
| Packaging | Python: wheels for PyPI (`yanju`) built in CI, published by the user. **Planned**: Docker image (web app) + crates.io (library crates). Today the Rust crates build from source | |

---

## Architecture

The platform is a Cargo workspace with clearly separated crates. The web application connects to the Rust core through a local Axum server (`yanju-web`), which also serves the single-page frontend (vanilla JS, embedded in the binary). Crate dependencies are listed in `docs/dev/architecture.md`.

```
rust-cp-platform/
├── crates/
│   ├── yanju-core/          # Traits, solver, state managers, domains, variables, fix-point engines
│   ├── yanju-propagators/   # engines, textbook binary AC-3/4/6/2001, constraint catalogue, SeqVar constraints
│   ├── yanju-search/        # Heuristics, DFS/restarts/LNS/portfolio, static order, AND/OR search
│   ├── yanju-bridges/       # CpModel IR, native backend, MaxiCP/OscaR (JVM) and Gecode (C++) bridges
│   ├── yanju-apps/          # VRP / CVRPTW, routing, scheduling libraries
│   ├── yanju-trace/         # Trace events, .cptrace files, snapshots, replay, TraceObserver
│   ├── yanju-extensions/    # CP4Learning extension-point traits (interfaces only)
│   ├── yanju-mining/        # Pattern mining + optimal decision trees (OscaR-ML port, LGPL-2.1+)
│   └── yanju-web/           # Axum HTTP + WebSocket server; embedded SPA in static/
├── bindings/
│   └── python/              # yanju-py: PyO3 module + `yanju` Python package (maturin)
└── docs/                    # user and developer guides
```

**Planned**: a `web/` React frontend (`editor/` Monaco Rust DSL editor, `gui-builder/` React Flow canvas, `debugger/`) replacing the embedded SPA, and a top-level `examples/` directory. Today the examples live in the crates (next section).

### Examples

- N-Queens: `crates/yanju-apps/examples/n_queens.rs` (`cargo run --release --example n_queens -- 10`).
- VRP: `crates/yanju-apps/examples/vrp.rs`; SeqVar routing: `tsptw_seqvar.rs`, `darp_seqvar.rs`; report programs `vrp_exact_report.rs`, `vrptw_report.rs`, `vrptw_lns_report.rs`.
- Search reports: `crates/yanju-search/examples/heuristics_report.rs`, `lns_report.rs`; domain layout benchmark: `crates/yanju-core/examples/domain_layout_bench.rs`; mining CLI: `crates/yanju-mining/examples/mine.rs`, `pattern_bench.rs`.
- **Planned**: a scheduling example.

### Data flow

```
┌─────────────────────────────────────────────────────┐
│           Browser (vanilla JS single-page app)       │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   JSON    │  │   Builder    │  │   Debugger   │  │
│  │  Editor   │  │ (JSON-gen)   │  │  (trace UI)  │  │
│  └─────┬─────┘  └──────┬───────┘  └──────┬───────┘  │
│        │ HTTP POST      │ JSON push        │ WS recv  │
└────────┼───────────────┼──────────────────┼──────────┘
         │               │                  │
┌────────▼───────────────▼──────────────────▼──────────┐
│                Axum Web Server (yanju-web)            │
│   /api/solve, /api/validate, /api/kinds (CpModel)     │
│   /trace/stream (WS) → broadcast TraceEvents          │
└───────────────────────────┬───────────────────────────┘
                            │ NativeBackend (yanju-bridges)
┌───────────────────────────▼───────────────────────────┐
│       yanju-core + yanju-propagators + yanju-search    │
│   Solver<S: StateManager>  ←  ConsistencyAlgorithm    │
│   + Propagators            ←  BranchingHeuristic      │
│   + SearchObserver → yanju-trace TraceObserver/Tracer │
└──────────┬────────────────────────────────────────────┘
           │ optional (same CpModel)
┌──────────▼────────────────────────────────────────────┐
│                  yanju-bridges                         │
│   MaxiCpBridge (JNI)  |  OscarBridge (JNI)            │
│   GecodeBridge (C++ shim via cc)                      │
└───────────────────────────────────────────────────────┘
```

The Solver emits search events through the `SearchObserver<S>` trait defined in `yanju-core` (`Solver::set_observer`); `yanju_trace::TraceObserver` implements it and records into a `SharedTracer` (batched, snapshots with per-variable depths), so `yanju-core` does not depend on `yanju-trace`. The `Tracer` broadcasts events on a `tokio::sync::broadcast` channel that `yanju-web` forwards to WebSocket clients. `SolveConfig::trace_enabled` is advisory (tells a runner to attach an observer); `snapshot_interval`/`snapshot_buffer_size` are read by `TraceObserver::from_config`. The bridges do not produce traces.

**Code is canonical.** The GUI builder generates the model text and pushes it into the editor. Editing the text does not update the GUI. This is the explicit design choice for reliability. The model text is a JSON `CpModel`. **Planned**: Rust DSL source as the model text.

---

## Features (Detailed)

### Feature 1: Core Solver (`yanju-core`)

**What it does**: Defines the fundamental Rust traits, the solver, state managers, domains and variables. Every other crate depends on this. `#![forbid(unsafe_code)]`: zero `unsafe` in `yanju-core` (`yanju-bridges` is the only crate with hand-written `unsafe`: the Gecode FFI and one `libc` call; `yanju-py` contains only the `unsafe` that the PyO3 macros generate).

**Key traits** (as implemented):

```rust
/// State restoration mechanism — trailing or copy-based.
/// Generic parameter used at compile time throughout the solver.
pub trait StateManager: Sized + Send + Sync + 'static {
    type ReversibleInt: ReversiblePrimitive<i64>;
    type ReversibleBool: ReversiblePrimitive<bool>;
    type ReversibleUsize: ReversiblePrimitive<usize>;

    fn push(&mut self);            // save checkpoint
    fn pop(&mut self);             // restore last checkpoint
    fn level(&self) -> usize;      // current depth
    /// Identity of the open frame at `level` (minted by `push`, never reused after `pop`;
    /// `None` above the current level). Default `None` for every level: StaticOrder then
    /// rescans from index 0 and QueueFixPoint revises everyone at every fix-point. Both
    /// built-in managers implement it.
    fn frame_token(&self, level: usize) -> Option<u64> { None }
    fn make_reversible_int(&mut self, initial: i64) -> Self::ReversibleInt;
    fn make_reversible_bool(&mut self, initial: bool) -> Self::ReversibleBool;
    fn make_reversible_usize(&mut self, initial: usize) -> Self::ReversibleUsize;
}

pub trait ReversiblePrimitive<T: Copy>: Send + Sync {
    fn get(&self) -> T;
    fn set(&mut self, val: T, sm: &mut impl StateManager);
}

pub trait Variable<S: StateManager>: Send + Sync {   // implemented by IntVar
    fn is_fixed(&self) -> bool;
    fn size(&self) -> usize;        // domain cardinality
    fn id(&self) -> VarId;
}

pub trait Propagator<S: StateManager>: Send + Sync {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult;
    fn name(&self) -> &'static str;
    fn id(&self) -> PropId;
    fn is_idempotent(&self) -> bool { false }
    /// Variables this propagator constrains. Default `&[]` = "unknown".
    fn scope(&self) -> &[VarId] { &[] }
    /// Event kinds (yanju_core::events bit mask) of the structured variables of the scope that
    /// can make it prune; compared with `StructVar::event_count(mask)` by EventFixPoint and
    /// QueueFixPoint::with_event_skip. Default `events::ALL`.
    fn subscriptions(&self) -> u32 { events::ALL }
    /// Opt-in (default false): promises `propagate` depends ONLY on the domains of the
    /// integer vars of a non-empty `scope()` (no internal/reversible state, no set/sequence
    /// reads). Lets the yanju-propagators engines skip it at fix-point entry if no scope var changed.
    fn is_stateless(&self) -> bool { false }
}

pub trait BranchingHeuristic<S: StateManager>: Send + Sync {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision>;

    // Optional feedback hooks — all default to no-ops; the solver never
    // allocates to call them:
    fn on_failure(&mut self, prop: Option<PropId>, decision: Option<&Decision>) {}
    fn wants_impacts(&self) -> bool { false }            // opt-in, costs O(#int vars)/node
    fn on_decision_impact(&mut self, decision: &Decision, impact: DecisionImpact) {}
    fn on_restart(&mut self) {}                           // only called by Solver::notify_restart
}

pub trait ConsistencyAlgorithm<S: StateManager>: Send + Sync {
    fn add_propagator(&mut self, p: Box<dyn Propagator<S>>);
    fn fix_point(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult;
    /// Propagator behind the most recent failing `fix_point` (default `None`).
    fn last_failure(&self) -> Option<PropId> { None }
    /// Hand back every posted propagator in posting order (used by `Solver::add_property`
    /// to move them to a new algorithm). Default `None`.
    fn take_propagators(&mut self) -> Option<Vec<Box<dyn Propagator<S>>>> { None }
    /// Install the stop request to poll (cancel flag + time-limit deadline); the Solver calls it
    /// at the start of every search call. Default: ignored.
    fn set_interrupt(&mut self, interrupt: Interrupt) {}
    /// `Some(reason)` iff the last `fix_point` returned `Failure` because it was interrupted
    /// (not because the node is inconsistent). Default `None`. Wrappers must forward both.
    fn interrupted(&self) -> Option<InterruptReason> { None }
}

// yanju_core::interrupt: Interrupt { cancel: Option<Arc<AtomicBool>>, deadline: Option<Instant> },
// InterruptReason::{Cancelled, Deadline} (cancel wins), InterruptPoll helper for algorithms:
// begin() / tick() per revision / fired(); cancel flag read EVERY tick, clock at an adaptive
// interval of at most InterruptPoll::PERIOD = 1024 ticks (target about 1 ms).

/// Search-space reduction caused by one decision: Σ ln|D(x)| before / after.
pub struct DecisionImpact { pub log_size_before: f64, pub log_size_after: f64, pub failed: bool }
impl DecisionImpact { pub fn reduction(&self) -> f64 /* in [0,1]; 1.0 on failure */ }
```

`SearchObserver<S>` (also in `yanju-core`) is the tracing hook; see Feature 6.

**`Propagator::scope()` contract** (relied on by the yanju-propagators engines and the default `QueueFixPoint`, `AGENT.md`, `docs/dev/invariants.md`): a propagator with a **non-empty** scope must only modify *integer* variables listed in its scope, and is woken only when a variable of its scope changes, so the scope must list every variable whose domain `propagate` reads (`QueueFixPoint` also sees writes outside the scope, through the store's write log); `&[]` means "woken by, and allowed to touch, everything" (revised at every fix-point and after every change). `Solver::add_constraint` reads the scope once (cold path); `Solver::constraint_scopes()` exposes `(PropId, &[VarId])` pairs so heuristics such as dom/wdeg can build var↔constraint maps.

**`Propagator::is_stateless()` contract** (`AGENT.md`): `true` lets the yanju-propagators engines (`PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep`) skip the propagator at fix-point entry when none of its scope variables changed since the end of the last successful fix-point (they revise every other propagator at least once per fix-point). Return `true` **only** if `propagate` is a function of the domains of the integer variables of a non-empty `scope()` alone (no internal or trailed state, no set/sequence variable reads); a wrong `true` means **missed propagation**. Wrappers must forward it. It is read once when the propagator is added. The default `QueueFixPoint` does not read it: like MiniCP / OscaR it revises a propagator with a non-empty scope only when a scope variable changed since its last revision (a backtrack restores a state where it was at its fix-point, reversible state included), and an empty-scope propagator at least once per fix-point. So a scoped propagator must not prune more because of plain (non-reversible) state carried across nodes or of variables outside its scope; such a propagator needs an empty scope or `SimpleFixPoint`. (Queueing every non-stateless propagator at every fix-point entry would make the queue cost what `SimpleFixPoint` costs, since almost no propagator declares `is_stateless`.)

**`VarStamp`**: `IntVar::stamp()` / `VariableStore::var_stamp(id)` give an O(1), allocation-free modification stamp (`epoch` + `version`), compared for equality only: equal stamps mean the domain had the same contents and was not modified in between. Every effective change bumps it, including `pop()` restores (stamps are deliberately **not** trailed, so a restored domain never looks unchanged) and `domain_mut()`. It backs skip-at-entry for stateless propagators and the observer's domain-event diffing.

**Interruptible fix-points**: before every search call the `Solver` installs `Interrupt::new(cancel_flag, deadline = start + time_limit_ms)` on the consistency algorithm. `SimpleFixPoint`, `QueueFixPoint`, `EventFixPoint` and the four yanju-propagators engines call `InterruptPoll::tick()` before every revision (cancel flag: one `Relaxed` load every revision; clock: adaptive, at most every `InterruptPoll::PERIOD` (1024) revisions, about every millisecond) and abandon the fix-point with `Failure` + `interrupted() = Some(reason)`; domains are then only partially propagated (every removal is still sound). The solver treats this as **not a failure** (no `on_failure`, no observer failure events, no impact report): the search stops with `Timeout` (deadline) / `Unknown` (cancel), or `Sat` if a solution was already found — **never `Unsat`**. This also covers the root fix-point. An interrupted fix-point leaves no debt: the next fix-point at the same node (a second `solve()` after an interrupted root fix-point, or `propagate()` again at a manual node) reaches the full fix-point (`QueueFixPoint` revises every propagator after an interrupted or failed fix-point whose frame is still open). `SolveStats::interrupted` is true whenever the search stopped before exhausting the tree (time / node limit, cancel), also when the status is `Sat`. The search loop reads the clock at least every 64 nodes (a node-count countdown); the fix-points poll it adaptively (see above).

**Search-hook semantics**:
- `on_failure(prop, decision)` fires whenever a node fails: root fix-point, a decision that empties a domain, failing propagation after a decision, or a failing objective bound cut. `prop` is `Some` only if the `ConsistencyAlgorithm` reports it via `last_failure()` (all built-in algorithms do); `decision` is `None` at the root.
- `on_decision_impact` is called after every decision/refutation node is propagated (refutation of an `Assign` is reported as `DecisionKind::Remove`), only when `wants_impacts()` is true (read once per search call).
- `on_restart` is invoked by `Solver::notify_restart()` (called by `RestartStrategy`), never by the solver on its own.

**Built-in `StateManager` implementations**:

- `TrailingStateManager`: trail stack; every reversible cell is `Arc`-shared (atomic primitives; atomic-backed `Domain`s with `Relaxed` ordering) between the variable and the manager, so no raw pointers and zero `unsafe`. `push()` records a checkpoint; `pop()` unwinds it. Domain trail saves raw words into a reusable buffer (cost O(words) per first touch per level). Recommended default — matches MaxiCP/Oscar semantics.
- `CopyingStateManager`: keeps a registry of the shared cells and clones them on `push()`; `pop()` restores. O(N) push/pop. Useful for restart-heavy strategies or shallow trees.
- Reversible building blocks: `ReversibleInt/Bool/Usize`, `RevWords` (reversible `u64` array, per-word trailing), `RevSparseSet`, `RevTriPartition`.
- Both managers are recovered from `S` by `TypeId`; a *third-party* `StateManager` gets a `debug_assert!` and **no domain reversibility** (closed-world contract documented in the `StateManager` rustdoc; open question 11). **Planned** (GitHub issue #6): a `save_domain`-style trait method so any manager can save domains.
- Thread-safety contract: `(sm, store)` must not be read on one thread while another mutates (torn reads possible, no UB). Parallel search gives every worker its own `Solver`.

**StateManager selection at model level (compile-time)**:

```rust
let mut solver = Solver::<TrailingStateManager>::new();
// or
let mut solver = Solver::<CopyingStateManager>::new();
```

**Variable types** (all generic over `S: StateManager`; variables live in `VariableStore<S>` and are referenced by `VarId` — `Solver::add_*_var` returns a `VarId`, not an `IntVar<S>` handle):

- `IntVar<S>` — integer variable; `Domain` (activity bitset + interval cache, see **Domain storage** below). `remove`, `assign`, `update_min`, `update_max`, `contains`. `Domain::from_range` wider than `MAX_DOMAIN_WIDTH` (2^24) yields an **empty** domain; use `try_from_range` (returns `None`). `Domain::from_values` is empty only when the set fits neither storage (`try_from_values` returns `None`). `Domain::next_value(v)` / `prev_value(v)` iterate values without scanning `[min, max]`.
- **Domain storage**: `DomainStorage { Bitset, Discrete, Auto }`; `Domain::storage()` reports the concrete one.
  - *Bitset*: bitmap over the numeric span `[offset, offset + 64·words)` (holes included), O(1) membership, span ≤ `MAX_DOMAIN_WIDTH` = 2^24 (2 MiB).
  - *Discrete*: immutable sorted `Arc<[i64]>` universe + activity bitmap indexed by **rank**; O(log n) membership, everything else (memory, iteration, bound updates, trail/copy saves) proportional to the number of values, not the span; ≤ `MAX_DISCRETE_CARDINALITY` = 2^20 values (universe ≤ 8 MiB, allocated once and shared by `Arc` with every clone, snapshot and `SetVar` bound; what the trail/copying manager saves is ≤ 2^14 activity words = 128 KiB). Ranks never leak: iteration, bounds, `next_value`/`prev_value`, every mutator and every propagator see real `i64` values (bound updates may land in holes of the universe).
  - *Auto* (**the default**) is what `from_range`, `from_values`, `try_from_values` and the `From` impls use: Bitset when the span is ≤ 256 values (inline, no heap) or when `⌈width/64⌉ ≤ card + ⌈card/64⌉` (the Bitset payload is no larger than the Discrete one, i.e. density ≥ ~1/64); Discrete otherwise; whichever fits when only one does; rejected when neither fits. A range is always dense, hence **always a Bitset**, so `ModelLimits` (width-based) is exact for `CpModel`, whose variables are ranges. A sparse set with a span above 2^24 (e.g. `from_values(&[0, 10^12])`) is Discrete. A `from_values` set with span > 256 and density < ~1/64 (e.g. `from_values(&[0, 1000])`) serialises as the Discrete envelope below. `Debug` prints storage, size, bounds and at most 16 values.
  - Explicit constructors: `Domain::try_from_values_with_storage(&[i64], DomainStorage)` and `Domain::try_from_intervals_with_storage(&[(lo, hi)], DomainStorage)` (union of intervals; a Bitset is filled word by word, never value by value). Forced storages return `None` when their cap is exceeded.
  - Wire format (serde, also bincode): Bitset domains use the dense `{bits, offset}` encoding, fixed **byte for byte** so old snapshots decode; Discrete uses the reserved `offset = i64::MAX` with `bits = [TAG "RCPDISC1", n, universe (two's-complement u64) × n, ⌈n/64⌉ activity words]` (unambiguous: a valid dense encoding at that offset can only have bit 0 set). Decoding validates (`TryFrom`: counts, strictly increasing universe, no activity bit past the universe or past `i64::MAX`, dense width ≤ 2^24) and never buffers more than `2 + 2^20 + 2^14` words, whatever length the input announces. No in-tree file format persists a `Domain` (`.cptrace` stores events and assignments).
  - Reversibility: both state managers save/restore only activity words + `(min, max, size)` (universe immutable); stamps (`VarStamp`) behave as for Bitsets; the trail stays allocation-free after warm-up (tested). Run `cargo run --release -p yanju-core --example domain_layout_bench` for the layout trade-offs.
- `BoolVar<S>` — alias for `IntVar<S>` with domain `{0, 1}`.
- `SetVar<S>` — lower-bound (must-be-in) and upper-bound (may-be-in) `Domain`s; `include`/`exclude`.
- `StructVar<S>` — extension point for variable kinds defined outside the integer core (pattern variables in yanju-mining, `SeqVar`): stored in `VariableStore` (`add_struct_var`), ids tagged with `VarId::STRUCT_TAG` (never alias integer ids), a monotone `changes()` counter drives scheduling (and `event_count(mask)`, monotone per-kind event counts for `Propagator::subscriptions`; default `changes()`), decisions are `DecisionKind::Refine(op)` / `Refute(op)` applied by `StructVar::apply`; `all_fixed()` (the solution test) includes them. Design: `docs/dev/design/patternvar.md`.
- `SeqVar<S>` — insertion-based sequence variable (MaxiCP `CPSeqVar`, routing and sequencing) as a `StructVar`, created with `SeqVar::new(n, start, end, sm)` or `yanju_propagators::seqvar::add_seq_var(&mut solver, n, start, end)`: members `start -> .. -> end`, nodes required / possible / excluded, possible-edge graph with insertion counters; `insert`, `exclude`, `require`, `not_between`; decision ops `OP_INSERT` / `OP_REQUIRE`; branching `yanju_search::SeqFirstFail`, `SeqCheapestInsertion` and `SeqRoutingInsertion` (several routes). Constraints in `yanju_propagators::seqvar`: `Distance`, `TransitionTimes`, `Precedence`, `SubSequence`, `relaxed_sequence` (a one-shot insertion), `Cumulative` (with `add_cumulative`), `Duration` (integer starts, fixed durations, Theta-tree edge finding), `VisitOnce` and `Load` (route capacity). `yanju_apps::VrpModel::solve_seqvar` is the SeqVar model of the CVRPTW; it rejects non-metric matrices. The traits `SeqView` / `SeqViewMut` and the reversed view `Flip<T>` (MaxiCP flip). `Solver::minimize_with` reports each improving solution with the store. Unrelated to the positional `SequenceVar`. Design: `docs/dev/design/seqvar.md`; user guide: `docs/user/sequence-variables.md`.
- `SequenceVar<S>` — positional sequence variable (from MaxiCP research), created with `Solver::add_seq_var(max_size)`: `fixed`/`possible` position domains, reversible `member_set`, untrailed `slots`. `fix_position`, `remove_possible`, `fixed_positions()`, `member_at`, `members()`/`positions()` (allocating `Vec<usize>`, cold use). `SequenceVar::new(max_size > 2^24)` is capped: use `try_new` / `VariableStore::try_add_seq_var` (`None` when too large). `fix_position` is allocation-free.
- `VariableStore::all_fixed()` (the solver's solution criterion) covers **integer and structured variables**; the built-in search does not branch on set or `SequenceVar` variables (`all_vars_fixed()` includes them).
- Custom variable kinds via `StructVar<S>`; `IntVar` also implements the small `Variable<S>` trait.

**`Solver<S>` struct and API** (as implemented):

```rust
pub struct Solver<S: StateManager> {
    sm: S,
    store: VariableStore<S>,
    consistency: Box<dyn ConsistencyAlgorithm<S>>,   // default: QueueFixPoint (see below)
    branching: Box<dyn BranchingHeuristic<S>>,       // default: first unfixed var, min value
    config: SolveConfig,
    scopes: Vec<(PropId, Vec<VarId>)>,
    cancel: Option<Arc<AtomicBool>>,
    observer: Option<..Box<dyn SearchObserver<S>>..>, // set_observer; yanju-trace::TraceObserver records events
    // + failure names by PropId, manual-node deadline / interrupt state
}

impl<S: StateManager + Default> Solver<S> { pub fn new() -> Self }
impl<S: StateManager> Solver<S> {
    pub fn with_state_manager(sm: S) -> Self;
    pub fn add_int_var(&mut self, domain: impl Into<Domain>) -> VarId;
    pub fn add_bool_var(&mut self) -> VarId;
    pub fn add_seq_var(&mut self, max_size: usize) -> VarId;      // positional SequenceVar
    pub fn add_constraint(&mut self, p: impl Propagator<S> + 'static);   // at depth 0
    pub fn next_prop_id(&self) -> PropId;
    pub fn add_property(&mut self, algo: impl ConsistencyAlgorithm<S> + 'static); // any time: posted propagators move to the new algorithm (take_propagators); panics if they cannot
    pub fn set_branching(&mut self, h: impl BranchingHeuristic<S> + 'static);
    pub fn set_config(&mut self, c: SolveConfig);  pub fn config(&self) -> &SolveConfig;

    pub fn solve(&mut self) -> SolveResult;
    pub fn solve_all(&mut self, on_solution: impl FnMut(&Assignment)) -> SolveResult;
    pub fn solve_all_with(&mut self, on_solution: impl FnMut(&VariableStore<S>) -> SearchControl) -> SolveResult;
    pub fn minimize(&mut self, obj: VarId) -> SolveResult;
    pub fn minimize_with(&mut self, obj: VarId, on_solution: impl FnMut(&VariableStore<S>) -> SearchControl) -> SolveResult;
    // LNS repair API:
    pub fn solve_with_fixed(&mut self, fixed: &[(VarId, i64)]) -> SolveResult;
    pub fn minimize_with_fixed(&mut self, obj: VarId, fixed: &[(VarId, i64)],
                               strictly_below: Option<i64>) -> SolveResult;

    // Manual node API (custom drivers, AND/OR search):
    pub fn push_node(&mut self);  pub fn apply(&mut self, d: &Decision) -> PropagResult;
    pub fn propagate(&mut self) -> PropagResult;  pub fn pop_node(&mut self);  pub fn depth(&self) -> usize;
    pub fn interrupted(&self) -> Option<InterruptReason>;  pub fn set_deadline(&mut self, d: Option<Instant>);

    pub fn constraint_scopes(&self) -> impl Iterator<Item = (PropId, &[VarId])>;
    pub fn notify_restart(&mut self);              // -> BranchingHeuristic::on_restart
    pub fn branching_mut(&mut self) -> &mut dyn BranchingHeuristic<S>;
    pub fn set_cancel_flag(&mut self, flag: Arc<AtomicBool>);  pub fn clear_cancel_flag(&mut self);
    pub fn set_observer(&mut self, o: Box<dyn SearchObserver<S>>);  pub fn clear_observer(&mut self) -> Option<Box<dyn SearchObserver<S>>>;
    pub fn store(&self) / store_mut(&mut self) / state_manager(&self) / state_manager_mut(&mut self) / parts_mut(&mut self);
}
```

- **Fix-point algorithms in `yanju-core`**, all public, all reaching the same fix-point (hence the same search tree for monotone propagators), installed with `add_property`:
  - `QueueFixPoint` (**default**, `yanju_core::queue`): propagation queue with per-variable watch lists fed by the store's write log (every mutable variable access logs the id; filtered by `VarStamp` / `StructVar::changes`), as MiniCP / OscaR. Models with at most `SWEEP_MAX_PROPAGATORS` = 8 propagators are swept like `SimpleFixPoint`. A fix-point revises every propagator once (a full revision, like `SimpleFixPoint`'s first pass) when its state is not covered by an earlier complete fix-point: the first call; after popping below the lowest open frame where a complete fix-point was reached (tracked with `StateManager::frame_token`; e.g. back to level 0 after `solve_with_fixed`, `minimize_with_fixed`, a bound, or a manual `push_node`/`propagate`/`pop_node`); after an interrupted or failed fix-point whose frame is still open; after a level was pushed over writes no fix-point saw (`apply` / `store_mut` then `push_node`). A search therefore pays at most one full revision per call. `QueueFixPoint::always_queue()` (no sweep), `with_event_skip()` (skip by subscribed events). Known cost: a split borrow (`struct_and_ints_mut`) or a set / sequence variable write triggers an O(#variables) counter scan. `Solver::add_property` turns the write log off when the algorithm is replaced. Rationale: `docs/dev/design/fixpoint-investigation.md`.
  - `SimpleFixPoint`: re-runs every propagator until a pass is quiescent (skips idempotent ones nobody else changed).
  - `EventFixPoint` (`yanju_core::events`): revises a propagator when its scope's integer stamps or subscribed structured-variable event counts (`StructVar::event_count(mask)`, monotone, never restored; default `changes()`) differ from its last revision.
- **Branching calls**: `next_decision` is called once at every consistent node, solution leaves included (`None` with every variable fixed is the solution test); heuristics with RNGs or per-call statistics see these calls.
- `solve_with_fixed` / `minimize_with_fixed`: the fixings are applied in their own state level that is popped before returning. A fixing outside the current domain, two conflicting fixings, or an unknown `VarId` give `SolveStatus::Unsat` (no panic). `strictly_below = Some(ub)` adds `obj < ub` (typically the incumbent) so only improving solutions are returned. Both run under the current `SolveConfig` limits.
- **Cancel flag**: polled once per branching node and, inside long fix-points, on every propagator revision (see *Interruptible fix-points*). When set, the search stops with `Unknown` (or `Sat` if a solution was already found) and the solver is unwound to its starting level.
- **After any `solve*`/`minimize*` call the solver is back at the level it was called from** (domains reset; the solution is in `SolveResult::solution`).

**Limits, statuses and node accounting**:
- The root and every decision / refutation node count as one node; `node_limit` is checked **before every node is opened**, so `stats.nodes <= node_limit` always holds. **`node_limit = Some(0)` opens no node at all** (not even the root) and reports `Unknown`.
- Node limit / cancel → `Unknown`; `time_limit_ms` → `Timeout` (enforced between nodes **and** inside fix-points); a limit or cancel hit *after* a solution was found still reports `Sat` with the best one (`solve_all` / `minimize`).
- `SolveStats::propagation_calls` counts `fix_point` invocations (the trait gives no per-propagator visibility).
- `minimize` applies the objective cut *before* the fix-point of each node (one fix-point per node).
- **Unwind safety**: the search runs behind a `SearchGuard`; if a heuristic, propagator or `on_solution` callback panics, the state manager is popped back to the entry level while unwinding, so a caller using `catch_unwind` gets a solver whose domains are exactly as before the call.

**Edge cases**:
- Empty domain during propagation → `PropagResult::Failure`; triggers backtrack.
- Integer overflow in domain arithmetic → `checked_*` / i128 arithmetic, never wraps; constraint-level overflow handling (e.g. `Sum`, `Cumulative`) prunes or fails instead of losing solutions.
- `pop()` on empty trail → `debug_assert!` panics in dev, no-op guard in release (both state managers).
- Variable assigned twice to conflicting values → detected in `assign()`, returns `PropagResult::Failure`.
- `IntVar::domain_mut()` bypasses the trail and **panics** once a manager shares the cell (model construction only).
- Heuristic returns `None` with unfixed variables → `debug_assert!` in dev; in release the search stops with `Unknown` (not a `Result::Err`). The guard lives in `Solver::search`, not in each heuristic.

---

### Feature 2: Pluggable Propagation (`yanju-propagators`)

**What it does**: provides the propagation engines `PropFifo`, `VarFifoStamped`, `PropCounterLifo` and `PropCyclicSweep` (each one a `ConsistencyAlgorithm`, inspired by AC-3, AC-2001, AC-4 and AC-6); the textbook arc-consistency algorithms AC-3, AC-4, AC-6 and AC-2001 for binary constraints (`BinaryAc`, chosen per constraint); and the constraint catalogue as `Propagator` implementations. User guide: `docs/user/modeling.md`; how to write a propagator: `docs/dev/adding-a-propagator.md`.

Two choices are independent, as in Choco, Gecode, MiniZinc and OscaR:

- **The engine** (global, `add_property`): the order in which propagators are revised until the fix-point. It never changes the fix-point.
- **The filtering algorithm** (per constraint, chosen when the constraint is posted): how one constraint removes values. Choco's `table(x, y, tuples, "AC2001")`, Gecode's `IntPropLevel`, MiniZinc's `:: domain`. For binary relations it is an `AcAlgo`; other constraints have their own levels (e.g. `AllDiffLevel`).

**Engines** (renamed from `Ac3` / `Ac2001` / `Ac4` / `Ac6`, which named the textbook algorithms they are inspired by but are not):

```rust
solver.add_property(PropFifo::new());         // before or after add_constraint (posted constraints are moved)
solver.add_property(VarFifoStamped::new());
solver.add_property(PropCounterLifo::new());
solver.add_property(PropCyclicSweep::new());
```

`Propagator` is an opaque trait object (no per-value support query), so these engines schedule **whole propagators**, driven by **variables**: each propagator's `scope()` (see Feature 1 contract) builds a var→propagators index (shared `sched.rs`); after each propagator call, size-snapshot change detection on the preallocated buffers decides which scoped propagators to wake. An empty scope means "watch all"; a safety net wakes everything if a call reported `Changed` but no scoped integer variable shrank (e.g. changes to set/sequence variables). `last_failure()` is implemented by all four. They differ in scheduling policy only and reach the same fix-point and the same search tree (verified by random cross-check tests against `SimpleFixPoint`):

| Engine | Policy | Inspired by |
|---|---|---|
| `PropFifo` | FIFO queue of propagators with an in-queue flag; simple, educational | AC-3 (Mackworth 1977), constraint-oriented |
| `VarFifoStamped` | FIFO queue of variables plus per-propagator change stamps (a stale-stamp check replaces the residue check) | AC-2001/3.1 (Bessière, Régin, Yap, Zhang 2005) |
| `PropCounterLifo` | per-propagator lost-change counters, LIFO worklist; highest bookkeeping cost | AC-4 (Mohr, Henderson 1986) |
| `PropCyclicSweep` | cyclic sweep over a bitset of unsupported propagators | AC-6 (Bessière 1994) |

Each engine's rustdoc states "inspired by AC-x, \<reference\>; not the textbook algorithm", and `inspired_by() -> &'static str` returns `"AC-3"`, `"AC-2001"`, `"AC-4"` or `"AC-6"`. The textbook complexity figures do not apply to them. Measured: n-queens(12) all-solutions (14,200 solutions, 291,675 nodes for all four) in release 1.2–1.4 s (~10 M revisions). **Skip unchanged stateless propagators**: a fix-point does not start with a full pass. The shared scheduler (`sched.rs`, `Watches::seed`) revises first only: every propagator if no fix-point has succeeded yet; otherwise propagators added since the last successful fix-point, the non-skippable ones (not `is_stateless()` or empty scope) and the watchers of variables whose `VarStamp` differs from the one recorded at the end of the last successful fix-point (`commit`). Stateless propagators with unchanged scopes are skipped (sound: they were at their fix-point for exactly those domains; `pop()` restores bump stamps). A failed fix-point does not commit. Mixed-scope propagators (a scope id that is not an integer variable) always wake everyone (known limitation: set/sequence ids that alias a valid integer id are treated as that integer variable). All four engines and `SimpleFixPoint` implement `set_interrupt`/`interrupted`.

**Textbook arc consistency for binary constraints** (module `yanju_propagators::binary`). These are the published algorithms, with their data structures, at the level of `(variable, value)` pairs:

```rust
pub trait BinaryRelation: Send + Sync {
    /// The two variables, `x` first. `x != y`.
    fn vars(&self) -> [VarId; 2];
    /// Is `(a, b)` allowed for `(x, y)`? Pure: same answer for the same pair, no side effects.
    fn check(&self, a: i64, b: i64) -> bool;
    /// Called once by `BinaryAc` when it sizes its storage, with the hulls of `x` and `y`
    /// (`lo[i] ..= hi[i]`). Default: nothing. `Extension` builds its bit matrix here.
    fn on_hulls(&mut self, lo: [i64; 2], hi: [i64; 2]) {}
}

pub enum AcAlgo { Ac3, Ac4, Ac6, Ac2001 }   // Default: Ac2001; FromStr/Display: "AC3", "AC4", "AC6", "AC2001"

// Relations
Extension::allowed(x, y, &[(a, b), ..])     // allowed pairs; the matrix is over the variables' hulls (pairs outside are ignored)
Extension::forbidden(x, y, &[(a, b), ..])   // forbidden pairs
Intension::new(x, y, |a, b| ..)             // any `Fn(i64, i64) -> bool + Send + Sync`
Predicate::new(x, y, PredOp::AbsNe, k)      // serialisable; PredOp { Eq, Ne, Lt, Le, AbsEq, AbsNe } = codes 0..5 of `BinaryPredicate`

// The constraint: BinaryAc<S, R: BinaryRelation>, scope [x, y]
BinaryAc::new(id, relation, AcAlgo::Ac2001, &mut sm)            // hulls read at the first propagate
BinaryAc::try_new(id, relation, algo, &store, &mut sm) -> Result<Self, BinaryAcError>  // checks MAX_PAIRS now
BinaryAc::<S, R>::MAX_PAIRS                                     // 2^24
BinaryAc::with_counters(self, AcCounters) -> Self
```

What each algorithm keeps for its constraint `c` over `(x, y)`, and how it filters when `propagate` is called. Every scan goes through the current domain in **ascending** order and stops at the first support; initialisation handles the `x` side completely (removals applied at once) and then the `y` side, on the current domains. This fixes the check counts the tests pin.

| `AcAlgo` | Data structures | Filtering | Reference |
|---|---|---|---|
| `Ac3` | none | `revise(x)` then `revise(y)` by full scan: `a` stays iff some `b ∈ D(y)` has `check(a, b)`; repeat both until neither removes a value (the constraint is idempotent) | Mackworth 1977 |
| `Ac4` | static support lists `S[x,a]` (values of `y` compatible with `a`) and `S[y,b]`, built at the first call; reversible counters `counter[x,a]` = number of supports of `a` left in `D(y)` (same for `y`) | first call: build lists and counters by checking every pair, remove values with counter 0; later calls: for each value removed from `x` or `y` since the last call, decrement the counters of the values in its list; remove the values whose counter reaches 0, and propagate those removals too | Mohr, Henderson 1986 |
| `Ac6` | for each `(x,a)` in the domain, one current support in `D(y)`; lists `S[y,b]` of the values whose current support is `b` (same for `y`) | first call: find the first support of each value in domain order; later calls: for each value `b` removed from `y` since the last call, look for a new support for each `(x,a) ∈ S[y,b]` still in the domain, after `b` only (supports are reversible and found in ascending order, so every value below `b` is already known to be incompatible); remove `a` if there is none (same for `x`) | Bessière 1994 |
| `Ac2001` | reversible pointer `Last[x,a]` (the smallest support of `a` found so far; same for `y`) | `revise(x)`: if `Last[x,a] ∈ D(y)` keep `a`; else look for the next support after `Last[x,a]` in domain order; found: update `Last`, keep `a`; not found: remove `a`. Repeat both directions until neither removes a value | Bessière, Régin, Yap, Zhang 2005 |

Rules common to the four:

- **Same result**: each one removes exactly the values with no support (arc consistency of `c`). The four give the same domains after every call, hence the same search tree under any engine.
- **Deltas**: `Ac4` and `Ac6` need the values removed since their last call. `BinaryAc` keeps, per variable, a reversible copy of the domain it last saw (a bitset over the hull at post time) and diffs it against the current domain. A value removed and restored by backtracking between two calls is not a delta.
- **Backtracking (MAC)**: after a backtrack, the structures must describe the restored domains. `Ac4` counters, `Ac2001` `Last` pointers and `Ac6` current supports and `S` lists are reversible (saved through the `StateManager`, restored by `pop`), as in MAC-4, MAC-2001 and MAC-6. A non-reversible shortcut is allowed only if the tests below still hold; it must be documented in the rustdoc.
- **No allocation in `propagate`** after the first call (AGENT.md hot-path rule). Support lists, counters and copies are sized at the first call.
- `is_idempotent()` is `true`, `is_stateless()` is `false` (`Ac3` alone could be stateless, but all four report `false` for one behaviour).
- **Domains**: hulls `[min, max]` at post time (`try_new`) or at the first call (`new`); every size computation is checked (`checked_mul` / `checked_add`, overflow = `TooLarge`). An `Extension` keeps its pairs sorted and the constraint builds its bit matrix over the variables' hulls, so its memory is bounded by `MAX_PAIRS` bits whatever the pair values; a value outside the hull is never in the domain. A hull product above `BinaryAc::MAX_PAIRS` = 2^24 pairs is refused by `try_new` (`BinaryAcError::TooLarge`); `new` defers the check to the first `propagate`, which then panics, so the `CpModel` path and checked users call `try_new`; `CpModel` charges `(|D(x)| · |D(y)|)` bits per `Extension` constraint in `ModelLimits` (new field `max_binary_pairs`, default 2^26 summed).

**Counters** (the measure used to compare the algorithms in the literature): `AcCounters` is a cloneable handle (`Arc` of `AtomicU64`, `Relaxed`) with `checks()` (calls to `BinaryRelation::check`), `list_ops()` (support-list and counter updates, `Ac4`/`Ac6`), `removals()` and `reset()`. Several constraints may share one handle. Without `with_counters`, nothing is counted (no atomic on the hot path).

**Choosing per problem**: Rust users pick an `AcAlgo` per constraint. In `CpModel`, `SearchSpec::consistency` is the default `AcAlgo` for the binary relation kinds (`AC2001` when absent) and a constraint can override it in its first parameter (below). `SearchSpec::engine` chooses the engine (Feature 4); like `consistency`, it is omitted from the JSON when `None`.

**Arc-oriented engine `ArcNetwork`** (GitHub issue #48). An engine that schedules **arcs** `(c, side)` of the `BinaryAc` constraints, as in the textbooks, instead of whole propagators. It opens the black box only for constraints that opt in:

```rust
// yanju-core, Propagator: new opt-in hook (default None)
fn arcs(&mut self) -> Option<&mut dyn ArcRevise<S>> { None }

pub trait ArcRevise<S: StateManager> {
    /// Variables of side 0 (x) and side 1 (y).
    fn arc_vars(&self) -> [VarId; 2];
    /// Revise one side: remove the values of `side`'s variable that have no support on the
    /// other side, with this constraint's `AcAlgo` data structures. Returns `Failure`,
    /// `Changed` or `NoChange`, like `propagate`.
    fn revise(&mut self, side: usize, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult;
}

solver.add_property(ArcNetwork::new());   // yanju-propagators
```

- `BinaryAc` implements `arcs()`. Every other propagator returns `None` and is scheduled as by `PropFifo` (a FIFO of propagators), interleaved with the arcs, so a model may mix both.
- **Queue**: a FIFO of arcs with an in-queue flag (AC-3's queue `Q` of Mackworth 1977). Initially every arc. When `revise(c, side)` removes values from variable `v`, every arc `(c', side')` whose revised variable is the *other* variable of a constraint on `v` is enqueued, except the arcs of `c` itself (as in AC-3: `(x_k, x_i)` for `k != j`); opaque propagators watching `v` are enqueued as by `PropFifo`. `revise` itself uses the constraint's `AcAlgo` (AC-3 scan, AC-2001 `Last`, AC-4 counters, AC-6 supports), so with `AcAlgo::Ac3` everywhere `ArcNetwork` is exactly arc-oriented AC-3 and with `Ac2001` it is AC-2001 with its arc queue.
- **Counters**: `ArcNetwork::with_counters(ArcCounters)` counts `revisions()` (calls to `revise`), `enqueues()` (the initial queue included) and `dequeues()`; `ArcCounters` is a cloneable shared handle like `AcCounters` (`new`, `reset`). The constraint checks stay in each constraint's `AcCounters`.
- **Initial queue**: at every `fix_point`, every arc, in posting order, side 0 then side 1 (then the opaque propagators, in posting order).
- **Trace for teaching**: `ArcNetwork::with_trace(bool)` records, per fix-point, the sequence of revised arcs readable with `last_trace() -> &[(PropId, usize, usize)]` (`(constraint, side, number of values removed)`) (cleared at each fix-point; off by default, no cost when off).
- Same contract as the other engines: same fix-point, `last_failure`, `take_propagators`, `set_interrupt` / `interrupted`, skip of unchanged stateless propagators not required (arcs are always revised when enqueued). `inspired_by()` is `"AC-3"`.
- `KNOWN_ENGINES` gains `ArcNetwork`.

**n-ary generalised arc consistency** (`yanju_propagators::nary`, issue #48). The n-ary counterpart of `BinaryAc`:

```rust
pub trait NaryRelation: Send + Sync {
    fn vars(&self) -> &[VarId];                 // arity >= 2, distinct
    fn check(&self, t: &[i64]) -> bool;        // pure
    fn on_hulls(&mut self, lo: &[i64], hi: &[i64]) {}
    /// The tuples, for the algorithms that need them (`GacSchema`, `Str2`). Default: `None`
    /// (an intension); `NaryExtension` returns `NaryTable::Allowed(..)` / `NaryTable::Forbidden(..)`.
    fn table(&self) -> Option<NaryTable<'_>> { None }
}
NaryExtension::allowed(vars, &[tuple, ..]) / ::forbidden(vars, &[tuple, ..])
NaryIntension::new(vars, |t: &[i64]| ..)

pub enum GacAlgo { Gac3, Gac2001, GacSchema, Str2 }   // Default: Str2 for extension; FromStr/Display "GAC3", "GAC2001", "GACSCHEMA", "STR2"
NaryAc::new(id, relation, GacAlgo::Gac2001, &mut sm)
NaryAc::try_new(id, relation, algo, &store, &mut sm) -> Result<Self, NaryAcError>
NaryAc::with_counters(self, AcCounters) -> Self      // same counters as BinaryAc
```

| `GacAlgo` | Data structures | Filtering | Reference |
|---|---|---|---|
| `Gac3` | none | for each variable `x_i` and value `a`: search the valid tuples (the Cartesian product of the current domains with `x_i = a`) in lexicographic order until one satisfies `check`; remove `a` if none. Repeat until no removal | Mackworth 1977 (GAC-3) |
| `Gac2001` | reversible `Last[x_i, a]`: the smallest supporting valid tuple found so far | resume the search after `Last[x_i, a]` when it is no longer valid | Bessière, Régin, Yap, Zhang 2005 |
| `GacSchema` | extension only (allowed tuples): for each `(x_i, a)`, one current supporting tuple; lists of the `(x_j, b)` each tuple supports | on the removal of `(x_j, b)`, seek a new allowed, valid tuple for each value it supported, after the old one in the list of allowed tuples for `(x_i, a)` | Bessière, Régin 1997 |
| `Str2` | extension only: reversible sparse set of the tuples still valid (Simple Tabular Reduction) | remove the tuples that are no longer valid, checking only the variables whose domain changed since the last call (`S^val`); collect the values still supported (`S^sup`); remove the others | Ullmann 2007; Lecoutre 2011 |

- Rules as for `BinaryAc`: ascending (lexicographic) order, the structures reversible under MAC, no allocation after the first call, `is_idempotent()` true, `is_stateless()` false, checked sizes. Limits: `NaryAc::MAX_TUPLES` = 2^24 for extensions. `Gac3` and `Gac2001` enumerate the valid tuples, which cannot be interrupted inside one `propagate`, so for both forms (extension and intension) the product of the hull sizes must be at most `NaryAc::MAX_SEARCH` = 2^20 (the search is lazy, nothing of that size is allocated), and `Gac2001`'s `Last` storage (`arity · Σ |hull(x_i)|` words) at most `NaryAc::MAX_LAST_WORDS` = 2^24; above either, `TooLarge` (`ResourceLimit` from `CpModel`). These two algorithms are for teaching and small relations; use `Str2` or Compact-Table for large tables. `GacSchema` over a forbidden table first builds the allowed complement over the domains (at most `MAX_TUPLES`; this can take seconds and hundreds of MiB near the cap).
- **Rebuilds**: `on_hulls` (and every other preparation step) must not lose information: after a `pop` above the level of the first call, the structures are rebuilt over the restored, wider domains, so the relation keeps its full table and the hull-filtered copies are rebuilt from it.
- `GacSchema` and `Str2` over a `NaryIntension` are `NaryAcError::NeedsExtension`.
- **Counting**: `checks()` counts calls to `check` for `Gac3` and `Gac2001` (a domain-membership test of `Last` is not a check); for `GacSchema`, the tuples of the support lists it examines while seeking a support; for `Str2` / STR-N, which never call `check`, the validity tests performed (a tuple is tested on the changed variables, stopping at its first invalid value). `GacAlgo` names are normalised like `AcAlgo` (case-insensitive, `-`/`_` ignored).
- An `NaryAc` of arity 2 must give the same domains as a `BinaryAc` on the same relation.

**`CpModel`** kinds `GacTable` and `GacNegativeTable`: `vars` = the scope (arity >= 2, distinct), `params` = `[algo, t1.., t2.., ..]` with the tuples flattened (length `1 + k * arity`). `algo`: `0` = Compact-Table (the existing `Table` / `NegativeTable` propagators), `1` = GAC3, `2` = GAC2001, `3` = GACSCHEMA (allowed only, `GacNegativeTable` with `3` is `InvalidModel`), `4` = STR2 (for `GacNegativeTable`: STR-N, the negative STR of Li et al. 2013, same contract). Tuples count towards `max_table_tuples` on the native and the lowered paths; the external bridges lower them to `Table` / `NegativeTable`. Python: `gac_table(xs, tuples, algo=None)`, `gac_negative_table(xs, tuples, algo=None)` with `algo` in `"CT"`, `"GAC3"`, `"GAC2001"`, `"GACSCHEMA"`, `"STR2"` (`None` = `"CT"`).

**Tests** (`tests/arc_network.rs`, `tests/nary_ac.rs`): `ArcNetwork` reaches the same fix-point as `PropFifo` on random mixed models (binary arcs + opaque propagators), both state managers; exact arc traces and revision counts on textbook examples (e.g. the `x < y < z` chain); n-queens(8) = 92. `NaryAc`: brute-force GAC closure on random n-ary networks (arity 2 to 4, holes, every algorithm, both forms where allowed), MAC agreement, backtracking walks, arity 2 = `BinaryAc`, hand-computed check counts, `Str2` touches only changed variables (counter), no allocation after the first call, limits. `CpModel`: layouts and codes of the two kinds, native solutions vs brute force for every code, lowering. Python: helpers.

**Tests** (`yanju-propagators/tests/binary_ac.rs` and unit tests in `binary/`):

- **Hand examples**: textbook networks with known arc-consistent domains (e.g. `x < y`, `y < z` over `{1,2,3}` gives `x = 1`, `y = 2`, `z = 3`; a relation with no support for some values; an inconsistent network that wipes a domain out). Each algorithm, each relation form (allowed, forbidden, closure, `Predicate` for every `op`), each argument order.
- **Brute force**: random binary networks (random hulls with holes, densities and tightnesses, 1 to 4 constraints per pair, both state managers, every engine): after the root fix-point, every algorithm gives exactly the domains of the brute-force arc-consistency closure (repeat: remove every unsupported value).
- **MAC agreement**: under search with any engine, the four algorithms give the same number of solutions, nodes and backtracks as each other and as brute force on small instances; n-queens with `|x_i - x_j| != j - i` and `x_i != x_j` as `BinaryPredicate` gives the known counts (n = 8: 92).
- **Backtracking**: random push / remove / propagate / pop walks: after each `pop`, propagating gives the same domains as a fresh `BinaryAc` posted on those domains (the reversible structures describe the restored state).
- **Counters**: on fixed examples, the check counts are exactly the hand-computed values for each algorithm; on random networks `checks(AC-2001) <= checks(AC-3)` at every root fix-point, and after initialisation `AC-4` performs no checks.
- **No allocation** after the first call (counting allocator, as for the other hot-path tests).
- **Limits**: a hull product above `MAX_PAIRS` is refused; the `CpModel` layouts, the `algo` and `op` codes, odd-length checks and `max_binary_pairs` (bridge tests); the bridge lowering gives the same solutions as the native backend (differential tests, when the bridges are available).
- **Engines rename**: the old tests run unchanged under the new names; `inspired_by()` values.

**Built-in global constraints** (constructors take a `PropId` first; all report `scope()` and, unless stated otherwise, set `is_idempotent() == true` since each loops to its own fix-point):
- `AllDifferent` — two levels via `AllDifferent::with_level(id, vars, AllDiffLevel)`: `ValueElim` (default, `AllDifferent::new`): value elimination + span check on fixed values; `Domain`: Régin's domain-consistent GAC — maximum matching (greedy + augmenting paths) + residual-graph SCCs (iterative Tarjan) and free-value reachability; alloc-free after the first call (buffers grow only if a value returns after `pop`), stateless (rebuilt each call). n-queens(12): 19% fewer nodes but ~1.45× time; pigeonhole n+1→n fails at the root. The GAC value union OR-s a cluster of overlapping hulls into a bitmap only when its span is ≤ 2^24 and needs no more words than the cluster has edges; wider or sparser clusters (e.g. Discrete domains spanning the `i64` range) are merged value by value with a heap. Note: the `ValueElim` pigeonhole test looks at the span `max - min` (sound for every storage, but vacuous on widely spread values). **Planned**: bounds consistency (López-Ortiz/Puget).
- `Sum(id, vars, total)`, `WeightedSum(id, vars, weights, total)` — exact i128 arithmetic with `WideSum` overflow detection; full domain filtering for ≤2 non-zero weights, bounds reasoning otherwise. Two terms with weights ±1 over hole-free domains: two bound revisions instead of a value walk (O(1)). With ≥3 non-zero weights the bounds filtering is incremental (MiniCP `Sum`: a reversible sum of the fixed terms, each call scans the free terms only) in `i64` when every partial sum fits (`Σ |w|·max(|min|,|max|)` and `|total|` ≤ 2^59 at the root); the mode is chosen at the first propagation **at level 0** (a constraint first propagated below the root, or with wider ranges, stays on the stateless `i128` path for good); `WeightedSum::stateless` forces the reference path. Same fix-point either way; still `is_stateless()` (the reversible state only caches the domains of the scope).
- `Element(id, array, index, value)` — `array[index] == value` (array of variables).
- `Circuit(id, succ)` / `Circuit::with_level(id, succ, AllDiffLevel)` (`name()` is `"Circuit"`) — Hamiltonian circuit on successor variables: range `0..n`, no self-loop (n > 1); implied AllDifferent at `ValueElim` (default: value elimination + single predecessor — a node only one successor domain still contains is assigned to it, a node none contains fails) or `Domain` (Régin GAC); subtour elimination on fixed chains in O(n) (chain starts = nodes without a fixed predecessor; a chain `s → … → e` of < n nodes forbids `e → s`, a closed fixed cycle < n fails); reachability: the successor graph must be strongly connected (one iterative Tarjan pass, else `Failure`; nothing to prune once it is). O(n + E) per inner pass, where `E` is the bitset words scanned, so a sparse universe with outliers costs its width. One call repeats the pass per single-predecessor assignment: up to O(n·(n + E)) at `ValueElim` (quadratic on ladder-like graphs; `Domain` avoids it). It loops to its own fix-point. `Circuit::level()` returns the chosen level. It is alloc-free after construction (`Domain`: after the first call), stateless. Differentially tested against brute-force Hamiltonian-circuit enumeration (n ≤ 7). **Planned**: dominator / bridge-arc pruning, cost-based (assignment / 1-tree) bounds.
- `Cumulative` — time-tabling on compulsory parts; ends that overflow `i64` prune instead of failing.
- `Sequence(id, seq_var)` — constraint on a `SequenceVar`: **gap-free prefix semantics** — occupied positions are exactly `0,1,…,k-1` (user decision, `AGENT.md`).
- `Among(id, vars, values, count)`, `Gcc` — cardinality constraints (counting-based filtering; `Gcc` need-counts precomputed).
- Basic constraints (MaxiCP / OscaR equivalents and strengths in `docs/dev/design/basic-constraints.md`): `LessOrEqual`, `Equal`, `NotEqual` (`x op y + c`), `Absolute`, `Mul` (interval reasoning), `Maximum`, `Minimum`, reified `IsEqual`, `IsLessOrEqual`, `IsEqualVar`, `IsLessOrEqualVar`, clauses `Or` / `IsOr`, `Table` (Compact-Table, reversible; `Table::new` takes the state manager), `NegativeTable`, `element_2d`, `LexLeq`, `Inverse`. All are sound with a variable repeated in the scope; `Table`/`NegativeTable` stay domain consistent then. All are available in `CpModel` and every bridge (`element_2d` as kind `Element2D`).
- Global constraints: `Regular` with an `Automaton` (possibly non-deterministic; domain consistent), `BinPacking` (load, total-load, elimination and commitment rules), `Unary` (no-overlap of fixed-duration tasks: overload checking, detectable precedences, edge finding, not-first/not-last). All are available in `CpModel` and every bridge (`Unary` as kind `Disjunctive`).
- Pattern-model building blocks (used by `yanju_mining::decomp` and the pattern-set models): `BoolSumReif` (`t ◇ Σ xs ≥ k`, `◇` ∈ {⇔, ⇒}, optional negated truth; 0/1 variables are a documented precondition — `debug_assert!` in dev, no pruning in release; domain consistent for distinct variables; not idempotent), `ImplyEq` (`x = a ⇒ y = b`, domain consistent for `x ≠ y`), `LexLessBool` (`xs <lex ys` / `<=lex` on 0/1 variables, domain consistent for distinct variables; with a repeated or shared variable it iterates its passes to a fix-point inside `propagate`, so it stays idempotent) over `lex_filter` (domain-consistent filtering on 0/1 domain masks, linear: one suffix scan reused while the first undecided position moves), `regular::Regular` over a `RegularDfa` (deterministic automaton, stateless forward/backward layered graph, domain consistent for distinct variables, fix-point loop with a repeated one; `RegularDfa::new` errors on out-of-range or conflicting transitions and on a table size overflow; the root `Regular` is the `Automaton` one), `ReversibleSparseBitSet` (Compact-Table core), and the process-wide `bitset::set_dense_mode` switch (dense `ReversibleSparseBitSet`, for experiment binaries only).
- `SeqVar` constraints in `yanju_propagators::seqvar` (see Feature 1, `SeqVar`).
- Custom constraints via `Propagator<S>` trait.

**Edge cases**:
- Post-time check: there is no entailment hook; the check happens in the first `fix_point` (every propagator runs once), and satisfied constraints stay scheduled (not dropped).
- Idempotency flag prevents unbounded re-queuing; `SimpleFixPoint` skips idempotent propagators that did not change anything. `is_idempotent()` wrong `true` or `is_stateless()` wrong `true` = missed propagation.
- `AllDifferent` with fixed variables sharing a value (e.g. all singleton equal domains) → immediate `Failure`.
- A 2-variable linear filter that overflows while computing a support removes that value instead of failing (documented caveat).

---

### Feature 3: Pluggable Search (`yanju-search`)

**What it does**: Search algorithms and heuristics, all injectable. User guide: `docs/user/search.md`.

**Built-in heuristics** (`yanju_search::heuristics`, re-exported at the crate root):
- `FirstFail`, `DomDeg::new(degrees: HashMap<VarId, usize>)`.
- `DomWDeg` — `new()` + `register(prop, &scope)` or **`DomWDeg::from_scopes(solver.constraint_scopes())`**; learns automatically through `on_failure` (the failing `PropId` is known because `Propagator::scope()` + `ConsistencyAlgorithm::last_failure()` exist); `record_failure(prop)` stays available for manual use. Variables with no registered constraint degrade to first-fail.
- `RandomVar::new(seed)` and **`RandomVal<H>::new(inner, seed)`** (wrapper: `inner` picks the variable, `RandomVal` picks a random value of its domain; seeded splitmix64 + Lemire reduction).
- `ImpactBased::new()` — returns `true` from `wants_impacts()` and learns running-average impacts (EMA, α = 0.1) from `on_decision_impact`; `record_impact(var, val, reduction)` for manual use; no probing phase; picks the variable with highest maximum impact and its least-impact value.
- `StaticOrder` with a `ValueOrder` selector (OscaR `binaryStatic`; caches its position per open frame with `StateManager::frame_token`).
- `SeqFirstFail`, `SeqCheapestInsertion`, `SeqRoutingInsertion` for `SeqVar` models.

**Custom heuristic injection**:

```rust
impl<S: StateManager> BranchingHeuristic<S> for MyHeuristic {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        // user logic — can call an ML model here
    }
    // optional: on_failure / wants_impacts + on_decision_impact / on_restart
}
solver.set_branching(MyHeuristic::new(params));
```

**Search strategies** (`yanju_search::strategies`, all take `&mut Solver<S>`; the solver's `SolveConfig` node/time limits are a **total budget** across the strategy's phases/runs, and the config is restored afterwards, even on panic, via a RAII guard):
- `DfsStrategy::new()` / `with_node_limit(n)`; `.solve(&mut solver)` — the effective limit is `min(strategy, solver)`.
- `LnsStrategy::new(destroy_fraction, max_iterations)` (panics unless `0 < fraction < 1`) with public `repair_node_limit` and `seed`; **`.solve(&mut solver, obj)`**: first solution via plain `solve()`, then per iteration a neighbourhood releases about `fraction * |candidates|` candidate variables, every other candidate is kept at the incumbent and `minimize_with_fixed(obj, kept, Some(incumbent))` repairs the rest. Returns `Sat` with the best solution and accumulated stats; incomplete — `Sat` does not prove optimality (but if a repair with *nothing* fixed proves `Unsat`, the incumbent is optimal and the loop stops early). Deterministic for a seed (when the time limit does not bind). `solve_with_proof` also returns whether optimality was proven. Repair limits below `MIN_REPAIR_NODES` = 2 are raised to it. With no candidate to relax it runs one full search with the remaining budget. It stops when a repair is interrupted by the solver's cancel flag. `LnsStrategy` is `#[non_exhaustive]`: build it with `new`, then set fields. Implemented in `yanju_search::lns` (re-exported from `strategies`). Public options, all with defaults set by `new`:
  - `decision_vars: Option<Vec<VarId>>` — candidates; default `None` = every integer variable except `obj` whose root domain is not a singleton. Giving only decision variables (successors, start times, marks) lets repairs recompute auxiliaries.
  - `neighbourhoods: Vec<LnsNeighbourhood>` — empty (default) = `LnsNeighbourhood::defaults()` = `Random` (random subset), `Block` (contiguous block of the candidate order), `ConstraintGraph` (Prim-like growth from a random candidate over constraint scopes, smallest scopes first, random tie-break), `ValueWindow` (contiguous window of the incumbent-value order); `Custom(Arc<dyn Neighbourhood>)` plugs in a user operator (`trait Neighbourhood: Send + Sync { fn name(&self) -> &str; fn relax(&self, ctx: &LnsContext, rng: &mut SplitMix64, out: &mut Vec<VarId>); }`; `LnsContext { vars, incumbent, objective, relax, fraction }` + `is_candidate`, `LnsContext::scoped(..)` to unit-test an operator). One neighbourhood per iteration by roulette wheel on weights `w <- 0.8 w + 0.2 r` (`r` = 1 on improvement, else 0; floor 0.05).
  - `adaptive: bool` (default `true`): per-neighbourhood fraction × `GROW` (1.25) after a repair that exhausted its neighbourhood (`Unsat`), ÷ `SHRINK` (1.1) after one stopped by its node limit (bounds: one candidate .. all); repair limit `repair_node_limit * min(luby(k), max_repair_scale)` with `k-1` iterations since the last improvement. `false` = fixed fraction and repair limit.
  - `max_repair_scale: u64` (default `DEFAULT_MAX_REPAIR_SCALE` = 16; 0 treated as 1).
  - `yanju_search::SplitMix64` (seeded RNG: `new`, `next_u64`, `below`, `unit_f64`) is public for custom neighbourhoods.
- `RestartStrategy::geometric(initial, factor)` / `luby(unit)` (+ `RestartSequence`), `max_restarts` (default cap `DEFAULT_MAX_RESTARTS` = 10 000), optional **`cancel: Option<Arc<AtomicBool>>`** (installed on the solver for the call and removed by a RAII guard when the call ends, **also on panic**; a flag the caller had installed is replaced for the duration and the solver has none afterwards; once true the strategy returns `Unknown` without the fallback DFS). Calls `solver.notify_restart()` between runs so adaptive heuristics see restarts. Run limits are clamped to ≥ 2 nodes (root counts as a node); `initial`/`unit` of 0 are treated as 1.
- **`PortfolioSolver::new(build_fn, configs).threads(n).solve()`**:

```rust
let result = PortfolioSolver::new(|i, cfg| build_model(i, cfg), configs)
    .threads(8)
    .solve();
```

  `build_fn: Fn(usize, &SolveConfig) -> Solver<S> + Sync` rather than a pre-built model because **`Solver` is not `Clone`** (it owns `Box<dyn Propagator>` / `Box<dyn BranchingHeuristic>` and a reversible-state manager, none of which can be duplicated through the traits) and each thread needs its own `(sm, store)` pair. `build_fn(i, &configs[i])` runs *on the worker thread*, so the solver never crosses threads and may pick a different heuristic/AC algorithm per index. Runs on `std::thread::scope` (not Rayon — user decision): `min(threads, configs)` workers (≥ 1, default 4) pull configs; each solver gets its config and a shared cancel flag; the first `Sat`/`Unsat` wins, raises the flag (running losers stop at their next node) and unstarted configs are skipped. If no run is definitive the first result in config order is returned (`Unknown` with empty stats when there are no configs). A worker panic (in `build_fn` or in search) raises the cancel flag; a definitive result from another worker wins, otherwise the lowest-index panic payload is re-raised with `resume_unwind`. Optimisation portfolios do not share bounds ("first definitive result wins").
- **AND/OR search** (`yanju_search::and_or`): `and_or_search(&mut solver, &mut problem, root, &AndOrConfig)` over an `AndOrProblem` (expansions into AND / OR nodes, optional cache and bound), driven by the manual node API; used by the optimal decision trees of `yanju-mining`.

**Edge cases**:
- Heuristic returns `None` with unfixed variables → `debug_assert!` in dev, search ends `Unknown` in release (see Feature 1).
- Restart count cap / limit overflow → falls back to one plain DFS with the remaining budget (a stalled run and a cancelled run are indistinguishable in that fallback).

---

### Feature 4: Solver Bridge Layer (`yanju-bridges`)

**Why bridges**: the Overview's problem is that MaxiCP, OscaR and Gecode are isolated ecosystems and researchers cannot compare mechanisms in one place. One `CpModel` running on the native solver and on those three gives (1) **baselines** for research comparisons under the same model, (2) **familiarity** for the target users (MaxiCP and OscaR come from UCLouvain), and (3) **differential correctness checking** — in practice the most valuable role: the 4-way random cross-check is the strongest oracle for the native solver and found real defects in the bridges and in MaxiCP 1.0.0 (`Among`). Bridges are reference/baseline backends, not production ones: no trace stream (useless in the debugger) and only the 33 constraint kinds of the `CpModel` IR. User guide: `docs/user/bridges.md`.

**What it does**: Drives MaxiCP, Oscar, and Gecode as alternative backends to the native solver; all three bridges drive the real solvers. `MaxiCpBridge` (MaxiCP 1.0.0) and `OscarBridge` (oscar-cp_3 4.0.0, Scala 3) run under the `jvm-bridge` feature: one JVM per process via j4rs, plus a small Java glue class per solver (embedded, compiled with `javac` on first use into a private per-user cache: `$CP_BRIDGES_CACHE_DIR`, else `$XDG_CACHE_HOME/yanju-bridges`, else `~/.cache/yanju-bridges` — never `/tmp`; the root must be owned by the user and not group/other-writable (mode 0700), entries are built in a private temp dir and renamed atomically, and every class file is verified against a SHA-256 manifest before each JVM start; the cache key covers the javac identity, the class path and the glue source). `GecodeBridge` (Gecode 6.x) runs under `gecode-bridge` through a hand-written `extern "C"` C++ shim compiled by `build.rs` with `cc` (not bindgen; see AGENT.md). Models and results cross the boundary as text (`textproto.rs`; bounds and parameters limited to ±2^30, Sum/Linear checked for 32-bit overflow). Every bridge has the `NativeBackend` contract (`load_model`, `solve`, `solve_all`, `solve_all_limited`, `with_limits`), maps statuses the same way, and supports `set_cancel_flag`. Time limits: `time_limit_ms` is measured from the moment the glue/shim receives the model and covers parsing, posting, root propagation and search (not the one-off JVM start and glue compilation); the deadline and cancel flag are checked between constraint posts and at every search node; a single post's fix-point (MaxiCP/OscaR), Gecode's root propagation and a single node's fix-point are not interruptible, so a timed solve runs on a worker thread and the Rust call returns at the latest at `time_limit_ms` + `WATCHDOG_GRACE_MS` (250 ms) with `Timeout` (the abandoned worker is detached; at most 64 at a time, else `WorkerLimit`). MaxiCP rejects Cumulative/Disjunctive models whose span exceeds its horizon (`MAXICP_HORIZON` = 10^8) with `InvalidModel`; task ends must stay within ±2^30; `stream_trace` is empty and `propagation_calls` is 0. Capability tables are verified against each solver's sources: all four backends translate the same 33 kinds (`ALL_KINDS`): AllDifferent, Element, Table, Circuit, Cumulative, Linear, Sum, Disjunctive, SlidingSequence, LessOrEqual, Equal, NotEqual, Absolute, Mul, Maximum, Minimum, IsEqual, IsLessOrEqual, IsEqualVar, IsLessOrEqualVar, Or, IsOr, NegativeTable, Element2D, LexLeq, Inverse, Regular, BinPacking, BinaryTable, BinaryNegativeTable, BinaryPredicate, GacTable and GacNegativeTable (the external bridges lower the binary relation kinds and the GAC tables to `Table` / `NegativeTable` and ignore the `AcAlgo`, as they ignore the `AllDifferent` level); `SequenceVar` has no `CpModel` layout and is accepted by none. `Backend::supported_heuristics()`: MaxiCP and OscaR support InputOrder and FirstFail; Gecode supports all except ImpactBased; Native supports all. Setup: `JAVA_HOME` (JDK 21), optionally `MAXICP_JAR`, `OSCAR_JAR` (solver jar first, then its dependencies; unset = the pinned releases downloaded from Maven Central, see `yanju-bridges/src/jars.rs`), `GECODE_DIR` (or system headers in `/usr/include`); every `*_JAR` must be set before the first JVM solve in a process.

**`SolverBackend` trait**:

```rust
pub trait SolverBackend: Send {
    fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError>;
    fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError>;
    fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send>;
}
```

**`CpModel` (IR)**: serializable (serde) intermediate representation shared by all backends. All ids are **`u32`** (not `usize`) in serialized form. The JSON layout of every kind is documented in `docs/user/web-ui.md`.

```rust
pub struct CpModel {
    pub vars: Vec<VarSpec>,                  // { name, min, max }
    pub constraints: Vec<ConstraintSpec>,    // { kind: String, vars: Vec<u32>, params: Vec<i64> }
    pub objective: Option<ObjectiveSpec>,    // { var: u32, minimize: bool }
    pub search: SearchSpec,                  // { branching: Vec<u32>, heuristic: Option<String>, consistency: Option<String>, engine: Option<String> }
}
```

`CpModel::validate()` returns `BridgeError::InvalidModel` for: empty variable domain (`min > max`); constraint/objective/search referencing an unknown variable id; empty constraint scope; per-kind shape errors (e.g. `Element` needs 2 vars + non-empty array params; `Table`/`NegativeTable` params a multiple of the arity (an empty table is valid); `Linear` params = one coefficient per var + rhs; `Sum` params empty or `[rhs]`; `Cumulative` params `[capacity, durations.., demands..]` non-negative; `Disjunctive` one non-negative duration per start; `SlidingSequence` params `[q, min, max, values..]` with `1 <= q <= vars`, `min <= max`; the shapes of the other kinds are listed on `CpModel::validate`); an unknown heuristic name (`KNOWN_HEURISTICS`: InputOrder, FirstFail, DomDeg, DomWDeg, RandomVar, RandomVal, ImpactBased) an unknown consistency name (`SearchSpec::consistency`, optional in JSON; `KNOWN_CONSISTENCY`: AC3, AC4, AC6, AC2001 (default); the default `AcAlgo` of the binary relation kinds) and an unknown engine name (`SearchSpec::engine`, optional in JSON, native backend only; `KNOWN_ENGINES`: Queue (default), Simple, Event, PropFifo, VarFifoStamped, PropCounterLifo, PropCyclicSweep, ArcNetwork); both case-insensitive, `-`/`_` ignored. Unknown kinds pass `validate` and are rejected by the capability check.

**`ModelLimits` / `BridgeError::ResourceLimit`**: `CpModel::check_limits(&ModelLimits)` (cheap, allocation-free, runs first in every `load_model`, before any solver is built) guards against memory amplification (a few hundred bytes of JSON can ask for gigabytes). Defaults: 100 000 vars, Σ domain width (`max - min + 1`) ≤ 2^26 bits **including helper variables created by the native translation** and `(n + 1) * states` per `Regular`, 100 000 constraints, 1 000 000 table tuples (summed over `Table` and `NegativeTable`), 4 000 000 `vars`+`params` entries, `max_gac_alldiff_values` = 2^20 (value-graph size summed over domain-consistent `AllDifferent`) and `max_binary_pairs` = 2^26 (`Σ |hull(x)| · |hull(y)|` over the binary relation kinds); `ModelLimits::UNLIMITED` for trusted callers. Exceeding one gives `BridgeError::ResourceLimit(String)`. The width charge is exact: every `CpModel` variable (and native helper) is a `[min, max]` range, which yanju-core always stores as a Bitset. **Planned** (GitHub issue #7): exposing Discrete storage (explicit value sets) in `CpModel` JSON.

**`NativeBackend`** (always compiled, no feature flag): a `SolverBackend` running a `CpModel` on `Solver<TrailingStateManager>` + `yanju-propagators` + `yanju-search`; model variable `i` is `VarId(i)` (helper variables are filtered from results). Kinds (translation table in the module docs of `native.rs`): `AllDifferent` (`params` `[]`/`[0]` = `ValueElim`, `[1]` = Régin `Domain`; anything else is `InvalidModel`; the external backends post their own DC/strong AllDifferent and ignore the level; a `[1]` constraint is traced as `AllDifferentGac`; its value graph, `min(Σ scope widths, span)`, is summed over all `[1]` constraints and capped by `ModelLimits::max_gac_alldiff_values`, giving `ResourceLimit` beyond), `Sum`, `Linear` (`WeightedSum`), `Element`, `Table` (Compact-Table `yanju_propagators::Table`), `Circuit`, `Cumulative`, `Disjunctive` (`Unary`), `SlidingSequence` (one `Among` per window; the count bounds are clamped to `[0, q]`, an empty clamped range is infeasible), `LessOrEqual`, `Equal`, `NotEqual`, `Absolute`, `Mul`, `Maximum`, `Minimum`, `IsEqual`, `IsLessOrEqual`, `IsEqualVar`, `IsLessOrEqualVar`, `Or`, `IsOr`, `NegativeTable`, `Element2D` (`element_2d`), `LexLeq`, `Inverse`, `Regular` (over an `Automaton`), `BinPacking`; `SequenceVar` is `UnsupportedFeature`. `SearchSpec::heuristic` selects the yanju-search heuristic (`None`/`InputOrder` = first unfixed, min value), `SearchSpec::engine` the engine (`QueueFixPoint` when absent; the native default used to be `Ac3`, now `PropFifo`, which reaches the same fix-point), `SearchSpec::consistency` the default `AcAlgo` of the binary relation kinds (AC-2001 when absent), `branching` is ignored. A maximize objective is `minimize !x` (bitwise not: exact for every `i64`, no overflow at `i64::MIN`) and the reported objective is mapped back with `!`. API: `with_limits(ModelLimits)`; `with_tracer(SharedTracer, domain_events, snapshot_interval)` (installs a `TraceObserver` on every solve; `last_trace_range()` gives the `(first_step, last_step)` it occupied); `set_cancel_flag(Option<Arc<AtomicBool>>)` (stops the search within one propagator revision; `Unknown`, or `Sat` with a solution already found); `solve_all(config)` and `solve_all_limited(config, max)` (enumeration without objective; stops once more than `max` solutions are found, returning at most `max + 1` so callers can tell it was cut short; status `Sat`).

**Binary relation kinds** (Feature 2, textbook AC). Each takes `vars = [x, y]` with `x != y`, and `params[0]` is the `AcAlgo`: `0` = the model default (`SearchSpec::consistency`), `1` = AC3, `2` = AC4, `3` = AC6, `4` = AC2001; anything else is `InvalidModel`.

| Kind | `params` | Relation |
|---|---|---|
| `BinaryTable` | `[algo, a1, b1, a2, b2, ..]` (odd length; no pairs = infeasible) | `(x, y)` is one of the pairs |
| `BinaryNegativeTable` | `[algo, a1, b1, ..]` (odd length; no pairs = no restriction) | `(x, y)` is none of the pairs |
| `BinaryPredicate` | `[algo, op, k]` | `op` `0`: `x = y + k`; `1`: `x != y + k`; `2`: `x < y + k`; `3`: `x <= y + k`; `4`: `|x - y| = k`; `5`: `|x - y| != k` (exact `i128` arithmetic); any other `op` is `InvalidModel` |

Native: one `BinaryAc` per constraint. `ModelLimits::max_binary_pairs` (default 2^26) caps `Σ |hull(x)| · |hull(y)|` over the three kinds; above `BinaryAc::MAX_PAIRS` = 2^24 for a single constraint gives `ResourceLimit`. External bridges: `BinaryTable` → `Table`, `BinaryNegativeTable` → `NegativeTable`, `BinaryPredicate` → `Table` of the allowed pairs of the hulls. The lowered size is checked **before** it is built: the bridges charge each `BinaryPredicate` its hull product to `max_table_tuples` and `max_constraint_entries` (2 entries per tuple), so a model the external bridges accept never expands beyond the table limits; the lowered model is not checked a second time.

**Engines in `CpModel`**: `SearchSpec::engine` maps `Queue` → `QueueFixPoint`, `Simple` → `SimpleFixPoint`, `Event` → `EventFixPoint`, and the four yanju-propagators engines by name. The external bridges ignore it. **Breaking change** (nothing released yet): `consistency: "AC3"` used to choose the engine now called `PropFifo`; it now chooses the `AcAlgo` of the binary relation kinds and has no effect on a model without them.

**Backends and capability tables**: `Backend::{MaxiCp, Oscar, Gecode, Native}` with `name()`, `supported_constraints()`, `supports(kind)`, `supported_heuristics()` and `validate_model(&CpModel)` (structural validation, then `UnsupportedFeature` for unlisted kinds or heuristics, then the MaxiCP horizon check). The tables are verified against the solvers' sources and confirmed by the user. `"SequenceVar"` (MaxiCP's native sequence variable) and `"SlidingSequence"` (sliding-window `among`: Gecode/OscaR `sequence`) are distinct capabilities.
- `MaxiCpBridge`: JVM via `j4rs`/JNI; requires a JVM (else `JvmNotFound`) and the solver jar: `MAXICP_JAR`, or unset to download the pinned MaxiCP 1.0.0 from Maven Central (SHA-256 checked, cached; `NotReady` when offline or with `CP_BRIDGES_OFFLINE=1`). OscaR likewise with `OSCAR_JAR` (OscaR 4.0.0 and the Scala 3 runtime). **Planned**: Java-side listener collecting per-node events (a trace stream for the JVM bridges).
- `OscarBridge`: same JNI mechanism.
- `GecodeBridge`: `libgecode` via a hand-written `extern "C"` C++ shim (`gecode-shim/gecode_shim.cpp`) compiled by `build.rs` with `cc` when Gecode headers are found (not bindgen). `build.rs` is a no-op unless `gecode-bridge`; then it looks up the headers, checks major version 6 and emits `cfg(gecode_not_found|gecode_version_mismatch)` (+ warning); reruns only on existing probed paths / `CP_GECODE_VERSION`.
- `BridgeInfo::available_bridges()` lists the external bridges compiled in (`"maxicp"`, `"oscar"`, `"gecode"`; `"native"` is not listed); `find_java()` accepts only absolute, executable paths.
- `run_with_timeout(limit_ms, f)`: `Some(0)` → immediate `BridgeTimeout(0)`; panics are caught on both paths → `FfiPanic`; a timed-out worker is detached (cannot be killed) and at most `MAX_DETACHED_WORKERS` (64) timed workers may be alive (slot reserved by CAS before spawn), beyond that `WorkerLimit`.

**`BridgeError` variants**: `JvmNotFound(String)`, `GecodeVersionMismatch { expected, found }`, `UnsupportedFeature { constraint, backend }`, `BridgeTimeout(u64)`, `InvalidModel(String)`, `ResourceLimit(String)`, `Unavailable(String)` (bridge not built), `FfiPanic(String)`, `WorkerLimit(usize)`, `NotReady(String)`. The Gecode version-mismatch path with a parseable real version is not unit-tested (needs real headers).

**Edge cases**:
- JVM or JDK missing → `JvmNotFound`; jar not available offline → `NotReady`; `solve` before `load_model` → `NotReady("no model loaded")`.
- Gecode headers of another major version → `GecodeVersionMismatch` (checked in `build.rs`); bridge not compiled in → `Unavailable`.
- Kind or heuristic not in the backend's table → `UnsupportedFeature` (heuristics as `constraint: "heuristic:<name>"`).
- Model too large → `ResourceLimit`; structurally invalid, out of ±2^30 for external bridges, or over the MaxiCP horizon → `InvalidModel`.
- Time limit or `Some(0)` → `Timeout` / `BridgeTimeout(0)`; panic in a worker or across FFI → `FfiPanic`; too many detached workers → `WorkerLimit`.

---

### Feature 5: Application Libraries (`yanju-apps`)

**What it does**: Domain-specific constraint families with `check_properties()` validators and exact or LNS solve helpers (built on `yanju-core` + `yanju-propagators` + `yanju-search`).

**Shared error type**: every `solve*` helper returns `Result<_, SolveError<V>>`, `V` being the model's violation type:

```rust
pub enum SolveError<V> {
    Invalid(Vec<V>),   // model failed check_properties() (all violations listed)
    Infeasible,        // valid model, provably no solution
    TooLarge,          // a needed domain exceeds MAX_DOMAIN_WIDTH (2^24) or overflows i64; undecided
    Unknown,           // search ended without a verdict (limit / cancellation)
}
```

**VRP** (`yanju_apps::vrp`): `VrpModel::builder()` (`vehicles(n, cap)`, `vehicle_capacities`, `distance_matrix`, `customer_demand`, `time_window`, `service_time`) → `check_properties()`. Node 0 is the depot. Constraints used by the solver: `Circuit<S>` over a giant tour, `Element`/`WeightedSum`-based load/time/vehicle propagation.
- **Multi-vehicle CVRPTW**: `VrpModel::solve()` ≡ `solve_with(&VrpSolveOptions::default())`; `solve_with(&VrpSolveOptions { node_limit, time_limit_ms, lns: Option<LnsOptions> }) -> Result<VrpSolution, SolveError<PropertyViolation>>`. Model: giant-tour successor variables (K depot copies + `Circuit`, at the Régin `AllDiffLevel::Domain` for giant tours of ≤ 128 nodes, value elimination above), Element-based load/time/vehicle propagation (load/time and the capacity link created only when relevant), shortest-path time bounds, arc pruning, custom cheapest-arc branching; symmetry breaking: depot copies visited in index order (route of vehicle `g` ends at copy `g+1 mod K`) and vehicles with the same effective capacity (capacity clamped at total demand) ordered by first customer, unused last — heterogeneous vehicles unconstrained; optional LNS (`LnsOptions { destroy_fraction (default 0.3), iterations (200), repair_node_limit (Some(2000)), seed }`) = first solution + `LnsStrategy`-style improvement, incomplete. The VRP LNS uses the successor variables as `decision_vars` (load/time/cost recomputed by each repair), `max_repair_scale` 4, and five neighbourhoods: Shaw removal (related by distance + time-window start, Ropke–Pisinger randomised rank `y^6`), route removal (whole routes), worst-cost removal (largest detour, rank `y^3`), SISR-like string removal (strings of ≤ 10 consecutive customers from the routes of a random customer's nearest neighbours) and `Random`. Removing customer `c` frees `succ[c]`, `succ[pred c]` and, as re-insertion points, the successors of the 3 nearest non-removed customers; customers are released in removal order until about `LnsContext::relax` successors are free (route removal: whole routes). Code: `yanju_apps::vrp_lns` (private), wired in `cvrp.rs`. `VrpSolution { routes: Vec<Vec<usize>> (per vehicle, depot excluded, empty = unused), cost: i64, optimal: bool }` (`optimal`: proven optimum; false under a binding limit, and for LNS unless it proved it).
- **SeqVar CVRPTW**: `VrpModel::solve_seqvar(..)` (`cvrp_seqvar.rs`) models the same problem with one `SeqVar` per route; it needs a metric distance matrix and returns `Invalid([TriangleInequality { i, j, k }])` otherwise.
- `VrpModel::check_solution(&routes) -> Result<i64, SolutionViolation>` validates a solution independently (each customer exactly once, load ≤ capacity, depart at depot-window lower bound, wait for windows, arrive ≤ latest, service times, back by depot window upper bound) and returns its distance.
- Performance caveat: exact search is practical only for small instances (10 customers / 3 vehicles ≈ 1 s / ~10k nodes; 12 customers ≈ 0.4–1.1 s on the Solomon-like R/C instances with time windows only. Plain random CVRP with 12 customers and tight capacities often finds no first solution within seconds, and LNS's first solve shares the total budget (#19); see BENCHMARKS.md); the cost lower bound is only the sum of per-node cheapest arcs. LNS reaches the proven optimum on the 10-customer Solomon-like benchmarks within 5k nodes and on 12 customers within 20k nodes (at 5k nodes, one R12 seed is off by 2). With a 20k budget it beats the 5 s exact search on 15 customers. Each iteration is a real repair search. Without `node_limit`/`time_limit_ms`, an LNS solve is bounded by `DEFAULT_LNS_NODE_BUDGET` = 20 000 nodes in total (about 1–3 s); unbounded, it took 55–65 s on 15–20 customers. `VrpSolution::optimal` is true for LNS only when `LnsStrategy::solve_with_proof` proved it, i.e. a repair with nothing fixed found nothing better. Brute-force-validated on 3000 (and once 20000) random instances: ≤ 6 customers, ≤ 5 vehicles, identical, heterogeneous, clamped-equal and zero capacities, zero demands.
- `VrpModel::solve_single_route() -> Result<Route, SolveError<PropertyViolation>>`: single-vehicle helper (largest capacity, time windows with waiting) by `Circuit` + `solve_all` enumeration and post-hoc filtering — small instances only. `Route { order: Vec<usize> (order[0] = depot), cost: i64 }`.

**Routing** (`yanju_apps::routing`): `RoutingModel::builder()` (`nodes`, `vehicles`, `depot`, `distance_matrix`, `node_demand`, `time_window`); `check_properties() -> Vec<RoutingViolation>`; `solve() -> Result<VrpSolution, SolveError<RoutingViolation>>` (multi-vehicle; renumbers the depot to 0 and delegates to `VrpModel::solve`; a demand above every capacity is `Infeasible`); `solve_single_route()`. **Planned**: a generic path library with path, precedence and resource constraints on sequence variables (the `SeqVar` constraints of Feature 1 are the building blocks; `RoutingModel` does not use them yet).

**Scheduling** (`yanju_apps::scheduling`): `SchedModel::builder()` (`resource(cap)`, `task(duration, earliest_start, latest_end)`, `uses_resource`, `precedes`) → `check_properties()`; `solve() -> Result<Schedule { starts, makespan }, SolveError<SchedViolation>>`. Implementation: start variables (time shifted by the true minimum earliest start, i128 arithmetic, tight per-variable domains), `WeightedSum` precedences with slack, `Cumulative` per resource (also for capacity 1), minimise makespan. `TooLarge` only when a single window exceeds 2^24. **Planned**: dedicated `NoOverlap<S>` / `Precedence<S>` scheduling constraints in the model (`yanju_propagators::Unary` provides no-overlap filtering but `SchedModel` does not post it).

**Violation enums** (implemented; `Display` via `thiserror`):

```rust
pub enum PropertyViolation {          // VRP
    NegativeCapacity { vehicle }, InfeasibleTimeWindow { customer },
    VehicleCountMismatch { num_vehicles, capacities },   // num_vehicles != capacities.len()
    NoVehicles, EmptyDistanceMatrix, NegativeDemand { customer }, NodeOutOfRange { node },
    NonSquareDistanceMatrix, InsufficientCapacity { vehicle, customer },
    NegativeServiceTime { customer }, NegativeDistance { from, to },
    TriangleInequality { i, j, k },                      // only from solve_seqvar
}
pub enum RoutingViolation {
    DepotOutOfBounds { depot, num_nodes }, InfeasibleTimeWindow { node },
    NonPositiveCapacity { vehicle }, NegativeDemand { node }, NodeOutOfRange { node },
    NegativeDistance { from, to }, NoVehicles, NonSquareDistanceMatrix,
    MatrixNodeMismatch { matrix_size, num_nodes },
}
pub enum SchedViolation {
    NegativeDuration { task }, InfeasibleTimeWindow { task },
    CircularPrecedence { cycle: Vec<usize> },   // cycle rotated to its smallest node
    UnknownResource { task, resource }, NegativeResourceUsage { task },
    PrecedenceOutOfRange { index, task }, NonPositiveResourceCapacity { resource },
}
pub enum SolutionViolation {          // VrpModel::check_solution
    InvalidModel, TooManyRoutes { given, vehicles }, BadNode { node },
    NotVisited { customer }, VisitedTwice { customer }, CapacityExceeded { vehicle },
    TimeWindow { customer }, DepotWindow { vehicle }, Overflow,
}
```

`NegativeDuration` / `CircularPrecedence` belong to scheduling only; the VRP enum does not have them.

---

### Feature 6: Trace & Debugger (`yanju-trace`)

**What it does**: Structured event stream, snapshot/replay system, `.cptrace` persistence, broadcast streaming to the debugger UI (WebSocket in `yanju-web`). User guide: `docs/user/tracing.md`.

**Trace events** (as implemented; every event carries a monotonically increasing `step: u64` stamped by `Tracer::record`, with `step()`/`set_step()` accessors):

```rust
pub enum TraceEvent {
    DomainPruned   { var: VarId, value: i64, step: u64 },
    VarAssigned    { var: VarId, value: i64, step: u64 },
    MinUpdated     { var: VarId, old_min: i64, new_min: i64, step: u64 },
    MaxUpdated     { var: VarId, old_max: i64, new_max: i64, step: u64 },
    PropagationStarted  { propagator_name: Cow<'static, str>, step: u64 },   // serialised as a string
    PropagationFinished { propagator_name: Cow<'static, str>, result: PropagResultTag, step: u64 },
    SearchPush     { depth: u32, decision_var: VarId, decision_value: i64, step: u64 },
    SearchPop      { depth: u32, step: u64 },        // depth = the depth being left
    SolutionFound  { step: u64, objective: Option<i64> },
    SnapshotTaken  { snapshot_id: u64, depth: u32, step: u64 },
    SnapshotSkipped{ depth: u32, reason: String, step: u64 },
    // bincode indices 0..=10 above are the base set of .cptrace v1/v2 (pinned by a test);
    // later variants are appended so files using only the base set still decode:
    SearchStarted  { step: u64 },                    // index 11: a search call began
    SearchEnded    { step: u64, status: String },    // index 12: Debug form of its SolveStatus
    SearchPushRemove { depth: u32, decision_var: VarId, decision_value: i64, step: u64 }, // index 13: x != v
}
// PropagResultTag = Changed | NoChange | Failure
```

`TraceObserver` never emits `MinUpdated` / `MaxUpdated` (replay still checks them). Structured-variable decisions are traced as `SearchPush` / `SearchPushRemove`.

**Planned**: timestamps and durations (`timestamp_ns`, `duration_ns`) on events, and per-propagator events (today a node's fix-point is reported as one `"fix_point"` propagation, with the failing propagator's name on failure).

**Emitting events**: `yanju-core` defines `SearchObserver<S>` (`Solver::set_observer` / `clear_observer`; hooks `on_search_start`, `on_push`, `on_pop`, `on_propagation_start/end`, `on_failure`, `on_solution`, `wants_snapshot`/`on_snapshot`, `on_search_end`; domain events (`on_var_fixed`, `on_domain_pruned`) opt-in via `wants_domain_events()`; no observer = one predictable branch per hook site; an interrupted fix-point reports neither `on_propagation_end` nor `on_failure`, only `on_search_end`). `yanju_trace::TraceObserver` implements it and records into a `SharedTracer` (batched; `with_domain_events`, `with_propagation_events`, `with_snapshot_interval`, `with_flush_every`, `from_config`). Every search call is bracketed by `SearchStarted` / `SearchEnded`, so traces of several calls (restarts, LNS, `solve` then `minimize`) form one replayable stream.

**`Tracer`**: `Tracer::new()` / `with_file(path)` (truncates; writes the magic) / `with_open_file(file)`, `record`, `subscribe()` (`tokio::sync::broadcast`, capacity 256, `set_broadcast_capacity` to change before subscribing), `enable`/`disable`/`is_enabled`, `buffer()` (ring buffer, default K = 1000 events), `drain_events`, `flush`, `take_snapshot`, `take_replay_snapshot`, `snapshots()`, `set_max_snapshot_bytes`, `set_snapshot_capacity`, `set_snapshot_memory_budget`, `set_snapshot_spill`, `snapshot_spill_status`; **file cap**: `set_max_file_bytes(Option<u64>)`, `file_bytes()` (header + v2 framing counted), `file_full()`, `file_full_at()` (step of the first event not written), `file_missing_from()`, `file_offset_at_or_before(step)`. The first event that would exceed the cap and every later one are left out of the file, which stays a valid v2 prefix; the ring buffer and the broadcast continue. Shared use via `SharedTracer = Arc<Mutex<Tracer>>` (`new_shared_tracer()`). The file sink is buffered (`BufWriter`) and flushed on `SolutionFound`, snapshot events, `flush()` and drop; a write failure disables the file sink only (tracing continues in memory).

**`.cptrace` file format**:
- **v2** (written by this version): 8-byte magic `CPTRACE2`, then records `[len: u32 LE][crc32(len bytes): u32 LE][payload: len bytes of bincode TraceEvent][crc32(payload): u32 LE]` (IEEE CRC-32, no extra dependency). The header checksum distinguishes a garbage length mid-file from a truncated tail. Max record 16 MiB (`MAX_RECORD_BYTES`); larger claimed lengths are `Corrupt` and oversized events are not written.
- Reading rules: a truncated final record (crash mid-write) is a clean end of stream; any other damage (bad header/payload checksum, undecodable payload, trailing bytes in a record) is `TraceError::Corrupt`; wrong magic is `BadMagic`.
- **v1 compatibility**: legacy files (`CPTRACE1` + back-to-back unframed bincode events) are still readable; there a garbage length ≤ 16 MiB mid-file remains indistinguishable from a truncated tail (known residual, v1 only).
- API: `read_cptrace(path)`, `read_cptrace_since(path, from_step)` (events with `step >= from_step`), the constant-memory streaming `scan_cptrace_until(path, |event| ControlFlow<()>)` (early exit) and `scan_cptrace_file_from` (positional reads on a held handle; used by `yanju-web` catch-up). Errors: `TraceError::{Io, BadMagic, Corrupt}`.

**Snapshot system**:
- `Tracer::take_snapshot(depth, &bytes)` stores serialized state (bincode; `ReplayState::to_bytes`) in a `SnapshotStore`, a ring buffer of the most recent K snapshots (default `DEFAULT_CAPACITY` = 1000) **and** bounded by a total-bytes budget (`DEFAULT_MAX_TOTAL_BYTES` = 256 MiB, `SnapshotStore::with_limits(cap, max_total_bytes)`, adjustable with `SnapshotStore::set_max_total_bytes` / `Tracer::set_snapshot_memory_budget`). With spilling configured (`SpillConfig { dir, max_disk_bytes }`; the `Tracer` default is the system temp dir with a 1 GiB cap, `set_snapshot_spill(None)` turns it off), overflow moves the oldest in-memory snapshots to an append-only spill file instead of evicting them. The file is private (`create_new`, 0600), created on the first overflow and removed with the store; on Unix it is unlinked right after creation, so nothing is left behind on SIGKILL. A snapshot larger than the whole memory budget goes straight to disk. `get` returns `Cow<Snapshot>` (read back from disk when spilled), `try_get` reports I/O errors, and `replay_from` maps them to `ReplayError::SnapshotUnreadable`. The first spill and a full or failing spill file are logged with `tracing::warn!` and exposed as `SpillStatus`. Past the disk cap, memory eviction resumes. The count bound evicts in memory and on disk alike. Once no stored snapshot remains on disk, the file is truncated and reused. Reads are positional (`read_exact_at`), so concurrent `&SnapshotStore` readers are safe. Spill writes run under the tracer lock. A snapshot that cannot be stored (larger than the budget with spilling off, allocation failure via `try_reserve_exact`, or a failed spill write) is refused with `SnapshotError::Oom` / `SnapshotError::Spill`, evicts nothing, and a `SnapshotSkipped` event is emitted.
- The snapshot payload is a `ReplayState { depth, step, assigned, assigned_depth }` — a minimal replayable state reconstructed from events, not a full solver dump. `assigned_depth` is a backward-compatible trailer (**depth-aware snapshots**): payloads without it still decode.
- **Replay API**: `replay_from(&store, snapshot_id) -> Replay` (takes the `SnapshotStore`, not just an id), then `.with_var_fixed(var, value)` (forced at depth 0, never undone; conflict → `ReplayError::StateMismatch`), `.from_depth(d)` (`d` must not exceed the snapshot depth), `.run(&events) -> Result<ReplayState, ReplayError>` (events with step ≤ the snapshot's are skipped). Depth-aware snapshots replay *past* the snapshot subtree (pops undo the snapshot's own assignments, back to the root); payloads without depths stop when a pop would leave the snapshot subtree. A snapshot belongs to one search call: replay **stops at the call boundary** (`SearchEnded` / `SearchStarted`).
- **`ReplayCursor`**: step-by-step replay with per-depth undo (`apply(&event)`, `state`, `is_depth_aware()`); on `SearchStarted` it **resets to the state it was created with** (a call may end at depth > 0 and root assignments are never undone), so multi-call traces replay as one stream for forward/backward stepping; checks consistency (monotone steps, push/pop depth, assignment conflicts) and rejects trailing/ill-formed state with `StateMismatch`. The web debugger has its own client-side replay (`replay.js`, Feature 7c).
- `ReplayError::{SnapshotNotFound(id), StateMismatch(msg), SnapshotUnreadable { id, reason }}`.
- Streaming: `tokio::sync::broadcast` → WebSocket → debugger UI (Feature 7).

**Edge cases**: snapshot OOM / over budget → spill, or skip + emit `SnapshotSkipped`; client disconnect → events keep going to the file, replayed on reconnect (`since`); state mismatch on replay → `ReplayError::StateMismatch`; crafted length prefixes cannot cause unbounded allocation (16 MiB cap, bincode limit).

---

### Feature 7: Web Platform (`yanju-web` + `web/`)

`yanju-web` (Axum 0.7) serves the trace stream, `POST /api/solve`, `POST /api/validate` (same checks, returns `{"ok":true}` or the 422 error, no solve gate), `GET /api/kinds` (constraint kinds with parameter layouts, heuristics, consistency names), and an embedded single-page frontend at `/` (`/app.js`, `/replay.js`, `/tree.js`, `/app.css`; strict CSP, `no-cache`, `nosniff`). The frontend has three tabs: 7a as a JSON `CpModel` editor, 7b as a form-based one-way builder, 7c as the debugger. Each subsection below lists what is implemented and what is planned. User guide (routes, JSON format, UI): `docs/user/web-ui.md`. **Planned**: the `web/` React frontend of the original design.

#### 7-impl. `yanju-web` server
- **Routes**: `GET /health` → `{"status":"ok"}`; `POST /trace/enable`, `POST /trace/disable` → 200; `GET /trace/snapshot` → JSON array of the tracer's buffered events (ring buffer, last 1000); `GET /trace/stream` → WebSocket upgrade streaming `TraceEvent` JSON frames, optional `?since=N` catch-up (events with `step > N`); `POST /api/solve`, `POST /api/validate`, `GET /api/kinds`; the static UI.
- **`POST /api/solve`**: body `{"model": CpModel, "config": {time_limit_ms, node_limit, all_solutions, max_solutions, trace: {domain_events, snapshot_interval}}}`. Response (serialized directly to bytes, no JSON value tree): `{"status", "solutions": [[i64]], "objective", "stats", "truncated", "optimal", "max_solutions", "trace": {"first_step","last_step"}|null}`. `optimal` is true only with an objective, a found solution and a search that finished without hitting the time/node limit (conservative: a limit hit reports false). `max_solutions` echoes the **effective** cap = `min(requested (default 1000), 10000, 2_000_000 / n_vars)` (at least 1), so one response holds at most 2M values. Errors `{"error": msg}`: **422** invalid/unsupported model or body **and models over `ModelLimits::default()`** (`ResourceLimit`, checked before the solve gate is taken), 413 body > 1 MiB, 409 a solve is already running, 500 solver panic. **Time limit** default 10 s, max 60 s, enforced by a per-request watchdog task that raises the solver's cancel flag (`NativeBackend::set_cancel_flag`) at the limit, which is polled on every propagator revision, so even a single long fix-point stops (a watchdog stop is reported as `Timeout`) and the gate is released.
- **Security**: binds **loopback only** — `CP_WEB_ADDR` (default `127.0.0.1:8080`) or `--port N`; non-loopback addresses are rejected at startup, unknown CLI args are rejected. Middleware: the `Host` header must be a loopback authority with the bound port (anti DNS-rebinding), WS upgrades and non-GET/HEAD/OPTIONS requests carrying a non-loopback `Origin` get 403 + JSON error (anti cross-site WS hijacking / CSRF); a missing `Origin` (curl, native clients) is allowed.
- **Env vars** (complete list; an invalid value is a startup error): `CP_WEB_ADDR`; `CP_WEB_TRACE_FILE` (`.cptrace` sink; enables `since` catch-up and the refill of events lost to broadcast lag; the file is truncated at startup. Unset → a private temporary file (`create_new`, 0600, system temp dir, 256 MiB cap unless `CP_WEB_TRACE_MAX_BYTES` is set). On Unix it is unlinked right after startup; elsewhere it is removed on Ctrl-C/SIGTERM. An unwritable temp dir means a warning and no file. Lagged events are refilled until the file is full. Empty string → no file. Resync seeks via `Tracer::file_offset_at_or_before` (one index entry per 4096 records) and `scan_cptrace_file_from`. It never reads past `Tracer::file_missing_from()`, the step at which the cap was reached or a write failed; steps past it are reported as `lagged` at once. Ctrl-C/SIGTERM/SIGHUP exit at once); `CP_WEB_CATCHUP_MAX` (max events replayed per `since` client, default 100 000); `CP_WEB_TRACE_MAX_BYTES` (max `.cptrace` size incl. header/framing, default 1 GiB = 1073741824; strict positive integer; applied via `Tracer::set_max_file_bytes`); `CP_WEB_SNAPSHOT_MEM_BYTES` (snapshot memory budget, default 256 MiB); `CP_WEB_SNAPSHOT_SPILL_MAX_BYTES` (snapshot spill cap, default 1 GiB, `0` disables spilling).
- **WebSocket frames** (all JSON text): a `TraceEvent` object per event; `{"lagged": n}` — exactly `n` events the client missed that the file cannot supply; `{"truncated": {"cap", "skipped_from_step", "skipped_to_step"}}` — a catch-up/refill was capped at `CP_WEB_CATCHUP_MAX` and that step range was skipped; `{"catchup_error": "..."}` — `since` without a trace file, or a read/corruption error; `{"trace_file_full": {"max_bytes", "at_step"}}` — sent once per client when the file cap was reached; `at_step` is the first step missing from the file, so `since` catch-up can no longer supply steps >= `at_step` (live streaming continues); `{"snapshot_spill": {"memory_budget", "spilled", "disk_bytes", "exhausted", "error"}}` — sent when replay snapshots first spill to disk and when the spill file is full or failed. Notices are checked on connect, every 64 steps and on the ping tick. Catch-up streams the file through a bounded channel (constant memory: 3 idle `since=0` clients on a 160 MB trace ≈ 2.5 MB RSS). Live/file handover: tracer steps are consecutive, the server tracks the next step each client is owed, refills gaps from the file (same cap/truncated rules), drops events < expected (no false lag), so there are no duplicates and no gaps.
- **Keepalive**: server ping every 30 s; clients silent for 90 s are dropped; every send is under the idle timeout so a never-reading client cannot pin a thread.
- Catch-up / lock work runs in `spawn_blocking`; locks are poison-tolerant. Solvers must run on `spawn_blocking`, never on the async runtime. `/api/solve` with `trace` runs the solver on `spawn_blocking` and feeds the shared tracer through `NativeBackend::with_tracer`.

#### 7a. Code Editor
- **Implemented**: a textarea editing a JSON `CpModel` (the `model` part of `/api/solve`) with a line-number gutter; templates (n-queens, pigeonhole, a `Cumulative` schedule, a magic square, a `Table` model) and **Format**; live validation (400 ms after the last keystroke, through `/api/validate`; JSON syntax errors located client-side); run configuration (time / node limits, all solutions, max solutions, trace, domain events, snapshot interval); **Run** → `/api/solve` → results panel (status, objective, `optimal`, truncation, traced step range, stats, solution table).
- **Planned**: Monaco editor, Rust syntax, `yanju-core` API completions; file tree (models, app snippets, examples), inline `rustc` diagnostics. Needs the sandboxing decision (open question 6) and the LSP choice (open question 2).

#### 7b. GUI Model Builder (code-generating, one-way)
- **Implemented**: a form that generates JSON into the editor, one way (editing the JSON does not update the form): add variables (name, min, max); add constraints by picking a kind from `/api/kinds` (its `vars_doc` / `params_doc` shown), an ordered scope and kind-specific parameters; objective (none / minimise / maximise), heuristic, consistency, optional branching order; **Generate JSON into editor**. Built-in `CpModel` kinds only; no custom expressions.
- **Planned**: drag-and-drop canvas (React Flow) with a palette of IntVar, BoolVar, SetVar, SequenceVar, constraint nodes, search node and objective node; flow drag → configure in sidebar → connect to variables → "Generate Code" → "Push to Editor" with Rust DSL output; explicit limitations shown in the UI (built-in constraints only; no custom Rust expressions; GUI does not update from code edits).

#### 7c. Trace Debugger
- **Implemented** (consumes `/trace/stream`): automatic reconnect with backoff and `?since=<last step>`, "reconnect from step 0", "load buffered (last 1000)"; one group per traced solve (`SearchStarted`), matched to its `/api/solve` run; search tree (SVG, collapsible, green solutions / red failures, click to jump); step scrubber (first / -100 / previous / next / +100 / last) with the decision path, assignments with depths, and bounds and pruned values per variable at the selected event, computed client-side by `Timeline` in `replay.js` (checkpoints every 2000 events); virtualised event log filterable by event type and variable; server notices as banners. Limits: 400 000 events stored, 5000 tree nodes drawn per client.
- **Planned**: a domain evolution panel per variable (over time); a propagation log per node with timing (needs the planned event timestamps and per-propagator events, Feature 6); a snapshot list with replay from server-side snapshots; filters by constraint and depth range.

---

### Feature 8: Parallelism Design

**Principle**: all core types `Send + Sync + 'static`. No `Rc`, no `RefCell` in hot path. Reversible cells are `Arc`-shared atomics (`Relaxed`); parallel search gives each worker its own `Solver`.

**Portfolio solving** (implemented, see Feature 3):
```rust
let result = PortfolioSolver::new(build_fn, configs).threads(8).solve();
```
`build_fn: Fn(usize, &SolveConfig) -> Solver<S> + Sync` builds one fresh solver per config on its worker thread (`Solver` is not `Clone`); workers are `std::thread::scope` threads sharing an `AtomicBool` cancel flag (`Solver::set_cancel_flag`).

**Work-stealing DFS** — Status: planned (not implemented). Tree split at depth D → N Rayon threads; idle threads steal subtrees. Rayon is the intended library for this; no crate uses it today.

**GPU readiness** — Status: planned (design only; no GPU code exists):
- Bitset domains: flat words (`SmallVec<[u64; 4]>` semantics externally; atomic words internally) — implemented.
- `u32` ids (`VarId`, `PropId`) — implemented.
- No linked lists in hot path — implemented.
- **Planned**: Structure-of-Arrays layout for variable arrays (`VariableStore` holds one `IntVar` per variable today).
- **Planned**: `CudaAc3`, a drop-in `ConsistencyAlgorithm` impl: `solver.add_property(CudaAc3::new(device))`.
- **Planned**: GPU-backed ML heuristics: `BranchingHeuristic` returns `Decision` to CPU after GPU inference.

---

### Feature 9: CP×Learning Extension Points (`yanju-extensions`)

Interfaces only; **bodies are `todo!()` by design** (tests assert the constructors panic). The crate depends on `yanju-core` and `yanju-trace`. Implemented shape:

```rust
pub trait MLModel: Send + Sync {                // pluggable pruning model
    fn predict_prunings(&self, domain_sizes: &[usize]) -> Vec<(usize, i64)>;
}
pub struct MLPropagator<S: StateManager, M: MLModel>;      // impl Propagator<S>; new(model, id)
pub trait BranchingModel: Send + Sync {
    fn select_variable(&self, domain_sizes: &[usize], degrees: &[usize]) -> Option<usize>;
}
pub struct MLHeuristic<S: StateManager, M: BranchingModel>; // impl BranchingHeuristic<S>; new(model)
pub struct DataMiningExtractor;   // new(tracer: SharedTracer), tracer(), extract_features() -> Vec<f64>
pub struct ReinforcementLearner<M: BranchingModel>;  // new(model, learning_rate), reward(&[(usize, i64)]), penalise(..)
```

`extract_features` returns one `f64` per feature dimension.

**Planned** (not implemented): the bodies above, and the learning-loop methods of the original sketch: `MLPropagator::update_model(&SolveTrace)` / `confidence()`, `MLHeuristic::update_from_outcome`, `DataMiningExtractor::extract(&SolveTrace) -> Features`. There is no `SolveTrace` type: traces are `TraceEvent` streams (Feature 6), so these methods would take events. The `CoverageMeasure` trait and a trace-to-transactions extractor for `yanju-mining` are planned too (Feature 10).

---

### Feature 10: Constraint-Based Data Mining (`yanju-mining`)

Status: implemented, except the `yanju-extensions` hooks (planned). User guide: `docs/user/pattern-mining.md`.

**What it does**: Rust port of OscaR-ML: frequent / closed / discriminative itemset mining, sequential pattern mining (with time constraints), frequent episode mining, and optimal classification trees, all as native global constraints on this solver. Decomposed models exist only as declared baselines (`yanju_mining::decomp`, below). Motivation: the CPMpy port (`cp4dm-cpmpy-oscar-ml`) had to re-implement a CP engine inside the CPMpy solver interface because CPMpy cannot host stateful incremental globals; here they are first-class propagators.

**Licence**: `yanju-mining` is LGPL-2.1-or-later (derivative of OscaR-ML, see `crates/yanju-mining/NOTICE`); the generic building blocks it needs live in the MIT/Apache crates (user decision; `docs/dev/licensing.md`). **Planned**: Python access through a separate LGPL package `yanju-mining` (Feature 11), never inside the MIT/Apache `yanju` wheel.

**Layering** (what is generic goes down, what is mining-specific stays in `yanju-mining`):

| Layer | Additions | Reused for |
|---|---|---|
| `yanju-core` | `state::RevWords` (reversible `u64` array, per-word trailing, both managers, no `StateManager` trait change); `state::RevSparseSet` (permutation + reversible size); manual node API on `Solver` (`push_node`/`apply`/`propagate`/`pop_node`); `solve_all_with(\|store\|)` (no per-solution allocation, early stop) | any incremental global constraint; custom search drivers (AND/OR, LDS, beam, ML rollouts); large enumerations |
| `yanju-propagators` | `ReversibleSparseBitSet` (Compact-Table core: collect / intersect / intersect-count / subset / count) | Compact-Table `Table`, coverage-based globals |
| `yanju-search` | `StaticOrder` heuristic with value selector (OscaR `binaryStatic`); generic cached AND/OR search driver over the manual node API | tree learning, decomposable optimisation |
| `yanju-mining` | `data`, `fim`, `spm`, `fem`, `tree`, `pattern`, `decomp`, `api` (below) | — |
| `yanju-extensions` — **Planned** | `CoverageMeasure` trait (pluggable anti-monotone / discriminative measures over a cover); `DataMiningExtractor` turning solver traces into transaction databases mined by `yanju-mining` | CP4DM / DM4CP research loops |

**Global constraints** (Scala → Rust, semantics and counts must match OscaR's own tests):

| Module | Constraints |
|---|---|
| `fim` | `Fim` (frequency ≥ minsup), `ClosedFim` (`ClosedFimOptions` / `post_closed_fim_with`: ClosedFim+ shortcuts, skip refuted items and rescan on cover change; both off = OscaR), `CoverSize` (support as an int var), `CoverClosure` (closed + support var), `Zdc` (zero-diagonal-convex discriminative bound on (p, n) supports) + score functions (info gain, χ², Fisher, …); `post_association_rule_nv(_xyz)` (native-variable rule model `X → Y`, Belaid et al.: `z = x + y`, two `CoverSize`, confidence row `b·s_xy − a·s_x ≥ 0` where `a/b` is the smallest fraction with `b ≤ n` that is at least `num/den`, so any `u64` fixed-point confidence posts weights ≤ n + 1 and accepts exactly the rules with `den·s_xy ≥ num·s_x`) |
| `spm` | `Ppic`, `Ppdc`, `PpMixed` (prefix projection, pseudo-projected DB), `PpicT` (minspan/maxspan/mingap/maxgap; `post_ppict_with(.., span_bound)` adds the minimum-span bound), `PpicSup` (`post_ppic_sup`: the support of the pattern as an int var, pruning with `min(sup)` and re-pruning — then re-projecting — when it rises with the prefix unchanged); helpers `min_span_support(_in)` (support under a minimum span only; decreasing times read as span 0) and `oscar_ppict_occurs` (replay of OscaR PPICt's truncated projection; false for the empty pattern) |
| `fem` | `EpisodeSupport`, `EpisodeSupportT` (episodes in one long sequence, with time) |
| `tree` | `DTree` model builder, `CoverSizeSR`, `SplitPossible`, `SplitUseful`, `Dummy`, AND/OR search with cache and min-pruning (DL8-style optimal trees, Verhaeghe et al.) |

**Data loading** (`yanju_mining::data`): typed databases `TransactionDb` (optional labels, `split_by_label` for discriminative mining), `SequenceDb` (optional timestamps + the position tables PPIC/PPICt need), `EventSequence`, `LabeledBinaryDb`; `Vocabulary` (string tokens ↔ dense ids, item 0 = epsilon); a `Format` enum covering every OscaR format (TDB/FIMI, TDB+label, SPADE, BSPADE, SPMF ±header ±time, long sequence ±time, protein, Sparse/BinaryPre/BinaryPost) with readers, writers, extension+content detection and line-numbered errors; preprocessing (infrequent-item filtering with reindex maps, support ordering).

**One-call API** (`yanju_mining::api`): `FimMiner` (frequent / closed, length bounds, `include_empty`, infrequent-item filtering), `DiscriminativeMiner` (top-1 itemset by χ² / info gain / Gini / Fisher), `SpmMiner` (PPIC / PPDC / PPmixed, or PPICt with `TimeOptions`), `EpisodeMiner`, `mine_file(_as)` with format detection, pattern / time limits; the `mine` example is a small CLI over it. Every miner renumbers the items that occur densely before posting and translates patterns back, so memory follows the items used, not the largest id (except `FimMiner` with minsup 0, where itemsets of absent items qualify and every id is kept). `MiningStats::timed_out` is conservative (a run finishing just after the limit is flagged).

**Input validation**: FIM-family constraints reject an item variable used for two items (it would break closure reasoning); item ids are capped at `MAX_ITEM_ID` (10^7); SPMF `@ITEM` header names are stored sparsely; SPADE sequence-id gaps are capped at `n_rows + 10^6`.

**Pattern variables**: `yanju_mining::pattern` adds first-class pattern variables (`StructVar`s) beside the native-variable globals (which stay as baselines): the `PatternVar` contract, `ItemsetPatternVar` (required / possible / excluded items + shared cover), generic `MinSupport` and support view, `ClosedItemset`, size view, class supports (with `fim::Zdc`: discriminative mining on one variable), `PatternBranching`; `SequencePatternVar` (PPIC kernel, termination status) with `SequenceLength`, `PrefixAutomaton`, `SymbolCount`, and its time-constrained form (PPICt kernel shared with `spm::PpicT`, complete support for the minimum span), and episode variables over one long event sequence (`fem` engines as kernels, support counted by start). Design and differences with the original pattern-variable specification: `docs/dev/design/patternvar.md`.

**Decomposed baselines** (`yanju_mining::decomp`, level STD of the PatternVar study): CP4IM itemsets (`post_std_itemset`), the CPSM sequence decomposition (`post_std_sequence`: one `EmbedReif` per sequence, `ImplyEq` epsilon tail, `BoolSumReif` frequency, `NonEmptyPattern` so the empty pattern is never a solution, as in the native models) and STD concept learning, built from generic `yanju-propagators` constraints only; same solutions as the native models (`tests/decomp_parity.rs`). `std_*_entries` give their variable-occurrence counts (memory proxy).

**Testing**: OscaR's own test expectations ported; brute-force parity on fixtures and proptest-random databases; Trailing vs Copying and fix-point agreement (default fix-point, `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` for the FIM family); optimal trees vs brute force (60 random databases × depth 1–3 × complete / non-complete × cache / bound × value orderings × both managers).

---

### Feature 11: Python bindings (`yanju-py`)

Status: in progress (branch `feat/yanju-py`). User guide: `docs/user/python.md`. **Planned**: Julia bindings through a C ABI (`yanju-capi` + `Yanju.jl` over `ccall`), tracked as GitHub issue #44.

**What it does**: makes the solver usable from Python. You build a `CpModel` with a Python API, solve it on the native backend, and read solutions, the objective and statistics as Python objects. Install with `pip install yanju` (PyPI wheels; the user decides when to publish).

**Why `CpModel` and not `yanju-core` directly**: the IR already has validation, resource limits, JSON serialization and a backend contract. That keeps the binding thin, makes every model portable to the web UI (`/api/solve` accepts the same JSON) and to the bridges, and avoids exposing the generic `Solver<S>`, trait objects and `Arc`-shared cells to Python. The cost is that Python sees only the 33 `CpModel` kinds; the IR grows when needed (for example issue #7, sparse domains).

**Layout** (in this repository, not a separate one: the `yanju-*` crates are not on crates.io, and an IR change and its binding must land in the same commit):

```
bindings/python/
├── Cargo.toml          # crate `yanju-py`, lib name `_yanju`, crate-type cdylib, publish = false, [lib] test = false, doctest = false
├── pyproject.toml      # maturin build backend, project name `yanju`, dynamic version (= workspace version), requires-python >= 3.10
├── README.md           # PyPI long description
├── src/lib.rs          # PyO3 module `yanju._yanju`
├── python/yanju/__init__.py   # public API: re-exports + typed constraint helpers (pure Python)
├── python/yanju/_yanju.pyi    # type stubs of the native module
├── python/yanju/py.typed
└── tests/test_*.py     # pytest suite
```

- Workspace member, **not** in `default-members`, so `cargo build` / `cargo test` from the root are unchanged; `--workspace` (CI) includes it. `[lib] test = false` keeps `cargo test --workspace` from linking a test binary against libpython; the Python behaviour is tested with pytest.
- Dependencies: `yanju-bridges` (default features only: no JVM, no Gecode), `yanju-core` (`SolveConfig`, `SolveStatus`), `serde_json`, `pyo3` (features `abi3-py310` and the extension-module setup of the PyO3 version in use; macOS link arguments through `pyo3-build-config` in `build.rs` if that version needs them). One abi3 wheel per platform covers CPython 3.10+.
- **Licence**: Apache-2.0, like the core. `yanju-py` must not depend on `yanju-mining` (LGPL) directly or transitively; CI checks this with `cargo tree -p yanju-py`. The licence files and `THIRD_PARTY_NOTICES.md` go into the wheel and the sdist.
- **No hand-written `unsafe`** (PyO3 macros generate some; the crate has `#![deny(unsafe_code)]` unless the PyO3 macros make that impossible, in which case this is noted in the module docs). The Feature 1 statement "`yanju-bridges` is the only crate with `unsafe`" still holds for hand-written code.

**Python API** (module `yanju`; the native module `yanju._yanju` is private):

- `yanju.__version__`: the workspace version. `yanju.KINDS`, `yanju.HEURISTICS`, `yanju.CONSISTENCIES`, `yanju.ENGINES`: tuples of `ALL_KINDS`, `KNOWN_HEURISTICS`, `KNOWN_CONSISTENCY`, `KNOWN_ENGINES`.
- **`Model()`** (native class, subclassed in Python to add the typed helpers):
  - `int_var(min, max, name=None) -> IntVar`: appends a `VarSpec`; the default name is `x{index}`. `min > max` raises `InvalidModelError` immediately. `bool_var(name=None)` is `int_var(0, 1, name)`. `int_vars(n, min, max, prefix="x") -> list[IntVar]` names them `{prefix}{i}` with `i` from 0 to `n - 1`.
  - `add(kind, vars, params=()) -> None`: appends a `ConstraintSpec` as is. This is the generic escape hatch for every IR kind.
    - `vars` items are `IntVar`s of this model or integer indices (any object with `__index__`, e.g. numpy integers; `bool` raises `TypeError`, here and wherever an integer is expected, `limits` values included; the same `__index__` rule applies to every integer argument). An `IntVar` of another model raises `ValueError`; an index out of range raises `InvalidModelError`; another type raises `TypeError`. `params` are Python ints; a value outside `i64` raises `OverflowError`.
    - Shape errors (wrong arity, bad params) and unknown kinds are reported by `validate()` and `solve*()`, not by `add`, because validation is per model. `add` stays O(len(vars) + len(params)).
  - Typed helpers (pure Python, one per kind, each a call to `add` with the layout of `docs/user/web-ui.md`):
    - `all_different(xs, level="value")`; `level` is `"value"` (`[0]`) or `"domain"` (`[1]`).
    - `element(array, index, result)`; `table(xs, tuples)`; `negative_table(xs, tuples)`; `circuit(succ)`.
    - `cumulative(starts, durations, demands, capacity)`; `disjunctive(starts, durations)`.
    - `linear(coeffs, xs, rhs)`; `sum(xs, rhs=0)`; `sliding_sequence(xs, q, lo, hi, values)`.
    - `less_or_equal(x, y, c=0)`; `equal(x, y, c=0)`; `not_equal(x, y, c=0)`.
    - `absolute(x, y)`; `mul(x, y, z)`; `maximum(xs, y)`; `minimum(xs, y)`.
    - `is_equal(b, x, c)`; `is_less_or_equal(b, x, c)`; `is_equal_var(b, x, y)`; `is_less_or_equal_var(b, x, y)`.
    - `or_(bs)`; `is_or(b, bs)`; `element_2d(matrix, i, j, z)`; `lex_leq(xs, ys)`; `inverse(f, g)`.
    - `regular(xs, n_states, initial, accepting, transitions)`, where `transitions` is an iterable of `(from, symbol, to)`.
    - `bin_packing(items, sizes, loads)`.
    - `binary_table(x, y, pairs, algo=None)`; `binary_negative_table(x, y, pairs, algo=None)`; `binary_predicate(x, y, op, k=0, algo=None)`. `algo` is `None` (`0`, the model default) or one of `"AC3"`, `"AC4"`, `"AC6"`, `"AC2001"` (case-insensitive, `-`/`_` ignored); `op` is one of `"=="`, `"!="`, `"<"`, `"<="`, `"|-|=="`, `"|-|!="` (codes 0 to 5). An unknown `algo` or `op`, or a pair that is not of length 2, raises `ValueError`.
    - Argument mistakes the helper can see locally raise `ValueError`: `len(durations) != len(starts)`, `len(coeffs) != len(xs)` in `linear`, `len(sizes) != len(items)` in `bin_packing`, a tuple of the wrong length, `len(xs) != len(ys)` in `lex_leq`, or a ragged `matrix`. Everything else is left to `validate()`.
    - Helpers always write optional parameters explicitly. `all_different` writes `[0]` or `[1]`; `sum` writes `[rhs]`; `less_or_equal`, `equal` and `not_equal` write `[c]`, so defaults serialise as `[0]`.
  - `minimize(x)`, `maximize(x)`, `clear_objective()`.
  - `set_search(heuristic=None, consistency=None, engine=None, branching=None)` sets `SearchSpec`. Names are checked by `validate()`.
  - Read-only: `num_vars`, `num_constraints`, `vars` (`list[IntVar]`), `objective` (`None` or `(IntVar, "min" | "max")`).
  - `validate(limits=None) -> None` runs `Backend::Native.validate_model` and then `check_limits`, raising the mapped exception.
  - `to_json() -> str` (the `CpModel` JSON of `/api/solve`) and `Model.from_json(s) -> Model` (classmethod; a non-`str` argument raises `TypeError`; `serde_json` errors raise `InvalidModelError`; the model is not validated until it is used). The round trip is exact: `Model.from_json(m.to_json()).to_json() == m.to_json()`.
  - `Model` accepts and ignores constructor arguments, so Python subclasses may define their own `__init__`. `copy()`, `from_json` and `__deepcopy__` create the new instance through `cls.__new__(cls)` (no `__init__` call) and `copy()` also copies the instance `__dict__` (shallow for `copy.copy`, deep for `copy.deepcopy`). In that copy every `IntVar` of the source model is replaced by the `IntVar` of the same index in the new model (also inside containers for the deep copy; for the shallow copy only direct attribute values and flat lists/tuples of `IntVar`s held directly by an attribute, which become new lists/tuples; other containers stay shared), so the common pattern `self.xs = self.int_vars(...)` keeps working on the copy. `IntVar` copies are itself. `__slots__` of subclasses and `__new__` overrides with required arguments are not supported by `copy`/`from_json` (documented).
  - Read-only accessors never raise on an unvalidated model: `repr` and `objective` of a model whose objective index is out of range show `?` / raise `InvalidModelError`.
  - Mutating a `Model` while it is being solved (from another thread or a signal handler) is allowed and does not affect the running solve, which works on its own clone; a borrow conflict is never a panic.
  - `int_vars(n, ...)` rejects a batch `n` that would push the variable count past `u32::MAX` with `ValueError` (nothing is added); allocation failure is `MemoryError`. Model size is otherwise limited at solve time by `limits`, as for `int_var`.
  - `copy() -> Model`: an independent deep copy, also used by `copy.copy` and `copy.deepcopy`. `__repr__` shows the numbers of variables and constraints and the objective.
  - `solve(*, time_limit_ms=None, node_limit=None, limits=None) -> SolveResult`.
  - `solve_all(*, max_solutions=None, time_limit_ms=None, node_limit=None, limits=None) -> AllSolutions`. A model with an objective raises `InvalidModelError`. `max_solutions=0` raises `ValueError`.
  - `limits` is `None` (`ModelLimits::default()`), the string `"unlimited"` (`ModelLimits::UNLIMITED`) or a dict that overrides some `ModelLimits` fields by name. An unknown key, a negative value or any other string raises `ValueError`; another type raises `TypeError`.
- **`IntVar`** (immutable): `index`, `name`, `min`, `max`. `__index__` returns `index`, so an `IntVar` works wherever an index is accepted. Equality and hash are by `(model identity, index)`. `__repr__` is `IntVar(name, [min, max])`. A `Model` and the `IntVar`s it creates share an internal model id (a process-wide counter); `copy()` and `from_json` get a new id.
- **`SolveResult`**:
  - `status`: `"sat"`, `"unsat"`, `"timeout"` or `"unknown"` (lower-case `SolveStatus`).
  - `values`: `tuple[int, ...]` in model-variable order (built once and cached; immutable, so the result cannot disagree with itself), or `None` without a solution.
  - `objective`: `int` or `None`.
  - `is_optimal`: `True` only with an objective, a solution and `stats["interrupted"] == False`; this is the `/api/solve` `optimal` rule.
  - `stats`: a dict with keys `nodes`, `backtracks`, `solutions_found`, `wall_time_ms`, `propagation_calls` and `interrupted`.
  - `result[x]` (an `IntVar` or an index) gives the value. Without a solution it raises `LookupError`; an index out of range raises `IndexError`.
  - `as_dict() -> dict[str, int]` maps variable names to values (a later duplicate name wins). `__repr__` shows the status and objective.
- **`AllSolutions`**:
  - `solutions` (`tuple[tuple[int, ...], ...]`, built once and cached); `__len__`, `__iter__` and `__getitem__` over it (a slice gives a tuple, an out-of-range index of any size `IndexError`, a `bool` `TypeError`).
  - `stats["solutions_found"]` is the solver's count, so it is `max_solutions + 1` when `truncated`.
  - `status` and `stats` as above.
  - `truncated`: `max_solutions` was reached. The binding asks `solve_all_limited` for `max` and keeps the first `max` of the `max + 1` returned.
  - `complete`: `not truncated and not stats["interrupted"]`, i.e. the list is every solution.
- **Exceptions**: `YanjuError(Exception)` is the base. `BridgeError` maps to:

  | `BridgeError` | Python exception | Notes |
  |---|---|---|
  | `InvalidModel` | `InvalidModelError(YanjuError, ValueError)` | |
  | `UnsupportedFeature` | `UnsupportedFeatureError(YanjuError)` | attributes `constraint`, `backend` |
  | `ResourceLimit` | `ResourceLimitError(YanjuError)` | |
  | `Unavailable` | `UnavailableError(YanjuError)` | |
  | everything else (`FfiPanic`, `WorkerLimit`, `NotReady`, `BridgeTimeout`, `JvmNotFound`, `GecodeVersionMismatch`) | `SolverError(YanjuError)` | |

  The message is the `BridgeError` display string. A panic in the solver raises `SolverError` and never aborts the interpreter.

**Solving, GIL and Ctrl-C**:
- `solve*` validate and check limits, clone the `CpModel` and build a `NativeBackend` (with `with_limits`) while holding the GIL. Errors are raised before any thread starts.
- The search then runs on a scoped worker thread with a fresh cancel flag (`set_cancel_flag`). The calling thread releases the GIL and waits on the result with a timeout of about 50 ms. Between waits it briefly takes the GIL and calls `check_signals()`.
- If a signal handler raises (for example `KeyboardInterrupt` from Ctrl-C), the binding sets the cancel flag, joins the worker (the search stops within one propagator revision) and re-raises that exception. So Ctrl-C stops a long solve, and other Python threads run while it searches.
- A worker panic is caught and raised as `SolverError`.
- `time_limit_ms` and `node_limit` go into `SolveConfig` unchanged. A time limit gives status `"timeout"` and a node limit gives `"unknown"`, as in Feature 1.
- No trace and no solution callbacks in v1. **Planned**: a pull-style solution iterator (the solver runs on a worker and solutions go through a bounded channel), and tracing to a `.cptrace` file.
- Only the native backend: the published wheel builds no bridge features. **Planned**: `backend=` once a wheel can carry Gecode/JVM support.

**Edge cases**:
- Empty model (no variables): `solve()` gives `"sat"` with `values == []`, and `solve_all()` gives exactly one empty solution.
- `Model.from_json` with malformed JSON, a missing required field or a wrong type raises `InvalidModelError`. Unknown fields are ignored and `objective` may be absent, as in `CpModel`'s serde layout. An unknown constraint kind passes `from_json` and raises `UnsupportedFeatureError` at `validate`/`solve`.
- Index and bound conversion: a Python int outside `i64` raises `OverflowError`; an index outside `u32` raises `OverflowError`.
- `time_limit_ms=0` gives `"timeout"` (the solver stops at its first clock read), as `SolveConfig` does.
- Solving the same `Model` from several Python threads at once is allowed: each solve works on its own clone.

**Planned: `yanju-mining` Python package** (separate distribution, LGPL-2.1-or-later):
- **Why separate:** `yanju-mining` is LGPL (port of OscaR-ML, see `docs/dev/licensing.md`). Exposing it does not need the original authors' consent, since the LGPL already allows modification and redistribution; changing its licence would. A separate package keeps the `yanju` wheel purely Apache-2.0, so users who cannot take LGPL dependencies just skip it.
- **Layout:**
  - `bindings/python-mining/`: crate `yanju-mining-py` (licence LGPL-2.1-or-later, `publish = false`), PyPI project `yanju-mining`, import package `yanju_mining`.
  - It depends on `yanju-mining` and the core crates, and on the `yanju` Python package for shared types where needed. The `yanju-py` crate still never depends on `yanju-mining`, and the CI check stays.
- **Scope (v1):** the one-call API of `yanju_mining::api`:
  - `FimMiner` (frequent / closed itemsets);
  - `DiscriminativeMiner`;
  - `SpmMiner` (PPIC / PPDC / PPmixed / PPICt with time options);
  - `EpisodeMiner`;
  - `mine_file(_as)` with format detection.

  Each takes in-memory data (lists of transactions, sequences or events) or a file path, and returns patterns with supports and `MiningStats`. Limits and Ctrl-C follow the `yanju-py` rules: the GIL is released and a cancel flag stops the run. Optimal decision trees and pattern variables come later.
- **Licence compliance in the wheel and sdist:**
  - ship the LGPL text, `crates/yanju-mining/NOTICE` and the MIT/Apache texts of the statically linked core crates;
  - set the licence metadata to `LGPL-2.1-or-later AND (Apache-2.0)`;
  - the sdist and the public repository provide the complete buildable source, which satisfies the LGPL relinking condition for statically linked Rust code.
- **Release:** its own tag prefix (`py-mining-v*`), the same TestPyPI and PyPI flow as `yanju`.
- Tracked as GitHub issue #43.

**Packaging and CI**:
- Local build: `cd bindings/python && maturin develop` (in a virtualenv), then `pytest`.
- CI job `python` (in `ci.yml`): Python 3.10 and 3.13 on Linux, plus macOS on 3.13. It builds with `maturin develop`, runs `pytest bindings/python/tests`, and checks that `cargo tree -p yanju-py -e normal` has no `yanju-mining`.
- The `msrv` job builds the crate too, so the chosen PyO3 version must support Rust 1.85.
- Release workflow `.github/workflows/python-wheels.yml`, triggered by a tag `py-v*` or by hand:
  - `PyO3/maturin-action` builds abi3 wheels for manylinux x86_64/aarch64, macOS x86_64/arm64 and Windows x86_64, plus an sdist.
  - It runs the test suite on the built wheels (every built platform that a GitHub runner can execute) and publishes with Trusted Publishing (OIDC, no token): a manual run publishes to TestPyPI only (even when started on a tag), a pushed `py-v<version>` tag to PyPI only, after checking that the tag equals the package version. Third-party actions are pinned by commit SHA.
  - The PyPI project and trusted publisher are configured by the user; until then the workflow builds and uploads artifacts only. TestPyPI comes first.
- The PyPI name `yanju` is to be confirmed as available by the user.

**Testing** (pytest, `bindings/python/tests/`): every typed helper, checked against its expected `ConstraintSpec` (through `to_json`) and against a brute-force Python enumeration on small domains. Also tested:
- n-queens (6: 4 solutions, 8: 92) through `solve_all`;
- a known minimization and maximization optimum;
- an unsatisfiable model;
- node and time limits;
- the error mapping for every reachable `BridgeError`;
- `limits` handling;
- the JSON round trip, and parity with the `crates/yanju-web` example models;
- `max_solutions` truncation;
- foreign `IntVar`s;
- the GIL being released during a solve (another Python thread makes progress);
- `KeyboardInterrupt` through `_thread.interrupt_main()` during a long solve: it is raised within 2 s and the model can be solved again afterwards.

---

## Data Model

**Primitive types (GPU-friendly)**:
- `VarId(pub u32)`, `PropId(pub u32)` — `u32` newtypes, GPU-compatible indices; structured-variable ids carry `VarId::STRUCT_TAG`
- `Domain`: activity bitset `SmallVec<[u64; 4]>` semantics (≤256 bits inline, heap beyond) + `(min, max, size)` cache, stored internally as `Relaxed` atomic words, over either a numeric span (**Bitset**, capped at `MAX_DOMAIN_WIDTH` = 2^24 values) or a shared sorted `Arc<[i64]>` universe (**Discrete**, capped at `MAX_DISCRETE_CARDINALITY` = 2^20 values, any span); `DomainStorage::Auto` default (see Feature 1 — Domain storage); serde-canonical (dense bytes fixed, validated decoding); `Eq` (value semantics, storage-independent); `next_value`/`prev_value`
- `Decision`: `{ var_id: VarId, value: i64, kind: DecisionKind::Assign | Remove | Refine(op) | Refute(op) }` (`Refine`/`Refute` act on structured variables; `value` is then the operation's argument)
- `Assignment`: `HashMap<VarId, i64>`
- `PropagResult`: `Changed | NoChange | Failure`

**Solver configuration** (`yanju_core::SolveConfig`). The consistency algorithm and the heuristic are not configuration fields: they are chosen with `add_property` / `set_branching`; parallelism is chosen with `PortfolioSolver` configs.
```
SolveConfig {
    time_limit_ms: Option<u64>,
    node_limit: Option<u64>,        // exact: stats.nodes <= limit; Some(0) opens no node
    trace_enabled: bool,            // advisory: asks a runner to attach an observer; the Solver ignores it
    snapshot_interval: u32,         // default 100; read by TraceObserver::from_config (0 = never)
    snapshot_buffer_size: u32,      // default 1000; read by TraceObserver::from_config
}
```

**Solver result**:
```
SolveResult {
    status: Sat | Unsat | Timeout | Unknown,   // node limit / cancel -> Unknown; time limit -> Timeout
    solution: Option<Assignment>,
    objective_value: Option<i64>,
    stats: SolveStats { nodes, backtracks, solutions_found, wall_time_ms, propagation_calls, interrupted },
}
```

**Layout principle**: flat arrays throughout; no `Box<dyn>` in hot propagation loop; vtable dispatch only at fix-point boundary (once per propagator revision and once per node for the heuristic).

---

## Error Handling

- **Hot path**: `PropagResult::Failure` (not `Err`) — no heap allocation.
- **Model construction**: bad inputs are handled by the type that detects them, not by a single error type: `Domain::try_from_range` / `try_from_values` / `try_from_values_with_storage` / `try_from_intervals_with_storage` / `SequenceVar::try_new` return `Option`; deserialising a `Domain` returns a serde error on malformed input; `Solver::solve_with_fixed` reports bad fixings as `Unsat`; `RegularDfa::new` returns an error on bad transitions.
- **App libraries**: `check_properties() -> Vec<…Violation>` (`PropertyViolation`, `RoutingViolation`, `SchedViolation`) and `solve*() -> Result<_, SolveError<V>>` (`Invalid | Infeasible | TooLarge | Unknown`), plus `SolutionViolation` from `check_solution`.
- **Bridges**: `Result<T, BridgeError>` — `JvmNotFound`, `GecodeVersionMismatch`, `UnsupportedFeature`, `BridgeTimeout`, `InvalidModel`, `ResourceLimit`, `Unavailable`, `FfiPanic`, `WorkerLimit`, `NotReady`.
- **Trace**: `TraceError { Io, BadMagic, Corrupt }`, `ReplayError { SnapshotNotFound, StateMismatch, SnapshotUnreadable }`, `SnapshotError { Oom, Spill }`.
- **Search panics**: a panic in a heuristic/propagator is unwind-safe for the solver (`SearchGuard`); `PortfolioSolver` re-raises a worker panic unless another worker produced a definitive result.
- **Web API**: HTTP 403 + JSON error body for bad `Host`/`Origin`; WS notice frames (`lagged`, `truncated`, `catchup_error`, `trace_file_full`, `snapshot_spill`). `/api/solve`: 422 invalid/unsupported model or `ResourceLimit`, 413 body > 1 MiB, 409 solve already running, 500 solver panic caught at the handler boundary; time limit default 10 s / max 60 s, enforced by a per-request watchdog (also inside a single fix-point); `max_solutions` default 1000 / cap `min(10000, 2_000_000 / n_vars)`, echoed back (enumeration stops early).
- **Logging**: the `tracing` crate is used for warnings (snapshot spilling in `yanju-trace`); no subscriber is installed by the crates. **Planned**: structured JSON logs, per-crate `RUST_LOG` levels, `trace_id` spans per solve.

---

## Testing Strategy

`cargo test --workspace` is green; `clippy -D warnings` and `fmt --check` are clean; the MSRV job runs on 1.85. Bridge tests that need a JDK or Gecode are `#[ignore]`d and run in the `bridges-solvers` CI job with `--include-ignored`; slow or timing tests (the 10-customer VRP test, mining `*_perf.rs`) are `#[ignore]`d and run with `--release -- --ignored`. n-queens lives in `yanju-propagators` tests (avoids a circular dev-dependency). Details per test kind: `docs/dev/testing.md`. Measured results: `BENCHMARKS.md`.

**Unit tests**: domain operations, `push`/`pop` invariants, `ReversiblePrimitive` set/get/restore; engine fix-points; textbook binary AC-3/4/6/2001 (Feature 2); heuristic variable selection; trace serialization roundtrip; solver hook, node-limit, unwind and interrupt tests.

**Property-based (`proptest`)**: domains never exceed bounds; `push`/`pop` are inverse; propagation is monotone; AC achieved after fixpoint; `next_value`/`prev_value` and lazy bounds; `SeqVar` operations; two-term and incremental sums; mining formats and globals. Failing seeds are kept in `*.proptest-regressions` files.

**Integration tests**: n-queens solution counts (n=12: 14,200 solutions, 291,675 nodes for all four engines); differential tests against brute force under both state managers, every fix-point algorithm and both domain storages; a random-walk stamp differential; brute-force cross-checks for scheduling (3000 random instances), routing (1500) and multi-vehicle VRP (3000); observer replay; `.cptrace` v2 fuzz-style tests; `/api/solve` limit tests; bridge tests: MaxiCP, OscaR and Gecode each solve n-queens(8) (92 solutions), every supported kind (independent checker), and 150–300 random optimisation models cross-checked against `NativeBackend` (same status and optimum). **Planned**: VRP benchmark subset on the real Solomon files (benches use generated Solomon-like instances); a Jobshop optimal-makespan integration test; running the JavaScript tests (`crates/yanju-web/static/tests/replay.test.mjs`) in CI.

**Benchmarks (`criterion`)**: `bench_core` (domain operation throughput, trailing push/pop and first touch), `bench_propagators` (n-queens first solution at n = 20 and all solutions at n = 10, per fix-point algorithm), `bench_search` (heuristics, restarts), `bench_hard` (yanju-search: hard instances; yanju-apps: VRPTW), `bench_apps` (scheduling, CVRP exact and LNS). CI compiles them (`cargo bench --workspace --no-run`). **Planned**: a verified portfolio-speedup benchmark (1/4/8 threads).

**Python bindings**: pytest suite in `bindings/python/tests/` (Feature 11), run by the `python` CI job; not part of `cargo test`.

**Trace correctness**: record → replay from each snapshot → same solution; `.cptrace` v1/v2 roundtrip, truncation and corruption tests; `yanju-web` catch-up boundary tests (0 duplicates, 0 gaps).

---

## Deployment

**Python package**: `pip install yanju` once published (Feature 11); from source: `cd bindings/python && maturin develop`.

**Library crates**: built from source (workspace version 0.1.0, versioned together). **Planned**: publishing to crates.io (`yanju-core`, `yanju-propagators`, `yanju-search`, `yanju-apps`, `yanju-trace`, `yanju-extensions`, and the others once their APIs settle).

**Web app**: `cargo run --release -p yanju-web` (optionally `-- --port N`) builds one binary with the frontend embedded; open `http://127.0.0.1:8080/`. **Planned**: Docker multi-stage build (Rust binary + Node frontend → Alpine), `docker run -p 8080:8080 rust-cp-platform`; it needs the planned React frontend or a static-only image.

**Local dev**: `cargo run -p yanju-web` serves the API and the embedded UI. **Planned**: the `web/` frontend with `npm run dev`.

**CI (GitHub Actions)** (`.github/workflows/ci.yml`, on pushes to `main` and `dev` and on pull requests to `main`): `test` (stable: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, `cargo test --workspace`); `msrv` (Rust 1.85: build + test); `proptest` (`proptest_state` with `PROPTEST_CASES=1000`); `bench-check` (`cargo bench --workspace --no-run`); `bridges-check` (`cargo check` of `yanju-bridges` with `jvm-bridge` and with `gecode-bridge`); `bridges-solvers` (Temurin 21 + `libgecode-dev`, real-solver bridge tests with `--include-ignored`); `python` (maturin build + pytest on CPython 3.10/3.13, no `yanju-mining` in `yanju-py`'s dependency tree). Release: `python-wheels.yml` (tag `py-v*`): abi3 wheels + sdist, PyPI Trusted Publishing. **Planned**: frontend build + type-check (with the planned React frontend), a nightly job (benchmark runs and bridge smoke tests).

**Deployment target**: local / lab server only (v1). Public deployment requires sandboxing (open question 6).

---

## Open Questions

1. **JVM bridge performance**: JNI per propagation step is expensive. Should bridges batch calls (send whole fix-point request, receive all events) via a thin Java-side orchestration class? *(Resolved: each solve is one whole-model call into a Java glue class — no per-propagation JNI.)*

2. **LSP in the web editor**: `rust-analyzer` server-side is several hundred MB. Options: (a) syntax + API completion only; (b) WASM `rust-analyzer` in browser; (c) full server-side LSP per session. Which for v1? *(Backlog, issue #8: the JSON `CpModel` editor stays; revisit only if a Rust DSL editor is adopted.)*

3. **Snapshot memory budget**: large model snapshots can be 10s of MB each. Acceptable memory cap? Should snapshots spill to disk automatically? *(Resolved: `SnapshotStore` is bounded by count (1000) and an adjustable total-bytes budget (default 256 MiB); when it is exceeded, a warning is logged and the oldest snapshots spill to disk up to a configurable cap (default 1 GiB), see Feature 6 and the `CP_WEB_SNAPSHOT_*` env vars; beyond that cap, or with spilling off, the oldest are evicted and an unstorable snapshot is skipped with `SnapshotSkipped`.)*

4. **Sequence variable interoperability**: MaxiCP's `SequenceVar` has a specific internal structure (member/possible/not-member bitmaps + insertion positions). Match exactly for bridge fidelity, or define a cleaner abstraction with a bridge adapter? *(Partly resolved: `SeqVar` is a port of MaxiCP's `CPSeqVar` (insertion-based); the positional `SequenceVar` is yanju-core's own abstraction (`fixed`/`possible` position domains + reversible member set) and `Sequence` has gap-free-prefix semantics; the bridge capability table keeps MaxiCP's native `"SequenceVar"` separate from `"SlidingSequence"`. **Planned**: a `CpModel` layout for sequence variables and a bridge adapter; no backend accepts `"SequenceVar"` today.)*

5. **`CpModel` IR completeness**: some native features (custom propagators, ML heuristics) have no bridge equivalent. Strict parity, or native-only features are acceptable? *(Resolved in practice: `Backend::validate_model` rejects unlisted constraints and heuristics with `UnsupportedFeature`, i.e. native-only features are acceptable and reported; the capability tables are verified, see question 13.)*

6. **Code execution sandboxing**: running user Rust server-side is a security risk for networked deployment. Should WASM target (`wasm32-wasi`) be designed in from the start (implications for FFI bridges, Rayon)? *(Backlog, issue #9; for now the server is loopback-only with Host/Origin checks, and `/api/solve` accepts only declarative JSON `CpModel`s — no user code is compiled or executed.)*

7. **Project name** *(resolved)*: **YAnJu CP Solver** (*Yet ANother JUstified*). Rust has no `.jl`-style suffix convention and the API guidelines discourage `-rs`/`-rust` in crate names, so the crates are `yanju-*` (renamed from `cp-*`); the repository rename is still pending.

8. **Rust version / MSRV** *(resolved)*: MSRV is **1.85** (lockfile v4 and edition-2024 dependencies rule out older toolchains); `rust-version = "1.85"` in `[workspace.package]`, `resolver = "3"`, CI `msrv` job.

9. **Portfolio threading model** *(resolved)*: `std::thread::scope` with a shared cancel flag, not Rayon (see Feature 3/8).

10. **`Sequence` constraint semantics** *(resolved)*: gap-free prefix — occupied positions are exactly `0,1,…,k-1`.

11. **Third-party `StateManager`s** *(documented, not implemented — issue #6)*: domain reversibility is only provided for the two built-in managers (closed world, recovered by `TypeId`); a third-party manager runs but does not restore domains on `pop()`. Supporting others would need a `save_domain`-style trait method; deferred until needed.

12. **Solver → trace wiring** *(resolved)*: `yanju-core` defines `SearchObserver<S>` (`Solver::set_observer`); `yanju-trace::TraceObserver` implements it, so `yanju-core` does not depend on `yanju-trace`. See Architecture.

13. **Bridge capability tables** *(resolved, confirmed by the user)*: verified against each solver's sources and by the 4-way random cross-check (Native/MaxiCP/OscaR/Gecode, 0 disagreements).

---

## Decisions Log

| Decision | Choice | Reason |
|----------|--------|--------|
| Implementation language | Rust (stable), MSRV 1.85 | Memory safety, zero-cost generics, `Send+Sync`, GPU-friendly layouts |
| State mechanism selection | Compile-time generic `<S: StateManager>` | Zero runtime overhead; type system enforces consistency |
| Built-in state managers | Trailing + Copy-based | Covers both major research paradigms |
| Modeling interface | Rust embedded DSL (builder API); JSON `CpModel` for the web UI and bridges | No parser to maintain; full Rust power for custom components |
| Web editor format | JSON `CpModel` (what `/api/solve` accepts), not Rust DSL source | Running user Rust server-side needs the sandboxing decision (open question 6) |
| GUI sync direction | Code canonical; GUI one-way code generation | Avoids AST round-trip complexity |
| Consistency algorithm API | `add_property(impl ConsistencyAlgorithm)`; default `QueueFixPoint` | MaxiCP idiom; familiar to target users. Queue with watch lists as in MiniCP / OscaR (`docs/dev/design/fixpoint-investigation.md`) |
| Parallelism library | Portfolio: `std::thread::scope`; Rayon planned for work-stealing DFS | Portfolio = a few long, blocking, cancellable runs sharing an `AtomicBool`; scoped threads fit better and keep a dependency out of `yanju-search` |
| `Sequence` constraint semantics | Gap-free prefix: positions `0..k-1` | Spec was silent; confirmed by the user |
| `PortfolioSolver` entry point | `new(build_fn, configs).threads(n).solve()` | `Solver` is not `Clone`; each worker builds its own |
| Search extension hooks | Additive `BranchingHeuristic` hooks + `solve_with_fixed`/`minimize_with_fixed` + cancel flag in yanju-core | Enable LNS, dom/wdeg, impact-based, restarts, portfolio cancel without yanju-core knowing strategies (user-approved) |
| `.cptrace` format | v2: `CPTRACE2` + CRC-framed records; v1 still readable | Distinguish mid-file corruption from truncated tail; no new deps |
| Web exposure | Loopback only + Host/Origin checks | Local-only v1; anti DNS-rebinding / CSRF / WS hijacking |
| Web frontend | Vanilla JS embedded in `yanju-web`; React planned | No build step, no external loads, strict CSP |
| Async runtime | Tokio | WebSocket in `yanju-web`; not used in core solver |
| Bridge mechanism | `j4rs` + embedded Java glue (MaxiCP/OscaR); hand-written C++ shim via `cc` (Gecode) | j4rs cannot pass Java lambdas; bindgen cannot bind Gecode's C++ API |
| Domain representation | `SmallVec<[u64;4]>` bitset + interval cache | GPU-friendly, SIMD-compatible, fast bounds |
| Domain storage: Auto default | `DomainStorage { Bitset, Discrete, Auto }`, `Auto` the default for `from_range`/`from_values` (user decision). Discrete = immutable sorted `Arc<[i64]>` universe (≤ 2^20 values) + rank-indexed activity bitset; Auto = Bitset for spans ≤ 256 or density ≥ ~1/64 (Bitset payload ≤ Discrete payload), Discrete otherwise; ranges always Bitset; dense serde bytes fixed, Discrete in a tagged envelope | Wide sparse domains (e.g. XCSP3 values spread over `i64`) would otherwise be rejected or cost the span; Discrete makes memory/trail/iteration proportional to the cardinality while dense models keep the exact Bitset behaviour. The 1/64 threshold is memory-based and conservative (only clearly sparse sets switch); the layout benchmark shows Discrete trails up to ~28× cheaper at that density but membership ~5× slower, so it is a tunable trade-off |
| Trace streaming | `tokio::sync::broadcast` → WebSocket | Low-latency; survives client disconnect |
| GPU strategy | Design for it; do not implement | Drop-in trait impls when needed |
| v1 deployment | Local / lab server only | Eliminates auth, multi-tenancy, sandboxing |
| Snapshot serialization | `bincode` | Fast, compact, widely used in Rust ecosystem |
| Project name | YAnJu CP Solver (*Yet ANother JUstified*) | Crates `yanju-*`, repository not renamed yet; no `-rs` suffix (Rust API guidelines) |
| Role of bridges | Reference and baseline backends + differential oracle | They carry no trace and cover the 33 `CpModel` kinds; the native solver is the product |
| OscaR-ML port | New `yanju-mining` crate, LGPL-2.1-or-later; generic primitives (`RevWords`, `RevSparseSet`, manual node API, `solve_all_with`, `ReversibleSparseBitSet`, `StaticOrder`, AND/OR driver) in the MIT/Apache crates (user decision) | Mining globals are stateful incremental propagators; the CPMpy port showed they need engine-level support. Keeping the licence boundary at the crate keeps the rest permissive |
| Python bindings (2026-12-18) | `yanju-py` in this repository (`bindings/python/`), PyO3 over `CpModel` + `NativeBackend`, abi3 wheels on PyPI; Julia later through a C ABI (`yanju-capi` + `ccall`) | One repo: crates are not on crates.io and IR changes must land with their binding. `CpModel` already has validation, limits and JSON, so the binding stays thin and models are portable to the web UI. PyO3 rather than a C layer: native exceptions and classes, GIL release |
| Textbook AC (2026-12-19) | Engines renamed `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` (inspired by AC-3, AC-2001, AC-4, AC-6); textbook AC-3/4/6/2001 as `BinaryAc` + `AcAlgo`, chosen per constraint; `SearchSpec::engine` separate from `SearchSpec::consistency`; hard break of the old names; binary constraints only | Opaque propagators cannot support `(variable, value)` algorithms; per-constraint choice as in Choco, Gecode, MiniZinc and OscaR; n-ary GAC and an arc-oriented engine later |
| ArcNetwork and n-ary GAC (2026-12-19, issue #48) | `Propagator::arcs()` opt-in hook + `ArcRevise`; `ArcNetwork` engine (arc FIFO, opaque propagators interleaved); `NaryAc` + `GacAlgo` (GAC3, GAC2001, GAC-schema, STR2); `GacTable` / `GacNegativeTable` kinds with `0` = Compact-Table | Keeps `Table`'s layout unchanged; the engine only opens constraints that opt in |
| Snapshot budget overflow | Configurable budget; warn and spill to disk up to a cap, then evict | Skipping loses replay points silently |

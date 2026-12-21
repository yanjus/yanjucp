# AGENT.md — YAnJu CP Solver (Yet ANother JUstified)

> A research-grade constraint programming platform in Rust with pluggable propagation, a code-first model editor, bidirectional GUI builder, and trace-based debugger.

## What this is

A Cargo workspace implementing a research CP solver for PhD students, researchers, and practitioners. Users write models in a Rust DSL, swap propagation algorithms with one line (`add_property`), visualize the search trace, plug in custom ML-guided heuristics, and replay traces from any snapshot — all in one environment.

Target users: PhD students, CP practitioners (e.g., building VRP/scheduling solutions), and ML+CP researchers exploring hybrid approaches.

## Current state

All nine crates are implemented and tested (`cargo test --workspace` is green; bridge tests that need a JVM or Gecode are `#[ignore]`d). User and developer documentation lives in `docs/` (start at `docs/README.md`); `docs/dev/invariants.md` distils the rules below.

## What to implement

### Feature 1: Core Solver (`crates/yanju-core`)
- **Unit tests**: `#[cfg(test)]` modules in `src/state.rs`, `src/domain.rs`, `src/variables.rs`, `src/solver.rs`
- **Integration tests**: `tests/integration_test.rs`
- **Property-based tests**: `tests/proptest_state.rs`
- **Stubs**: `src/state.rs` (TrailingStateManager, CopyingStateManager), `src/domain.rs` (Domain bitset), `src/variables.rs` (IntVar, BoolVar, SetVar, SequenceVar), `src/solver.rs` (Solver<S>)
- **Key edge cases**:
  - Empty domain during propagation → `PropagResult::Failure` (no panic, no heap alloc)
  - Integer overflow in domain arithmetic → `checked_*` ops, return `Failure`
  - `pop()` on empty trail → `debug_assert!` panic in dev, no-op guard in release
  - Variable assigned twice with conflicting values → `Failure`
  - `push()`/`pop()` must be exact inverses (proptest covers this)

### Feature 2: Pluggable Propagation (`crates/yanju-propagators`)
- **Unit tests**: `#[cfg(test)]` modules in the engine files (`src/prop_fifo.rs`, `src/var_fifo_stamped.rs`, `src/prop_counter_lifo.rs`, `src/prop_cyclic_sweep.rs`), `src/binary/` (textbook AC-3/4/6/2001), `src/constraints.rs`
- **Integration tests**: `tests/integration_test.rs`
- **Stubs**: engines `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` (inspired by AC-3, AC-2001, AC-4, AC-6) as `ConsistencyAlgorithm` impls; textbook AC-3/4/6/2001 as `BinaryAc` (one binary constraint, `AcAlgo` per constraint); AllDifferent, Sum, WeightedSum, Circuit, Cumulative, Sequence, Among, GCC as `Propagator` impls
- **Key edge cases**:
  - Idempotency flag (`is_idempotent()`) prevents unbounded re-queuing
  - Constraint posted on already-fixed vars → check at post time, don't queue if satisfied
  - `AllDifferent` with all singleton same-value domains → immediate `Failure`

### Feature 3: Pluggable Search (`crates/yanju-search`)
- **Unit tests**: `#[cfg(test)]` modules in `src/heuristics.rs`, `src/strategies.rs`
- **Integration tests**: `tests/integration_test.rs`
- **Stubs**: FirstFail, DomDeg, DomWDeg, RandomVar, ImpactBased heuristics; DFS, LNS, Restart, Portfolio strategies
- **Key edge cases**:
  - Heuristic returns `None` with unfixed vars → `panic!` in dev, `Err` in release
  - Restart count overflow → configurable cap, fall back to plain DFS

### Feature 4: Solver Bridges (`crates/yanju-bridges`)
- **Tests**: feature-flagged — `#[cfg(feature = "jvm-bridge")]` and `#[cfg(feature = "gecode-bridge")]`
- **Run bridge tests**: `cargo test -p yanju-bridges --features jvm-bridge` (requires JVM) or `--features gecode-bridge` (requires libgecode)
- **Stubs**: `MaxiCpBridge` and `OscarBridge` (JNI via j4rs), `GecodeBridge` (hand-written `extern "C"` C++ shim compiled by `build.rs` with `cc`)
- **Key edge cases**: `JvmNotFound`, `GecodeVersionMismatch` (checked in `build.rs`), `UnsupportedFeature { constraint, backend }`, `BridgeTimeout`
- **Normal `cargo test`** skips bridge tests automatically — no external deps needed

### Feature 5: Application Libraries (`crates/yanju-apps`)
- **Unit tests**: `#[cfg(test)]` modules in `src/vrp.rs`, `src/routing.rs`, `src/scheduling.rs`
- **Integration tests**: `tests/integration_test.rs`
- **Stubs**: `VrpModel::builder()`, `RoutingModel::builder()`, `SchedModel::builder()` + `check_properties()` validators
- **Key edge cases**: `NegativeCapacity { vehicle }`, `InfeasibleTimeWindow { customer }`, `NegativeDuration { task }`, `CircularPrecedence { cycle }`

### Feature 6: Trace & Debugger (`crates/yanju-trace`)
- **Unit tests**: `#[cfg(test)]` modules in `src/events.rs`, `src/snapshot.rs`
- **Integration tests**: `tests/integration_test.rs`
- **Stubs**: `TraceEvent` enum, `Tracer` and `TraceObserver`, snapshot ring buffer (capacity K, default 1000), `.cptrace` file serialization
- **Key edge cases**:
  - Snapshot OOM → skip + emit `TraceEvent::SnapshotSkipped`
  - Client disconnect → buffer in file, replay on reconnect
  - State mismatch on replay → `ReplayError::StateMismatch`
  - Serialization roundtrip must be exact (bincode)

### Feature 7: Web Platform (`crates/yanju-web`)
- Axum route handler stubs only — no HTTP tests in this scaffold
- When implementing: Tokio for async, `tokio::sync::broadcast` channel for trace streaming

### Feature 8: CP×Learning Extension Points (`crates/yanju-extensions`)
- Extension points: the traits `MLModel` and `BranchingModel`, and the structs `MLPropagator`, `MLHeuristic`, `DataMiningExtractor`, `ReinforcementLearner`
- **Do NOT implement** the `todo!()` bodies — the interfaces are the deliverable

### Feature 9: Python bindings (`bindings/python`, crate `yanju-py`, package `yanju`)
- **Spec**: specs.md Feature 11. PyO3 + maturin, abi3 (CPython >= 3.10), over `CpModel` + `NativeBackend` only (no bridge features, never `yanju-mining`: LGPL)
- **Tests**: pytest in `bindings/python/tests/` (not `cargo test`: `[lib] test = false`)
- **Key edge cases**:
  - `BridgeError` → Python exception mapping (`InvalidModelError` is also a `ValueError`); a solver panic raises `SolverError`, never aborts the interpreter
  - GIL released during the search; Ctrl-C (`KeyboardInterrupt`) cancels through the cancel flag and the model stays usable
  - `IntVar` of another model → `ValueError`; out-of-range ints → `OverflowError`
  - `solve_all` with an objective → `InvalidModelError`; `max_solutions` truncation reported (`truncated`, `complete`)

## How to run tests

```bash
# Install Rust (if needed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup override set stable

# Build the whole workspace (should succeed — stubs compile)
cargo build --workspace

# Run all tests (most will fail — that's expected until you implement)
cargo test --workspace

# Run tests for a specific crate
cargo test -p yanju-core
cargo test -p yanju-propagators
cargo test -p yanju-search
cargo test -p yanju-apps
cargo test -p yanju-trace

# Run the property-based tests of yanju-core
cargo test -p yanju-core --test proptest_state --test proptest_domain

# Run bridge tests (requires JVM and/or Gecode installed)
cargo test -p yanju-bridges --features jvm-bridge
cargo test -p yanju-bridges --features gecode-bridge

# Run benchmarks
cargo bench -p yanju-core
cargo bench -p yanju-propagators

# Python bindings (in a virtualenv; keep CARGO_TARGET_DIR outside the repo in the container)
cd bindings/python && uv venv && . .venv/bin/activate && uv pip install maturin pytest
maturin develop && pytest tests

# Lint (must be clean for CI)
cargo clippy --workspace --all-targets -- -D warnings

# Format check
cargo fmt --check
```

## Decisions already made

| Decision | Choice | Reason |
|----------|--------|--------|
| Language | Rust stable, MSRV 1.85 (raised from 1.75 on 2026-11-20) | Memory safety, zero-cost generics, Send+Sync. 1.75 was unreachable (lockfile v4, edition2024 deps); `resolver = "3"` + `rust-version` keep `cargo update` MSRV-safe |
| State mechanism | Compile-time `<S: StateManager>` | Zero overhead; enforced by type system |
| Built-in state managers | Trailing + Copy-based | Covers both research paradigms |
| Modeling interface | Rust embedded DSL | No parser; full Rust for custom components |
| GUI sync direction | Code canonical; GUI one-way | Avoids AST round-trip complexity |
| Web editor format | JSON `CpModel` (what `/api/solve` accepts), not Rust DSL source (2026-11-21) | Running user Rust server-side needs the sandboxing decision (specs open question 6); the frontend is vanilla JS embedded in yanju-web — no npm/CDN |
| Consistency API | `add_property(impl ConsistencyAlgorithm)` | MaxiCP idiom; familiar to users |
| Parallelism | Portfolio: `std::thread::scope` (changed from Rayon, 2026-11-19); Rayon still the plan for work-stealing DFS | Portfolio runs a few long, blocking solver runs that must be cancellable via a shared `AtomicBool`; scoped OS threads fit that better than a work-stealing pool and drop a dependency from yanju-search. Rayon stays in `[workspace.dependencies]` for future work-stealing search |
| `Sequence` constraint semantics | Gap-free prefix: occupied positions are exactly 0,1,2,…,k-1 | Spec was silent; confirmed by the user 2026-11-19 |
| Async runtime | Tokio | WebSocket in yanju-web only; not in core solver |
| Bridge mechanism | JVM (MaxiCP, OscaR): j4rs + a small Java glue class per solver, embedded and compiled with the JDK's `javac` on first use (needs a JDK, not just a JRE). Gecode: hand-written `extern "C"` C++ shim compiled by `build.rs` with `cc` (changed from bindgen, 2026-11-21). All bridges exchange models/results via the text format in `yanju-bridges/src/textproto.rs` | j4rs cannot pass Java lambdas (stop predicate, solution listener), hence the glue. bindgen cannot usefully bind Gecode's C++ API (templates, class hierarchies, exceptions) and needs libclang at build time |
| Domain representation | `SmallVec<[u64;4]>` bitset + interval cache | GPU-friendly, SIMD-compatible |
| Domain storage (2026-12-05) | `DomainStorage { Bitset, Discrete, Auto }`, **Auto is the default** (`from_range`/`from_values`). Discrete = immutable sorted `Arc<[i64]>` universe (≤ 2^20 values) + activity bitset indexed by rank; Auto picks Bitset for spans ≤ 256 or density ≥ ~1/64, Discrete otherwise; ranges are always Bitset. Legacy dense serde bytes unchanged | Wide sparse domains (values spread over `i64`) cost the span or were rejected; dense models must keep the exact Bitset behaviour and speed |
| Data mining (2026-12-06) | New `yanju-mining` crate (OscaR-ML port) is **LGPL-2.1-or-later**; everything it needs that is generic goes in the MIT/Apache crates: yanju-core `RevWords`, `RevSparseSet`, manual node API, `solve_all_with`; yanju-propagators `ReversibleSparseBitSet`; yanju-search `StaticOrder` + AND/OR driver (user-approved) | Licence boundary = crate boundary; generic pieces are reusable by any global constraint / custom search |
| Python bindings (2026-12-18) | `yanju-py` in `bindings/python/` (same repo), PyO3 over `CpModel` + `NativeBackend`, abi3 wheels for PyPI; Julia later via a C ABI | Crates are not on crates.io; IR changes land with their binding; `CpModel` already validates and limits |
| Trace streaming | `tokio::sync::broadcast` → WebSocket | Low-latency, survives disconnect |
| GPU strategy | Design for it; do not implement kernels | Drop-in trait impls when needed |
| Snapshot serialization | bincode | Fast, compact |
| v1 deployment | Local / lab server only | Eliminates auth, sandboxing |

## Things to be careful about

- **Hot path**: use `PropagResult` (not `Result<T, E>`) — no heap allocation on failure
- **No `Rc` or `RefCell`** in solver core — everything must be `Send + Sync + 'static`
- **No `Box<dyn>` in hot loop** — vtable dispatch only at fix-point boundary
- **Domain bitsets**: `SmallVec<[u64;4]>` holds ≤256 values inline; heap for larger
- **Domain storage is invisible to propagators**: never assume value = offset + bit index or `max - min + 1` ≈ cardinality, and never allocate `O(max - min)` (a Discrete domain can span the whole `i64` range with 3 values). Walk values with `next_value`/`prev_value`/`iter`, test with `contains`; bound updates may land in holes. The Bitset hot paths in `domain.rs` are monomorphised (`with_universe!`, Discrete arm out of line): adding a storage test inside them measurably slows dense search
- **`Domain` wire format**: dense encodings must stay byte-identical (old `.cptrace`/snapshots); decoding untrusted input must validate and never pre-allocate from an announced length
- **`VarId` and `PropId` are `u32`**, not `usize` — GPU-compatible
- **`push()`/`pop()` must be exact inverses** — the proptest suite will catch violations
- **`PropagResult::Failure` vs panic**: `Failure` is a normal propagation outcome, not an error; panics are programming errors only
- **`is_idempotent()`**: set to `true` only if the propagator truly needs at most one call per fix-point; wrong `true` causes missed propagation
- **`Propagator::scope()`**: The yanju-propagators engines wake propagators by variable. A propagator with a non-empty scope must only modify integer variables listed in its scope (return `&[]` to be woken by, and allowed to touch, everything)
- **`Propagator::is_stateless()`** (default `false`): `true` lets the yanju-propagators engines skip the propagator at fix-point entry when none of its scope vars changed (per-var `VarStamp`). Return `true` ONLY if `propagate` depends solely on the domains of the int vars in a non-empty scope — no internal state, no set/sequence var reads; wrappers must forward it. A wrong `true` causes missed propagation

## Out of scope — do NOT implement

- GPU kernel implementation
- Full MiniZinc compatibility
- Distributed solving
- VS Code extension
- Automated ML model training
- Cloud/multi-tenant deployment
- Code execution sandboxing (open question 6 in specs.md)

## Success

`cargo test --workspace` passes (excluding feature-flagged bridge tests). `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` are clean. See specs.md for acceptance criteria.

# Testing

## Commands

```bash
cargo test --workspace                       # everything that needs no JVM / Gecode
cargo test -p yanju-propagators              # one crate
cargo test -p yanju-core --test proptest_state --test proptest_domain   # property tests
PROPTEST_CASES=1000 cargo test -p yanju-core --test proptest_state      # as in CI
cargo test --release -p yanju-propagators    # search-heavy suites run much faster in release
cargo test --release -p yanju-mining --test fim_perf -- --ignored --nocapture   # perf smoke tests
cargo test -p yanju-bridges --features jvm-bridge,gecode-bridge -- --include-ignored   # real solvers
```

Some suites (n-queens over every fix-point, the mining brute-force parities)
take minutes in debug builds; `--release` is the practical way to run them
locally.

## Kinds of tests

### Unit tests

`#[cfg(test)]` modules next to the code, in every crate (for example
`domain.rs`, `state.rs`, `solver.rs`, every AC-x module, `heuristics.rs`,
`strategies.rs`, `events.rs`, `snapshot.rs`, yanju-web's `main.rs`). Larger
unit suites of yanju-propagators sit in test-only modules
(`circuit_tests.rs`, `regin_tests.rs`, `interrupt_tests.rs`) sharing the
random-model generator and brute force of `test_util.rs`.

### Property tests (proptest)

Generated inputs with shrinking; failing seeds are kept in the
`*.proptest-regressions` files next to the tests and replayed first (commit
them).

| Area | Files |
|------|-------|
| state managers: `push`/`pop` exact inverses, nested levels, both managers | `yanju-core/tests/proptest_state.rs` |
| domains: `next_value`/`prev_value` against a `BTreeSet`, lazy bounds | `yanju-core/tests/proptest_domain.rs`, `lazy_bounds.rs` |
| `SeqVar` operations and the `Flip` view | `yanju-core/tests/seqvar.rs`, `seqvar_flip.rs` |
| reversible bitset, DFA `Regular` | `yanju-propagators/src/bitset.rs`, `regular.rs` |
| two-term sums domain consistent, incremental sums | `yanju-propagators/tests/binary_sum_dc.rs`, `incremental_sum.rs` |
| `SeqVar` constraints and search | `yanju-search/tests/seqvar_*.rs` |
| mining formats, globals and pattern variables | most of `yanju-mining/tests/` |

### Differential tests against brute force

The main correctness argument. A test draws random small models, enumerates
every solution by brute force, and compares the solver's solution set (or
optimum) under every relevant configuration:

- both state managers (`TrailingStateManager`, `CopyingStateManager`);
- every consistency algorithm (`QueueFixPoint`, `SimpleFixPoint`,
  `EventFixPoint` where relevant, `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep`);
- both domain storages (`Bitset`, `Discrete`:
  `yanju-propagators/tests/storage_agreement.rs`,
  `yanju-search/tests/storage_heuristics.rs`);
- with and without an observer (`yanju-core/tests/observer_alloc.rs`).

Root fix-points are also compared with the documented strength (for domain
consistency, every remaining value has a support) and checked for
idempotence. Examples: `yanju-propagators/tests/basic_constraints.rs`,
`global_constraints.rs`; `yanju-apps/tests/cvrp_test.rs` (CVRPTW against an
independent brute force); `yanju-mining/tests/*_bruteforce.rs`,
`*_parity.rs`, `tree_optimal.rs`; `yanju-mining/tests/api_miners.rs`.

A random-walk check (random decisions, propagations and pops, including pops
of unpropagated levels) compares each fix-point with a fresh recomputation
(`test_util.rs`: `random_walk`, `cross_check`).

### Differential tests against external solvers

`yanju-bridges/src/testkit.rs` provides models, an independent constraint
checker and a cross-check of a bridge against `NativeBackend` on random small
`CpModel`s. The MaxiCP, OscaR and Gecode tests are `#[ignore]`d (they need a
JDK, network or local jars, and Gecode); they run in the `bridges-solvers` CI
job with `--include-ignored`. Ports of upstream test suites are in
`yanju-mining/tests/fim_oscar.rs`, `spm_oscar.rs`, `fem_oscar.rs`
(OscaR-ML) and `yanju-core/tests/seqvar.rs` (MaxiCP `CPSeqVarTest`).

Disagreements with upstream that turned out to be upstream bugs are
documented with reproductions in [upstream/](upstream/).

### Mutation checks

New propagators and engine changes are validated by hand-made mutants (a
dropped rule, an off-by-one, a wrong flag) that the suite must catch. The
surviving mutants are noted in the design documents.

### Regression and edge-case tests

Named after the issue they cover (e.g. `yanju-mining/tests/review_regressions.rs`,
`yanju-core/tests/queue_fixpoint.rs`, `interrupt.rs`, `interrupted_flag.rs`,
`yanju-propagators/tests/add_property_order.rs`). The edge cases from
[invariants.md](invariants.md) (empty domain → `Failure`, overflow, pop on an
empty trail, conflicting assignments, idempotence) each have a test.

### Ignored tests

`#[ignore]` marks tests that need external software (bridges) or measure
time (`*_perf.rs` in yanju-mining, `measure_gac_vs_value_elim` in
`regin_tests.rs`, `test_circuit_enumeration_timing`,
`test_cvrp_ten_customers_exact_and_lns`). Run them in release with
`-- --ignored --nocapture`.

### JavaScript

`crates/yanju-web/static/tests/replay.test.mjs` tests the browser-side replay
cursor, timeline and tree layout:

```bash
node crates/yanju-web/static/tests/replay.test.mjs
```

It is not run by CI.

## Benchmarks

Criterion benches (`harness = false`):

| Crate | Benches |
|-------|---------|
| yanju-core | `bench_core` |
| yanju-propagators | `bench_propagators` |
| yanju-search | `bench_search`, `bench_hard` (instances in `benches/instances`) |
| yanju-apps | `bench_apps`, `bench_hard` |

```bash
cargo bench -p yanju-propagators
cargo bench --workspace --no-run          # compile check, as in CI
```

Report programs (examples printing markdown tables) and the measured results
are listed in [`BENCHMARKS.md`](../../BENCHMARKS.md). The `instrument`
feature of yanju-core enables the propagation counters used by experiments
(`cargo run --release --features yanju-core/instrument ...`); never time a
build with it.

## CI jobs

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml), on pushes to
`main` and `dev` and on pull requests to `main`:

| Job | Runs |
|-----|------|
| `test` (stable) | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, `cargo test --workspace` |
| `msrv` (Rust 1.85) | `cargo build --workspace`, `cargo test --workspace` |
| `proptest` | `cargo test --package yanju-core --test proptest_state` with `PROPTEST_CASES=1000` |
| `bench-check` | `cargo bench --workspace --no-run` |
| `bridges-check` | `cargo check --package yanju-bridges --features jvm-bridge` and `--features gecode-bridge` (no JDK / Gecode needed) |
| `bridges-solvers` (ubuntu-24.04, Temurin 21, `libgecode-dev`) | `cargo test --package yanju-bridges --features jvm-bridge,gecode-bridge -- --include-ignored`; MaxiCP / OscaR jars downloaded from Maven Central and SHA-256 checked |

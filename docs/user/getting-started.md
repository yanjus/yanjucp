# Getting started

## Requirements

- Rust stable, at least **1.85** (the workspace MSRV, `rust-version` in the
  root `Cargo.toml`). Install with [rustup](https://rustup.rs).
- Nothing else for the core crates. Optional, per feature:
  - a JDK (not only a JRE) for the MaxiCP / OscaR bridges (`jvm-bridge`),
  - Gecode 6 headers and libraries for the Gecode bridge (`gecode-bridge`);
  see [bridges.md](bridges.md).

## Build and test

```bash
git clone https://github.com/johnaoga/rust-cp-platform.git
cd rust-cp-platform

cargo build --workspace                  # every crate, no optional feature
cargo test --workspace                   # bridge tests that need a JVM / Gecode are #[ignore]d
cargo test -p yanju-core                 # one crate
cargo doc --workspace --no-deps --open   # API reference
```

Use `--release` for anything that searches seriously: debug builds are one to
two orders of magnitude slower on search-heavy code.

## Run an example

Examples live in the crates (`crates/*/examples/`). From the workspace root:

```bash
cargo run --release --example n_queens -- 10            # yanju-apps
cargo run --release -p yanju-apps --example vrp          # small CVRPTW, exact and LNS
cargo run --release -p yanju-mining --example mine -- fim crates/yanju-mining/tests/fixtures/contextPasquier99.txt --minsup 0.4
```

| Crate | Example | What it does |
|-------|---------|--------------|
| yanju-apps | `n_queens [N]` | N-queens with `AllDifferent`, `WeightedSum`, `VarFifoStamped`, `FirstFail` |
| yanju-apps | `vrp` | 2-vehicle CVRPTW, exact and LNS |
| yanju-apps | `tsptw_seqvar FILE [ci\|ff\|root] [TIME_LIMIT_S]` | TSPTW on a `SeqVar` (Dumas instances) |
| yanju-apps | `darp_seqvar FILE [TIME_LIMIT_S] [maxicp] [scaled-capacity]` | dial-a-ride on `SeqVar`s (Cordeau instances) |
| yanju-apps | `vrp_exact_report`, `vrptw_report`, `vrptw_lns_report` | benchmark reports (see `BENCHMARKS.md`) |
| yanju-search | `heuristics_report`, `lns_report` | heuristic / strategy / LNS comparison tables |
| yanju-core | `domain_layout_bench` | Bitset vs Discrete domain micro-benchmark |
| yanju-mining | `mine`, `pattern_bench` | command-line miner; pattern-variable benchmarks ([pattern-mining.md](pattern-mining.md)) |

Each example's arguments are documented in its header comment.

## Run the web UI

```bash
cargo run --release -p yanju-web            # http://127.0.0.1:8080
cargo run --release -p yanju-web -- --port 9000
```

The server binds to loopback only. Open the address in a browser to edit a
JSON `CpModel`, solve it, and replay its search trace. See
[web-ui.md](web-ui.md).

## A first model

Add the crates as path or git dependencies of your own crate:

```toml
[dependencies]
yanju-core        = { git = "https://github.com/johnaoga/rust-cp-platform" }
yanju-propagators = { git = "https://github.com/johnaoga/rust-cp-platform" }
yanju-search      = { git = "https://github.com/johnaoga/rust-cp-platform" }
```

Find three distinct digits `x < y` and `z` with `x + y + z = 12` and `z`
minimal:

```rust
use yanju_core::variables::PropId;
use yanju_core::{Domain, SolveStatus, Solver, TrailingStateManager};
use yanju_propagators::{AllDifferent, LessOrEqual, WeightedSum};
use yanju_search::FirstFail;

fn main() {
    let mut s = Solver::<TrailingStateManager>::new();
    let x = s.add_int_var(Domain::from_range(0, 9));
    let y = s.add_int_var(Domain::from_range(0, 9));
    let z = s.add_int_var(Domain::from_range(0, 9));

    s.add_constraint(AllDifferent::new(PropId(0), vec![x, y, z]));
    s.add_constraint(WeightedSum::new(PropId(1), vec![x, y, z], vec![1, 1, 1], 12));
    s.add_constraint(LessOrEqual::new(PropId(2), x, y, -1)); // x <= y - 1

    s.set_branching(FirstFail);
    let r = s.minimize(z);
    assert_eq!(r.status, SolveStatus::Sat);
    let sol = r.solution.unwrap();
    println!("x={} y={} z={} ({} nodes)", sol[&x], sol[&y], sol[&z], r.stats.nodes);
}
```

What happens:

1. `Solver<S>` is generic over the state manager `S`
   (`TrailingStateManager` or `CopyingStateManager`), fixed at compile time.
2. `add_int_var` returns a `VarId`; `Domain::from_range` / `Domain::from_values`
   build the initial domain.
3. Each constraint is a `Propagator`; the caller gives it a `PropId`
   (any `u32`, unique per solver: it identifies the propagator in failure
   reports, traces and dom/wdeg).
4. The default fix-point is `QueueFixPoint`; replace it with
   `s.add_property(...)` (see [modeling.md](modeling.md#consistency-algorithms)).
5. The default branching assigns the first unfixed integer variable its
   minimum value; `set_branching` installs another heuristic
   ([search.md](search.md)).
6. `solve`, `solve_all`, `solve_all_with`, `minimize`, `minimize_with` run a
   depth-first search and return a `SolveResult { status, solution,
   objective_value, stats }`.

Next: [modeling.md](modeling.md) for variables and the constraint catalogue,
[search.md](search.md) for heuristics and strategies.

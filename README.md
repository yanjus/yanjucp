# YAnJu CP Solver

**YAnJu** (Yet ANother JUstified) is a research constraint-programming
platform written in Rust. Models are written in Rust against a solver that is
generic over its backtracking mechanism (trailing or copying), with
interchangeable fix-point algorithms, a catalogue of propagators with stated
filtering strength, pluggable search (heuristics, restarts, LNS, portfolio,
AND/OR search), sequence variables for routing, pattern variables for
constraint-based data mining, search tracing and replay, a local web UI, and
bridges that run the same model on MaxiCP, OscaR or Gecode.

## Crates

| Crate | Purpose | Licence |
|-------|---------|---------|
| [`yanju-core`](crates/yanju-core) | solver, state managers, domains, variables (integer, set, sequence, structured), fix-point engines, core traits | Apache-2.0 |
| [`yanju-propagators`](crates/yanju-propagators) | AC-3/2001/4/6 fix-points and the constraint catalogue (arithmetic, reification, globals, tables, scheduling, `SeqVar` constraints) | Apache-2.0 |
| [`yanju-search`](crates/yanju-search) | branching heuristics, DFS, restarts, LNS, portfolio, static order, AND/OR search, `SeqVar` heuristics | Apache-2.0 |
| [`yanju-trace`](crates/yanju-trace) | trace events, `.cptrace` files, snapshots, replay, `TraceObserver` | Apache-2.0 |
| [`yanju-apps`](crates/yanju-apps) | VRP / CVRPTW, routing and scheduling models | Apache-2.0 |
| [`yanju-bridges`](crates/yanju-bridges) | JSON `CpModel`, native backend, MaxiCP / OscaR (JVM) and Gecode (C++) bridges | Apache-2.0 |
| [`yanju-web`](crates/yanju-web) | local HTTP/WebSocket server and browser UI: model editor, solving, trace debugger | Apache-2.0 |
| [`yanju-extensions`](crates/yanju-extensions) | extension-point traits for learned propagators and heuristics (interfaces only) | Apache-2.0 |
| [`yanju-mining`](crates/yanju-mining) | itemset, sequence and episode mining, pattern variables, optimal decision trees (port of OscaR-ML) | LGPL-2.1-or-later |

## Quick start

Requires Rust 1.85 or later.

```bash
cargo build --workspace
cargo test --workspace

# 10-queens
cargo run --release --example n_queens -- 10

# web UI on http://127.0.0.1:8080 (loopback only)
cargo run --release -p yanju-web
```

A minimal model:

```rust
use yanju_core::variables::PropId;
use yanju_core::{Domain, Solver, TrailingStateManager};
use yanju_propagators::{Ac2001, AllDifferent, WeightedSum};
use yanju_search::FirstFail;

let mut s = Solver::<TrailingStateManager>::new();
let xs: Vec<_> = (0..3).map(|_| s.add_int_var(Domain::from_range(0, 9))).collect();
s.add_constraint(AllDifferent::new(PropId(0), xs.clone()));
s.add_constraint(WeightedSum::new(PropId(1), xs.clone(), vec![1, 1, 1], 12));
s.add_property(Ac2001::new());       // swap the fix-point algorithm
s.set_branching(FirstFail);
let r = s.minimize(xs[2]);
```

## Documentation

- [docs/README.md](docs/README.md): index.
- User guides: [getting started](docs/user/getting-started.md),
  [modeling](docs/user/modeling.md), [search](docs/user/search.md),
  [sequence variables](docs/user/sequence-variables.md),
  [pattern mining](docs/user/pattern-mining.md), [web UI](docs/user/web-ui.md),
  [bridges](docs/user/bridges.md), [tracing](docs/user/tracing.md).
- Developer guides: [architecture](docs/dev/architecture.md),
  [contributing](docs/dev/contributing.md),
  [adding a propagator](docs/dev/adding-a-propagator.md),
  [testing](docs/dev/testing.md), [invariants](docs/dev/invariants.md),
  [licensing](docs/dev/licensing.md).
- Benchmarks: [BENCHMARKS.md](BENCHMARKS.md).

## Licence

All crates except `yanju-mining` are licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), or
- MIT license ([LICENSE-MIT](LICENSE-MIT)),

at your option.

`crates/yanju-mining` is a port of OscaR-ML and is licensed under the GNU
Lesser General Public License, version 2.1 or later
([crates/yanju-mining/LICENSE](crates/yanju-mining/LICENSE)); see
[crates/yanju-mining/NOTICE](crates/yanju-mining/NOTICE) for the original
authors and papers, and [docs/dev/licensing.md](docs/dev/licensing.md) for
the boundary between the two licences.
Code ported from MaxiCP (MIT) keeps its notice in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the MIT/Apache crates by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.

## Author

John O. R. Aoga ([@johnaoga](https://github.com/johnaoga)),
ICTEAM, UCLouvain. <john.aoga@uclouvain.be>

## How to cite

For the solver (`yanju_core`, `yanju_search`, `yanju_propagators`, etc.):

> J. O. R. Aoga, "Yanju: Yet Another CP Solver", arXiv, 2026.

```bibtex
@techreport{aoga2026yanju,
  author      = {Aoga, John O. R. et al.},
  title       = {Yanju: Yet Another Constraint Programming Solver},
  institution = {ICTEAM, UCLouvain},
  type        = {arXiv},
  year        = {2026}
}
```

For the pattern variables (`yanju_mining::pattern`):

> J. O. R. Aoga, "Pattern Variables: A Constraint Programming Computational
> Domain for Constrained Pattern Mining", Under review, 2026.

```bibtex
@techreport{aoga2026patternvar,
  author      = {Aoga, John O. R.},
  title       = {Pattern Variables: A Constraint Programming Computational Domain for Constrained Pattern Mining},
  institution = {ICTEAM, UCLouvain},
  type        = {Under review},
  year        = {2026}
}
```

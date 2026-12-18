# Contributing

## Toolchain

- Rust stable. The minimum supported version is **1.85** (`rust-version` in
  `[workspace.package]`, inherited by every crate). The workspace uses
  `resolver = "3"`, so `cargo update` only selects dependency versions that
  build on 1.85.
- Edition 2021 for every crate.
- No `rust-toolchain`, `rustfmt.toml` or `clippy.toml`: default rustfmt and
  clippy settings apply.

Check the MSRV locally with:

```bash
rustup toolchain install 1.85
cargo +1.85 test --workspace
```

## Checks (as in CI)

The `test` job of [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
runs, in this order:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace
cargo test --workspace
```

Run all four before pushing. Clippy must be clean with `--all-targets`
(tests, benches and examples included). Other CI jobs are listed in
[testing.md](testing.md#ci-jobs).

Rustdoc is kept warning-free for yanju-core:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc -p yanju-core --no-deps
```

## Branches and commits

- `main` is the integration branch; CI runs on pushes to `main` and `dev` and
  on pull requests to `main`.
- Work on a topic branch named by kind: `feat/<topic>` (features),
  `chore/<topic>` (maintenance), `exp/<topic>` (experiments). Merge into
  `main` through a pull request with a green CI.
- One commit per coherent, green step. Subject line:
  `<crate>: <what changed>`, e.g.
  `yanju-propagators: BoolSumReif checks the 0/1 precondition once, at posting`.
  Changes that span the workspace use a plain imperative sentence.
- Do not commit generated data, solver jars (`docs/dev/upstream/**/*.jar` is
  ignored) or local experiment output.

## Source file header

Every source file (`.rs`, `.java`, `.cpp`, `.js`, `.css`, `.html`) starts
with a copyright and SPDX header. In the MIT/Apache crates:

```rust
// YAnJu CP Solver (Yet ANother JUstified) - <crate-name>
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0
```

In `crates/yanju-mining` (sources, tests and examples), the header names the
port and the LGPL licence:

```rust
// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later
```

HTML files carry the same lines in an `<!-- -->` comment, CSS files in a
`/* */` block. The header is
followed by a blank line and the module documentation (`//!`). See
[licensing.md](licensing.md) for where each licence applies.

## Code rules

The rules that protect soundness and performance are in
[invariants.md](invariants.md). Read them before touching yanju-core,
yanju-propagators or a propagator anywhere. In short:

- no heap allocation, `Rc`/`RefCell` or `Box<dyn>` dispatch inside
  propagation;
- `PropagResult::Failure` for inconsistency, panics only for programming
  errors;
- checked or widened arithmetic (`i128`) wherever bounds are combined;
- a correct `scope()`, `is_idempotent()` and `is_stateless()` on every
  propagator;
- `push`/`pop` exact inverses;
- yanju-core and yanju-mining are `#![forbid(unsafe_code)]`.

Comments describe the code as it is: what it does, its strength, its
complexity, its sources (paper, upstream class). No change history in
comments or docs.

## Adding things

- A propagator: [adding-a-propagator.md](adding-a-propagator.md).
- A heuristic: implement `BranchingHeuristic<S>`
  ([../user/search.md](../user/search.md#writing-a-heuristic)), add it to
  `yanju-search/src/heuristics.rs`, re-export it from `lib.rs`, test it in
  `yanju-search/tests/integration_test.rs`.
- A `CpModel` constraint kind: `yanju-bridges/src/model.rs` (validation and
  limits), `native.rs` (translation), each external bridge, and the kind list
  served by yanju-web; see [../user/bridges.md](../user/bridges.md).
- Anything in `yanju-mining`: keep generic building blocks (reversible
  structures, search drivers) in the MIT/Apache crates
  ([licensing.md](licensing.md)).

## Documentation

- User and developer guides live in `docs/` (index: [../README.md](../README.md)).
  When an API changes, update the guide that shows it; code snippets in the
  guides must compile.
- Design notes go in `docs/dev/design/`, research notes in
  `docs/dev/research/`, upstream bug reports with reproductions in
  `docs/dev/upstream/`.
- `STATUS.md` is the progress ledger, `BENCHMARKS.md` holds measured results,
  `specs.md` the design specification (partly aspirational).

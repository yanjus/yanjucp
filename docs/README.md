# YAnJu documentation

## User guides

| Guide | Content |
|-------|---------|
| [user/getting-started.md](user/getting-started.md) | install, build, test, examples, a first model |
| [user/modeling.md](user/modeling.md) | state managers, variables, domains, the constraint catalogue, consistency algorithms (`add_property`), limits, application models |
| [user/search.md](user/search.md) | search calls, heuristics, restarts, LNS, portfolio, AND/OR search, limits and interruption |
| [user/sequence-variables.md](user/sequence-variables.md) | the insertion-based `SeqVar` (routing, sequencing) and the positional `SequenceVar` |
| [user/pattern-mining.md](user/pattern-mining.md) | `yanju-mining`: itemset, sequence and episode mining, pattern variables, decision trees, the one-call API, data formats |
| [user/web-ui.md](user/web-ui.md) | `yanju-web`: launching, HTTP API, the JSON `CpModel` format, the browser UI, trace streaming |
| [user/bridges.md](user/bridges.md) | `yanju-bridges`: the native backend and the MaxiCP, OscaR and Gecode bridges |
| [user/python.md](user/python.md) | `yanju-py`: the `yanju` Python package, models, solving, limits, errors, Ctrl-C, building from source |
| [user/tracing.md](user/tracing.md) | `yanju-trace`: trace events, `.cptrace` files, snapshots, replay |

## Developer guides

| Guide | Content |
|-------|---------|
| [dev/architecture.md](dev/architecture.md) | crate graph, solver, state managers, domains, fix-point algorithms, events, propagator lifecycle |
| [dev/contributing.md](dev/contributing.md) | toolchain, CI checks, branches and commits, source file header, documentation |
| [dev/adding-a-propagator.md](dev/adding-a-propagator.md) | writing, declaring, testing and integrating a propagator |
| [dev/testing.md](dev/testing.md) | unit, property, differential and bridge tests; benchmarks; CI jobs |
| [dev/invariants.md](dev/invariants.md) | rules that keep the solver sound and fast |
| [dev/licensing.md](dev/licensing.md) | the MIT/Apache vs LGPL boundary, NOTICE, third-party algorithms |
| [dev/references.md](dev/references.md) | bibliography of the papers cited in the source documentation |

## Design notes, research and upstream reports

| Document | Content |
|----------|---------|
| [dev/design/fixpoint-investigation.md](dev/design/fixpoint-investigation.md) | the propagation-queue fix-point and its soundness argument |
| [dev/design/basic-constraints.md](dev/design/basic-constraints.md) | basic and global constraints compared with MaxiCP and OscaR |
| [dev/design/seqvar.md](dev/design/seqvar.md) | the `SeqVar` port of MaxiCP and its constraints |
| [dev/design/patternvar.md](dev/design/patternvar.md) | pattern variables: contract, kernels, design decisions |
| [dev/research/patternvar-beyond-mining.md](dev/research/patternvar-beyond-mining.md) | pattern variables outside data mining |
| [dev/upstream/maxicp-issues.md](dev/upstream/maxicp-issues.md) | issues found in MaxiCP, with reproductions in `dev/upstream/maxicp-repro/` |
| [dev/upstream/oscar-issues.md](dev/upstream/oscar-issues.md) | issues found in OscaR, with reproductions in `dev/upstream/oscar-repro/` |

## Other documents at the repository root

- [`README.md`](../README.md): overview and quick start.
- [`BENCHMARKS.md`](../BENCHMARKS.md): measured results.
- [`specs.md`](../specs.md): design specification; parts of it describe
  planned features. The guides above describe the code as it is.
- [`STATUS.md`](../STATUS.md), [`PLAN.md`](../PLAN.md), [`AGENT.md`](../AGENT.md):
  development ledger and agent instructions.

API reference: `cargo doc --workspace --no-deps --open`.

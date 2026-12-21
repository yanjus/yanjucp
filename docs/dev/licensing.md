# Licensing

## Boundary at crate level

| Crate | Licence |
|-------|---------|
| yanju-core, yanju-propagators, yanju-search, yanju-trace, yanju-extensions, yanju-apps, yanju-bridges, yanju-web | Apache-2.0 (`license.workspace = true`) |
| yanju-mining | LGPL-2.1-or-later |

The licence boundary is the crate boundary. Each crate's `Cargo.toml` states
its licence; every source file states it again in its SPDX header
([contributing.md](contributing.md#source-file-header)).

- MIT / Apache texts: [`LICENSE-MIT`](../../LICENSE-MIT),
  [`LICENSE-APACHE`](../../LICENSE-APACHE) at the repository root.
- LGPL text and attribution: [`crates/yanju-mining/LICENSE`](../../crates/yanju-mining/LICENSE),
  [`crates/yanju-mining/NOTICE`](../../crates/yanju-mining/NOTICE).

## Why yanju-mining is LGPL

`yanju-mining` is a Rust port of the OscaR-ML module of OscaR
(<https://bitbucket.org/oscarlib/oscar>), distributed under
LGPL-2.1-or-later; the port is a derivative work and keeps that licence. Its
`NOTICE` lists the authors of the ported Scala code and the papers each part
implements: frequent and closed itemset mining (CoverSize, CoverClosure,
ZDC), sequential pattern mining (PPIC, PPDC, PPmixed, PPICt), episode mining
(EpisodeSupport), and optimal decision trees (CoverSizeSR, AND/OR search).
The pattern variables of `yanju_mining::pattern` (whose reference design is
the Java `patternvar` work on MaxiCP, see
[design/patternvar.md](design/patternvar.md)) live in the same crate and are
distributed with it under the same licence.

## Keeping the boundary

The MIT/Apache crates never depend on yanju-mining. Generic building blocks
that the mining code needs are written as original code in the MIT/Apache
crates, so any global constraint or search can use them without the LGPL:

| Building block | Crate |
|----------------|-------|
| `RevWords`, `RevSparseSet`, `RevTriPartition`, manual node API, `solve_all_with`, `StructVar`, events | yanju-core |
| `ReversibleSparseBitSet`, `BitSet`, `lex_filter`, `regular::Regular`, `reif` | yanju-propagators |
| `StaticOrder`, `and_or_search` | yanju-search |

When adding code:

- code translated from OscaR-ML (or another LGPL source) goes into
  yanju-mining only;
- generic code (no mining semantics) goes into the MIT/Apache crates as
  original code, not as a translation of LGPL sources;
- a binary or library that links yanju-mining must meet the LGPL-2.1
  conditions for that crate (in particular, allowing users to replace it with
  a modified version); the rest of the workspace stays Apache-2.0.

## Third-party algorithms and ports

Algorithms implemented from the literature are cited in the documentation of
the type that implements them; full references are in
[references.md](references.md). The main ones:

| Component | Source |
|-----------|--------|
| `AllDifferent` at `AllDiffLevel::Domain` | Régin, matching + SCC filtering |
| `Table` | Compact-Table (Demeulenaere et al., CP 2016) |
| `Regular` (both forms) | Pesant, CP 2004 |
| `Unary` | Vilím's rules (overload, detectable precedences, edge finding, not-first / not-last) over task intervals |
| `BinPacking` | Shaw, CP 2004, without knapsack reasoning |
| `LexLeq` | Frisch, Hnich, Kiziltan, Miguel, Walsh, CP 2002 |
| `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` (engines); `BinaryAc` | Mackworth 1977; Bessière, Régin, Yap, Zhang 2005; Mohr, Henderson 1986; Bessière 1994; the engines are adapted to whole propagators, `BinaryAc` is the textbook form |
| `QueueFixPoint` | the propagation queue of MiniCP / MaxiCP and OscaR |
| `SeqVar` and the `seqvar` constraints and heuristics | MaxiCP's `CPSeqVar` and its sequence constraints ([design/seqvar.md](design/seqvar.md)) |
| `StaticOrder`, `and_or_search` | OscaR's `binaryStatic` and decision-tree AND/OR search |

The `SeqVar` port follows MaxiCP's design and code structure. MaxiCP
(<https://github.com/aia-uclouvain/maxicp>) is distributed under the MIT
License (copyright UCLouvain), which is compatible with the workspace licence;
its notice is reproduced in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
and must be kept with that code.

## External solvers in yanju-bridges

The bridges do not include MaxiCP, OscaR or Gecode code. The MaxiCP and OscaR
jars are downloaded at run time from Maven Central (or given through
`MAXICP_JAR` / `OSCAR_JAR`), and Gecode is linked from the system when the
`gecode-bridge` feature is enabled. Distributing a binary that bundles any of
them is subject to that solver's licence. The Java glue classes
(`crates/yanju-bridges/java/`) and the C++ shim
(`crates/yanju-bridges/gecode-shim/`) are original code under
Apache-2.0.

## Citing

The PatternVar computational domain implemented in `yanju_mining::pattern` is
described in: J. O. R. Aoga, "Pattern Variables: A Constraint Programming
Computational Domain for Constrained Pattern Mining", research report, 2026.

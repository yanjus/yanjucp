# Basic constraints from MaxiCP and OscaR (design note)

Date: 2026-12-08. Branch `feat/basic-constraints` (on top of `feat/seqvar`).

## 1. Survey

Before this branch, `yanju-propagators` had `AllDifferent`, `Sum`,
`WeightedSum`, `Element` (array of variables), `Circuit`, `Cumulative`
(time-tabling), `Sequence`, `Among` and `Gcc`, plus the SeqVar constraints.
`yanju-bridges` had a stateless `Table` of its own (`native::TableProp`). Every
relation as simple as `x <= y + c` was written as a local propagator: for
example `LeqOffset` in `yanju-apps/examples/darp_seqvar.rs`.

The catalogues compared are:

* MaxiCP 1.0.0, `org.maxicp.cp.engine.constraints` and its `scheduling`
  package;
* OscaR 4.0.0, `oscar.cp.constraints` and `oscar.cp.scheduling.constraints`.

### Added on this branch

| Here | MaxiCP | OscaR | Strength |
|---|---|---|---|
| `LessOrEqual(x, y, c)`: `x <= y + c` | `LessOrEqual` | `LeEq`, `GrEq` | domain |
| `Equal(x, y, c)`: `x = y + c` | `Equal` | `Eq`, `EqualityDC` | domain |
| `NotEqual(x, y, c)`: `x != y + c` | `NotEqual` | `DiffVar`, `DiffVal` | domain |
| `Absolute(x, y)`: `y = \|x\|` | `Absolute` | `Abs` | domain |
| `Mul(x, y, z)`: `z = x * y` | `MulVar` | `MulVar` | interval (bounds(R)) |
| `Maximum(xs, y)`, `Minimum(xs, y)` | `Maximum` | `Maximum`, `Minimum` | bounds |
| `IsEqual(b, x, c)`, `IsLessOrEqual(b, x, c)` | `IsEqual`, `IsLessOrEqual` | `EqReif`, `LeEqReif`-style | domain |
| `IsEqualVar(b, x, y)`, `IsLessOrEqualVar(b, x, y)` | `IsEqualVar`, `IsLessOrEqualVar` | `EqReifVar`, `GrEqVarReif` | domain |
| `Or(bs)`, `IsOr(b, bs)` | `Or`, `IsOr` | `Or`, `OrReif` | domain |
| `Table(xs, tuples)` (Compact-Table) | `TableCT` | `TableCT` | domain |
| `NegativeTable(xs, tuples)` | `NegTableCT` | `TableCTNeg` | domain |
| `element_2d(m, i, j, z)` (as a table) | `Element2D` | `ElementCst2D` | domain |
| `LexLeq(xs, ys)` | `LexLe` | `LexLeq` | domain (distinct variables) |
| `Inverse(f, g)` | `InversePerm` | `Inverse` | channelling |

All of them:
* accept a variable repeated in the scope, and stay sound then;
* are stateless and idempotent, except `Table`, which keeps a reversible
  bitset of the valid tuples (`ReversibleSparseBitSet`) and the domain
  sizes of its last call, so it is not stateless.

`Table` and `NegativeTable` merge the repeated columns, so they stay
domain consistent where MaxiCP 1.0.0 and OscaR 4.0.0 accept wrong
solutions (`docs/dev/upstream/maxicp-issues.md`, issue 2).

### Added next (branch `feat/global-constraints-2`)

| Here | MaxiCP | OscaR | Strength |
|---|---|---|---|
| `Regular(xs, automaton)` (automaton may be non-deterministic) | — | `Regular` | domain (distinct variables) |
| `BinPacking(items, sizes, loads)` | `BinPacking` | `BinPacking`, `BinPackingFlow` | load bounds, total load, elimination, commitment |
| `Unary(starts, durations)` | `NoOverlap` | `UnaryResource` | bounds: overload, detectable precedences, edge finding, not-first/not-last |

* `Regular` builds Pesant's layered graph on every call. It is stateless,
  and it repeats its pass when a variable occurs twice.
* `BinPacking` applies Shaw's rules without the knapsack reasoning, until
  nothing changes. On the loads it is weaker than OscaR's flow version.
* `Unary` takes `Ω` over the task intervals, built incrementally: O(n³)
  per pass, where Vilím's Θ-Λ-trees take O(n log n) for the same rules. On
  10,000 random instances it never prunes less than a capacity-1
  `Cumulative` (time-tabling), and it prunes more on 715. A start variable
  shared by two tasks with a positive duration fails at once.

### Still missing

In both MaxiCP and OscaR:
* **Scheduling:** MaxiCP's interval variables and cumulative functions;
  OscaR's reservoir resource. `Unary` has no optional tasks and no
  O(n log n) version yet.
* **Packing:** `BinaryKnapsack`, and the knapsack reasoning of
  `BinPacking`.
* **Counting:** n-value (MaxiCP `AtLeastNValue`, OscaR `AtMostNValue`);
  cardinalities given by variables (OscaR `GCCVar`; MaxiCP
  `CardinalityMin/Max`, whose fixed-count case `Gcc` covers).
* **Costs and soft constraints:** MaxiCP's `CostAllDifferentDC`,
  `CostCardinalityMaxDC` and `SoftCardinalityDC`; OscaR's
  `SoftAllDifferent` and `SoftGCC`.
* **Routing:** `SubCircuit`.
* **Arithmetic:** integer division and modulo (MaxiCP `DivVar`, OscaR
  `IntDivisionAC` and `ModuloLHS`). Square is `Mul(x, x, z)` here, which
  is weaker than MaxiCP's `Square`.
* **Tables:** short and smart tables (`ShortTableCT`, OscaR's `*` and
  smart variants).
* **Set variables:** subset, cardinality and inclusion. The workspace's
  `SetVar` has no constraints yet.

In OscaR only:
* stretch, MDD;
* `Sorted` (MaxiCP has it too) and `Spread`;
* `NotAllEqual`, `AllDifferentExcept`;
* the graph-variable constraints;
* the Held–Karp and min-circuit bounds.

**Suggested next:** n-value, `SubCircuit` and division/modulo. (The
constraints above are exposed in `CpModel` and every bridge since
2026-12-08; see `yanju-bridges/src/model.rs` for the layouts.)

## 2. Validation

`yanju-propagators/tests/basic_constraints.rs`:

* **Root propagation**, 24,000 random instances over the 18 kinds. Domains
  are random subsets of small ranges. 15 % of the scope positions repeat a
  variable, and Boolean domains sometimes go outside `{0, 1}`. Checks:
  * every brute-force solution survives;
  * failure only without a solution, and always without one when every
    variable is claimed domain consistent;
  * the claimed strength, without repeats:
    * domain consistency: the domains equal the projections of the
      solutions;
    * bounds: each bound has a support with the other variables over
      their intervals;
    * `Mul`: `z` lies within the interval product;
    * `Inverse`: the channelling postcondition;
  * a second call returns `NoChange`.

  Every kind has satisfiable, infeasible and pruned instances.
* **Full search**, 9,000 instances: the solutions are exactly the
  brute-force ones, on both state managers. This also covers `Table`'s
  reversible state through push and pop.
* **Targeted tests:** a table of 150 tuples (several bitset words); the
  MaxiCP repeated-variable table; strict lexicographic pruning; a clause
  with a repeated variable; extreme `i64` values (no overflow panic).
* **Mutations:** 18 applied by hand to the new propagators; 17 are
  caught. The survivor is equivalent: `a < b` becomes `a <= b` under
  `a != b` in `LexLeq`. The first round had three other survivors:
  * two led to the targeted lexicographic and clause tests;
  * the third showed that `NotEqual`'s second pass was useless, and it
    was removed.

`yanju-propagators/tests/global_constraints.rs` (`Regular`, `BinPacking`,
`Unary`):

* **Root propagation**, 30,000 random instances, some with repeated
  variables, negative sizes or durations, and non-deterministic automata.
  Checks:
  * soundness, and a second call returns `NoChange`;
  * `Regular` without repeats: domain consistency;
  * `BinPacking`: each load lies within its required and possible sizes;
  * `Unary`: at least as strong as a capacity-1 `Cumulative`.
* **Full search**, 9,000 instances on both state managers, against brute
  force.
* **Targeted tests:** one case per scheduling rule (edge finding,
  not-first with `i` outside and inside `Ω`, not-last), elimination and
  commitment in `BinPacking`, an automaton, overflow, repeated starts.
* **Mutations:** 14; 13 are caught. The survivor changes nothing on
  60,000 instances: it uses the earliest end in `Ω` for not-first instead
  of the earliest end in `Ω \ {i}`, and the fixpoint then recovers the
  bound. The first round had four survivors; each needed a rule that the
  other rules cover on random instances, so they led to the targeted
  cases.

## 3. Not done

* `Table` uses no deltas: an update collects the supports of the remaining
  values, not of the removed ones. Compact-Table's reset-based update
  would be the next step for large domains.
* `Mul` reasons on intervals only. A value of `z` inside the interval
  product may have no factorization with the current bounds.

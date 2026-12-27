# MaxiCP issues found while porting and bridging

Date: 2026-12-08. Every issue below was reproduced against **MaxiCP 1.0.0**
from Maven Central (`org.maxicp:maxicp:1.0.0`, built 2026-10-31, the
latest release). The sources quoted are those of
`maxicp-1.0.0-sources.jar`.

They were found in two places:

* the MaxiCP bridge in `yanju-bridges`, whose random cross-checks against the
  native solver, OscaR and Gecode exposed issues 1–3 and 6;
* the port of MaxiCP's sequence variable (`docs/dev/design/seqvar.md`), which
  exposed issues 4–5 in the DARP example.

## How to reproduce

The programs are in `docs/dev/upstream/maxicp-repro/`. Each one builds small
models, enumerates every solution, and checks the solutions against the
definition of the constraint or against brute force.

```sh
sh docs/dev/upstream/maxicp-repro/run.sh            # downloads the 1.0.0 jar
sh docs/dev/upstream/maxicp-repro/run.sh path/to/maxicp-1.0.0.jar
```

It needs a JDK 21 or later (the jar targets Java 21). Output on 1.0.0:

```
== AmongBugs
1 N=2, x0 = x2 = y, x1 free: 2 solutions, 1 violate Among [x=[0 1 0] N=2 count=1]
2 N=4, x0, x2 in {0,1}, x1, x3 in {2}: failure at post, 0 solutions
3 x0 in {5}, x1, x2 in {0,1}, N in 0..2: 4 solutions, 0 violate Among []
== AmongFuzz
...
models with invalid solutions: 641, with wrong valid count: 0 (of 4000)
== TableFuzz
scope [0, 0] (var indices), table [[2, 0], [0, 1]], domains 0..2: MaxiCP [[0]], expected []
...
mismatches: 232 of 3000
== TableAndHorizon
T table([x, x], {(2,0),(0,1)}), x in {0,1,2}
   expected: no solution
   solutions of x: 1 [0]
H interval start in [2e8, 2e8+10], length 5
   expected: a solution (or an explicit error)
   outcome: Inconsistency (unsat)
== InverseBugs
I1 f in [0,1]^2, g in [0,2]^2
   expected: posted (out-of-range values removed)
   outcome: ArrayIndexOutOfBoundsException: Index 2 out of bounds for length 2
I2 f in [-2,3]^2, g in [0,1]^2
   expected: posted (out-of-range values removed)
   outcome: ArrayIndexOutOfBoundsException: Index 2 out of bounds for length 2
```

Cases 2 and 3 of `AmongBugs` are correct in 1.0.0; they are kept as
regression checks (see issue 1).

## Summary

| # | Where | Kind | Effect |
|---|---|---|---|
| 1 | `constraints/Among` | soundness | accepts solutions where the count differs from `N` |
| 2 | `constraints/TableCT` | soundness | accepts solutions when a variable occurs twice in the scope |
| 3 | `Constants.HORIZON`, interval variables | silent limit | a model with times beyond 10^8 is reported infeasible |
| 4 | `examples/raw/darp/DARPSeqVar` | example bug | the branching score ignores the detour |
| 5 | both `DARPSeqVar` examples | example bug | the capacity is scaled by 100 but the loads are not, so it never binds |
| 6 | `constraints/InversePerm` | crash | `ArrayIndexOutOfBoundsException` when a domain is wider than `[0, n)` |
| 7 | `constraints/NegTableCT` | soundness | a repeated forbidden tuple accepts forbidden solutions or removes valid ones |

## 1. `Among` accepts invalid solutions

**Constraint.** `CPFactory.among(x, vals, N)`: `N = #{i : x[i] ∈ vals}`.

**Reproduction** (`AmongBugs`, case 1). Domains `y, x0, x1, x2 ∈ {0,1}`,
`vals = {1}`, `N = 2`, with `x0 = y` and `x2 = y`:

```java
CPIntVar y = makeIntVar(cp, 0, 1);
CPIntVar[] x = {makeIntVar(cp, 0, 1), makeIntVar(cp, 0, 1), makeIntVar(cp, 0, 1)};
CPIntVar n = makeIntVar(cp, 2, 2);
cp.post(among(x, Set.of(1), n));
cp.post(eq(x[0], y));
cp.post(eq(x[2], y));
// branch on y, then x1
```

* Expected: one solution, `y = 1, x = [1, 0, 1]`.
* MaxiCP 1.0.0: two solutions. The second, `x = [0, 1, 0]`, has one 1
  while `N = 2`.

`AmongFuzz` draws 4000 such models (2–4 variables, some tied to shared
variables, `N` fixed or a range). In 641 of them MaxiCP reports at least
one solution that violates `Among`. It never misses a valid solution: the
bug only makes the constraint too weak.

**Cause.** Branching `y = 0` fixes `x0` and `x2` in the same fix-point.

1. The listener of `x0` runs first. It moves `x0` out of
   `nonEmptyInterIdx` and calls `propagate()`.
2. `x2` is still in `nonEmptyInterIdx`, because its own listener has not
   run yet. So `ubN = 2 = N`.
3. The "force every possible variable into `vals`" loop skips fixed
   variables (`!x[i].isFixed()`), so it sets `x1 = 1` and never looks at
   `x2 = 0`.
4. Then it calls `setActive(false)`.
5. When the listener of `x2` runs, `propagate()` returns at once, because
   the constraint is inactive.

The same path exists for the lower bound (`N == lbN`).

**Suggested fix.** Before comparing `N` with the bounds, bring the state of
every fixed variable up to date. Alternatively, in the two forcing loops,
check fixed variables too: a fixed variable outside `vals` that is still
counted in `nonEmptyInterIdx` must be removed from it, or must fail. Only
call `setActive(false)` once every variable is decided.

**History.** In the 2026-07 sources of the `patternvar` research branch,
`post()` also installed the listeners only for
`i < nonEmptyInterIdx.size()`. It also skipped the bounds of `N` when `N`
was fixed. Those gave the wrong answers of cases 2 and 3. Both are
corrected in 1.0.0; the bug above is not.

**Here.** The MaxiCP bridge (`yanju-bridges/java/MaxiCpGlue.java`) does not
use `Among`: `SlidingSequence` is decomposed into `isEq` indicators and
sums.

## 2. `TableCT` with a repeated variable

**Constraint.** `CPFactory.table(x, tuples)`.

**Reproduction** (`TableAndHorizon`, case T):

```java
CPIntVar x = makeIntVar(cp, 0, 2);
cp.post(table(new CPIntVar[]{x, x}, new int[][]{{2, 0}, {0, 1}}));
```

* Expected: no solution, since no tuple has two equal components.
* MaxiCP 1.0.0: one solution, `x = 0`.

`TableFuzz` compares 3000 random tables (arity 2–3, one or two distinct
variables, scopes with repeats) with brute force: 232 differ, always by
extra solutions.

**Likely cause.** Compact-Table keeps one support mask per (scope
position, value). When `x` changes, the masks of only one of its positions
seem to be applied, so a tuple that is valid for one occurrence and not the
other survives. This is inferred from the symptom; we did not trace it
through the code.

**Suggested fix.** Either reject repeated variables in the constructor, or
merge repeated positions when posting: keep only the tuples whose repeated
components are equal, then drop the duplicate columns.

**Here.** The bridges give every repeat a fresh copy constrained equal
(`distinctVars`). OscaR 4.0.0 behaves the same way on repeats.

## 3. Times beyond `Constants.HORIZON` are reported as infeasible

**Reproduction** (`TableAndHorizon`, case H):

```java
CPIntVar s0 = makeIntVar(cp, 200_000_000, 200_000_010);
CPIntervalVar iv = makeIntervalVar(cp, false, 5);
cp.post(new IntervalVarStart(iv, s0));
```

* Expected: a solution, or an exception saying the start is out of range.
* MaxiCP 1.0.0: `InconsistencyException` at post, the same signal as a
  proven infeasibility.

**Cause.** Interval variables live in `[0, Constants.HORIZON]`, with
`HORIZON = 100_000_000`. Linking a start beyond it empties the domain.

**Suggested fix.** Raise `IllegalArgumentException` when an interval is
linked to, or created with, a value outside `[0, HORIZON]`. Alternatively,
document the limit in `makeIntervalVar` and `IntervalVarStart`.

**Here.** The bridge shifts each scheduling constraint so that its
earliest start is 0. Models whose tasks still span more than `HORIZON`
get `InvalidModel` instead of a wrong `Unsat`
(`yanju-bridges/src/backend.rs`, `check_maxicp_horizon`).

## 4. DARP example: the branching score ignores the detour

**Where.** `org/maxicp/cp/examples/raw/darp/DARPSeqVar.java`:

```java
private static int detourCost(CPSeqVar seq, int[][] d, int pred, int node) {
    int succ = seq.memberAfter(pred);
    return d[pred][node] + d[node][succ] - d[node][succ]; // detour for visiting first node
}
```

* The last term should be `d[pred][succ]`. As written, the score reduces
  to `d[pred][node]`, so insertions are ordered by the distance from the
  predecessor only, not by the detour.
* The same function, with the same typo, is in the modeling version
  (`examples/modeling/DARPSeqVar.java`) but is unused there: that example
  calls `Searches.branchesInsertingNode`, whose score is correct.

**Reproduction.** Read the line. Effect on the search, measured with our
port of the example (`yanju-apps/examples/darp_seqvar.rs`; the flag `maxicp`
uses the typo's score): best length within 20 s.

| Instance | typo score | detour score |
|---|---|---|
| pr01 | 214.41 | 215.31 |
| pr02 | 450.52 | 443.57 |

The typo is not always worse; it is simply not the documented heuristic.

**Fix.** Replace `d[node][succ]` with `d[pred][succ]` in the last term.

## 5. DARP examples: the capacity never binds

**Where.** Both `DARPSeqVar` examples (`raw/darp`, line 61; `modeling`,
line 78) read the instance with

```java
capacity = reader.getInt() * scaling;   // scaling = 100
```

while the request loads are read unscaled (`reader.getInt()`). They are
the fifth field of `DARPNode` / `NodeData`.

**Effect.** On Cordeau's instances the vehicle capacity is 6 and every load
is 1. The scaled capacity is 600, more than the number of requests, so the
`Cumulative` constraint can never fail. The example solves the DARP
without capacity.

**Reproduction.** Read the two lines. In our port, the flag
`scaled-capacity` reproduces MaxiCP's model, and the default uses the real
capacity. Every reported solution is checked independently, capacity
included.

**Fix.** Do not multiply the capacity by `scaling`. Only times and
distances are scaled.

## 6. `InversePerm` crashes on domains wider than `[0, n)`

**Where.** `InversePerm(x, y)` allocates `values = new int[x.length]` and
fills it with `fillArray` (in `post`) and with `DeltaCPIntVar.fillArray`
(in `propagate`). `post` restricts every `x[i]` to `[0, n-1]`, but never
`y[i]`.

**Effect.** If some `y[i]` has more than `n` values, `y[i].fillArray(values)`
in `post` writes past the end of `values`. If some `x[i]` loses more than
`n` values in `removeBelow` / `removeAbove`, the delta read in the first
`propagate` overflows in the same way. Either way the post throws
`ArrayIndexOutOfBoundsException` instead of pruning.

**Reproduction.** `InverseBugs.java`, cases I1 (`y` wider) and I2 (`x`
wider).

**Fix.** Restrict `y[i]` to `[0, n-1]` like `x[i]`, before reading any
domain, and size `values` by the largest domain (or read deltas in
chunks). The `yanju-bridges` glue restricts both arrays before posting.

## 7. `NegTableCT` with a repeated tuple

Found 2026-12-24 by the cross-backend agreement run (E012); also in 1.0.1.

**Where.** `NegTableCT.propagate` removes a value when the number of valid
forbidden tuples supporting it equals the number of valid tuples
(`threshold == validTuples.countIntersection(...)`, line 245 in 1.0.0,
251 in 1.0.1). A tuple listed twice is counted twice. The constructor only
`assert`s there is no duplicate (line 60 / 64), so without `-ea` nothing
checks it.

**Effect.** With `x, y in [0, 2]`:
* `{(0,0), (0,0)}`: 9 solutions instead of 8, `(0,0)` is returned;
* `{(0,0), (0,0), (0,0)}`: 6 instead of 8, the valid `(1,0)` and `(2,0)` are lost.

**Second defect, under `-ea`.** `hasDuplicates` compares tuples by
`Arrays.hashCode` only (line 103 / 107), so it also rejects tables with
distinct tuples, for example `{(0,31), (1,0)}` (both hash to 992).

**Fix.** Remove repeated tuples in the constructor (counting with `>=` would
be wrong), and compare tuples by value in `hasDuplicates`. The
`yanju-bridges` glue removes repeated tuples before posting.

## Not issues

Checked while preparing this report, and correct in 1.0.0:

* `circuit` on one node (`x0 = 0`);
* `circuit` with successor domains outside `[0, n-1]`;
* `plus(x, c)` near `Integer.MAX_VALUE`, which raises
  `IntOverFlowException`.

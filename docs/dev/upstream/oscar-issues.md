# OscaR issues found while bridging

Date: 2026-12-08. Every issue below was reproduced against **OscaR 4.0.0**
from Maven Central (`io.github.pschaus:oscar-cp_3:4.0.0`, with
`scala3-library_3` 3.3.8 and `scala-library` 2.13.18). The sources quoted
are those of `oscar-cp_3-4.0.0-sources.jar`.

They were found by the OscaR bridge in `yanju-bridges`. Its random tests
compare every solution OscaR enumerates with the native solver, which is
itself checked against brute force.

## How to reproduce

```sh
sh docs/dev/upstream/oscar-repro/run.sh     # downloads the three jars once
```

It needs a JDK 21 or later. Output on 4.0.0:

```
M1 Maximum([x0], y), x0 in [-1,2], y in [2,7]
   expected: [[2,2]]
   outcome:  [[-1,2], [0,2], [1,2], [2,2]]
M2 Maximum([x0, x1], y), x in [0,2], y in [2,3]
   expected: x0 = 2 or x1 = 2, y = 2 (5 solutions)
   outcome:  [[0,0,2], [0,1,2], [0,2,2], [1,0,2], [1,1,2], [1,2,2], [2,0,2], [2,1,2], [2,2,2]]
M3 Minimum([x0], y), x0 in [1,4], y in [-2,1]
   expected: [[1,1]]
   outcome:  [[1,1], [2,1], [3,1], [4,1]]
E1 Eq(x, x - 1), x in [4,6]
   expected: [] (no solution)
   outcome:  [[5]]
E2 LeEq(x, x - 1), x in [4,6]
   expected: [] (no solution)
   outcome:  [[5]]
X1 MulVar(x, y, z), x, y in [-1,1], z in [1,2]
   expected: [[-1,-1,1], [1,1,1]]
   outcome:  AssertionError: assertion failed
```

## Summary

| # | Where | Kind | Effect |
|---|---|---|---|
| 1 | `constraints/Maximum`, `Minimum` | soundness | accept solutions where `y` is not the maximum (minimum) |
| 2 | `Eq`, `LeEq` on two views of one variable | soundness | `x = x - 1` and `x <= x - 1` have a solution |
| 3 | `constraints/MulVar` | crash | `assert(!z.isBound)` fails when the bounds update fixes `z` |
| 4 | `constraints/tables/TableCTNeg` | soundness | a repeated forbidden tuple accepts forbidden solutions or removes valid ones |

## 1. `Maximum` and `Minimum` accept wrong solutions

**Where.** `Maximum.setup` registers `x(i)` for bound events only when
`x(i).getMax > y.getMin`. Once `y` is bound, it does not register `x(i)`
again, and `updateBoundsIdx` never runs for it. Nothing then checks that
some `x(i)` equals `y`. `Minimum` is the mirror.

**Effect.** M1: `y` is pruned to 2 (the largest maximum of the `x(i)`), and
then any `x0 <= 2` is accepted. M2: with `y = 2`, `[0, 0, 2]` is accepted
although no `x(i)` is 2.

**Fix.** Keep watching every unbound `x(i)` while no `x(i)` can still reach
`y.getMax`. Or, when the only remaining support for `y.getMin` is `x(k)`,
raise `x(k).getMin` to `y.getMin`.

## 2. `Eq` / `LeEq` between two views of one variable

**Where.** `Eq(x, y)` posts `EqualityBC`. Its `propagate` caches `xMin`,
then calls `y.updateMin(xMin)` and stops when `y.min == xMin`. When `y` is
`x - 1`, that update also raises `x.min`, so the cached `xMin` is stale. The
loop stops with `x = y + 1`. The constraint is `idempotent`, so it is not
called again for its own changes. With `x in [4,6]` this leaves
`x = 5, x - 1 = 4`.

`LeEq(x, y)` is `GrEq(y, x)`. `GrEq.setup` runs `propagate` once
(`x.updateMin(y.min)`, then `y.updateMax(x.max)`). It registers for events
only on variables that are still unbound. Here that one pass binds `x` to
5, so nothing registers and the violated `4 >= 5` is never checked again.

**Effect.** E1 and E2 accept `x = 5`, although neither constraint has a
solution.

**Fix.** In `EqualityBC`, re-read both bounds in the loop, or loop until
neither bound moves. In `GrEq.setup`, check `x.min >= y.max` (or fail)
after the first pass when both variables are bound. Detecting that `x` and
`y` are views of one variable, and deciding from the offset, avoids both
problems.

## 3. `MulVar` assertion

**Where.** `MulVar.propagate` updates `z` from the four corner products
and then calls `propagateMul(u, w, z)`. When `w` contains 0 inside its
bounds and `z` does not, it asserts `!z.isBound`. But the corner update
just above can fix `z`.

**Effect.** X1: `x, y in {-1, 1}` (0 removed because `z` excludes it) gives
corners `{-1, 1}`, so `z` becomes 1. The assertion then throws
`AssertionError` out of `CPSolver.post`.

**Fix.** Re-check `z.isBound` after the corner update and post
`MulCteRes(x, y, z.min)`, as the earlier branch does.

## 4. `TableCTNeg` with a repeated tuple

Found 2026-12-24 by the cross-backend agreement run (E012).

**Where.** `TableCTNeg` removes a value when the number of valid forbidden
tuples supporting it equals the size of the rest of the Cartesian product
(`count == cardinalSize`, line 213). The table is filtered to the domains
(line 49) but not deduplicated, so a tuple listed twice is counted twice.

**Effect.** With `x, y in [0, 2]`: `{(0,0), (0,0)}` gives 9 solutions instead
of 8, `(0,0)` included; `{(0,0), (0,0), (0,0)}` gives 6, the valid `(1,0)`
and `(2,0)` are lost. Same results with and without `-ea`.

**Fix.** Remove repeated tuples when the table is filtered.

## Workarounds in `yanju-bridges`

`OscarGlue.java` decomposes `Maximum` / `Minimum`: `y >= x_i` for all `i`,
plus an `Or` of `EqReifVar(x_i, y)`. It decides `x op x + c` from `c` alone,
and posts `Mul` as a table of products when `|D(x)| * |D(y)| <= 2^16`.
It removes repeated tuples from a negative table before posting `TableCTNeg`.

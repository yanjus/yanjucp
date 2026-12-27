// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

/*
 * yanju-bridges glue for OscaR (https://bitbucket.org/oscarlib/oscar;
 * io.github.pschaus:oscar-cp_3:4.0.0, Scala 3),
 * compiled at runtime by `yanju_bridges::oscar` with the JDK's `javac` against
 * $OSCAR_JAR plus the Scala runtime jars, then driven through j4rs.
 * Same wire format as MaxiCpGlue (see `yanju_bridges::textproto`).
 *
 * Translation (Scala package object `oscar.cp` = package$.MODULE$, or the
 * constraint classes directly):
 *   AllDifferent    -> allDifferent(Array[CPIntVar])          (oscar.cp.constraints.AllDifferent), posted Strong
 *   Sum / Linear    -> weightedSum(Array[Int], Array[CPIntVar], Int)   (WeightedSum)
 *   Element         -> new ElementCst(Array[Int], x, z)
 *   Table           -> new tables.TableCT(x, Array[Array[Int]])
 *   Circuit         -> new Circuit(succ, symmetric = true)     (successor encoding, 0-based)
 *   Cumulative      -> maxCumulativeResource(starts, durations, ends, demands, capacity)
 *   Disjunctive     -> unaryResource(starts, durations, ends)
 *   SlidingSequence -> new Sequence(x, SparseSet values, q, min, max) when q < n and values
 *                      are non-empty (Sequence asserts both); otherwise one Among per window.
 *   LessOrEqual / Equal / NotEqual -> new LeEq / Eq / DiffVar(x, plus(y, c)); decided
 *                      from c alone when x and y are the same variable (OscaR's Eq and
 *                      LeEq on two views of one variable accept x = x - 1)
 *   Absolute        -> new Abs(x, y)
 *   Mul             -> TableCT over (x, y, x * y) when |D(x)| * |D(y)| <= 2^16, else
 *                      new MulVar(x, y, z) (MulVar can fail its `assert(!z.isBound)` when its
 *                      own bounds update fixes z)
 *   Maximum / Minimum -> y >= x_i (<= x_i) for all i and Or(EqReifVar(x_i, y)): OscaR's
 *                      Maximum / Minimum stop checking once y is bound with no x_i watched
 *   IsEqual / IsLessOrEqual -> new EqReif / LeEqCteReif(x, c, b')
 *   IsEqualVar / IsLessOrEqualVar -> new EqReifVar(x, y, b') / GrEqVarReif(y, x, b')
 *   Or / IsOr       -> new Or(b'..) / OrReif(b'.., b')
 *                      (each b' a CPBoolVar constrained equal to the model variable)
 *   NegativeTable   -> new tables.TableCTNeg(x, distinct rows)  (duplicates break it)
 *   Element2D       -> Eq(element(int[][], i, j), z)
 *   LexLeq / Inverse -> new LexLeq / Inverse(xs, ys)
 *   Regular         -> state variables q_0..q_n with q_0 = initial, q_n accepting and
 *                      TableCT(q_i, x_i, q_i+1) over the transitions (OscaR's Regular needs a
 *                      deterministic automaton over the letters 0..L-1; CpModel's may not be)
 *   BinPacking      -> new BinPacking(items, sizes, loads), items restricted to [0, m)
 * Repeated variables: ElementCst, TableCT, Cumulative, Disjunctive,
 * SlidingSequence and the globals above (except the binary relations and the
 * reified forms) get a fresh copy (Eq-constrained) for every repeat, since
 * the OscaR globals assume distinct variables; AllDifferent and Circuit with a
 * repeat fail; weightedSum handles repeats.
 * Circuit: successors are first restricted to [0, n-1] (OscaR's Circuit
 * indexes arrays by successor value); n = 1 means x = 0.
 * Limits: `run` starts the clock on entry; the deadline and `cancel()` are
 * checked between two posts and at every search node.
 * Search: binaryStatic (InputOrder) / binaryFirstFail (FirstFail) over all
 * model variables, CPSolver.minimize / maximize, startSubjectTo(stop) with a
 * DFSearch => Boolean stop condition for the time / node / solution limits.
 */
package cpbridges;

import oscar.algo.Inconsistency;
import oscar.algo.reversible.SparseSet;
import oscar.algo.search.DFSearch;
import oscar.algo.search.SearchStatistics;
import oscar.cp.constraints.Abs;
import oscar.cp.constraints.Among;
import oscar.cp.constraints.BinPacking;
import oscar.cp.constraints.DiffVar;
import oscar.cp.constraints.EqReif;
import oscar.cp.constraints.EqReifVar;
import oscar.cp.constraints.GrEqVarReif;
import oscar.cp.constraints.Inverse;
import oscar.cp.constraints.LeEqCteReif;
import oscar.cp.constraints.LexLeq;
import oscar.cp.constraints.MulVar;
import oscar.cp.constraints.Or;
import oscar.cp.constraints.OrReif;
import oscar.cp.constraints.tables.TableCTNeg;
import oscar.cp.core.variables.CPBoolVar;
import oscar.cp.constraints.Circuit;
import oscar.cp.constraints.ElementCst;
import oscar.cp.constraints.Eq;
import oscar.cp.constraints.GrEq;
import oscar.cp.constraints.LeEq;
import oscar.cp.constraints.Sequence;
import oscar.cp.constraints.tables.TableCT;
import oscar.cp.core.CPPropagStrength;
import oscar.cp.core.CPSolver;
import oscar.cp.core.Constraint;
import oscar.cp.core.NoSolutionException;
import oscar.cp.core.variables.CPIntVar;
import oscar.cp.core.variables.CPIntVarViewOffset;
import oscar.cp.package$;
import scala.collection.immutable.ArraySeq;
import scala.runtime.BoxedUnit;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.StringTokenizer;

public class OscarGlue {
    private static final package$ CP = package$.MODULE$;
    private final CPSolver cp = new CPSolver();
    private CPIntVar[] x = new CPIntVar[0];
    private boolean rootFail = false;
    private int objVar = -1;
    private boolean minimize = true;
    private String heuristic = "InputOrder";
    private volatile boolean cancelled = false;
    private long deadline = Long.MAX_VALUE;

    private static final class Fail extends RuntimeException {
        Fail() { super(null, null, false, false); }
    }

    /** Model posting was interrupted by the deadline or {@link #cancel}. */
    private static final class Interrupted extends RuntimeException {
        Interrupted() { super(null, null, false, false); }
    }

    private static boolean isFailure(Throwable e) {
        return e instanceof Fail || e instanceof Inconsistency || e instanceof NoSolutionException;
    }

    public OscarGlue() {
        cp.silent_$eq(true);
    }

    /** Ask a running {@link #run} to stop at its next check (any thread). */
    public void cancel() { cancelled = true; }

    private boolean timeUp() { return System.currentTimeMillis() >= deadline; }

    private void load(String model) {
        StringTokenizer t = new StringTokenizer(model);
        try {
            while (t.hasMoreTokens()) {
                String tag = t.nextToken();
                switch (tag) {
                    case "V": {
                        int n = Integer.parseInt(t.nextToken());
                        x = new CPIntVar[n];
                        for (int k = 0; k < n; k++) {
                            int lo = Integer.parseInt(t.nextToken()), hi = Integer.parseInt(t.nextToken());
                            x[k] = CPIntVar.apply(lo, hi, cp);
                        }
                        break;
                    }
                    case "C": {
                        String kind = t.nextToken();
                        int[] vs = ints(t, Integer.parseInt(t.nextToken()));
                        int[] p = ints(t, Integer.parseInt(t.nextToken()));
                        if (cancelled || timeUp()) throw new Interrupted();
                        if (!rootFail) post(kind, vs, p);
                        break;
                    }
                    case "O":
                        objVar = Integer.parseInt(t.nextToken());
                        minimize = Integer.parseInt(t.nextToken()) == 1;
                        break;
                    case "H": heuristic = t.nextToken(); break;
                    default: throw new IllegalArgumentException("bad tag " + tag);
                }
            }
        } catch (Interrupted e) {
            throw e;
        } catch (Throwable e) {
            if (isFailure(e)) rootFail = true;
            else if (e instanceof RuntimeException) throw (RuntimeException) e;
            else throw new RuntimeException(e);
        }
        if (cp.isFailed()) rootFail = true;
    }

    private static int[] ints(StringTokenizer t, int n) {
        int[] a = new int[n];
        for (int k = 0; k < n; k++) a[k] = Integer.parseInt(t.nextToken());
        return a;
    }

    private static boolean hasDuplicates(int[] vs) {
        Set<Integer> s = new HashSet<>();
        for (int v : vs) if (!s.add(v)) return true;
        return false;
    }

    private void add(Constraint c) throws Exception {
        cp.post(c);
        if (cp.isFailed()) throw new Fail();
    }

    /** `CPPropagStrength.Strong` (Scala 3 case object; index 2 of `values`). */
    private static CPPropagStrength strong() {
        for (CPPropagStrength s : CPPropagStrength.values()) if (s != null && s.toString().equals("Strong")) return s;
        throw new IllegalStateException("CPPropagStrength.Strong not found");
    }

    private CPIntVar cst(int v) { return CPIntVar.apply(v, cp); }

    /** A Boolean variable constrained equal to model variable i (so i is 0 or 1). */
    private CPBoolVar bool(int i) throws Exception {
        CPBoolVar b = CPBoolVar.apply(cp);
        add(new Eq(b, x[i]));
        return b;
    }

    private CPIntVar[] vars(int[] vs) {
        CPIntVar[] r = new CPIntVar[vs.length];
        for (int k = 0; k < vs.length; k++) r[k] = x[vs[k]];
        return r;
    }

    /**
     * The m rows of p (n values each) with repeated rows removed, first occurrence kept.
     * Negative Compact-Table (MaxiCP NegTableCT, OscaR TableCTNeg) removes a value when the
     * count of valid forbidden tuples equals a threshold: a repeated tuple inflates that count,
     * so the constraint lets forbidden assignments through or removes valid ones.
     */
    private static int[][] distinctRows(int[] p, int n) {
        java.util.LinkedHashMap<java.util.List<Integer>, int[]> rows = new java.util.LinkedHashMap<>();
        for (int r = 0; r < p.length / n; r++) {
            int[] t = java.util.Arrays.copyOfRange(p, r * n, (r + 1) * n);
            java.util.List<Integer> key = new java.util.ArrayList<>(n);
            for (int v : t) key.add(v);
            rows.putIfAbsent(key, t);
        }
        return rows.values().toArray(new int[0][]);
    }

    /** Like {@link #vars}, but every repeat of a variable is a fresh copy constrained equal. */
    private CPIntVar[] distinctVars(int[] vs) throws Exception {
        CPIntVar[] r = new CPIntVar[vs.length];
        Set<Integer> seen = new HashSet<>();
        for (int k = 0; k < vs.length; k++) {
            CPIntVar v = x[vs[k]];
            if (!seen.add(vs[k])) {
                CPIntVar c = CPIntVar.apply(v.min(), v.max(), cp);
                add(new Eq(c, v));
                v = c;
            }
            r[k] = v;
        }
        return r;
    }

    private void post(String kind, int[] vs, int[] p) throws Exception {
        int n = vs.length;
        switch (kind) {
            case "AllDifferent":
                if (hasDuplicates(vs)) throw new Fail();
                cp.post(CP.allDifferent(vars(vs)), strong());
                if (cp.isFailed()) throw new Fail();
                break;
            case "Sum": {
                int[] w = new int[n];
                java.util.Arrays.fill(w, 1);
                add(CP.weightedSum(w, vars(vs), p.length == 0 ? 0 : p[0]));
                break;
            }
            case "Linear":
                add(CP.weightedSum(java.util.Arrays.copyOf(p, n), vars(vs), p[n]));
                break;
            case "Element": {
                CPIntVar[] xs = distinctVars(vs);
                add(new ElementCst(p, xs[0], xs[1]));
                break;
            }
            case "Table": {
                int m = p.length / n;
                if (m == 0) throw new Fail();
                int[][] tab = new int[m][n];
                for (int r = 0; r < m; r++) System.arraycopy(p, r * n, tab[r], 0, n);
                add(new TableCT(distinctVars(vs), tab));
                break;
            }
            case "Circuit": {
                if (hasDuplicates(vs)) throw new Fail();
                CPIntVar[] xs = vars(vs);
                // OscaR's Circuit indexes arrays by successor value: restrict first.
                for (CPIntVar v : xs) {
                    add(new GrEq(v, 0));
                    add(new LeEq(v, n - 1));
                }
                if (n == 1) break; // x = 0 already
                add(new Circuit(xs, true));
                break;
            }
            case "Cumulative": {
                List<Integer> keep = new ArrayList<>();
                for (int k = 0; k < n; k++) if (p[1 + k] > 0 && p[1 + n + k] > 0) keep.add(k); // others consume nothing
                if (keep.isEmpty()) break;
                CPIntVar[] xs = distinctVars(pick(vs, keep));
                CPIntVar[] d = new CPIntVar[xs.length], e = new CPIntVar[xs.length], r = new CPIntVar[xs.length];
                for (int j = 0; j < xs.length; j++) {
                    int dk = p[1 + keep.get(j)], rk = p[1 + n + keep.get(j)];
                    d[j] = cst(dk); e[j] = new CPIntVarViewOffset(xs[j], dk); r[j] = cst(rk);
                }
                add(CP.maxCumulativeResource(xs, d, e, r, cst(p[0])));
                break;
            }
            case "Disjunctive": {
                List<Integer> keep = new ArrayList<>();
                for (int k = 0; k < n; k++) if (p[k] > 0) keep.add(k); // zero-length tasks occupy no time
                if (keep.size() < 2) break;
                CPIntVar[] xs = distinctVars(pick(vs, keep));
                CPIntVar[] d = new CPIntVar[xs.length], e = new CPIntVar[xs.length];
                for (int j = 0; j < xs.length; j++) {
                    int dk = p[keep.get(j)];
                    d[j] = cst(dk); e[j] = new CPIntVarViewOffset(xs[j], dk);
                }
                add(CP.unaryResource(xs, d, e));
                break;
            }
            case "SlidingSequence": {
                int q = p[0];
                int lo = Math.max(p[1], 0), hi = Math.min(p[2], q);
                if (lo > hi) throw new Fail();
                Set<Integer> vals = new HashSet<>();
                for (int k = 3; k < p.length; k++) vals.add(p[k]);
                CPIntVar[] xs = distinctVars(vs);
                if (q < n && !vals.isEmpty()) {
                    int vmin = Integer.MAX_VALUE, vmax = Integer.MIN_VALUE;
                    for (int v : vals) { vmin = Math.min(vmin, v); vmax = Math.max(vmax, v); }
                    SparseSet set = new SparseSet(vmin, vmax, true);
                    for (int v : vals) set.insert(v);
                    add(new Sequence(xs, set, q, lo, hi));
                } else {
                    scala.collection.immutable.Set<Object> sset =
                        scala.jdk.javaapi.CollectionConverters.asScala(new HashSet<Object>(vals)).toSet();
                    for (int w = 0; w + q <= n; w++) {
                        CPIntVar[] win = java.util.Arrays.copyOfRange(xs, w, w + q);
                        add(new Among(CPIntVar.apply(lo, hi, cp), win, sset));
                    }
                }
                break;
            }
            case "LessOrEqual":
            case "Equal":
            case "NotEqual": {
                int c = p.length == 0 ? 0 : p[0];
                if (vs[0] == vs[1]) {
                    // x op x + c is decided by c alone (OscaR's Eq / LeEq on two
                    // views of one variable accept x = x - 1).
                    boolean ok = kind.equals("LessOrEqual") ? c >= 0
                            : kind.equals("Equal") ? c == 0 : c != 0;
                    if (!ok) throw new Fail();
                    break;
                }
                CPIntVar a = x[vs[0]];
                CPIntVar y = CP.plus(x[vs[1]], c);
                add(kind.equals("LessOrEqual") ? new LeEq(a, y)
                        : kind.equals("Equal") ? new Eq(a, y) : new DiffVar(a, y));
                break;
            }
            case "Absolute":
                add(new Abs(x[vs[0]], x[vs[1]]));
                break;
            case "Mul": {
                CPIntVar[] xs = distinctVars(vs);
                CPIntVar a = xs[0], b = xs[1], z = xs[2];
                // MulVar.propagate can fix z (non-zero) from the corner products
                // and then fails `assert(!z.isBound)` in propagateMul. Small
                // domains use a table of the products instead.
                if ((long) a.size() * b.size() <= 65536) {
                    List<int[]> rows = new ArrayList<>();
                    for (int u = a.min(); u <= a.max(); u++) {
                        if (!a.hasValue(u)) continue;
                        for (int v = b.min(); v <= b.max(); v++) {
                            if (b.hasValue(v) && z.hasValue(u * v)) rows.add(new int[]{u, v, u * v});
                        }
                    }
                    if (rows.isEmpty()) throw new Fail();
                    add(new TableCT(new CPIntVar[]{a, b, z}, rows.toArray(new int[0][])));
                } else {
                    add(new MulVar(a, b, z));
                }
                break;
            }
            case "Maximum":
            case "Minimum": {
                // OscaR's Maximum / Minimum stop checking once y is bound and no
                // x_i is watched (setup watches x_i only if it can exceed y.min):
                // Maximum([0..2, 0..2], 2..3) accepts [0, 1, 2]. Decomposed instead:
                // y >= x_i (<= for Minimum) for all i, and y = x_i for some i.
                boolean max = kind.equals("Maximum");
                CPIntVar y = x[vs[n - 1]];
                CPBoolVar[] eq = new CPBoolVar[n - 1];
                for (int k = 0; k < n - 1; k++) {
                    CPIntVar xi = x[vs[k]];
                    if (vs[k] != vs[n - 1]) add(max ? new LeEq(xi, y) : new LeEq(y, xi));
                    eq[k] = CPBoolVar.apply(cp);
                    add(new EqReifVar(xi, y, eq[k]));
                }
                add(new Or(eq));
                break;
            }
            case "IsEqual":
                add(new EqReif(x[vs[1]], p[0], bool(vs[0])));
                break;
            case "IsLessOrEqual":
                add(new LeEqCteReif(x[vs[1]], p[0], bool(vs[0])));
                break;
            case "IsEqualVar":
                add(new EqReifVar(x[vs[1]], x[vs[2]], bool(vs[0])));
                break;
            case "IsLessOrEqualVar":
                add(new GrEqVarReif(x[vs[2]], x[vs[1]], bool(vs[0])));
                break;
            case "Or":
            case "IsOr": {
                int from = kind.equals("Or") ? 0 : 1;
                CPBoolVar[] bs = new CPBoolVar[n - from];
                for (int k = from; k < n; k++) bs[k - from] = bool(vs[k]);
                add(kind.equals("Or") ? new Or(bs) : new OrReif(bs, bool(vs[0])));
                break;
            }
            case "NegativeTable": {
                int m = p.length / n;
                if (m == 0) break; // nothing forbidden
                int[][] tab = distinctRows(p, n); // see distinctRows
                add(new TableCTNeg(distinctVars(vs), tab));
                break;
            }
            case "Element2D": {
                int rows = p[0], cols = p[1];
                int[][] mat = new int[rows][cols];
                for (int r = 0; r < rows; r++) System.arraycopy(p, 2 + r * cols, mat[r], 0, cols);
                CPIntVar[] xs = distinctVars(vs);
                add(new Eq(CP.element(mat, xs[0], xs[1]), xs[2]));
                break;
            }
            case "LexLeq":
            case "Inverse": {
                CPIntVar[] xs = distinctVars(vs);
                int h = n / 2;
                CPIntVar[] a = java.util.Arrays.copyOfRange(xs, 0, h);
                CPIntVar[] b = java.util.Arrays.copyOfRange(xs, h, n);
                add(kind.equals("LexLeq") ? new LexLeq(a, b) : new Inverse(a, b));
                break;
            }
            case "Regular": {
                int states = p[0], init = p[1], k = p[2];
                int nt = (p.length - 3 - k) / 3;
                if (k == 0 || nt == 0) throw new Fail();
                int[][] acc = new int[k][1];
                for (int j = 0; j < k; j++) acc[j][0] = p[3 + j];
                int[][] tr = new int[nt][3];
                for (int t = 0; t < nt; t++) System.arraycopy(p, 3 + k + 3 * t, tr[t], 0, 3);
                CPIntVar q = cst(init);
                for (int i = 0; i < n; i++) {
                    CPIntVar q2 = CPIntVar.apply(0, states - 1, cp);
                    add(new TableCT(new CPIntVar[]{q, x[vs[i]], q2}, tr));
                    q = q2;
                }
                add(new TableCT(new CPIntVar[]{q}, acc));
                break;
            }
            case "BinPacking": {
                int items = p.length, m = n - items;
                CPIntVar[] xs = distinctVars(vs);
                for (int i = 0; i < items; i++) {
                    add(new GrEq(xs[i], 0));
                    add(new LeEq(xs[i], m - 1));
                }
                CPIntVar[] it = java.util.Arrays.copyOfRange(xs, 0, items);
                CPIntVar[] loads = java.util.Arrays.copyOfRange(xs, items, n);
                add(new BinPacking(it, p, loads));
                break;
            }
            default:
                throw new IllegalArgumentException("unsupported constraint " + kind);
        }
    }

    private static int[] pick(int[] vs, List<Integer> keep) {
        int[] r = new int[keep.size()];
        for (int j = 0; j < r.length; j++) r[j] = vs[keep.get(j)];
        return r;
    }

    private static String line(String status, SearchStatistics s, boolean completed) {
        int nodes = s == null ? 0 : s.nNodes();
        int fails = s == null ? 0 : s.nFails();
        int sols = s == null ? 0 : s.nSols();
        return "R " + status + " " + nodes + " " + fails + " " + sols + " " + (completed ? 1 : 0) + "\n";
    }

    /** Same contract as MaxiCpGlue.run. */
    public String run(String model, long timeMs, long nodeLimit, long maxSolutions) {
        final long t0 = System.currentTimeMillis();
        deadline = timeMs < 0 ? Long.MAX_VALUE : t0 + timeMs;
        try {
            if (cancelled || timeUp()) throw new Interrupted();
            load(model);
        } catch (Interrupted e) {
            return line(timeUp() ? "TIMEOUT" : "UNKNOWN", null, false);
        }
        if (rootFail) return line("UNSAT", null, true);
        final List<int[]> sols = new ArrayList<>();
        final boolean[] fired = new boolean[1];
        scala.collection.immutable.Seq<CPIntVar> seq = ArraySeq.unsafeWrapArray(x);
        if ("FirstFail".equals(heuristic)) cp.search(CP.binaryFirstFail(seq));
        else cp.search(CP.binaryStatic(seq));
        if (objVar >= 0) {
            if (minimize) cp.minimize(x[objVar]); else cp.maximize(x[objVar]);
        }
        cp.onSolution(() -> {
            int[] v = new int[x.length];
            for (int k = 0; k < x.length; k++) v[k] = x[k].min();
            if (objVar >= 0) sols.clear();
            sols.add(v);
            return BoxedUnit.UNIT;
        });
        SearchStatistics st;
        try {
            st = cp.startSubjectTo((DFSearch s) -> {
                if (timeUp()) { fired[0] = true; return true; }
                if (cancelled) return true;
                if (nodeLimit >= 0 && s.nNodes() >= nodeLimit) return true;
                return objVar < 0 && maxSolutions > 0 && sols.size() >= maxSolutions;
            }, Integer.MAX_VALUE, null, () -> BoxedUnit.UNIT);
        } catch (Throwable e) {
            if (isFailure(e)) return line("UNSAT", null, true);
            throw e;
        }
        String status;
        if (!sols.isEmpty()) status = "SAT";
        else if (st.completed()) status = "UNSAT";
        else if (fired[0]) status = "TIMEOUT";
        else status = "UNKNOWN";
        StringBuilder sb = new StringBuilder(line(status, st, st.completed()));
        for (int[] v : sols) {
            sb.append('S');
            for (int a : v) sb.append(' ').append(a);
            sb.append('\n');
        }
        return sb.toString();
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

/*
 * yanju-bridges glue for MaxiCP (https://github.com/aia-uclouvain/maxicp;
 * compiled at runtime by `yanju_bridges::maxicp`
 * with the JDK's `javac` against $MAXICP_JAR, then driven through j4rs).
 *
 * Input: the line-based model text produced by `yanju_bridges::textproto::encode_model`.
 * Output of `run`: the result text parsed by `yanju_bridges::textproto::decode_result`.
 * Translation (MaxiCP 1.0.0 API, org.maxicp.cp.CPFactory unless noted):
 *   AllDifferent    -> allDifferentDC(x)              (AllDifferentDC)
 *   Sum             -> sum(x, rhs)                    (Sum)
 *   Linear          -> sum(mul(x_i, a_i)..., rhs)     (CPIntVarViewMul views + Sum)
 *   Element         -> eq(element(int[] arr, idx), result)   (Element1D)
 *   Table           -> table(x, int[][])              (TableCT)
 *   Circuit         -> circuit(x)                     (Circuit, successor encoding, 0-based)
 *   Cumulative      -> alwaysIn(sum(pulse(iv_i, r_i)), 0, cap)  (GeneralizedCumulativeConstraint)
 *   Disjunctive     -> noOverlap(iv...)               (NoOverlap)
 *   SlidingSequence -> b_k = sum_v isEq(x_k, v) (v in vals), then sum(window of b) in [min, max]
 *                     per window (MaxiCP's Among is not used: it misses failures when several
 *                     of its variables are fixed in one fix-point)
 *   LessOrEqual / Equal / NotEqual -> le / eq / neq(x, plus(y, c))
 *   Absolute        -> eq(abs(x), y)
 *   Mul             -> eq(mul(x, y), z)                (MulVar)
 *   Maximum         -> new Maximum(xs, y); Minimum: Maximum over minus(x_i), minus(y)
 *   IsEqual / IsLessOrEqual / IsEqualVar / IsLessOrEqualVar -> eq(isEq / isLe(..), b)
 *   Or / IsOr       -> or(isEq(b_i, 1)..) / eq(isOr(..), b), the b_i restricted to {0, 1}
 *   NegativeTable   -> negTable(x, distinct rows)       (NegTableCT; duplicates break it)
 *   Element2D       -> eq(element(int[][], i, j), z)   (Element2D)
 *   LexLeq          -> new LexLe(xs, ys, false)
 *   Inverse         -> new InversePerm(f, g), f and g first restricted to [0, n)
 *                      (InversePerm overflows its buffer on wider domains)
 *   Regular         -> no automaton constraint in MaxiCP: state variables q_0..q_n with
 *                      q_0 = initial, q_n accepting and table(q_i, x_i, q_i+1) over the
 *                      transitions (domain consistent, the layered graph is Berge-acyclic)
 *   BinPacking      -> new BinPacking(items, sizes, loads), items restricted to [0, m)
 * Interval variables (scheduling) are mandatory, fixed length, and linked to the
 * model start variable with IntervalVarStart through an offset view that shifts
 * the smallest start lower bound of the constraint's tasks to 0 (MaxiCP
 * intervals live in [0, Constants.HORIZON]; the Rust side rejects spans beyond
 * it, see `backend::check_maxicp_horizon`).
 * Repeated variables: Element, Table, Cumulative, Disjunctive and the other
 * globals (Mul, Maximum/Minimum, NegativeTable, Element2D, LexLeq, Inverse,
 * BinPacking) get a fresh copy (constrained equal) for every repeat, since
 * TableCT and the globals assume distinct variables; AllDifferent and Circuit with a repeat
 * fail; Sum / Linear / the SlidingSequence decomposition handle repeats.
 * Circuit: successors are first restricted to [0, n-1]; n = 1 means x = 0.
 * Limits: `run` starts the clock on entry; the deadline and `cancel()` are
 * checked between two posts and at every search node.
 * Search: DFSearch with Searches.staticOrderBinary (InputOrder) or
 * Searches.firstFailBinary (FirstFail) over all model variables; objective via
 * CPSolver.minimize / maximize and DFSearch.optimize.
 */
package cpbridges;

import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.constraints.BinPacking;
import org.maxicp.cp.engine.constraints.InversePerm;
import org.maxicp.cp.engine.constraints.LexLe;
import org.maxicp.cp.engine.constraints.Maximum;
import org.maxicp.cp.engine.core.CPBoolVar;
import org.maxicp.cp.engine.constraints.scheduling.CPCumulFunction;
import org.maxicp.cp.engine.constraints.scheduling.IntervalVarStart;
import org.maxicp.cp.engine.core.CPIntVar;
import org.maxicp.cp.engine.core.CPIntervalVar;
import org.maxicp.cp.engine.core.CPSolver;
import org.maxicp.search.DFSearch;
import org.maxicp.search.Objective;
import org.maxicp.search.SearchStatistics;
import org.maxicp.search.Searches;
import org.maxicp.util.exception.InconsistencyException;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.StringTokenizer;

public class MaxiCpGlue {
    private final CPSolver cp = CPFactory.makeSolver();
    private CPIntVar[] x = new CPIntVar[0];
    private boolean rootFail = false;
    private int objVar = -1;
    private String heuristic = "InputOrder";
    private boolean minimize = true;
    private volatile boolean cancelled = false;
    private long deadline = Long.MAX_VALUE;

    private static final class Tok {
        final StringTokenizer st;
        Tok(String s) { st = new StringTokenizer(s); }
        boolean has() { return st.hasMoreTokens(); }
        String s() { return st.nextToken(); }
        int i() { return Integer.parseInt(st.nextToken()); }
        int[] ints(int n) { int[] a = new int[n]; for (int k = 0; k < n; k++) a[k] = i(); return a; }
    }

    /** Model posting was interrupted by the deadline or {@link #cancel}. */
    private static final class Interrupted extends RuntimeException {
        Interrupted() { super(null, null, false, false); }
    }

    public MaxiCpGlue() {}

    /** Ask a running {@link #run} to stop at its next check (any thread). */
    public void cancel() { cancelled = true; }

    private boolean timeUp() { return System.currentTimeMillis() >= deadline; }

    private void load(String model) {
        Tok t = new Tok(model);
        try {
            while (t.has()) {
                String tag = t.s();
                switch (tag) {
                    case "V": {
                        int n = t.i();
                        x = new CPIntVar[n];
                        for (int k = 0; k < n; k++) {
                            int lo = t.i(), hi = t.i();
                            x[k] = CPFactory.makeIntVar(cp, lo, hi);
                        }
                        break;
                    }
                    case "C": {
                        String kind = t.s();
                        int[] vs = t.ints(t.i());
                        int[] p = t.ints(t.i());
                        if (cancelled || timeUp()) throw new Interrupted();
                        if (!rootFail) post(kind, vs, p);
                        break;
                    }
                    case "O": objVar = t.i(); minimize = t.i() == 1; break;
                    case "H": heuristic = t.s(); break;
                    default: throw new IllegalArgumentException("bad tag " + tag);
                }
            }
        } catch (InconsistencyException e) {
            rootFail = true;
        }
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
    private CPIntVar[] distinctVars(int[] vs) {
        CPIntVar[] r = new CPIntVar[vs.length];
        Set<Integer> seen = new HashSet<>();
        for (int k = 0; k < vs.length; k++) {
            CPIntVar v = x[vs[k]];
            if (!seen.add(vs[k])) {
                CPIntVar c = CPFactory.makeIntVar(cp, v.min(), v.max());
                cp.post(CPFactory.eq(c, v));
                v = c;
            }
            r[k] = v;
        }
        return r;
    }

    private static boolean hasDuplicates(int[] vs) {
        Set<Integer> s = new HashSet<>();
        for (int v : vs) if (!s.add(v)) return true;
        return false;
    }

    private void post(String kind, int[] vs, int[] p) {
        int n = vs.length;
        switch (kind) {
            case "AllDifferent":
                // A repeated variable can never differ from itself.
                if (hasDuplicates(vs)) throw new InconsistencyException();
                cp.post(CPFactory.allDifferentDC(vars(vs)));
                break;
            case "Sum":
                cp.post(CPFactory.sum(vars(vs), p.length == 0 ? 0 : p[0]));
                break;
            case "Linear": {
                CPIntVar[] xs = vars(vs);
                List<CPIntVar> terms = new ArrayList<>();
                for (int k = 0; k < n; k++) if (p[k] != 0) terms.add(CPFactory.mul(xs[k], p[k]));
                if (terms.isEmpty()) {
                    if (p[n] != 0) throw new InconsistencyException();
                } else {
                    cp.post(CPFactory.sum(terms.toArray(new CPIntVar[0]), p[n]));
                }
                break;
            }
            case "Element": {
                CPIntVar[] xs = distinctVars(vs);
                cp.post(CPFactory.eq(CPFactory.element(p, xs[0]), xs[1]));
                break;
            }
            case "Table": {
                int m = p.length / n;
                if (m == 0) throw new InconsistencyException();
                int[][] tab = new int[m][n];
                for (int r = 0; r < m; r++) System.arraycopy(p, r * n, tab[r], 0, n);
                cp.post(CPFactory.table(distinctVars(vs), tab));
                break;
            }
            case "Circuit": {
                if (hasDuplicates(vs)) throw new InconsistencyException();
                CPIntVar[] xs = vars(vs);
                for (CPIntVar v : xs) { v.removeBelow(0); v.removeAbove(n - 1); }
                cp.fixPoint();
                if (n == 1) break; // x = 0 already
                cp.post(CPFactory.circuit(xs));
                break;
            }
            case "Cumulative": {
                int cap = p[0];
                List<Integer> keep = new ArrayList<>();
                for (int k = 0; k < n; k++) {
                    int d = p[1 + k], r = p[1 + n + k];
                    if (d == 0 || r == 0) continue; // consumes nothing
                    if (r > cap) throw new InconsistencyException();
                    keep.add(k);
                }
                if (keep.isEmpty()) break;
                CPIntVar[] xs = distinctVars(pick(vs, keep));
                int off = offset(xs);
                CPCumulFunction[] pulses = new CPCumulFunction[xs.length];
                for (int j = 0; j < xs.length; j++) {
                    int k = keep.get(j);
                    pulses[j] = CPFactory.pulse(interval(xs[j], p[1 + k], off), p[1 + n + k]);
                }
                cp.post(CPFactory.alwaysIn(CPFactory.sum(pulses), 0, cap));
                break;
            }
            case "Disjunctive": {
                List<Integer> keep = new ArrayList<>();
                for (int k = 0; k < n; k++) if (p[k] > 0) keep.add(k); // zero-length tasks occupy no time
                if (keep.size() < 2) break;
                CPIntVar[] xs = distinctVars(pick(vs, keep));
                int off = offset(xs);
                CPIntervalVar[] ivs = new CPIntervalVar[xs.length];
                for (int j = 0; j < xs.length; j++) ivs[j] = interval(xs[j], p[keep.get(j)], off);
                cp.post(CPFactory.noOverlap(ivs));
                break;
            }
            case "SlidingSequence": {
                int q = p[0];
                int lo = Math.max(p[1], 0), hi = Math.min(p[2], q);
                if (lo > hi) throw new InconsistencyException();
                Set<Integer> vals = new HashSet<>();
                for (int k = 3; k < p.length; k++) vals.add(p[k]);
                // b_k = [x_k in vals] as a sum of isEq indicators (MaxiCP's Among
                // misses failures when several of its variables change in one
                // fix-point), then lo <= sum(window of b) <= hi.
                CPIntVar[] xs = vars(vs);
                CPIntVar[] b = new CPIntVar[n];
                for (int k = 0; k < n; k++) {
                    List<CPIntVar> ind = new ArrayList<>();
                    for (int v : vals) if (xs[k].contains(v)) ind.add(CPFactory.isEq(xs[k], v));
                    b[k] = ind.isEmpty() ? CPFactory.makeIntVar(cp, 0, 0)
                         : ind.size() == 1 ? ind.get(0)
                         : CPFactory.sum(ind.toArray(new CPIntVar[0]));
                }
                for (int w = 0; w + q <= n; w++) {
                    CPIntVar[] win = new CPIntVar[q];
                    System.arraycopy(b, w, win, 0, q);
                    cp.post(CPFactory.sum(win, CPFactory.makeIntVar(cp, lo, hi)));
                }
                break;
            }
            case "LessOrEqual":
            case "Equal":
            case "NotEqual": {
                CPIntVar y = CPFactory.plus(x[vs[1]], p.length == 0 ? 0 : p[0]);
                CPIntVar a = x[vs[0]];
                cp.post(kind.equals("LessOrEqual") ? CPFactory.le(a, y)
                        : kind.equals("Equal") ? CPFactory.eq(a, y) : CPFactory.neq(a, y));
                break;
            }
            case "Absolute":
                cp.post(CPFactory.eq(CPFactory.abs(x[vs[0]]), x[vs[1]]));
                break;
            case "Mul": {
                CPIntVar[] xs = distinctVars(vs);
                cp.post(CPFactory.eq(CPFactory.mul(xs[0], xs[1]), xs[2]));
                break;
            }
            case "Maximum":
            case "Minimum": {
                CPIntVar[] xs = distinctVars(vs);
                CPIntVar[] in = new CPIntVar[n - 1];
                for (int k = 0; k < n - 1; k++)
                    in[k] = kind.equals("Maximum") ? xs[k] : CPFactory.minus(xs[k]);
                CPIntVar y = kind.equals("Maximum") ? xs[n - 1] : CPFactory.minus(xs[n - 1]);
                cp.post(new Maximum(in, y));
                break;
            }
            case "IsEqual":
                cp.post(CPFactory.eq(CPFactory.isEq(x[vs[1]], p[0]), x[vs[0]]));
                break;
            case "IsLessOrEqual":
                cp.post(CPFactory.eq(CPFactory.isLe(x[vs[1]], p[0]), x[vs[0]]));
                break;
            case "IsEqualVar":
                cp.post(CPFactory.eq(CPFactory.isEq(x[vs[1]], x[vs[2]]), x[vs[0]]));
                break;
            case "IsLessOrEqualVar":
                cp.post(CPFactory.eq(CPFactory.isLe(x[vs[1]], x[vs[2]]), x[vs[0]]));
                break;
            case "Or":
                cp.post(CPFactory.or(bools(vs, 0)));
                break;
            case "IsOr":
                cp.post(CPFactory.eq(CPFactory.isOr(bools(vs, 1)), x[vs[0]]));
                break;
            case "NegativeTable": {
                int m = p.length / n;
                if (m == 0) break; // nothing forbidden
                int[][] tab = distinctRows(p, n); // see distinctRows
                cp.post(CPFactory.negTable(distinctVars(vs), tab));
                break;
            }
            case "Element2D": {
                int rows = p[0], cols = p[1];
                int[][] mat = new int[rows][cols];
                for (int r = 0; r < rows; r++) System.arraycopy(p, 2 + r * cols, mat[r], 0, cols);
                CPIntVar[] xs = distinctVars(vs);
                cp.post(CPFactory.eq(CPFactory.element(mat, xs[0], xs[1]), xs[2]));
                break;
            }
            case "LexLeq":
            case "Inverse": {
                CPIntVar[] xs = distinctVars(vs);
                int h = n / 2;
                CPIntVar[] a = java.util.Arrays.copyOfRange(xs, 0, h);
                CPIntVar[] b = java.util.Arrays.copyOfRange(xs, h, n);
                if (kind.equals("Inverse")) {
                    // InversePerm never restricts y, and its value buffer has n
                    // slots: wider domains overflow it (ArrayIndexOutOfBounds).
                    for (CPIntVar v : xs) { v.removeBelow(0); v.removeAbove(h - 1); }
                    cp.fixPoint();
                }
                cp.post(kind.equals("LexLeq") ? new LexLe(a, b, false) : new InversePerm(a, b));
                break;
            }
            case "Regular": {
                int states = p[0], init = p[1], k = p[2];
                int nt = (p.length - 3 - k) / 3;
                if (k == 0 || nt == 0) throw new InconsistencyException();
                int[][] acc = new int[k][1];
                for (int j = 0; j < k; j++) acc[j][0] = p[3 + j];
                int[][] tr = new int[nt][3];
                for (int t = 0; t < nt; t++) System.arraycopy(p, 3 + k + 3 * t, tr[t], 0, 3);
                CPIntVar q = CPFactory.makeIntVar(cp, init, init);
                for (int i = 0; i < n; i++) {
                    CPIntVar q2 = CPFactory.makeIntVar(cp, 0, states - 1);
                    cp.post(CPFactory.table(new CPIntVar[]{q, x[vs[i]], q2}, tr));
                    q = q2;
                }
                cp.post(CPFactory.table(new CPIntVar[]{q}, acc));
                break;
            }
            case "BinPacking": {
                int items = p.length, m = n - items;
                CPIntVar[] xs = distinctVars(vs);
                for (int i = 0; i < items; i++) { xs[i].removeBelow(0); xs[i].removeAbove(m - 1); }
                cp.fixPoint();
                CPIntVar[] it = java.util.Arrays.copyOfRange(xs, 0, items);
                CPIntVar[] loads = java.util.Arrays.copyOfRange(xs, items, n);
                cp.post(new BinPacking(it, p, loads));
                break;
            }
            default:
                throw new IllegalArgumentException("unsupported constraint " + kind);
        }
    }

    /** The variables vs[from..] restricted to {0, 1}, as Booleans (isEq(b, 1)). */
    private CPBoolVar[] bools(int[] vs, int from) {
        CPBoolVar[] r = new CPBoolVar[vs.length - from];
        for (int k = from; k < vs.length; k++) {
            CPIntVar b = x[vs[k]];
            b.removeBelow(0);
            b.removeAbove(1);
            r[k - from] = CPFactory.isEq(b, 1);
        }
        cp.fixPoint();
        return r;
    }

    private static int[] pick(int[] vs, List<Integer> keep) {
        int[] r = new int[keep.size()];
        for (int j = 0; j < r.length; j++) r[j] = vs[keep.get(j)];
        return r;
    }

    /** Shift so that the smallest start lower bound becomes 0 (MaxiCP intervals start at 0). */
    private static int offset(CPIntVar[] xs) {
        int m = Integer.MAX_VALUE;
        for (CPIntVar v : xs) m = Math.min(m, v.min());
        return -m;
    }

    private CPIntervalVar interval(CPIntVar start, int length, int off) {
        CPIntervalVar iv = CPFactory.makeIntervalVar(cp, false, length);
        cp.post(new IntervalVarStart(iv, off == 0 ? start : CPFactory.plus(start, off)));
        return iv;
    }

    private String line(String status, SearchStatistics s, boolean completed) {
        int nodes = s == null ? 0 : s.numberOfNodes();
        int fails = s == null ? 0 : s.numberOfFailures();
        int sols = s == null ? 0 : s.numberOfSolutions();
        return "R " + status + " " + nodes + " " + fails + " " + sols + " " + (completed ? 1 : 0) + "\n";
    }

    /**
     * Post {@code model} and run the search. {@code timeMs}/{@code nodeLimit} < 0
     * mean no limit (the time limit counts from entry, so it covers posting);
     * {@code maxSolutions} <= 0 means all (enumeration), otherwise stop once that
     * many solutions were recorded. With an objective, only the best (last)
     * solution is returned.
     */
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
        DFSearch dfs;
        switch (heuristic) {
            case "FirstFail": dfs = CPFactory.makeDfs(cp, Searches.firstFailBinary(x)); break;
            default: dfs = CPFactory.makeDfs(cp, Searches.staticOrderBinary(x)); break;
        }
        dfs.onSolution(() -> {
            int[] v = new int[x.length];
            for (int k = 0; k < x.length; k++) v[k] = x[k].min();
            if (objVar >= 0) sols.clear();
            sols.add(v);
        });
        java.util.function.Predicate<SearchStatistics> limit = s -> {
            if (timeUp()) { fired[0] = true; return true; }
            if (cancelled) return true;
            if (nodeLimit >= 0 && s.numberOfNodes() >= nodeLimit) return true;
            return objVar < 0 && maxSolutions > 0 && sols.size() >= maxSolutions;
        };
        SearchStatistics st;
        try {
            if (objVar >= 0) {
                Objective obj = minimize ? cp.minimize(x[objVar]) : cp.maximize(x[objVar]);
                st = dfs.optimize(obj, limit);
            } else {
                st = dfs.solve(limit);
            }
        } catch (InconsistencyException e) {
            return line("UNSAT", null, true);
        }
        String status;
        if (!sols.isEmpty()) status = "SAT";
        else if (st.isCompleted()) status = "UNSAT";
        else if (fired[0]) status = "TIMEOUT";
        else status = "UNKNOWN";
        StringBuilder sb = new StringBuilder(line(status, st, st.isCompleted()));
        for (int[] v : sols) {
            sb.append('S');
            for (int a : v) sb.append(' ').append(a);
            sb.append('\n');
        }
        return sb.toString();
    }
}

import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.core.CPIntVar;
import org.maxicp.cp.engine.core.CPSolver;
import org.maxicp.search.DFSearch;
import org.maxicp.search.Searches;
import org.maxicp.util.exception.InconsistencyException;
import java.util.*;

/** Random Among models (some x tied to shared y by equality, N fixed or not):
 *  every solution found must satisfy count == N, and the number of solutions
 *  must equal brute force. Prints the first failing models in source form. */
public class AmongFuzz {
    public static void main(String[] a) {
        Random r = new Random(Long.parseLong(a.length > 0 ? a[0] : "1"));
        int invalid = 0, missing = 0, shown = 0;
        for (int it = 0; it < 4000; it++) {
            int n = 2 + r.nextInt(3), ny = 1 + r.nextInt(2);
            int[][] dom = new int[n][];
            int[] tie = new int[n];
            for (int i = 0; i < n; i++) {
                dom[i] = r.nextInt(5) == 0 ? new int[]{2} : new int[]{0, 1};
                tie[i] = r.nextInt(3) == 0 ? -1 : r.nextInt(ny);
            }
            int nlo = r.nextInt(n + 1), nhi = r.nextBoolean() ? nlo : Math.min(n, nlo + r.nextInt(2));
            Set<Integer> vals = Set.of(1);
            // Brute force over y and free x.
            int bf = 0;
            for (int code = 0; code < (1 << (n + ny)); code++) {
                int[] y = new int[ny];
                for (int j = 0; j < ny; j++) y[j] = (code >> j) & 1;
                boolean ok = true; int c = 0;
                for (int i = 0; i < n; i++) {
                    int v = tie[i] >= 0 ? y[tie[i]] : (code >> (ny + i)) & 1;
                    if (dom[i].length == 1) { if (tie[i] >= 0) { ok = false; break; } v = 2; if (((code >> (ny + i)) & 1) == 1) { ok = false; break; } }
                    else if (tie[i] >= 0 && ((code >> (ny + i)) & 1) == 1) { ok = false; break; }
                    c += vals.contains(v) ? 1 : 0;
                }
                if (ok && c >= nlo && c <= nhi) bf++;
            }
            // Solver: one solution per (y, free x, N) assignment; N is
            // determined by the count, so solutions = brute force count.
            CPSolver cp = CPFactory.makeSolver();
            CPIntVar[] y = new CPIntVar[ny];
            for (int j = 0; j < ny; j++) y[j] = CPFactory.makeIntVar(cp, 0, 1);
            CPIntVar[] x = new CPIntVar[n];
            for (int i = 0; i < n; i++) x[i] = dom[i].length == 1 ? CPFactory.makeIntVar(cp, 2, 2) : CPFactory.makeIntVar(cp, 0, 1);
            CPIntVar nv = CPFactory.makeIntVar(cp, nlo, nhi);
            int[] found = {0}, bad = {0};
            try {
                cp.post(CPFactory.among(x, vals, nv));
                for (int i = 0; i < n; i++) if (tie[i] >= 0) {
                    if (dom[i].length == 1) throw new InconsistencyException();
                    cp.post(CPFactory.eq(x[i], y[tie[i]]));
                }
                CPIntVar[] br = new CPIntVar[ny + n + 1];
                System.arraycopy(y, 0, br, 0, ny); System.arraycopy(x, 0, br, ny, n); br[ny + n] = nv;
                DFSearch dfs = CPFactory.makeDfs(cp, Searches.staticOrderBinary(br));
                dfs.onSolution(() -> {
                    found[0]++;
                    int c = 0; for (CPIntVar v : x) c += vals.contains(v.min()) ? 1 : 0;
                    if (c != nv.min()) bad[0]++;
                });
                dfs.solve();
            } catch (InconsistencyException e) { /* root failure */ }
            int good = found[0] - bad[0];
            if (bad[0] > 0) invalid++;
            if (good != bf) missing++;
            if ((bad[0] > 0 || good != bf) && shown++ < 4) {
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < n; i++) sb.append(String.format(" x%d in %s%s", i, Arrays.toString(dom[i]), tie[i] >= 0 ? " = y" + tie[i] : ""));
                System.out.printf("model: vals {1}, N in [%d,%d],%s; ys=%d -> %d solutions, %d invalid, brute force %d%n", nlo, nhi, sb, ny, found[0], bad[0], bf);
            }
        }
        System.out.printf("models with invalid solutions: %d, with wrong valid count: %d (of 4000)%n", invalid, missing);
    }
}

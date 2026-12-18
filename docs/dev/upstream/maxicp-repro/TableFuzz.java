import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.core.*;
import org.maxicp.search.DFSearch;
import org.maxicp.search.Searches;
import org.maxicp.util.exception.InconsistencyException;
import java.util.*;

/** TableCT with a repeated variable (scope [x, y, x] etc.) against brute force. */
public class TableFuzz {
    public static void main(String[] a) {
        Random r = new Random(1);
        int bad = 0, shown = 0;
        for (int it = 0; it < 3000; it++) {
            int nv = 1 + r.nextInt(2), arity = 2 + r.nextInt(2), dmax = 1 + r.nextInt(2);
            int[] scope = new int[arity];
            for (int i = 0; i < arity; i++) scope[i] = r.nextInt(nv);
            int m = 1 + r.nextInt(5);
            int[][] tab = new int[m][arity];
            for (int[] t : tab) for (int i = 0; i < arity; i++) t[i] = r.nextInt(dmax + 1);
            // brute force over the distinct variables
            Set<String> want = new TreeSet<>();
            int combos = (int) Math.pow(dmax + 1, nv);
            for (int c = 0; c < combos; c++) {
                int[] val = new int[nv]; int cc = c;
                for (int v = 0; v < nv; v++) { val[v] = cc % (dmax + 1); cc /= dmax + 1; }
                for (int[] t : tab) {
                    boolean ok = true;
                    for (int i = 0; i < arity; i++) ok &= t[i] == val[scope[i]];
                    if (ok) { want.add(Arrays.toString(val)); break; }
                }
            }
            CPSolver cp = CPFactory.makeSolver();
            CPIntVar[] v = new CPIntVar[nv];
            for (int i = 0; i < nv; i++) v[i] = CPFactory.makeIntVar(cp, 0, dmax);
            CPIntVar[] sc = new CPIntVar[arity];
            for (int i = 0; i < arity; i++) sc[i] = v[scope[i]];
            Set<String> got = new TreeSet<>();
            try {
                cp.post(CPFactory.table(sc, tab));
                DFSearch dfs = CPFactory.makeDfs(cp, Searches.staticOrderBinary(v));
                dfs.onSolution(() -> { int[] val = new int[nv]; for (int i = 0; i < nv; i++) val[i] = v[i].min(); got.add(Arrays.toString(val)); });
                dfs.solve();
            } catch (InconsistencyException e) { }
            if (!got.equals(want)) {
                bad++;
                if (shown++ < 3) System.out.printf("scope %s (var indices), table %s, domains 0..%d: MaxiCP %s, expected %s%n",
                    Arrays.toString(scope), Arrays.deepToString(tab), dmax, got, want);
            }
        }
        System.out.println("mismatches: " + bad + " of 3000");
    }
}

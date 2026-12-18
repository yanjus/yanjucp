import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.core.CPIntVar;
import org.maxicp.cp.engine.core.CPSolver;
import org.maxicp.search.DFSearch;
import org.maxicp.search.Searches;
import java.util.*;


/** MaxiCP Among: enumerate all solutions and count those violating #{i : x[i] in vals} == N. */
public class AmongBugs {
    interface Model { CPIntVar[] build(CPSolver cp, List<CPIntVar> x, CPIntVar[] n); }

    static void run(String name, Set<Integer> vals, Model m) {
        CPSolver cp = CPFactory.makeSolver();
        List<CPIntVar> x = new ArrayList<>();
        CPIntVar[] n = new CPIntVar[1];
        CPIntVar[] branch;
        try { branch = m.build(cp, x, n); }
        catch (org.maxicp.util.exception.InconsistencyException e) {
            System.out.printf("%s: failure at post, 0 solutions%n", name); return;
        }
        DFSearch dfs = CPFactory.makeDfs(cp, Searches.staticOrderBinary(branch));
        int[] bad = {0}, total = {0};
        List<String> ex = new ArrayList<>();
        dfs.onSolution(() -> {
            total[0]++;
            int c = 0;
            StringBuilder sb = new StringBuilder("x=[");
            for (CPIntVar v : x) { c += vals.contains(v.min()) ? 1 : 0; sb.append(v.min()).append(' '); }
            if (c != n[0].min()) { bad[0]++; if (ex.size() < 2) ex.add(sb.toString().trim() + "] N=" + n[0].min() + " count=" + c); }
        });
        dfs.solve();
        System.out.printf("%s: %d solutions, %d violate Among %s%n", name, total[0], bad[0], ex);
    }

    public static void main(String[] a) {
        Set<Integer> one = Set.of(1);
        // 1. Two variables fixed in one fix-point (x0 = x2 = y): the
        //    listener of the first sees stale sparse sets, forces the rest
        //    and deactivates the constraint. Expected: 1 solution (y=1, x1=0).
        run("1 N=2, x0 = x2 = y, x1 free", one, (cp, x, n) -> {
            CPIntVar y = CPFactory.makeIntVar(cp, 0, 1);
            for (int i = 0; i < 3; i++) x.add(CPFactory.makeIntVar(cp, 0, 1));
            n[0] = CPFactory.makeIntVar(cp, 2, 2);
            cp.post(CPFactory.among(x.toArray(new CPIntVar[0]), one, n[0]));
            cp.post(CPFactory.eq(x.get(0), y));
            cp.post(CPFactory.eq(x.get(2), y));
            return new CPIntVar[]{y, x.get(1)};
        });
        // 2. (Fixed in 1.0.0; wrong on the 2026-07 sources.) A variable with
        //    no value in vals at post: post() installed the listeners for
        //    i < nonEmptyInterIdx.size() instead of all i, and skipped the
        //    bounds of a fixed N. Expected: 0 solutions.
        run("2 N=4, x0, x2 in {0,1}, x1, x3 in {2}", one, (cp, x, n) -> {
            x.add(CPFactory.makeIntVar(cp, 0, 1));
            x.add(CPFactory.makeIntVar(cp, 2, 2));
            x.add(CPFactory.makeIntVar(cp, 0, 1));
            x.add(CPFactory.makeIntVar(cp, 2, 2));
            n[0] = CPFactory.makeIntVar(cp, 4, 4);
            cp.post(CPFactory.among(x.toArray(new CPIntVar[0]), one, n[0]));
            return new CPIntVar[]{x.get(0), x.get(2)};
        });
        // 3. (Fixed in 1.0.0.) As 2 with N free: x2 was unwatched.
        //    Expected: 4 solutions, each with N = number of ones.
        run("3 x0 in {5}, x1, x2 in {0,1}, N in 0..2", one, (cp, x, n) -> {
            x.add(CPFactory.makeIntVar(cp, 5, 5));
            for (int i = 0; i < 2; i++) x.add(CPFactory.makeIntVar(cp, 0, 1));
            n[0] = CPFactory.makeIntVar(cp, 0, 2);
            cp.post(CPFactory.among(x.toArray(new CPIntVar[0]), one, n[0]));
            return new CPIntVar[]{x.get(1), x.get(2), n[0]};
        });
    }
}

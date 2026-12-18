import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.constraints.scheduling.IntervalVarStart;
import org.maxicp.cp.engine.core.*;
import org.maxicp.search.DFSearch;
import org.maxicp.search.SearchStatistics;
import org.maxicp.search.Searches;
import org.maxicp.util.exception.InconsistencyException;
import java.util.*;
import java.util.function.Consumer;

/** Small MaxiCP models whose expected answer is known; prints what MaxiCP does. */
public class TableAndHorizon {
    static void report(String name, String expected, Runnable r) {
        System.out.println(name + "\n   expected: " + expected);
        String got;
        try { r.run(); got = "search ran"; }
        catch (InconsistencyException e) { got = "Inconsistency (unsat)"; }
        catch (Throwable t) { got = t.getClass().getSimpleName() + ": " + t.getMessage(); }
        System.out.println("   outcome: " + got);
    }

    static int solutions(CPSolver cp, CPIntVar[] vars, List<String> out) {
        DFSearch dfs = CPFactory.makeDfs(cp, Searches.staticOrderBinary(vars));
        dfs.onSolution(() -> {
            StringBuilder sb = new StringBuilder();
            for (CPIntVar v : vars) sb.append(v.min()).append(' ');
            out.add(sb.toString().trim());
        });
        return dfs.solve().numberOfSolutions();
    }

    public static void main(String[] a) {
        // T. Table with a repeated variable: table([x, x], {(2,0), (0,1)})
        //    has no solution (no tuple has equal components).
        report("T table([x, x], {(2,0),(0,1)}), x in {0,1,2}", "no solution", () -> {
            CPSolver cp = CPFactory.makeSolver();
            CPIntVar x = CPFactory.makeIntVar(cp, 0, 2);
            cp.post(CPFactory.table(new CPIntVar[]{x, x}, new int[][]{{2, 0}, {0, 1}}));
            List<String> s = new ArrayList<>();
            System.out.println("   solutions of x: " + solutions(cp, new CPIntVar[]{x}, s) + " " + s);
        });
        // H. Interval start beyond Constants.HORIZON (1e8): a start variable
        //    in [2e8, 2e8 + 10] linked to an interval of length 5.
        report("H interval start in [2e8, 2e8+10], length 5", "a solution (or an explicit error)", () -> {
            CPSolver cp = CPFactory.makeSolver();
            CPIntVar s0 = CPFactory.makeIntVar(cp, 200_000_000, 200_000_010);
            CPIntervalVar iv = CPFactory.makeIntervalVar(cp, false, 5);
            cp.post(new IntervalVarStart(iv, s0));
            List<String> s = new ArrayList<>();
            System.out.println("   solutions: " + solutions(cp, new CPIntVar[]{s0}, s));
        });
    }
}

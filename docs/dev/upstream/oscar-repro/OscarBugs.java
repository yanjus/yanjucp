import oscar.algo.search.DFSearch;
import oscar.algo.search.SearchStatistics;
import oscar.cp.constraints.Eq;
import oscar.cp.constraints.LeEq;
import oscar.cp.constraints.Maximum;
import oscar.cp.constraints.Minimum;
import oscar.cp.constraints.MulVar;
import oscar.cp.core.CPSolver;
import oscar.cp.core.Constraint;
import oscar.cp.core.variables.CPIntVar;
import oscar.cp.package$;
import scala.runtime.BoxedUnit;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

/** Small OscaR 4.0.0 models whose solutions are known; prints what OscaR finds. */
public class OscarBugs {
    static final package$ CP = package$.MODULE$;

    /** All solutions over `vars` of the model built by `post`, or the exception. */
    static String solve(int[][] doms, Function<CPIntVar[], Constraint[]> post) {
        CPSolver cp = CPSolver.apply();
        CPIntVar[] x = new CPIntVar[doms.length];
        for (int i = 0; i < doms.length; i++) x[i] = CPIntVar.apply(doms[i][0], doms[i][1], cp);
        List<String> sols = new ArrayList<>();
        try {
            for (Constraint c : post.apply(x)) cp.post(c);
            if (cp.isFailed()) return "[] (failed at post)";
            scala.collection.immutable.Seq<CPIntVar> seq = scala.collection.immutable.ArraySeq.unsafeWrapArray(x);
            cp.search(CP.binaryStatic(seq));
            cp.onSolution(() -> {
                StringBuilder sb = new StringBuilder("[");
                for (int i = 0; i < x.length; i++) sb.append(i == 0 ? "" : ",").append(x[i].min());
                sols.add(sb.append("]").toString());
                return BoxedUnit.UNIT;
            });
            cp.startSubjectTo((DFSearch d) -> false, Integer.MAX_VALUE, null, () -> BoxedUnit.UNIT);
        } catch (Throwable t) {
            return t.getClass().getSimpleName() + ": " + t.getMessage();
        }
        return sols.toString();
    }

    static void report(String name, String expected, String got) {
        System.out.println(name + "\n   expected: " + expected + "\n   outcome:  " + got);
    }

    public static void main(String[] a) {
        // 1. Maximum(x, y) once y is bound with no x_i watched.
        report("M1 Maximum([x0], y), x0 in [-1,2], y in [2,7]", "[[2,2]]",
                solve(new int[][]{{-1, 2}, {2, 7}}, x -> new Constraint[]{new Maximum(new CPIntVar[]{x[0]}, x[1])}));
        report("M2 Maximum([x0, x1], y), x in [0,2], y in [2,3]", "x0 = 2 or x1 = 2, y = 2 (5 solutions)",
                solve(new int[][]{{0, 2}, {0, 2}, {2, 3}},
                        x -> new Constraint[]{new Maximum(new CPIntVar[]{x[0], x[1]}, x[2])}));
        report("M3 Minimum([x0], y), x0 in [1,4], y in [-2,1]", "[[1,1]]",
                solve(new int[][]{{1, 4}, {-2, 1}}, x -> new Constraint[]{new Minimum(new CPIntVar[]{x[0]}, x[1])}));
        // 2. Eq / LeEq between two views of one variable.
        report("E1 Eq(x, x - 1), x in [4,6]", "[] (no solution)",
                solve(new int[][]{{4, 6}}, x -> new Constraint[]{new Eq(x[0], CP.plus(x[0], -1))}));
        report("E2 LeEq(x, x - 1), x in [4,6]", "[] (no solution)",
                solve(new int[][]{{4, 6}}, x -> new Constraint[]{new LeEq(x[0], CP.plus(x[0], -1))}));
        // 3. MulVar fixing z itself, then asserting z is not bound.
        report("X1 MulVar(x, y, z), x, y in [-1,1], z in [1,2]",
                "[[-1,-1,1], [1,1,1]]",
                solve(new int[][]{{-1, 1}, {-1, 1}, {1, 2}}, x -> new Constraint[]{new MulVar(x[0], x[1], x[2])}));
    }
}

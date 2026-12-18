import org.maxicp.cp.CPFactory;
import org.maxicp.cp.engine.constraints.InversePerm;
import org.maxicp.cp.engine.core.*;

/** InversePerm with domains wider than [0, n): it should prune them, not crash. */
public class InverseBugs {
    static void run(String name, int[][] fDom, int[][] gDom) {
        CPSolver cp = CPFactory.makeSolver();
        int n = fDom.length;
        CPIntVar[] f = new CPIntVar[n], g = new CPIntVar[n];
        for (int i = 0; i < n; i++) {
            f[i] = CPFactory.makeIntVar(cp, fDom[i][0], fDom[i][1]);
            g[i] = CPFactory.makeIntVar(cp, gDom[i][0], gDom[i][1]);
        }
        String got;
        try {
            cp.post(new InversePerm(f, g));
            got = "posted";
        } catch (Throwable t) {
            got = t.getClass().getSimpleName() + ": " + t.getMessage();
        }
        System.out.println(name + "\n   expected: posted (out-of-range values removed)\n   outcome: " + got);
    }

    public static void main(String[] a) {
        // f, g of size 2: g may take 2, outside [0, 2); fillArray overflows `values` (length n).
        run("I1 f in [0,1]^2, g in [0,2]^2", new int[][]{{0, 1}, {0, 1}}, new int[][]{{0, 2}, {0, 2}});
        // f wider than [0, n): post's removeBelow/removeAbove make a delta of more than n values.
        run("I2 f in [-2,3]^2, g in [0,1]^2", new int[][]{{-2, 3}, {-2, 3}}, new int[][]{{0, 1}, {0, 1}});
    }
}

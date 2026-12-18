# Pattern variables beyond mining: possible investigations

Status: a log of ideas, none started. Date: 2026-12-08. Add to it; mark
an entry as started or dropped, with the reason, rather than deleting it.

## What transfers

A pattern variable (`docs/dev/design/patternvar.md`) is three things:

1. **A value built by refinement.** An itemset grows by adding items; a
   sequence grows by appending a symbol to a prefix. A domain is the set
   of completions of the current partial value.
2. **An occurrence kernel** owned by the variable: the cover of an itemset,
   or the projected database of a prefix. It is updated incrementally at
   each refinement and restored on backtrack.
3. **Constraints that read the kernel instead of recomputing it**: minimum
   support, closedness, automata, length, symbol counts.

Nothing in the extension point (`StructVar`, `Refine` / `Refute`
decisions, `changes()`) is about mining. Mining is just the case where the
"database" is data. Any problem fits where:

* a solution is a word or a set built step by step;
* each step filters a set of *witnesses* (transactions, states, scenarios,
  examples);
* constraints are statements about the surviving witnesses.

The entries below are such problems. For each: the mapping, what already
exists here, a first experiment, and the risk.

## A. Sequences grown by prefix

### A1. Longest common subsequence and its constrained variants (bioinformatics)

* **Mapping.** The LCS of `k` strings is the longest sequential pattern
  with support `k`. The `SequencePatternVar` with the PPIC kernel and
  `MinSupport(k)` is exactly a CP model of it, with `SequenceLength` as
  the objective.
* **Variants that are hard for dedicated algorithms but natural here:**
  * constrained LCS (a required or forbidden subsequence, via
    `PrefixAutomaton`);
  * LCS with gap bounds (the timed kernel PPICt);
  * longest common *repetition-free* subsequence (`SymbolCount` ≤ 1);
  * LCS over `≥ q` of the `k` strings.
* **First experiment.** Benchmark against a known exact LCS solver on
  standard instances (random strings, |Σ| = 4 and 20, k = 3–100). Report
  where propagation from support and automata pays.
* **Risk.** Dedicated DP / beam search is very strong when k is small;
  value expected in the constrained variants and large k.

### A2. Synchronizing and homing words for automata (testing, verification)

* **Mapping.** A word is grown by prefix. The witnesses are the states of
  a DFA, and the "projection" of a prefix is the set of states reachable
  from each start state.
  * A synchronizing word: all witnesses collapse to one state.
  * A homing or distinguishing sequence: the outputs separate the
    witnesses.
* **Kernel.** A new one, the image of a state set under a prefix: a sparse
  set per start state, restored on backtrack. The kernel interface
  already supports a custom occurrence structure.
* **First experiment.** Shortest synchronizing words on random automata
  (n = 20–100 states) against the known exact BFS / SAT approaches.
* **Risk.** The search space is large; strength depends on a good lower
  bound (e.g. pairwise merging distances) as a constraint on length.

### A3. Conformant and robust plans

* **Mapping.** A plan is a prefix-grown action sequence. The witnesses
  are possible initial states (conformant planning) or scenarios (robust
  routing / scheduling). A witness stays covered while the plan is still
  executable and on track in it.
  * "The plan works in all scenarios": support = all.
  * "In at least 95 %": support ≥ q, which is a chance constraint, and is
    exactly `MinSupport`.
* **Link with routing.** A route built by appending (not by insertion as
  in the routing `SeqVar`) with one time window kernel per scenario. That
  is a stochastic VRP with a "feasible in q scenarios" constraint.
* **First experiment.** A single-vehicle TSPTW with 50–200 travel-time
  scenarios: maximize the visited customers, with the route feasible in
  at least q % of the scenarios.
* **Risk.** Prefix growth gives weaker bounds than insertion for routing;
  compare with the `SeqVar` model with one time-variable copy per scenario.

### A4. Test-sequence and trace generation

* **Mapping.** Generate input sequences, from an automaton or a protocol
  (`PrefixAutomaton` + `Dfa`), that cover a set of requirements. The
  requirements are the witnesses: a requirement is covered when the
  sequence reaches the target transition. Objectives are coverage or
  length.
* **Pattern sets** (several sequences jointly covering everything) need
  the future `PatternSetVar` (report, appendix A).
* **First experiment.** Shortest transition-tour versus all-transition
  coverage on small protocol models.

### A5. Episodes for runtime monitoring and alarm correlation

* **Mapping.** The episode variable over an event stream finds partially
  ordered alarm patterns that occur within a window. Outside mining, the
  same variable can *check* a given episode against a stream, with the
  structure fixed and the window minimized: monitor synthesis.
* **First experiment.** Synthesize the tightest window for which a
  specification episode holds on all normal runs and fails on the faulty
  ones (a concept-learning flavour, see C1).

## B. Sets grown by refinement

### B1. Bicliques and formal concepts (graph combinatorics)

* **Mapping.** An itemset with its cover is a biclique of the bipartite
  graph between items and transactions. Closed itemsets are the maximal
  bicliques (formal concepts). So:
  * **maximum edge biclique** is an objective `size × support` on the
    closed itemset variable;
  * **maximum balanced biclique** adds `size = support`;
  * **quasi-bicliques** relax support to a fraction.
* **Exists.** `ClosedItemset`, `ItemsetSize`, `PatternSupport`; only the
  objective and a bound on `size × support` are missing.
* **First experiment.** Maximum edge biclique on standard bipartite
  benchmark graphs, against published MIP / branch-and-bound results.
* **Risk.** Needs a good upper bound on `size × support` during search
  for the objective to prune.

### B2. Tiling and Boolean matrix factorization

* **Mapping.** A tile is a closed itemset weighted by area. Rank-k Boolean
  matrix factorization is k rectangles covering the ones. This is the
  "array of pattern variables" step of the report's appendix A, applied
  to matrix decomposition rather than pattern-set mining.
* **First experiment.** Exact rank-2/3 BMF on small matrices with an array
  of k itemset variables and a cover-union constraint.

### B3. Combinatorial testing and feature models

* **Mapping.** An itemset over features (a configuration). The witnesses
  are the t-wise interactions still to cover, or the product-line
  constraints still satisfiable.
* **Exists.** The partition (mandatory / optional / excluded) of
  `ItemsetPatternVar` is a set variable with a kernel attached.
* **First experiment.** Greedy covering arrays where each step solves
  "the configuration covering the most uncovered pairs" exactly, with the
  pairs as witnesses.
* **Risk.** Existing tools are fast; the gain is exactness of each step.

## C. Learning and synthesis

### C1. Concept learning and rule lists (interpretable ML)

* **Mapping.** A rule is an itemset; positive and negative examples are
  the witnesses (`ClassSupport` exists). A rule list or a decision tree
  composes several pattern variables through gates (report, appendix A.4).
* This is close to mining but is a supervised task; it is the natural
  first step toward `PatternSetVar`.

### C2. Regular-expression and query synthesis from examples

* **Mapping.** A regular expression (or a simple query) grown by
  refinement. The witnesses are positive and negative example strings. A
  refinement filters the examples that can still match.
* **Kernel.** For each example, a set of NFA states (as in A2).
* **Risk.** The refinement order on regular expressions is not a simple
  prefix order; start with sequences of character classes and bounded
  stars.

## D. Engine-level investigations (not domain-specific)

1. **Explanations and nogood learning through the kernel.** A failure of
   `MinSupport` is explained by the witnesses lost. Can these give
   learned nogoods (lazy clause generation) on refinement decisions?
2. **LNS on pattern variables.** Relax a suffix of the prefix, or a subset
   of the mandatory items. This needs `relaxed`-style restarts like the
   routing `relaxed_sequence`.
3. **Arrays of pattern variables with `AllDifferent` / symmetry breaking**
   (canonical codes; report, section 15: "AllDiff(PatternVar)").
4. **Bridging.** No other solver has these variables. A textproto encoding
   could let MaxiCP's `patternvar` branch be driven for cross-checks, as
   the integer bridges do.
5. **Tree and graph pattern variables** (spec §12): the same three parts
   with subtree / subgraph isomorphism as the occurrence test. Outside
   mining: molecule design, where a fragment is grown under property
   constraints and the witnesses are target molecules.

## Suggested order

1. **A1 (LCS):** it needs no new code, only a model and benchmarks.
2. **B1 (bicliques):** it needs only an objective bound.
3. **A2 (synchronizing words):** the first new kernel, a state-set image.
   This kernel is also what A4 and C2 need.
4. **A3 (robust routes):** it connects the two sequence variables of the
   workspace.

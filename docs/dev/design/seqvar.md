# SeqVar: insertion-based sequence variables (design note)

Status: core variable and branching (slice 1), `Distance` and
`TransitionTimes` with a TSPTW example (slice 2), `Precedence`,
`SubSequence` and `relaxed_sequence` (slice 3), `Cumulative`, `Duration`
and `VisitOnce` with a DARP example (slice 4), the flip view (slice 5),
a SeqVar model of `VrpModel` in yanju-apps (slice 6).
Date: 2026-12-08. Date: 2026-12-07.

Source: MaxiCP (MIT, UCLouvain), `CPSeqVarImpl` and `Searches.firstFailBinary`,
from Delecluse, Schaus & Van Hentenryck, *Sequence variables: a constraint
programming computational domain for routing and sequencing* (2025).

## 1. Place in the workspace

* `yanju_core::seqvar::SeqVar` sits beside the positional `SequenceVar`, which
  holds one value per position and is unrelated. `SeqVar` is a `StructVar`:
  * it is stored in `VariableStore` and has a tagged id;
  * propagators reach it with `struct_var_mut`;
  * its `changes()` counter drives scheduling;
  * decisions are `Refine` / `Refute` ops.
* `yanju_search::SeqFirstFail` is the branching.
* The constraints (`Precedence`, `TransitionTimes`, `Distance`, `Cumulative`,
  `Duration`, `SubSequence`, `RelaxedSequence`) and the flip view will go in
  `yanju_propagators::seqvar`, in the next slices.

## 2. Domain (as MaxiCP)

* **Partial sequence.** The members form the partial sequence
  `start -> .. -> end`, kept as a closed loop of reversible successor /
  predecessor pointers. A non-member points to itself.
* **Node status.** Every node is required, possible or excluded (a
  `RevTriPartition`). Members are required. `insertable` holds the nodes
  that are neither member nor excluded.
* **Edge graph.** Each node has two reversible sparse sets, its possible
  predecessors and its possible successors, so memory is `O(n²)`. A node
  can be inserted after the member `p` only if the edges `p -> node` and
  `node -> member_after(p)` both exist. Each node keeps a reversible count
  of its insertion points.
* **Operations.** `insert`, `exclude`, `require` and `not_between` follow
  MaxiCP line by line:
  * excluding a node removes all its edges;
  * requiring a node with a single insertion point inserts it;
  * when `not_between` removes the last insertion point, the node is
    excluded, or the operation fails if the node is required;
  * when a required node is left with one insertion point, it is inserted.
* **Inserting `node` between `prev` and `after`:**
  * the edges between `node` and the non-adjacent members are removed;
  * every possible node `x` that could go after `prev` gains an insertion
    point;
  * every other non-member node loses its edges with `node`. This rule
    makes forbidding an insertion stick to later insertions between the
    same two members.

## 3. Differences from MaxiCP

1. **Errors.** MaxiCP's `InconsistencyException` becomes
   `PropagResult::Failure`, and its `IllegalArgumentException` cases change:
   * inserting two members that are out of order returns `Failure`;
   * `not_between` with endpoints that are not members returns `NoChange`
     (and a `debug_assert`).
   * Out-of-range nodes and malformed decision arguments return `Failure`.
   * Constructor misuse panics, as before.
2. **Listeners.** MaxiCP has per-event listeners (`onInsert`, `onExclude`,
   `onRequire`, `onInsertRemoved`, `onFix`, per node and per variable).
   They are not ported. The workspace schedules from the `changes()`
   counter, and propagators work out what changed themselves. Whether the
   constraints need finer events will be decided when they are ported.
3. **Branching.** MaxiCP's `firstFailBinary` is n-ary: one branch per
   insertion point, plus an exclusion branch for an optional node. Our
   decisions are binary:
   * `Refine(OP_INSERT)` inserts the node after its first insertion point;
   * its refutation forbids that insertion with
     `not_between(p, node, member_after(p))`.
   * When the second-to-last insertion point is refuted, the node is
     inserted at the last one if it is required, and is otherwise kept as
     a candidate for exclusion.
   * A node with no insertion point gets `Refute(OP_REQUIRE)`, which
     excludes it.

   Thanks to the edge-removal rule in `insert`, the binary tree yields
   the same sequences, each once. A property test checks this against an
   n-ary enumeration after random root operations.

## 4. Validation

* `yanju-core/tests/seqvar.rs` ports the MaxiCP `CPSeqVarTest` cases:
  constructor, insert, exclude, notBetween, the removal sequences, require,
  the counters, the double operations, the inconsistencies, the ignored
  notBetweens and the decisions.
  * It runs on both state managers.
  * A random-operation proptest checks the insertion counters against
    their definition, status and edge consistency, `NoChange` / `Changed`
    honesty, and restoration after push/pop.
* `yanju-search/tests/seqvar_search.rs`:
  * counts every arrangement of every subset (MaxiCP's
    `testBranchingMaintainsState`; 326 sequences for 7 nodes);
  * checks binary enumeration = n-ary enumeration with no duplicates;
  * checks the same tree on both managers.
* Mutations (each caught):
  * dropping the edge-removal rule;
  * dropping the counter increment;
  * dropping the `prev -> after` edge removal;
  * dropping the exclusion when the last insertion point goes;
  * dropping the insertion at the only remaining place.

## 5. Slice 2: Distance, TransitionTimes, TSPTW

* `VariableStore::struct_and_ints_mut` lends a structured variable and the
  integer variables (`IntVarsMut`) at once, so a propagator can link them.
* `yanju_propagators::seqvar` holds `Distance`, `TransitionTimes` (with
  optional service times), `add_seq_var` and `triangle_violation`. Both
  constraints assume the triangle inequality, as MaxiCP's do. MaxiCP only
  prints a warning when it does not hold; here `triangle_violation`
  reports it and the callers decide.
* Filtering follows MaxiCP:
  * forward / backward time bounds along the members;
  * removal of insertions that arrive too late, or that make the successor
    late;
  * the window of a required, not yet inserted node shrinks to its earliest
    arrival and latest departure over its insertions;
  * the length lower bound and removal of over-long detours.
* Each call recomputes everything. The propagators are not idempotent (a
  forced insertion can enable more filtering), so the fix-point re-runs
  them. MaxiCP's incremental per-node sub-constraint (`NodeTimeWindow`) is
  not ported: it gives the same filtering as the full pass, only earlier.
* `yanju_search::SeqCheapestInsertion` is the search of MaxiCP's
  `TSPTWSeqVar` example: the node with the fewest insertions, at the
  cheapest detour. MaxiCP's lambda takes the successor of the non-member
  node itself, so every detour scores 0 and it always picks the first
  insertion point. Ours uses the intended successor.
* Validation (`yanju-search/tests/seqvar_constraints.rs`), on random instances
  with Manhattan distances and service times, with nodes required,
  excluded or inserted at the root:
  * the exact solution count (sequence × time values) against brute force,
    using a chain DP for the time assignments;
  * no duplicate solutions, and the same tree on both managers;
  * fix-point postconditions written from the rules: chain bounds, no late
    insertion, required windows, no over-long detour;
  * a non-triviality sweep: 130 of 150 instances have solutions, 175,461
    solutions in total;
  * six mutations, each caught. Three only weaken pruning and are caught
    by the postconditions.
* TSPTW (`yanju-apps/examples/tsptw_seqvar.rs`) on MaxiCP's Dumas instances,
  using MaxiCP's model (depot copy, shortest-path closure, depot at
  time 0). Every tour is checked independently.

  | Instance | Optimum (Rust = MaxiCP) | Rust ci: nodes / fails / ms | MaxiCP, original heuristic: fails / ms | MaxiCP, fixed detour: fails / ms |
  |---|---|---|---|---|
  | n20w20.001 | 376 | 27 / 26 / 0.2 | 1 / 0.4 | 3 / 0.4 |
  | n40w20.001 | 500 | 109 / 108 / 0.4 | 52 / 4.1 | 49 / 6.9 |
  | n60w20.001 | 551 | 58 021 / 58 020 / 257 | 31 589 / 524 | 15 970 / 294 |

  The root fix-points of the two solvers differ, but neither contains the
  other: forced insertions depend on the propagation order. The tree size
  depends mostly on tie-breaking. Reversing our ties takes n60 to 7,296
  fails in 42 ms. So the gap is search order, not weaker filtering.

## 6. Slice 3: Precedence, SubSequence, RelaxedSequence

* `Precedence::new(id, seq, order, together)`: the nodes of `order` in
  the sequence appear in that order. With `together`, they are all in or
  all out.
  * MaxiCP posts `together` as reified `Equal` constraints on the
    presence booleans. There are no such booleans here, so the propagator
    applies it directly: once one node is required (excluded), all are.
  * Filtering as MaxiCP: the members of `order` must be in order;
    insertable nodes go between the members of `order` around them; a
    required (or `together`) insertable node bounds the later and earlier
    nodes of `order`.
  * A bounding node with no insertion point is excluded if possible and
    fails otherwise. Inserting another node can cause this (only
    `not_between` excludes such a node by itself). MaxiCP's search loop
    assumes it cannot happen.
* `SubSequence::new(id, main, sub)`: `sub`'s nodes are in `main`, in
  `sub`'s order. Both variables have the same `n`.
  * MaxiCP's reified implications (required in `sub` ⇒ required in `main`;
    excluded from `main` ⇒ excluded from `sub`) are part of the
    propagator.
  * The rest is as MaxiCP: the common members are checked in order, then
    each sequence's members keep the other's insertable nodes in place.
    This helper (`keep_between`) is shared with `Precedence`.
* `relaxed_sequence(v, ordered, relaxed, sm)` is a function, not a
  propagator: MaxiCP's `RelaxedSequence` only inserts at post time. Each
  kept node of `ordered` is inserted right after the previous kept one. A
  kept node that is already a member must come after the previous one,
  otherwise the call fails (MaxiCP skips it unchecked). The intended use
  is an LNS restart on a fresh sequence.
* Validation (`yanju-search/tests/seqvar_order.rs`):
  * brute force on random instances (nodes required, excluded or inserted
    at the root; one or two precedences, with or without `together`;
    pairs of sequences for `SubSequence`): exact solution sets, no
    duplicates, both state managers;
  * root fix-point postconditions written from the rules;
  * a non-triviality sweep: 210 to 238 of 300 cases per constraint have
    solutions;
  * mutations: 16 of 17 caught. The forward bound needed a targeted case,
    since at the root a required node can always go right after the
    start. The survivor is the exclusion of a bounding node with no
    insertion point: a defensive branch that no test reaches.

## 7. Slice 4: Cumulative, Duration, pickup and delivery

* `add_cumulative(solver, seq, starts, ends, load, capacity)` posts, as
  MaxiCP, a `Precedence(together)` per activity and a `Cumulative`.
  * Activity `i` holds `load[i]` from the pickup's visit until, but not
    including, the delivery's visit.
  * Filtering is MaxiCP's: the load profile over the members; the missing
    half of a partially inserted activity cannot pass an overloaded
    member; and an insertion of an activity with neither half inserted is
    kept only if a matching insertion of the other half closes it.
  * MaxiCP keeps a reversible sparse set of the activities still to
    consider; this skips fully excluded activities at each call instead.
* `Duration::new(id, seq, start, duration)` works on integer start
  variables and fixed durations; MaxiCP uses interval variables, which
  the workspace does not have.
  * MaxiCP's intervals are optional, tied to the node's status. Here,
    windows are tightened only for required nodes, as in
    `TransitionTimes`. A node that is not required is excluded when a
    bound shows it cannot fit.
  * Filtering is MaxiCP's:
    * chain bounds along the members;
    * the insertion check, and the windows of required insertable nodes;
    * edge finding with a Theta-tree: a node starts after the earliest
      completion of the members before it plus the required nodes that
      must be inserted before it.
  * The backward pass reruns the forward one on mirrored times, where
    MaxiCP uses the flip view.
* `VisitOnce::new(id, routes, nodes)`: each node is on exactly one route.
  This is MaxiCP's sum of presence booleans equal to 1, as a propagator.
* `Solver::minimize_with` minimizes like `minimize`, calling back with the
  store at each improving solution. An `Assignment` does not hold
  structured variables, so this is how a caller reads the routes.
* Validation:
  * **`Duration`** (`seqvar_constraints.rs`): exact solution counts
    (sequences × times) against brute force with zero distances.
    Together with `TransitionTimes`, the solution set must equal
    `TransitionTimes` alone (`Duration` is then implied).
    * Fix-point postconditions recompute the edge-finding bounds by
      enumerating task sets.
    * Two targeted cases need forward and backward edge finding.
    * 8 of 13 mutations caught. Four of the survivors remove rules that
      the edge finding subsumes at the fix-point (chain bounds, a
      required node's window minimum, the forward exclusion); the fifth
      is the backward exclusion.
  * **`Cumulative`** (`seqvar_order.rs`): exact solution sets against
    brute force (load profile per position).
    * Fix-point postconditions are recomputed from the fully inserted
      activities alone, a lower bound of the constraint's profile.
    * In a sweep, the capacity changes the solution set in 77 of 300
      cases.
    * Six filtering mutations caught, plus an off-by-one in the capacity.
  * **`VisitOnce`**: exact pairs or triples of routes against brute force,
    plus a root postcondition; both mutations caught.
* DARP (`yanju-apps/examples/darp_seqvar.rs`) reproduces MaxiCP's
  `DARPSeqVar`, on Cordeau's `pr01` and `pr02`.
  * The model is MaxiCP's:
    * `TransitionTimes`, `Cumulative` and `Distance` per route;
    * ride time, pickup before delivery and route duration (a small
      `x + c <= y` propagator in the example);
    * `VisitOnce`.
  * Each best solution is checked independently (windows, order, ride
    time, capacity, route duration, total length).
  * Two MaxiCP issues found:
    * its branching score `d[pred][node] + d[node][succ] -
      d[node][succ]` only counts the first leg (flag `maxicp`);
    * it scales the capacity by 100 but not the loads, so the capacity
      never binds (flag `scaled-capacity`).
  * Rounded distances break the triangle inequality slightly (as in
    MaxiCP); the example reports it.

  Best length within 20 s (the same machine):

  | Instance | MaxiCP | Rust, MaxiCP score | Rust, detour score |
  |---|---|---|---|
  | pr01 | 212.57 | 214.41 | 215.31 |
  | pr02 | 443.24 | 450.52 | 443.57 |

  * Throughput is about 24k nodes/s for us, against 32k choices/s for
    MaxiCP.
  * MaxiCP branches n-ary over all insertions of the chosen node. Ours is
    binary, and after a refutation the heuristic may move to another node,
    so the trees differ.
  * With 120 s we reach 211.49 and 442.48. The best known values are
    190.02 and 301.34, so plain DFS is far from them on both sides.

## 8. Slice 5: the flip view

* `SeqView` (reading) and `SeqViewMut<S>` (the four operations) are traits
  over the `SeqVar` API. They are implemented by `SeqVar`, by references
  to any view, and by `Flip<T>`, the reversed view (MaxiCP
  `CPSeqVarViewFlip`):
  * start and end swap, and so do `member_after` / `member_before` and
    predecessors / successors;
  * ordered fills follow the reversed order;
  * an insertion point `p` becomes `member_after(p)`;
  * `insert(prev, node)` inserts before `prev` in the original;
  * `not_between(p, x, q)` is the original `not_between(q, x, p)`.
* `Flip(&v)` reads and `Flip(&mut v)` writes; `Flip(Flip(v))` reads as
  `v`.
* Unlike MaxiCP, `Flip::insert` fails on a predecessor that is not a
  member, or that is the flipped end. MaxiCP calls `memberBefore` on it
  and lets the variable reject the result.
* `Duration`'s backward pass now runs the forward pass on `Flip(v)` with
  mirrored times, as MaxiCP does. This removed the separate backward
  position bookkeeping; the existing exact, fix-point and backward
  edge-finding tests pass unchanged.
* Validation (`yanju-core/tests/seqvar_flip.rs`):
  * every read through the view is checked against the mirrored read on
    the variable;
  * random operation sequences applied through the view and, mirrored,
    directly give the same results and identical states (members,
    statuses, edges, insertion counts);
  * eight mutations of the view, each caught.

## 9. Slice 6: a SeqVar routing model in yanju-apps

* `VrpModel::solve_seqvar(node_limit, time_limit_ms)` (in
  `yanju-apps/src/cvrp_seqvar.rs`) is a second model of the existing
  multi-vehicle CVRPTW, next to the giant-tour `Circuit` model, with the
  same semantics and the same checker (`check_solution`).
  * One `SeqVar` per vehicle; each has its own start and end copy of the
    depot.
  * `VisitOnce` over all nodes; `Load` (new: route demand at most the
    vehicle's capacity, excluding nodes that no longer fit); `Distance`
    per route, summed into the objective.
  * `TransitionTimes` with service times, only when a window or the depot
    closes. Time domains are capped by a horizon that no earliest
    schedule can exceed.
* `yanju_search::SeqRoutingInsertion` is cheapest insertion over several
  routes: the node with the fewest insertion points, nodes already
  required in some route first; then the times in route order.
* The constraints assume the triangle inequality, so `solve_seqvar`
  rejects a matrix that breaks it, with the new
  `PropertyViolation::TriangleInequality` (`check_properties` does not
  report it, since the `Circuit` model does not need it).
* There is no symmetry breaking between identical vehicles yet; the
  `Circuit` model has it.
* Validation (`yanju-apps/tests/cvrp_test.rs`):
  * 200 random instances, closed under shortest paths: the optimum equals
    the existing brute force and the `Circuit` model on all 148 feasible
    ones (24 using several routes), and both report the 47 infeasible
    ones;
  * the medium 7- and 9-customer instances reach the same proven optimum
    as the `Circuit` model;
  * a non-metric matrix is rejected.

## 10. Plan

1. **(done) Slice 1:** the variable, the branching and the tests.
2. **(done)** Constraints with integer variables:
   * a split borrow in `VariableStore` (a struct variable and the integer
     variables at once);
   * `TransitionTimes` and `Distance`;
   * a TSPTW example and benchmark against MaxiCP's instances.
3. **More constraints:**
   * **(done)** `Precedence`, `SubSequence` and `RelaxedSequence`;
   * **(done)** `Cumulative` and `Duration` (pickup and delivery, DARP);
   * **(done)** the flip view.
4. **(done)** A SeqVar model in yanju-apps next to the `Circuit` model
   (`VrpModel::solve_seqvar`).
5. **Open:**
   * symmetry breaking between identical vehicles in `solve_seqvar`;
   * LNS on sequence variables (the restart `relaxed_sequence` is for);
   * n-ary branching (MaxiCP's DARP search branches over all insertions
     of a node), which the binary search engine cannot express directly;
   * MaxiCP's incremental per-node `TransitionTimes` sub-constraint;
   * a pickup-and-delivery application model in yanju-apps (the DARP example
     has it as an example only).

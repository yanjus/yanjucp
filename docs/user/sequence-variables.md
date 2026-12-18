# Sequence variables

YAnJu has two unrelated kinds of sequence variable. Use `SeqVar` for routing
and sequencing; the positional `SequenceVar` is a basic container with very
little propagation.

| | `SeqVar` (insertion-based) | `SequenceVar` (positional) |
|---|---|---|
| Source | [`yanju-core/src/seqvar.rs`](../../crates/yanju-core/src/seqvar.rs) | [`yanju-core/src/variables.rs`](../../crates/yanju-core/src/variables.rs) |
| Origin | port of MaxiCP `CPSeqVarImpl` (Delecluse, Schaus, Van Hentenryck, "Sequence variables for routing problems", CP 2022) | native |
| Domain | partial sequence `start -> ... -> end`, node statuses, graph of possible edges | positions `0..max_size`, each fixed to a value or still possible |
| Created with | `yanju_propagators::seqvar::add_seq_var(&mut solver, n, start, end)` | `Solver::add_seq_var(max_size)` / `VariableStore::add_seq_var` |
| Stored as | structured variable (`StructVar`) | dedicated `seq_vars` slot of the `VariableStore` |
| Constraints | `Distance`, `TransitionTimes`, `Precedence`, `SubSequence`, `Cumulative`, `Duration`, `VisitOnce`, `Load`, `relaxed_sequence` | `Sequence` (gap-free prefix) |
| Search | `SeqFirstFail`, `SeqCheapestInsertion`, `SeqRoutingInsertion` | none |

The two methods called `add_seq_var` do different things:
`Solver::add_seq_var(max_size)` creates a positional `SequenceVar`, and
`yanju_propagators::seqvar::add_seq_var(solver, n, start, end)` creates a
`SeqVar`.

For the design rationale, the differences from MaxiCP and the validation
strategy, see [the SeqVar design note](../dev/design/seqvar.md).

## The insertion-based `SeqVar`

### Domain

A `SeqVar<S>` ranges over the nodes `0..n`. It has a fixed first node
`start` and a fixed last node `end` (distinct). At any point of the search
its domain consists of:

* the **members**: the current partial sequence, a chain from `start` to
  `end`. `member_after(x)` and `member_before(x)` walk it; `member_after(end)`
  is `start`, and a non-member returns itself.
* a three-way partition of all nodes into **required** (will be in the final
  sequence; members are required), **possible** and **excluded**;
* a graph of **possible edges** (`has_edge(from, to)`). A node that is not a
  member can be inserted between consecutive members `p -> q` only if both
  `p -> node` and `node -> q` are still edges. These places are its
  **insertion points**: `fill_insert(node, dest)` lists the members `p`, and
  `n_insert(node)` counts them.

The variable is fixed (`StructVar::is_fixed`) when no node is possible and
every required node is a member. Memory is `O(n²)` (two reversible sparse
sets per node), as in MaxiCP. No operation allocates, except the
convenience methods `nodes` and `members_ordered`.

### `SeqStatus`

Queries take a `SeqStatus`: `is_node(node, status)`,
`n_node_with(status)`, `fill_node(dest, status)`, `nodes(status)`, and the
edge queries `fill_pred(node, dest, status)` and
`fill_succ(node, dest, status)`.

| Status | Nodes |
|---|---|
| `Required` | will be in the sequence (members included) |
| `Member` | in the current partial sequence |
| `MemberOrdered` | members, in sequence order (the only status for which `fill_node` returns the nodes in a defined order) |
| `Possible` | neither required nor excluded |
| `Excluded` | will not be in the sequence |
| `NotExcluded` | required or possible |
| `Insertable` | not a member and not excluded |
| `InsertableRequired` | required and not yet a member |

### Operations

All operations take the state manager and return a `PropagResult`
(`Changed`, `NoChange` or `Failure`). Changes are reversible: `push`/`pop`
on the state manager restore them.

| Method | Effect |
|---|---|
| `insert(prev, node, sm)` | insert `node` right after the member `prev` (the node becomes required). If both nodes are members and already in this order: `NoChange`. If they are members out of order, or the insertion is impossible: `Failure`. |
| `exclude(node, sm)` | exclude `node` and remove its edges; `Failure` if it is required |
| `require(node, sm)` | require `node`; `Failure` if it is excluded. If the node has only one insertion point left, it is inserted there at once. |
| `not_between(prev, node, succ, sm)` | forbid every insertion of `node` between the members `prev` and `succ`. If no insertion point is left, the node is excluded (`Failure` if it is required). If the node is required and one insertion point is left, it is inserted there. A member between `prev` and `succ` is a `Failure`; endpoints that are not members give `NoChange` (and a `debug_assert`). |

Read accessors: `n_node`, `start`, `end`, `member_after`, `member_before`,
`n_pred`, `n_succ`, `has_edge`, `has_insert(prev, node)`, `fill_insert`,
`n_insert`, `members_ordered`. `Debug` prints the members joined by
` -> `.

### Views: `SeqView`, `SeqViewMut`, `Flip`

`SeqView` (read) and `SeqViewMut<S>` (write: `exclude`, `require`,
`insert`, `not_between`) expose the methods above as traits. They are
implemented by `SeqVar`, `&T` and `&mut T`, and by `Flip<T>`.

`Flip(v)` is the reversed sequence (MaxiCP `CPSeqVarViewFlip`): `start` and
`end` swap, `member_after` is the original `member_before`, predecessors
are the original successors, and inserting after `prev` in the view is
inserting before `prev` in the original. Wrap a `&SeqVar` to read and a
`&mut SeqVar` to write. `Flip(Flip(v))` is `v`. Propagators use the view
to write a filtering rule once and run it in both directions; for example,
the backward pass of `Duration` is its forward pass on the flipped view.

### Adding a `SeqVar` to a model

```rust
use yanju_propagators::seqvar::add_seq_var;
let route = add_seq_var(&mut solver, n, start, end); // a VarId
```

Call `add_seq_var` at depth 0. It builds `SeqVar::new(n, start, end, sm)`
and registers it with `VariableStore::add_struct_var`. `SeqVar::new`
panics if `n < 2`, if `start == end`, or if an endpoint is out of range.
To read or modify the variable outside a propagator, take a typed
reference:

```rust
let (sm, store) = solver.parts_mut();
let v = store.struct_var_mut::<SeqVar<TrailingStateManager>>(route).unwrap();
v.require(3, sm);
```

The integer `Assignment` returned in a `SolveResult` does not hold
structured variables. To read the sequence of a solution, use
`Solver::minimize_with` or `Solver::solve_all_with`, whose callbacks
receive the store (see the example below).

### Decisions

A `SeqVar` is branched on through `StructVar::apply` with two decision ops
from `yanju_core::seqvar`:

| Op | Argument | Positive branch | Refutation |
|---|---|---|---|
| `OP_INSERT` | `SeqVar::insert_arg(pred, node)` (`pred << 32 \| node`; decode with `split_insert_arg`) | `insert(pred, node)` | `not_between(pred, node, member_after(pred))` |
| `OP_REQUIRE` | the node | `require(node)` | `exclude(node)` |

A heuristic emits `DecisionKind::Refine(OP_INSERT)` for an insertion and
`DecisionKind::Refute(OP_REQUIRE)` to exclude a node. MaxiCP branches n-ary
over the insertion points of a node. YAnJu's search is binary, and it
enumerates the same sequences, each exactly once (checked in
[`yanju-search/tests/seqvar_search.rs`](../../crates/yanju-search/tests/seqvar_search.rs)).

### Constraints

All constraints are in
[`yanju_propagators::seqvar`](../../crates/yanju-propagators/src/seqvar.rs).
Each propagator recomputes its filtering from the current domains on every
call. None of them is idempotent, so the fix-point re-runs them until
nothing changes. MaxiCP's incremental per-node sub-constraint of
`TransitionTimes` is not ported.

| Constraint | Constructor | Meaning and filtering |
|---|---|---|
| `Distance` | `Distance::new(id, seq, dist, total)` | `total` = sum of `dist` over consecutive members once fixed. Filtering: `total >= ` current length; an insertion whose detour `dist[p][node] + dist[node][q] - dist[p][q]` exceeds `max(total) -` current length is removed. |
| `TransitionTimes` | `TransitionTimes::new(id, seq, time, dist, service: Option<Vec<i64>>)` | `time[i]` is the start of service at node `i`; `time[next] >= time[i] + service[i] + dist[i][next]` along the sequence (waiting allowed); excluded nodes leave their time free. Filtering: forward/backward bounds along the members, removal of insertions that cannot be reached in time, time windows of required insertable nodes shrunk to their insertions. |
| `Precedence` | `Precedence::new(id, seq, order, together)` | the nodes of `order` that are in the sequence appear in that relative order. With `together`, they are either all in or all out (enforced inside the propagator, where MaxiCP posts reified `Equal`s). |
| `SubSequence` | `SubSequence::new(id, main, sub)` | every node of `sub` is in `main`, in the same order (both over the same `n` nodes). |
| `Cumulative` | `add_cumulative(&mut solver, seq, starts, ends, load, capacity)` (or `Cumulative::new(id, seq, starts, ends, load, capacity)`) | activity `i` takes `load[i]` from the visit of `starts[i]` until the visit of `ends[i]` (pickup and delivery); the load never exceeds `capacity`. `add_cumulative` also posts `Precedence(vec![s, e], true)` for each activity, as MaxiCP does; prefer it over `Cumulative::new`. |
| `Duration` | `Duration::new(id, seq, start, duration)` | node `i` is a task starting at `start[i]` lasting `duration[i] >= 0`; tasks do not overlap along the sequence. Filtering: bounds along the members, removal of insertions, edge finding with a Theta-tree in both directions (forward pass on the `Flip` view for the mirror bound). |
| `VisitOnce` | `VisitOnce::new(id, routes, nodes)` | each node of `nodes` is in exactly one of the `routes`. A node required in one route is excluded from the others; a node left open in a single route is required there. |
| `Load` | `Load::new(id, seq, weight, capacity)` | sum of the weights of the nodes in the sequence is at most `capacity` (non-negative weights; not in MaxiCP). A non-required node that no longer fits is excluded. |
| `relaxed_sequence` | `relaxed_sequence(&mut seqvar, ordered, relaxed, sm) -> PropagResult` | a function, not a propagator: inserts, in order, the nodes of `ordered` (from `start` to `end`) that are not `relaxed`, each after the previous kept one. Intended for LNS restarts. No LNS on `SeqVar` uses it yet. |

`Distance` and `TransitionTimes` assume the triangle inequality (with the
service times, for `TransitionTimes`). If it does not hold, solutions may
be lost. `triangle_violation(dist, extra)` returns the first `(i, j, k)`
with `dist[i][k] + extra[k] + dist[k][j] < dist[i][j]`; check it before
posting, or close the matrix under shortest paths (the TSPTW example runs
Floyd-Warshall).

There are two constraints named `Cumulative`. The one re-exported at
`yanju_propagators::Cumulative` is the scheduling constraint over integer
start variables from `constraints.rs`. The `SeqVar` constraint is
`yanju_propagators::seqvar::Cumulative`.

The constructors take an explicit `PropId`. The examples number constraints
with `PropId(s.constraint_scopes().count() as u32)`.

### Search

Heuristics are in
[`yanju_search::seqvar`](../../crates/yanju-search/src/seqvar.rs) and
re-exported at the crate root.

| Heuristic | Constructor | Strategy |
|---|---|---|
| `SeqFirstFail` | `SeqFirstFail::new(vars)` | picks the unfixed `SeqVar` with the fewest members, then its insertable node with the fewest insertion points, and inserts it after its first insertion point. A node without insertion points is excluded. MaxiCP `firstFailBinary`, in binary form. |
| `SeqCheapestInsertion` | `SeqCheapestInsertion::new(var, dist)` | picks the node with the fewest insertion points and inserts it at the point with the smallest detour (MaxiCP `TSPTWSeqVar` search, using the intended successor; MaxiCP's version has every detour equal to 0). |
| `SeqRoutingInsertion` | `SeqRoutingInsertion::new(routes, dist, nodes, times)` | cheapest insertion over several routes: picks the node of `nodes` with the fewest insertion points over all routes (nodes already required somewhere first) and inserts it at the cheapest `(route, pred)`. Then it excludes leftover optional nodes and assigns `times` in route order, earliest first. |

Once the sequences are fixed, each heuristic assigns the remaining unfixed
integer variables to their minimum.

### Example: TSP with a precedence

A tour from depot `0` through customers `1..=4`, back to the depot copy `5`.
Customer 3 must come before customer 1. The model minimises the length.
It is adapted from
[`yanju-search/tests/seqvar_constraints.rs`](../../crates/yanju-search/tests/seqvar_constraints.rs)
and [`tsptw_seqvar.rs`](../../crates/yanju-apps/examples/tsptw_seqvar.rs). It
depends on `yanju-core`, `yanju-propagators` and `yanju-search`.

```rust
use yanju_core::variables::PropId;
use yanju_core::{Domain, PropagResult, SearchControl, SeqVar, Solver, TrailingStateManager};
use yanju_propagators::seqvar::{add_seq_var, triangle_violation, Distance, Precedence};
use yanju_search::SeqFirstFail;

type T = TrailingStateManager;

fn main() {
    // Node 0 is the depot, nodes 1..=4 the customers, node 5 a copy of the
    // depot that closes the tour. Manhattan distances on a grid, so the
    // triangle inequality holds.
    let pts = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 1), (0, 0)];
    let dist: Vec<Vec<i64>> = pts
        .iter()
        .map(|&(xa, ya): &(i64, i64)| {
            pts.iter()
                .map(|&(xb, yb)| (xa - xb).abs() + (ya - yb).abs())
                .collect()
        })
        .collect();
    assert_eq!(triangle_violation(&dist, None), None);

    let n = pts.len();
    let mut s = Solver::<T>::new();
    let route = add_seq_var(&mut s, n, 0, 5);
    {
        // Every customer must be visited.
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<T>>(route).unwrap();
        for i in 1..5 {
            assert_ne!(v.require(i, sm), PropagResult::Failure);
        }
    }
    let total = s.add_int_var(Domain::from_range(0, 100));
    s.add_constraint(Distance::new(PropId(0), route, dist, total));
    // Customer 3 is visited before customer 1.
    s.add_constraint(Precedence::new(PropId(1), route, vec![3, 1], false));
    s.set_branching(SeqFirstFail::new(vec![route]));

    let mut tour = Vec::new();
    let r = s.minimize_with(total, |st| {
        tour = st.struct_var::<SeqVar<T>>(route).unwrap().members_ordered();
        SearchControl::Continue
    });
    println!("{:?} length {:?} tour {:?}", r.status, r.objective_value, tour);
}
```

Output:

```text
Sat length Some(10) tour [0, 4, 3, 2, 1, 5]
```

To add time windows, create one integer variable per node with its window
and post `TransitionTimes::new(id, route, time, dist, None)`, as
`tsptw_seqvar.rs` does.

### Applications and examples

**CVRP(TW) on `SeqVar`.** `yanju_apps::VrpModel::solve_seqvar(node_limit:
Option<u64>, time_limit_ms: Option<u64>) -> Result<VrpSolution,
SolveError<PropertyViolation>>`
([`cvrp_seqvar.rs`](../../crates/yanju-apps/src/cvrp_seqvar.rs)) is a
second model of the multi-vehicle CVRP with time windows, next to the
`Circuit` model behind `VrpModel::solve`. Both have the same semantics and
use the same checker (`check_solution`). It uses:

* one `SeqVar` per vehicle, each with its own start and end copy of the
  depot;
* `VisitOnce` over all nodes;
* `Load` per route;
* `Distance` per route, summed into the objective;
* `TransitionTimes` with service times, only when some time window or the
  depot closes;
* `SeqRoutingInsertion` for search.

A distance matrix that breaks the triangle inequality is rejected with
`PropertyViolation::TriangleInequality`. `check_properties` does not report
this violation, because the `Circuit` model does not need the inequality.
There is no symmetry breaking between identical vehicles. `optimal` is
`true` when no limit stopped the search. The CLI, the web UI and the
solver bridges do not expose this model; it is available from Rust only.

**TSPTW example**
([`tsptw_seqvar.rs`](../../crates/yanju-apps/examples/tsptw_seqvar.rs),
MaxiCP `TSPTWSeqVar`):

```sh
cargo run --release -p yanju-apps --example tsptw_seqvar -- FILE [ci|ff|root] [TIME_LIMIT_S]
```

* `FILE`: a Dumas instance as distributed with MaxiCP: `n`, the `n x n`
  distance matrix, then `earliest latest` for each node. No instance files
  are shipped in this repository.
* The depot is duplicated as the end node, and the matrix is closed under
  shortest paths.
* Branching: `ci` (default) is `SeqCheapestInsertion`, `ff` is
  `SeqFirstFail`, and `root` prints the root fix-point (members, time
  windows, insertion counts) and stops.
* The time limit defaults to 60 s.
* The model is `TransitionTimes` + `Distance`, minimised. The output
  reports the status, distance, nodes, fails and time, and a tour checked
  independently from the solution times.

**DARP example**
([`darp_seqvar.rs`](../../crates/yanju-apps/examples/darp_seqvar.rs),
MaxiCP `DARPSeqVar`):

```sh
cargo run --release -p yanju-apps --example darp_seqvar -- FILE [TIME_LIMIT_S] [maxicp] [scaled-capacity]
```

* `FILE`: a Cordeau (2003) instance (`data/DARP/Cordeau2003` in MaxiCP; not
  shipped here). Times and distances are scaled by 100 and rounded. When
  rounding breaks the triangle inequality, the program prints a note.
* The time limit defaults to 20 s.
* The model has one route per vehicle, with `TransitionTimes`,
  `add_cumulative` and `Distance` per route, plus `VisitOnce`. Ride-time,
  pickup-before-delivery and route-duration limits use a local `x + c <= y`
  propagator. The objective is the total distance (`WeightedSum`). The
  search is an example-local binary version of MaxiCP's DARP search.
* `maxicp` reproduces MaxiCP's branching score, which ignores the detour.
* `scaled-capacity` reproduces MaxiCP's capacity scaling, which makes the
  capacity non-binding.
* By default, the example uses the corrected detour and the real capacity.
  Both MaxiCP behaviours are documented as issues 4 and 5 in
  [the MaxiCP issues list](../dev/upstream/maxicp-issues.md).

### Limits

* **Events.** There are no per-event listeners (MaxiCP's `onInsert`,
  `onExclude`, ...). Propagators are woken by the variable's `changes()`
  counter and work out what changed themselves.
* **Branching.** Branching is binary only. MaxiCP's n-ary DARP branching
  over all insertions of a node is approximated by insert-or-forbid.
* **LNS.** There is no LNS on `SeqVar`.
* **Application models.** There is no pickup-and-delivery application
  model in `yanju-apps`; only the DARP example has one.
* **Model IR.** `SeqVar` is not part of the `CpModel` IR, so the web UI,
  the JSON models and the bridges cannot express it.

## The positional `SequenceVar`

`SequenceVar<S>` ([`variables.rs`](../../crates/yanju-core/src/variables.rs))
is an older, separate variable. It holds a value per position over
`0..max_size`:

* **Fixed positions:** each holds the value placed there.
* **Possible positions:** still open.
* **Member set:** the values already placed; a value can be placed at most
  once.

Create it with `Solver::add_seq_var(max_size)` or
`VariableStore::add_seq_var(max_size)`. `try_add_seq_var` returns `None`
when `max_size` exceeds `MAX_DOMAIN_WIDTH` (2^24). Access it with
`get_seq_var` / `get_seq_var_mut`.

| Method | Effect |
|---|---|
| `fix_position(pos, val, sm)` | place `val` at the possible position `pos`; `Failure` if the position is not possible or `val` is already a member |
| `remove_possible(pos, sm)` | close a position |
| `members()`, `positions()` | values and positions, in position order (allocate) |
| `member_at(pos)`, `is_member(val)`, `member_set()`, `fixed_positions()`, `possible()` | allocation-free queries |
| `is_fixed()` | no possible position left |

The only constraint on it is `yanju_propagators::Sequence::new(id,
seq_var)`. `Sequence` enforces gap-free prefix semantics: positions are
filled as a contiguous prefix `0, 1, 2, ...`. Let `g` be the first position
that is neither fixed nor possible. `Sequence` removes every possible
position after `g`, and fails if a fixed position lies after `g`. One pass
reaches the fix-point.

Limits:

* **No search.** No branching heuristic decides a `SequenceVar`, and
  `Solver::solve` does not require it to be fixed (only integer variables
  form the solution). Positions must be fixed by hand or by custom code.
* **No order or cost constraints.** There is no notion of edges,
  insertions, distances or times: none of the `SeqVar` constraints apply.
* **Not in the model IR.** The bridges and the web UI reject a
  `SequenceVar` constraint kind (`UnsupportedFeature`).

For any routing or sequencing model, use `SeqVar`.

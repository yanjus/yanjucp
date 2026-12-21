# Modeling

A model is a `yanju_core::Solver<S>` holding variables (in a
`VariableStore<S>`), propagators (in a consistency algorithm) and a branching
heuristic. Everything is built in Rust; there is no modeling language. The
JSON `CpModel` accepted by the web UI and the bridges is a separate,
smaller format ([web-ui.md](web-ui.md#the-cpmodel-json-format)).

## State manager

`Solver<S: StateManager>` picks the backtracking mechanism at compile time:

| Type | Mechanism | Cost profile |
|------|-----------|--------------|
| `TrailingStateManager` | undo log: each reversible cell is saved at most once per level, `pop` writes the old values back | O(#modifications) per level |
| `CopyingStateManager` | snapshot: `push` copies every registered cell, `pop` restores the copy | O(#registered cells) per level |

Both give the same search (the test suites run on both). Only these two
produce a working solver: the `StateManager` trait is public, but domain cells
are saved by code that recognises the two built-in types, so a third-party
manager does not undo domain changes on `pop` (see the trait documentation in
[`state.rs`](../../crates/yanju-core/src/state.rs)).

```rust
let mut s = Solver::<TrailingStateManager>::new();
let mut c = Solver::<CopyingStateManager>::new();
```

## Variables

| Kind | Created with | Notes |
|------|--------------|-------|
| integer `IntVar<S>` | `Solver::add_int_var(domain)` | the variable every built-in heuristic branches on |
| Boolean `BoolVar<S>` | `Solver::add_bool_var()` | an alias of `IntVar` with domain `{0, 1}` |
| set `SetVar<S>` | `VariableStore::add_set_var(possible)` | lower bound (required) and upper bound (possible) domains; no built-in constraint or heuristic uses it |
| positional sequence `SequenceVar<S>` | `Solver::add_seq_var(max_size)` | positions `0..max_size`; only the `Sequence` constraint uses it |
| insertion sequence `SeqVar<S>` | `yanju_propagators::seqvar::add_seq_var(..)` | MaxiCP-style routing variable, see [sequence-variables.md](sequence-variables.md) |
| pattern variables | `yanju-mining` | itemset / sequence / episode patterns, see [pattern-mining.md](pattern-mining.md) |
| custom | `VariableStore::add_struct_var(Box<dyn StructVar<S>>)` | the extension point used by `SeqVar` and the pattern variables |

Ids are `VarId(u32)`. Integer, set and positional-sequence ids live in
separate index spaces (a set id may equal an integer id); structured
variables (`StructVar`) carry the tag `VarId::STRUCT_TAG` and never alias an
integer id.

Reading values:

```rust
let v = s.store().get_int_var(x);        // &IntVar<S>
let (lo, hi, n) = (v.min(), v.max(), v.domain().size());
for value in v.domain().iter() { /* ascending */ }
```

A `SolveResult::solution` is an `Assignment` (`HashMap<VarId, i64>`) of the
integer variables. Structured variables are read from the store inside the
callbacks of `solve_all_with` / `minimize_with`.

## Domains

`yanju_core::Domain` is an activity bitmap over an immutable universe plus a
`(min, max, size)` cache. Two storages exist (`DomainStorage`):

| Storage | Universe | Membership | Cap |
|---------|----------|------------|-----|
| `Bitset` | the numeric span `[offset, offset + 64 * words)` | O(1) | `MAX_DOMAIN_WIDTH` = 2^24 values of span |
| `Discrete` | sorted explicit values (`Arc<[i64]>`), bit = rank | O(log n) | `MAX_DISCRETE_CARDINALITY` = 2^20 values, any span |

Constructors:

| Constructor | Result |
|-------------|--------|
| `Domain::from_range(lo, hi)` | Bitset; **empty** if `lo > hi` or the span exceeds 2^24 |
| `Domain::try_from_range(lo, hi)` | `None` when the span exceeds 2^24 |
| `Domain::from_values(&[i64])` | storage chosen by `DomainStorage::Auto` (Bitset for spans up to 256 values or density above about 1/64, Discrete otherwise) |
| `Domain::try_from_values(&[i64])` | `None` when neither storage fits |
| `Domain::try_from_values_with_storage(&[i64], storage)` | forced storage |
| `Domain::try_from_intervals_with_storage(..)` | union of intervals |

A few values spread over the whole `i64` range are therefore cheap:

```rust
let z = s.add_int_var(Domain::from_values(&[-7, 5, 1_000_000_000]));
```

Propagators never see the storage: they use `min`, `max`, `contains`,
`next_value`, `prev_value` and `iter`, and every bound update may land in a
hole.

Domain operations return `PropagResult`: `Changed`, `NoChange` or `Failure`
(the domain became empty). `Failure` is the normal way to report an
inconsistent node; it is not an error.

## Posting constraints

A constraint is a value implementing `Propagator<S>`. Post it with
`Solver::add_constraint(p)` at depth 0 (before search, outside manual nodes).
Every constructor takes a `PropId` first. Ids are chosen by the caller; keep
them unique per solver, since they identify the propagator in failure causes,
traces and `DomWDeg`.

```rust
use yanju_core::variables::PropId;
use yanju_propagators::{AllDiffLevel, AllDifferent, Table};

s.add_constraint(AllDifferent::with_level(PropId(0), xs.clone(), AllDiffLevel::Domain));
// Table needs the state manager to allocate its reversible bitset.
let t = Table::new(PropId(1), vec![xs[0], xs[1]], &[vec![0, 1], vec![1, 0]], s.state_manager_mut());
s.add_constraint(t);
```

Constructors and factory functions are re-exported at the root of
`yanju_propagators`.

## Constraint catalogue

"Strength" is the filtering each propagator reaches, as documented on its
type. Every propagator below iterates to its own fix-point (it is idempotent)
unless stated otherwise. Strength is a property of the propagator, not of the
consistency algorithm: changing the algorithm (next section) changes the
scheduling, never the pruning of an individual constraint.

### Arithmetic and relations (`arith`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| `x <= y + c` | `LessOrEqual::new(id, x, y, c)` | domain consistency (bounds) |
| `x = y + c` | `Equal::new(id, x, y, c)` | domain consistency |
| `x != y + c` | `NotEqual::new(id, x, y, c)` | domain consistency (prunes once one side is fixed) |
| `y = \|x\|` | `Absolute::new(id, x, y)` | domain consistency; `i64::MIN` removed from `x` |
| `z = x * y` | `Mul::new(id, x, y, z)` | interval reasoning (bounds(R)) |
| `y = max(xs)` | `Maximum::new(id, xs, y)` | bounds consistency |
| `y = min(xs)` | `Minimum::new(id, xs, y)` | bounds consistency |
| `Σ xs = total` | `Sum::new(id, vars, total)` | bounds consistency; domain consistency with two variables |
| `Σ wᵢ·xᵢ = total` | `WeightedSum::new(id, vars, weights, total)` | domain consistency with two non-zero weights, bounds otherwise; incremental with three or more terms (`WeightedSum::stateless` recomputes every call) |

All accept the same variable at several places and stay sound then.
Inequalities over sums are written with an auxiliary variable, e.g.
`Σ xs - s = 0` plus `LessOrEqual` on `s`.

### Reification and Boolean logic (`logic`, `reif`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| `b ⇔ x = c` | `IsEqual::new(id, b, x, c)` | domain consistency |
| `b ⇔ x <= c` | `IsLessOrEqual::new(id, b, x, c)` | domain consistency |
| `b ⇔ x = y` | `IsEqualVar::new(id, b, x, y)` | domain consistency |
| `b ⇔ x <= y` | `IsLessOrEqualVar::new(id, b, x, y)` | domain consistency |
| `OR(bs)` | `Or::new(id, bs)` | domain consistency; empty clause fails |
| `b ⇔ OR(bs)` | `IsOr::new(id, b, bs)` | domain consistency |
| `b ⇔ Σ xs ≥ k` or `b ⇒ Σ xs ≥ k` over 0/1 vars | `BoolSumReif::new(id, b, negated, xs, k, Reif::..)` | one scan per call; `.checked(store)` validates the 0/1 precondition once at posting |
| `x = a ⇒ y = b` | `ImplyEq::new(id, x, a, y, b)` | domain consistent for distinct `x`, `y` |

### Global constraints (`constraints`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| all different | `AllDifferent::new(id, vars)` | `AllDiffLevel::ValueElim`: value elimination + pigeonhole check |
| | `AllDifferent::with_level(id, vars, AllDiffLevel::Domain)` | domain consistency (Régin matching + SCC) |
| `vars[index] = value` | `Element::new(id, array, index, value)` | domain consistency on `index` and `value`, on `array[index]` once `index` is fixed |
| `count = \|{i : vars[i] ∈ values}\|` | `Among::new(id, vars, values, count)` | counting bounds, forces variables in / out when tight |
| global cardinality | `Gcc::new(id, vars, lower, upper)` with `Vec<(value, count)>` | per-value counting |
| Hamiltonian circuit on successors | `Circuit::new(id, succ)` / `Circuit::with_level(id, succ, level)` | implied AllDifferent at the given level, subtour elimination on fixed chains, strong connectivity check |
| cumulative resource | `Cumulative::new(id, starts, durations, resources, capacity)` | time-tabling on compulsory parts |
| gap-free positional sequence | `Sequence::new(id, seq_var)` | on a `SequenceVar`: occupied positions form the prefix `0..k` |

### Scheduling and packing (`unary`, `packing`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| disjunctive resource | `Unary::new(id, starts, durations)` | overload checking, detectable precedences, edge finding, not-first / not-last (O(n³) per pass) |
| bin packing | `BinPacking::new(id, items, sizes, loads)` | load bounds, total load, elimination, commitment (Shaw's rules without knapsack reasoning) |

### Extensional and automata (`table`, `automaton`, `regular`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| positive table | `Table::new(id, vars, &tuples, sm)` | domain consistency (Compact-Table, reversible bitset) |
| negative table | `NegativeTable::new(id, vars, &tuples)` | domain consistency |
| `z = m[i][j]` | `element_2d(id, &m, i, j, z, sm)` | a `Table` over `(i, j, z)` |
| regular language (NFA) | `Regular::new(id, vars, &Automaton { .. })` | domain consistency for distinct variables (Pesant layered graph) |
| regular language (DFA over `0..n_values`) | `regular::Regular::new(id, xs, Arc<RegularDfa>)` | domain consistency for distinct variables |

`yanju_propagators::Regular` (root) is the NFA version; the DFA version is
`yanju_propagators::regular::Regular` with `RegularDfa` re-exported at the
root.

### Ordering and channelling (`structure`, `lex`)

| Constraint | Constructor | Strength |
|------------|-------------|----------|
| `xs <=lex ys` | `LexLeq::new(id, xs, ys)` | domain consistency for distinct variables |
| `xs <lex ys` / `<=lex` on 0/1 vectors | `LexLessBool::new(id, xs, ys, strict)` | domain consistent filtering via `lex_filter` |
| inverse permutations | `Inverse::new(id, f, g)` | domain consistency of the channelling |

### Sequence-variable constraints (`seqvar`)

`Distance`, `TransitionTimes`, `Precedence`, `SubSequence`,
`relaxed_sequence`, `Cumulative` (with `add_cumulative`), `Duration`,
`VisitOnce` and `Load` work on `SeqVar`; see
[sequence-variables.md](sequence-variables.md). Note that
`yanju_propagators::Cumulative` is the scheduling constraint above and
`yanju_propagators::seqvar::Cumulative` the sequence one.

### Mining constraints

Pattern-mining globals (`CoverSize`, `ClosedItemset`, `MinSupport`, PPIC, …)
are in `yanju-mining`; see [pattern-mining.md](pattern-mining.md).

Design notes and comparisons with MaxiCP / OscaR for the basic constraints:
[../dev/design/basic-constraints.md](../dev/design/basic-constraints.md).

## Engines and per-constraint arc consistency

The engine runs the fix-point loop over all posted
propagators. Replace it with `Solver::add_property`:

```rust
use yanju_propagators::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};
use yanju_core::{QueueFixPoint, SimpleFixPoint, events::EventFixPoint};

s.add_property(VarFifoStamped::new());
```

`add_property` may be called before or after constraints are posted: posted
propagators are moved to the new algorithm in posting order. (A third-party
algorithm that does not implement `take_propagators` makes it panic after
constraints were posted.)

| Engine | Crate | Scheduling |
|--------|-------|------------|
| `QueueFixPoint` (default) | yanju-core | propagation queue with per-variable watch lists fed by the store's write log (as MiniCP / OscaR); models with at most 8 propagators are swept. `QueueFixPoint::always_queue()` disables the sweep, `QueueFixPoint::with_event_skip()` skips propagators by subscribed events |
| `SimpleFixPoint` | yanju-core | re-runs every propagator until a full pass changes nothing (idempotent propagators are skipped when nothing else changed) |
| `EventFixPoint` | yanju-core (`events`) | revises a propagator only when a subscribed event of a structured variable, or an integer variable of its scope, changed |
| `PropFifo` | yanju-propagators | FIFO queue of propagators, woken by scope variable |
| `VarFifoStamped` | yanju-propagators | FIFO queue of variables, per-propagator residue stamps |
| `PropCounterLifo` | yanju-propagators | lost-support counters per propagator, LIFO worklist |
| `PropCyclicSweep` | yanju-propagators | cyclic sweep over a bitset of unsupported propagators |
| `ArcNetwork` | yanju-propagators | FIFO of arcs `(constraint, side)` of the `BinaryAc` constraints, as in the textbook AC-3; other propagators are scheduled as by `PropFifo` |

The four yanju-propagators engines are inspired by AC-3, AC-2001, AC-4 and
AC-6 (not the textbook algorithms), adapted to opaque propagators: an "arc" is a whole propagator, scheduled through its
`scope()`. All algorithms reach the same fix-point on a correct model; they
differ in how many revisions they make. The four revise every propagator
that is not `is_stateless()` at least once per fix-point. The fix-point
design and measurements are in
[../dev/design/fixpoint-investigation.md](../dev/design/fixpoint-investigation.md).

Choosing a filtering strength is a per-constraint decision made at
construction (`AllDifferent::with_level`, `Circuit::with_level`,
`WeightedSum::stateless`), not through `add_property`.

### Textbook arc consistency for binary constraints

The engine is global; the textbook algorithms AC-3, AC-4, AC-6 and AC-2001 are
chosen **per constraint** with an `AcAlgo` on a `BinaryAc` propagator over a
relation (`Extension` pairs, `Predicate` `x op y + k`, or an `Intension`
closure). All four give the same domains; they differ in work and memory, which
`AcCounters` measures (`checks`, `list_ops`, `removals`).

```rust
use yanju_propagators::binary::{AcAlgo, AcCounters, BinaryAc, PredOp, Predicate};

let counters = AcCounters::new();
let (sm, store) = s.parts_mut();
let ne = BinaryAc::try_new(PropId(0), Predicate::new(x, y, PredOp::Ne, 0), AcAlgo::Ac6, store, sm)?
    .with_counters(counters.clone());
s.add_constraint(ne);
// after the search: counters.checks(), counters.list_ops(), counters.removals()
```

`try_new` refuses a hull product `|hull(x)| * |hull(y)|` above
`BinaryAc::MAX_PAIRS` (2^24). In a `CpModel`, the kinds `BinaryTable`,
`BinaryNegativeTable` and `BinaryPredicate` post one `BinaryAc` each; their
first parameter is the algorithm (0 = `SearchSpec::consistency`, default
`AC2001`; 1 = AC3, 2 = AC4, 3 = AC6, 4 = AC2001) and `SearchSpec::engine`
chooses the engine. See [web-ui.md](web-ui.md) for the layouts.

### The `ArcNetwork` engine

`ArcNetwork` opens the black box for the constraints that opt in (`BinaryAc`
does, through `Propagator::arcs()`): it keeps one FIFO of arcs `(c, side)`,
initially every arc in posting order (side 0, then side 1), as the queue `Q` of
Mackworth 1977. Revising `(c, side)` uses the constraint's `AcAlgo`. When it
removes values from `v`, the arcs revising the other variable of every other
constraint on `v` are enqueued (the arcs of `c` itself are not, as in AC-3).
Any other propagator is scheduled as by `PropFifo`, interleaved with the arcs,
so a model may mix both. With `AcAlgo::Ac3` everywhere it is arc-oriented AC-3,
with `Ac2001` it is AC-2001 with its arc queue.

```rust
use yanju_propagators::ArcNetwork;
use yanju_propagators::ArcCounters;

let counters = ArcCounters::new();
s.add_property(ArcNetwork::new().with_counters(counters.clone()).with_trace(true));
// after the search: counters.revisions(), counters.enqueues(), counters.dequeues()
// (the engine's last_trace() lists the arcs of the last fix-point)
```

Example: `x < y < z` over `{1, 2, 3}` (`c0: x < y`, `c1: y < z`, both AC-3).
The trace `(constraint, side, values removed)` of the fix-point is

| step | arc | removed | why |
|------|-----|---------|-----|
| 1 | `(c0, 0)` | 1 (`x = 3`) | no `y > 3` |
| 2 | `(c0, 1)` | 1 (`y = 1`) | no `x < 1`; `y` changed, so `(c1, 1)` (revises `z`) is enqueued, but it already is |
| 3 | `(c1, 0)` | 1 (`y = 3`) | no `z > 3`; enqueues `(c0, 0)` (arc of `x` on `c0`) |
| 4 | `(c1, 1)` | 2 (`z = 1, 2`) | `y` is now `{2}`; no `z` below 3 |
| 5 | `(c0, 0)` | 1 (`x = 2`) | needs `y > 2` |

i.e. `[(0,0,1), (0,1,1), (1,0,1), (1,1,2), (0,0,1)]`, ending with
`x = 1, y = 2, z = 3` after 5 revisions. `with_trace(true)` records this (off
by default, cleared at each fix-point), and `ArcNetwork::with_counters`
counts `revisions()` (calls to `revise`), `enqueues()` (initial queue included)
and `dequeues()`; the constraint checks stay in each constraint's `AcCounters`.
Select it in a `CpModel` with `SearchSpec::engine = "ArcNetwork"`.

### n-ary generalised arc consistency

`yanju_propagators::nary::NaryAc` is the n-ary counterpart of `BinaryAc`: one
constraint over a `NaryRelation` (a `NaryExtension` of allowed or forbidden
tuples, or a `NaryIntension` closure) of arity >= 2, with a per-constraint
`GacAlgo`. All algorithms give the same domains (generalised arc consistency)
and differ in work and memory, measured by `AcCounters`.

```rust
use yanju_propagators::nary::{GacAlgo, NaryAc, NaryExtension};

let rel = NaryExtension::allowed(&[x, y, z], &[vec![0, 1, 2], vec![2, 2, 0]]);
let (sm, store) = s.parts_mut();
let c = NaryAc::try_new(PropId(0), rel, GacAlgo::Str2, store, sm)?.with_counters(counters.clone());
s.add_constraint(c);
```

| `GacAlgo` | Needs | Idea | Use it when |
|-----------|-------|------|-------------|
| `Gac3` | nothing (works on intensions) | search the valid tuples of each value in lexicographic order, no memory | small hulls, intensions, or as a reference |
| `Gac2001` | nothing | `Gac3` resumed after a reversible `Last` support | intensions with large hulls; fewer checks than `Gac3` |
| `GacSchema` | allowed table | one current support tuple per value, supports lists | big tables with loose domains (few supports lost per removal) |
| `Str2` | a table (STR-N for a forbidden table) | simple tabular reduction: the valid tuples in a reversible sparse set | the default for tables; tight domains, short tables |

`try_new` refuses a table above `NaryAc::MAX_TUPLES` (2^24). `Gac3` and
`Gac2001` enumerate the valid tuples inside one `propagate` (it cannot be
interrupted), so for an extension or an intension they also need a hull-size
product of at most `NaryAc::MAX_SEARCH` (2^20) and, for `Gac2001`, `Last`
storage (`arity * sum of hull sizes` words) of at most 2^24; above either,
`NaryAcError::TooLarge` (`ResourceLimit` from a `CpModel`). These two are for
teaching and small relations: use `Str2` or Compact-Table for large tables.
`GacSchema` over a forbidden table first builds the allowed complement over the
domains (at most `MAX_TUPLES`); near the cap this can take seconds and hundreds
of MiB. `GacSchema` / `Str2` over an intension is `NeedsExtension`. Counters:
`checks()` counts calls to `check` for `Gac3` and `Gac2001` (a domain test of
`Last` is not a check); for `GacSchema`, the support-list tuples examined while
seeking a support; for `Str2` / STR-N (which never call `check`), the validity
tests performed (a tuple is tested on the changed variables, stopping at its
first invalid value). `list_ops()` and
`removals()` as for `BinaryAc`. For Compact-Table, use `Table` /
`NegativeTable`. In a `CpModel` the kinds `GacTable` and `GacNegativeTable`
(`params = [algo, t1.., t2.., ..]`; 0 = Compact-Table, 1 = GAC3, 2 = GAC2001,
3 = GACSCHEMA (allowed only), 4 = STR2 / STR-N) post one of them each; the
tuples count towards `max_table_tuples`. See [web-ui.md](web-ui.md) for the
layouts and [python.md](python.md) for `gac_table`.

## Limits and configuration

```rust
use yanju_core::SolveConfig;
s.set_config(SolveConfig {
    time_limit_ms: Some(5_000),
    node_limit: Some(1_000_000),
    ..SolveConfig::default()
});
```

`SolveConfig` also carries tracing requests (`trace_enabled`,
`snapshot_interval`, `snapshot_buffer_size`) that the core search never
reads; tracing is enabled by installing an observer
([tracing.md](tracing.md)). Interruption and limits are covered in
[search.md](search.md#limits-and-interruption).

## Manual node control

`push_node` / `apply` / `propagate` / `pop_node` let custom search code walk
the tree itself with the solver's model and consistency algorithm. They do
not update statistics or call the observer. Changes at depth 0 are
permanent. Example from the `Solver::depth` documentation:

```rust
use yanju_core::{Decision, DecisionKind, Domain, PropagResult, Solver, TrailingStateManager};

let mut s = Solver::<TrailingStateManager>::new();
let x = s.add_int_var(Domain::from_range(0, 3));
assert_ne!(s.propagate(), PropagResult::Failure); // root fix-point
s.push_node();
let d = Decision { var_id: x, value: 2, kind: DecisionKind::Assign };
if s.apply(&d) != PropagResult::Failure && s.propagate() != PropagResult::Failure {
    assert_eq!(s.store().get_int_var(x).min(), 2);
}
s.pop_node(); // every domain is back to its value at push_node
assert_eq!(s.store().get_int_var(x).size(), 4);
```

`yanju_search::and_or_search` is built on this API ([search.md](search.md#andor-search)).

## Application models (`yanju-apps`)

Builders over the solver for common problems, each with a validator
(`check_properties()`) that reports data errors before solving:

| Model | Builder | Solve |
|-------|---------|-------|
| CVRPTW (multi-vehicle, capacities, service times, windows) | `VrpModel::builder()` | `solve()`, `solve_with(&VrpSolveOptions)` (exact or LNS), `solve_seqvar(..)` (SeqVar model), `check_solution(&routes)` |
| routing over nodes with a depot | `RoutingModel::builder()` | `solve()` (delegates to the VRP model), `solve_single_route()` |
| scheduling (tasks, resources, precedences, makespan) | `SchedModel::builder()` | `solve()`; uses `Cumulative` per resource and `WeightedSum` precedences |

Errors are `SolveError<V> { Invalid, Infeasible, TooLarge, Unknown }` with
the model's violation type. See
[`crates/yanju-apps/examples/vrp.rs`](../../crates/yanju-apps/examples/vrp.rs).

## Extension points (`yanju-extensions`)

`yanju-extensions` defines the traits `MLModel` and `BranchingModel` and the
wrapper types `MLPropagator`, `MLHeuristic`, `DataMiningExtractor` and
`ReinforcementLearner`. The wrappers are interface definitions only: their
bodies are `todo!()` and panic when called. To plug in a learned component
today, implement `Propagator<S>` or `BranchingHeuristic<S>` directly.

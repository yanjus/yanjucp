# Search

The solver runs a binary depth-first search. At each node the branching
heuristic returns a `Decision` (`x = v` for integer variables, or an
operation of a structured variable); its refutation (`x != v`, or the
refuted operation) is the right branch. Strategies in `yanju-search` (DFS
with limits, restarts, LNS, portfolio, AND/OR) drive the solver from outside.

## Search calls

| Method | Goal | Result |
|--------|------|--------|
| `solve()` | first solution | `solution` = that solution |
| `solve_all(\|a: &Assignment\| ..)` | every solution, one `Assignment` (`HashMap`) per solution | `stats.solutions_found`, `solution` = the last one |
| `solve_all_with(\|store\| -> SearchControl)` | every solution, read from the store, no allocation per solution; return `SearchControl::Stop` to end early | `solution` is always `None` |
| `minimize(obj)` | branch and bound on `obj` (each solution adds the cut `obj < best`) | best solution, `objective_value` |
| `minimize_with(obj, \|store\| -> SearchControl)` | as `minimize`, callback at each improving solution (to read structured variables) | as `minimize` |
| `solve_with_fixed(&[(VarId, i64)])` | first solution under extra fixings, popped on return (LNS repair) | as `solve` |
| `minimize_with_fixed(obj, &fixed, strictly_below)` | as `minimize` under fixings and `obj < ub` | as `minimize` |

Maximisation: minimise a variable constrained to equal the negated objective
(`WeightedSum` with weights `[1, 1]` and total 0, for example).

`SolveStatus` is `Sat`, `Unsat`, `Timeout` or `Unknown`. `Sat` is reported as
soon as a solution exists, even when a limit stopped the search;
`stats.interrupted` tells whether the tree was exhausted (an enumeration or
an optimisation is complete only when it is `false`). `SolveStats` also has
`nodes`, `backtracks`, `solutions_found`, `wall_time_ms` and
`propagation_calls`.

A search call always unwinds the solver to the level it was called from, also
on panic, so a solver can be searched several times.

## Branching heuristics

Install with `Solver::set_branching(h)`. Without one, the solver assigns the
first unfixed integer variable its minimum value.

| Heuristic | Constructor | Variable selection | Value |
|-----------|-------------|--------------------|-------|
| `FirstFail` | `FirstFail` | smallest domain, ties by lowest `VarId` | min |
| `DomDeg` | `DomDeg::new(degrees: HashMap<VarId, usize>)` | smallest domain / degree | min |
| `DomWDeg` | `DomWDeg::from_scopes(solver.constraint_scopes())` or `DomWDeg::new()` + `register` | smallest domain / weighted degree; a propagator's weight grows each time it fails (via the solver's `on_failure` feedback) | min |
| `RandomVar` | `RandomVar::new(seed)` | uniformly random unfixed variable | min |
| `RandomVal<H>` | `RandomVal::new(inner, seed)` | the inner heuristic's choice | uniformly random value of the domain |
| `ImpactBased` | `ImpactBased::new()` | largest recorded impact (learned from `on_decision_impact`) | least-impact value |
| `StaticOrder` | `StaticOrder::new(vars, ValueOrder::Min \| Max \| Custom(fn))` | first unfixed variable of a fixed order, amortised O(1) per node | as `ValueOrder` |
| `SeqFirstFail`, `SeqCheapestInsertion`, `SeqRoutingInsertion` | see [sequence-variables.md](sequence-variables.md) | `SeqVar` insertions | |

The integer heuristics branch on integer variables only and return `None`
exactly when every integer variable is fixed; that is how a node is
recognised as a solution. A heuristic returning `None` while integer
variables are unfixed is a bug: `debug_assert!` in debug builds, status
`Unknown` in release. `StaticOrder` returns `None` once its listed variables
are fixed, so the list must cover every variable that needs a value.

Random heuristics use `SplitMix64` and are deterministic for a given seed.

```rust
use yanju_search::{DomWDeg, FirstFail, RandomVal, StaticOrder, ValueOrder};

s.set_branching(DomWDeg::from_scopes(s.constraint_scopes()));
s.set_branching(RandomVal::new(FirstFail, 42));
s.set_branching(StaticOrder::new(xs.clone(), ValueOrder::Max));
```

### Writing a heuristic

Implement `yanju_core::BranchingHeuristic<S>`:

```rust
fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision>;
```

Optional hooks (all default to no-ops; the solver never allocates to call
them): `on_failure(prop, decision)`, `wants_impacts()` +
`on_decision_impact(decision, impact)` (costs O(#int vars) per node, so
opt-in), and `on_restart()` (called by `Solver::notify_restart`, e.g. by
`RestartStrategy`). `next_decision` is called at every consistent node,
leaves included.

## Strategies

### DFS with a node limit

```rust
use yanju_search::DfsStrategy;
let r = DfsStrategy::with_node_limit(10_000).solve(&mut s);
```

The strategy's limit can only tighten the solver's own limit; the solver's
config is restored afterwards.

### Restarts

```rust
use yanju_search::RestartStrategy;
let r = RestartStrategy::luby(100).solve(&mut s);            // Luby × 100 nodes
let r = RestartStrategy::geometric(50, 1.5).solve(&mut s);   // limits grow by x1.5
```

Each run is bounded by the next node limit of the sequence and uses the
solver's current heuristic, so restarts only help with a randomised or
adaptive heuristic (`RandomVal`, `RandomVar`, `DomWDeg`, `ImpactBased`).
`Solver::notify_restart` is called between runs. The solver's node and time
limits are total budgets. After `max_restarts` runs (default
`RestartStrategy::DEFAULT_MAX_RESTARTS` = 10 000), or when the limit
sequence overflows, the strategy falls back to one plain DFS under the
remaining budget. Fields: `sequence`, `max_restarts`, `cancel`
(an `Arc<AtomicBool>`; when raised the strategy returns `Unknown` without
the fallback DFS).

### Large Neighbourhood Search

```rust
use yanju_search::{LnsNeighbourhood, LnsStrategy};

let mut lns = LnsStrategy::new(0.3, 200);        // destroy fraction, max iterations
lns.seed = 1;
lns.decision_vars = Some(xs.clone());            // release/fix only these
lns.neighbourhoods = vec![LnsNeighbourhood::Random, LnsNeighbourhood::ConstraintGraph];
let r = lns.solve(&mut s, obj);                  // minimise obj
let (r, proven_optimal) = lns.solve_with_proof(&mut s, obj);
```

1. A first solution is found with `solve()`.
2. Each iteration picks a neighbourhood by roulette wheel (weights updated
   from improvements), keeps every other candidate at its incumbent value,
   and repairs with `minimize_with_fixed(obj, kept, Some(incumbent))` under
   the repair node limit.
3. With `adaptive` (default `true`), neighbourhood sizes grow after a repair
   that exhausts its neighbourhood (`GROW` = 1.25) and shrink after one
   stopped by its limit (`SHRINK` = 1.1); repair limits follow
   `repair_node_limit × luby(k)` capped at `max_repair_scale` (default 16).
4. A repair with nothing fixed that proves `Unsat` proves the incumbent
   optimal and stops the loop.

| Neighbourhood | Releases |
|---------------|----------|
| `Random` | a uniformly random subset |
| `Block` | a contiguous block of the candidate order |
| `ConstraintGraph` | a region grown through constraint scopes, smallest constraints first |
| `ValueWindow` | candidates whose incumbent values form a contiguous window |
| `Custom(Arc<dyn Neighbourhood>)` | user-defined: implement `Neighbourhood::{name, relax}` |

`LnsNeighbourhood::defaults()` is the first four. LNS is incomplete: `Sat`
does not mean optimal (use `solve_with_proof`). The solver's limits are the
total budget; `LnsStrategy::new` panics unless `0 < destroy_fraction < 1`.

### Portfolio

```rust
use yanju_core::SolveConfig;
use yanju_search::{FirstFail, PortfolioSolver, RandomVal};

let r = PortfolioSolver::new(
    |i, _cfg: &SolveConfig| {
        let mut s = build_model();                      // a fresh solver per run
        s.set_branching(RandomVal::new(FirstFail, i as u64));
        s
    },
    vec![SolveConfig::default(); 4],
)
.threads(4)
.solve();
```

One solver per configuration is built and run on scoped OS threads
(`std::thread::scope`, at most `threads` at a time, default 4). The first
`Sat` or `Unsat` result wins and raises a shared cancel flag; the others stop
at their next node. If no run is definitive, the first result in
configuration order is returned. A panicking worker cancels the others; its
panic is re-raised unless another worker produced a definitive answer.

### AND/OR search

`and_or_search(&mut solver, &mut problem, root, &config)` runs an AND/OR
search with caching, branch and bound and a deadline on top of the manual
node API. The solver must already be at the root's state (root fix-point
propagated by the caller). The problem implements `AndOrProblem<S>` (choice variable per OR
node, an `Expansion` per value: a leaf cost or independent AND children,
cache key, solution combination). Costs must be non-negative when bound
pruning is on. `yanju-mining` uses it for optimal decision trees. See
[`and_or.rs`](../../crates/yanju-search/src/and_or.rs) and
[`tests/and_or_test.rs`](../../crates/yanju-search/tests/and_or_test.rs).

## Limits and interruption

| Mechanism | Set with | Effect |
|-----------|----------|--------|
| node limit | `SolveConfig::node_limit` | exact: at most that many nodes per search call (`Some(0)` opens none); status `Unknown` (or `Sat` with the best solution) |
| time limit | `SolveConfig::time_limit_ms` | per search call; checked between nodes and inside long fix-points; status `Timeout` (or `Sat`) |
| cancel flag | `Solver::set_cancel_flag(Arc<AtomicBool>)`, `clear_cancel_flag()` | raise from any thread; the search stops at the next node or within one revision of the fix-point; status `Unknown` (or `Sat`) |
| manual deadline | `Solver::set_deadline(Some(Instant))` | applies to `Solver::propagate` only |

Interruption inside a fix-point relies on
`ConsistencyAlgorithm::set_interrupt`: every built-in algorithm polls the
cancel flag at every revision and the clock at an adaptive interval (at most
`InterruptPoll::PERIOD` = 1024 revisions, about 1 ms). An interrupted search
never reports `Unsat`. After an interrupted `Solver::propagate`,
`Solver::interrupted()` returns the reason.

```rust
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};

let stop = Arc::new(AtomicBool::new(false));
s.set_cancel_flag(stop.clone());
// elsewhere: stop.store(true, Ordering::Relaxed);
```

Strategies (`DfsStrategy`, `RestartStrategy`, `LnsStrategy`) treat the
solver's limits as total budgets and restore the solver config on return.

## Observing the search

`Solver::set_observer(Box<dyn SearchObserver<S>>)` installs a passive
observer called at every push, pop, propagation, failure, solution and
snapshot; `yanju_trace::TraceObserver` records `.cptrace` traces with it. See
[tracing.md](tracing.md).

## Benchmarks

Comparison programs:

```bash
cargo run --release -p yanju-search --example heuristics_report -- [filter] [node_limit] [time_ms]
cargo run --release -p yanju-search --example lns_report -- [filter] [node_budget] [time_ms] [seeds]
cargo bench -p yanju-search
```

Results are collected in [`BENCHMARKS.md`](../../BENCHMARKS.md).

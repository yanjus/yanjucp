# Python bindings (`yanju`)

`yanju-py` (in `bindings/python/`) exposes the solver to Python as the package `yanju`. You build a model with a Python API, solve it on the native backend and read solutions, the objective and statistics. The model is the `CpModel` IR of [bridges.md](bridges.md): it has 33 constraint kinds, is validated and resource-limited, and round-trips through the JSON of the [web UI](web-ui.md).

## Install

```
pip install yanju
```

One abi3 wheel per platform covers CPython 3.10 and later (Linux x86_64 and aarch64, macOS x86_64 and arm64, Windows x86_64). Without a published wheel, build from source (below).

## A first model: n-queens

```python
import yanju

n = 8
m = yanju.Model()
q = m.int_vars(n, 0, n - 1, prefix="q")      # q0 .. q7, one column per row
m.all_different(q)
for i in range(n):
    for j in range(i + 1, n):
        m.not_equal(q[i], q[j], j - i)       # q[i] != q[j] + (j - i)
        m.not_equal(q[i], q[j], i - j)

r = m.solve()
print(r.status, r.values)                    # sat [0, 4, 7, 5, 2, 6, 1, 3]
print(len(m.solve_all()))                    # 92
```

An optimisation model:

```python
m = yanju.Model()
x, y = m.int_vars(2, 0, 5)
z = m.int_var(0, 10, "z")
m.all_different([x, y])
m.linear([1, 1], [x, y], 7)                  # x + y = 7
m.linear([2, 1, -1], [x, y, z], 0)           # 2x + y - z = 0
m.minimize(z)
r = m.solve()
print(r.objective, r.is_optimal, r.as_dict())    # 9 True {'x0': 2, 'x1': 5, 'z': 9}
```

## API overview

Everything is imported from `yanju`; the native module `yanju._yanju` is private.

**Constants**: `yanju.__version__`; `yanju.KINDS`, `yanju.HEURISTICS`, `yanju.CONSISTENCIES`, `yanju.ENGINES` (tuples of the constraint kinds, the heuristics, the consistency algorithms and the engines the native backend knows).

**`Model()`**
- Variables: `int_var(min, max, name=None)` (default name `x{index}`), `bool_var(name=None)`, `int_vars(n, min, max, prefix="x")` (names `{prefix}0` .. `{prefix}{n-1}`). They return `IntVar`s; `min > max` raises `InvalidModelError`.
- Constraints: `add(kind, vars, params=())` appends any IR kind as is; `vars` items are `IntVar`s of this model or `int` indices. The typed helpers below are one call to `add` each, with the layout of [web-ui.md](web-ui.md) (Constraint kinds). Shape errors and unknown kinds are reported by `validate()` and `solve*()`, not by `add`.
- Objective and search: `minimize(x)`, `maximize(x)`, `clear_objective()`, `set_search(heuristic=None, consistency=None, engine=None, branching=None)` (names are checked by `validate()`; `consistency` is the default algorithm of the binary relation helpers, `engine` the propagation engine).
- Read-only: `num_vars`, `num_constraints`, `vars`, `objective` (`None` or `(IntVar, "min" | "max")`).
- `validate(limits=None)`, `to_json()`, `Model.from_json(s)`, `copy()` (also `copy.copy` / `copy.deepcopy`).
- `solve(*, time_limit_ms=None, node_limit=None, limits=None) -> SolveResult` and `solve_all(*, max_solutions=None, time_limit_ms=None, node_limit=None, limits=None) -> AllSolutions`. All arguments are keyword-only. `solve_all` needs a model without objective and `max_solutions >= 1`.

**Typed helpers** (each returns `None`):

| Group | Helpers |
|-------|---------|
| Global | `all_different(xs, level="value")` (`"domain"` for domain consistency), `element(array, index, result)`, `table(xs, tuples)`, `negative_table(xs, tuples)`, `circuit(succ)`, `cumulative(starts, durations, demands, capacity)`, `disjunctive(starts, durations)` |
| Arithmetic | `linear(coeffs, xs, rhs)`, `sum(xs, rhs=0)`, `sliding_sequence(xs, q, lo, hi, values)`, `less_or_equal(x, y, c=0)`, `equal(x, y, c=0)`, `not_equal(x, y, c=0)` (`x <= y + c`, `x = y + c`, `x != y + c`), `absolute(x, y)`, `mul(x, y, z)`, `maximum(xs, y)`, `minimum(xs, y)` |
| Reified, Boolean | `is_equal(b, x, c)`, `is_less_or_equal(b, x, c)`, `is_equal_var(b, x, y)`, `is_less_or_equal_var(b, x, y)`, `or_(bs)`, `is_or(b, bs)` |
| n-ary tables (GAC) | `gac_table(xs, tuples, algo=None)`, `gac_negative_table(xs, tuples, algo=None)`: `algo` is `"CT"` (Compact-Table, the default), `"GAC3"`, `"GAC2001"`, `"GACSCHEMA"` (allowed tuples only; `validate` refuses it for the negative table) or `"STR2"` (STR-N for the negative table); names ignore case, `-` and `_` |
| Binary relations | `binary_table(x, y, pairs, algo=None)`, `binary_negative_table(x, y, pairs, algo=None)`, `binary_predicate(x, y, op, k=0, algo=None)`: `algo` is `"AC3"`, `"AC4"`, `"AC6"`, `"AC2001"` or `None` (the model default); `op` is `"=="`, `"!="`, `"<"`, `"<="` (`x op y + k`), `"|-|=="` or `"|-|!="` (`\|x - y\| op k`) |
| Structured | `element_2d(matrix, i, j, z)`, `lex_leq(xs, ys)`, `inverse(f, g)`, `regular(xs, n_states, initial, accepting, transitions)` (`transitions`: `(from, symbol, to)`), `bin_packing(items, sizes, loads)` |

Integers are anything with `__index__` (numpy integers included); `bool` is rejected with `TypeError` wherever an integer is expected. `Model` accepts and ignores constructor arguments, so a subclass can define its own `__init__`; `copy()`, `copy.copy` and `copy.deepcopy` keep the subclass and copy its instance attributes without calling `__init__`; the `IntVar`s of the source stored in those attributes are replaced by the same-index variables of the copy (anywhere inside containers for `deepcopy`; for `copy` in direct attributes and flat lists or tuples of them), so `self.xs = self.int_vars(...)` keeps working on a copy. Not supported by `copy` and `from_json`: subclasses that define `__slots__`, and a `__new__` override with required arguments. An `__index__` method that re-enters the model during a call on that model raises `RuntimeError` (the model is busy). `int_vars(n, ...)` raises `ValueError` when the batch would push the variable count past 2^32 - 1 (the size is otherwise limited at solve time by `limits`).

A helper raises `ValueError` for a mistake it sees locally (mismatched lengths, a tuple of the wrong length, a ragged matrix, a variable of another model).

**`IntVar`** (immutable): `index`, `name`, `min`, `max`; it works wherever an index is accepted (`__index__`). Equality and hash are by (model, index), so a variable of another model is never equal and is rejected by `add`.

**`SolveResult`**: `status` (`"sat"`, `"unsat"`, `"timeout"`, `"unknown"`), `values` (a tuple in variable order, or `None`), `objective`, `is_optimal`, `stats` (`nodes`, `backtracks`, `solutions_found`, `wall_time_ms`, `propagation_calls`, `interrupted`), `result[x]` (by `IntVar` or index; `LookupError` without a solution, `IndexError` out of range), `as_dict()`. A time limit gives `"timeout"` and a node limit gives `"unknown"`. `is_optimal` is true only with an objective, a solution and `stats["interrupted"] == False`.

**`AllSolutions`**: `solutions` (a tuple of tuples), `len()`, iteration and indexing (an index or a slice, as for a tuple), `status`, `stats` (`solutions_found` is the solver's count, so it is `max_solutions + 1` when truncated), `truncated` (`max_solutions` was reached) and `complete` (the list is every solution: not truncated and not interrupted).

The empty model solves to `"sat"` with `values == []`, and `solve_all()` gives one empty solution.

## Limits

`limits` of `validate`, `solve` and `solve_all` guards against models that would allocate a lot of memory. It is `None` (the defaults of `ModelLimits`), the string `"unlimited"` or a dict that overrides some fields by name:

```python
m.solve(limits={"max_vars": 1_000_000})
m.solve(limits="unlimited")
```

The fields are `max_vars`, `max_total_domain_bits`, `max_constraints`, `max_table_tuples`, `max_constraint_entries`, `max_gac_alldiff_values` and `max_binary_pairs` (see [bridges.md](bridges.md)). An unknown key, a negative value or another string raises `ValueError`; another type raises `TypeError`. Exceeding a limit raises `ResourceLimitError`.

## Errors

| Exception | Raised for |
|-----------|-----------|
| `YanjuError` | base class of the following |
| `InvalidModelError` (also a `ValueError`) | bad bounds, an index out of range, wrong constraint shape or parameters, unknown heuristic or consistency name, malformed JSON, `solve_all` with an objective |
| `UnsupportedFeatureError` | unknown constraint kind or heuristic (`.constraint`, `.backend`) |
| `ResourceLimitError` | the model exceeds the `limits` |
| `UnavailableError`, `SolverError` | backend unavailable; any other solver failure, including a panic (the interpreter is never aborted) |

The message is the display string of the Rust `BridgeError`. Python ints outside `i64` (parameters, bounds) or `u32` (indices) raise `OverflowError`; an object that is neither an `IntVar` nor an `int` in a variable list raises `TypeError`.

## GIL, threads and Ctrl-C

`solve` and `solve_all` check the model, clone it and build the solver while holding the GIL, then run the search on a worker thread with the GIL released: other Python threads keep running. Solving the same `Model` from several threads is allowed, each solve works on its own clone, and mutating the model during a solve (from another thread or a signal handler) is allowed too and does not affect the running solve.

The calling thread wakes up about every 50 ms to run Python signal handlers. Ctrl-C raises `KeyboardInterrupt`, the search stops within one propagator revision and the model can be solved again. v1 has no solution callback or trace; only the native backend is available (the wheel is built without the JVM and Gecode bridges).

## JSON

`m.to_json()` is the model JSON of the web UI (`/api/solve`); `Model.from_json(s)` reads it back (exact round trip). Malformed JSON raises `InvalidModelError`; the model is validated only when used.

## Building from source

```
cd bindings/python
python -m venv .venv && . .venv/bin/activate     # or: uv venv && . .venv/bin/activate
pip install maturin pytest
maturin develop --release                          # build and install in the venv
pytest tests -m "not slow"                         # fast tests
pytest tests -m slow                               # long solves, GIL, Ctrl-C
```

`bindings/python` is a workspace member but not a default member, so `cargo build` at the root skips it; `cargo build --workspace` includes it and needs a Python interpreter with its shared library. Inside a container, point `CARGO_TARGET_DIR` away from a `target/` that belongs to the host. CI (job `python`, and `.github/workflows/python-wheels.yml` for releases on a `py-v*` tag) runs the same steps and checks that `cargo tree -p yanju-py` has no `yanju-mining` (LGPL). The three licence files in `bindings/python/` are copies of those at the repository root; update them together.

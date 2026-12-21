# Web UI and HTTP API (`yanju-web`)

`yanju-web` is a local HTTP + WebSocket server around the native solver. It
serves a single-page UI (JSON model editor, form builder, trace debugger),
a JSON solve API, and a live stream of trace events. Source:
[`crates/yanju-web/src/main.rs`](../../crates/yanju-web/src/main.rs), frontend in
[`crates/yanju-web/static/`](../../crates/yanju-web/static/).

It is a single-user, local tool: it binds to loopback only, runs one solve at
a time, and accepts only declarative JSON models (no user code is compiled or
executed). For the trace event types and the `.cptrace` file format see
[tracing.md](tracing.md); for the other solver backends that accept the same
`CpModel` see [bridges.md](bridges.md).

## Launching

```sh
cargo run -p yanju-web                       # 127.0.0.1:8080
cargo run -p yanju-web -- --port 9000        # 127.0.0.1:9000
cargo run --release -p yanju-web -- --port 9000
```

Then open `http://127.0.0.1:8080/` (or the chosen port). The server prints
`yanju-web listening on <addr>` once bound. Ctrl-C, SIGTERM and SIGHUP exit
immediately, even during a solve.

The only command-line flag is `--port <N>`; any other argument is a startup
error (`usage: yanju-web [--port <N>]`). `--port` overrides the port of
`CP_WEB_ADDR`.

### Environment variables

All are read at startup; an invalid value is a startup error, reported before
any file is created.

| Variable | Default | Meaning |
|---|---|---|
| `CP_WEB_ADDR` | `127.0.0.1:8080` | Socket address to bind. Must be a loopback address (`127.0.0.1`, `[::1]`, ...); anything else is rejected. |
| `CP_WEB_TRACE_FILE` | unset: private temporary file | Path of the `.cptrace` sink (truncated at startup). The file enables `?since=` catch-up and the refill of events a slow WebSocket client lost. Unset: a fresh file `yanju-web-<pid>-<nanos>-<n>.cptrace` in the system temp dir, created with `create_new` and mode 0600, capped at 256 MiB unless `CP_WEB_TRACE_MAX_BYTES` is set; on Unix it is unlinked right after startup (the open descriptors keep the data), elsewhere it is removed on Ctrl-C / SIGTERM. If the temp dir is unwritable the server warns and runs without a file. Set to the empty string: no file at all (no catch-up, lost events cannot be recovered). On Windows, `set X=` (cmd) and `$env:X=''` (PowerShell) delete the variable instead of emptying it. |
| `CP_WEB_TRACE_MAX_BYTES` | 1 GiB (`1073741824`); 256 MiB for the temporary file | Maximum `.cptrace` size, header and framing included. Positive integer. Once reached, writing stops (the file stays a valid prefix); live streaming and the ring buffer continue and each client gets one `trace_file_full` frame. |
| `CP_WEB_CATCHUP_MAX` | `100000` | Maximum number of events replayed from the file to one client per catch-up or refill. Non-negative integer. Beyond it a `truncated` frame reports the skipped step range. |
| `CP_WEB_SNAPSHOT_MEM_BYTES` | 256 MiB (`268435456`) | In-memory budget of replay snapshots (`Tracer::set_snapshot_memory_budget`). Positive integer. |
| `CP_WEB_SNAPSHOT_SPILL_MAX_BYTES` | 1 GiB | Snapshots over the memory budget are spilled to a private file in the system temp dir up to this size. `0` disables spilling: the oldest snapshots are evicted instead. |

Example with an explicit trace file:

```sh
CP_WEB_TRACE_FILE=/tmp/run.cptrace CP_WEB_TRACE_MAX_BYTES=104857600 \
  cargo run --release -p yanju-web -- --port 9000
```

The trace file can be read afterwards with `yanju_trace::read_cptrace` (see
[tracing.md](tracing.md#reading-cptrace-files)), as long as the server did not
unlink it (only the temporary file is unlinked).

## Security model

- **Loopback only.** Startup fails for a non-loopback `CP_WEB_ADDR`.
- **Host check (anti DNS rebinding).** Every request carrying a `Host` header
  must name `127.0.0.1:<port>`, `localhost:<port>` or `[::1]:<port>` with the
  bound port (case-insensitive); otherwise `403 {"error":"invalid Host header"}`.
- **Origin check (anti CSRF / cross-site WebSocket hijacking).** WebSocket
  upgrades and every request other than GET/HEAD/OPTIONS that carry an
  `Origin` header must have an `http://` or `https://` origin with one of the
  loopback authorities above; otherwise `403 {"error":"invalid Origin header"}`.
  A missing `Origin` (curl, native clients) is allowed.
- **Static assets** are embedded in the binary and served with
  `Cache-Control: no-cache`, `X-Content-Type-Options: nosniff` and a strict
  Content Security Policy (`default-src 'self'`, no inline scripts or styles,
  `connect-src 'self' ws://127.0.0.1:* ws://localhost:*`,
  `frame-ancestors 'none'`). The UI loads nothing from the network.

## Routes

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | - | `200 {"status":"ok"}` |
| POST | `/api/solve` | `{"model": CpModel, "config": {...}}`, at most 1 MiB | `200` solve result, see below |
| POST | `/api/validate` | `{"model": CpModel}` or a bare `CpModel`, at most 1 MiB | `200 {"ok":true}` or `422 {"error": ...}` |
| GET | `/api/kinds` | - | `200 {"kinds":[...], "heuristics":[...], "consistency":[...], "engines":[...]}` |
| GET | `/trace/stream` | WebSocket upgrade, optional `?since=<step>` | JSON text frames, see [Trace streaming](#trace-streaming) |
| GET | `/trace/snapshot` | - | `200` JSON array of the events in the tracer ring buffer (the last 1000) |
| POST | `/trace/enable` | - | `200`, empty body; the shared tracer records again |
| POST | `/trace/disable` | - | `200`, empty body; the shared tracer drops every event until re-enabled |
| GET | `/`, `/app.js`, `/replay.js`, `/tree.js`, `/app.css` | - | the embedded UI |

### `POST /api/solve`

Request body:

```json
{
  "model": { "vars": [...], "constraints": [...], "objective": null, "search": {...} },
  "config": {
    "time_limit_ms": 10000,
    "node_limit": 50000,
    "all_solutions": false,
    "max_solutions": 1000,
    "trace": { "domain_events": true, "snapshot_interval": 100 }
  }
}
```

`config` and all its fields are optional.

| Field | Default | Meaning |
|---|---|---|
| `time_limit_ms` | `10000` | Wall-clock limit, clamped to `60000`. Enforced by a watchdog that raises the solver's cancel flag, which is polled on every propagator revision, so even one long fix-point stops. |
| `node_limit` | none | Search node limit. |
| `all_solutions` | `false` | Enumerate solutions instead of returning one (or the optimum). |
| `max_solutions` | `1000` | Solution cap in all-solutions mode, clamped to `10000` and to `2_000_000 / number_of_model_vars` (at least 1). The effective value is echoed back. |
| `trace` | absent: no tracing | Present: the solve is recorded into the server's shared tracer and streamed to `/trace/stream` clients. |
| `trace.domain_events` | `true` | Per-value `DomainPruned` / `VarAssigned` events; required for replay and snapshots. |
| `trace.snapshot_interval` | none | Take a replay snapshot every N nodes; absent or `0`: none. |

Response (`200`, `Content-Type: application/json`):

| Field | Type | Meaning |
|---|---|---|
| `status` | string | `"Sat"`, `"Unsat"`, `"Timeout"` or `"Unknown"`. A watchdog stop is reported as `Timeout`. |
| `solutions` | `[[i64]]` | One row per solution, one value per model variable in `vars` order. At most one row unless `all_solutions`. |
| `objective` | `i64` or `null` | Best objective value (single-solve mode with an objective); always `null` in all-solutions mode. |
| `stats` | object | `SolveStats`: `nodes`, `backtracks`, `solutions_found`, `wall_time_ms`, `propagation_calls`, `interrupted`. |
| `truncated` | bool | All-solutions mode stopped at `max_solutions`. |
| `optimal` | bool | `true` only with an objective, a solution, and a search that finished without hitting the time or node limit (a limit hit reports `false`, conservatively). |
| `max_solutions` | int | Effective solution cap. |
| `trace` | object or `null` | `{"first_step", "last_step"}`: the tracer steps (inclusive) this solve produced; `null` without `config.trace`. |

Errors are JSON `{"error": "<message>"}` except where noted:

| Status | When |
|---|---|
| `422` | Body is not valid JSON for the request shape; the model fails structural validation; a constraint kind is not supported by the native backend; the model exceeds `ModelLimits::default()` (see [Limits](#model-limits)). Checked before the solve gate is taken. |
| `413` | Body larger than 1 MiB (plain-text body from Axum, not JSON). |
| `409` | Another solve is running (`"another solve is already running"`). One solve at a time; the gate is held until the solver thread finishes, even if the client disconnected. |
| `500` | The solver panicked (`"solver panicked"`) or an internal backend error. |
| `403` | Host / Origin check failed (see [Security model](#security-model)). |

### `POST /api/validate`

Runs the same checks as `/api/solve` (resource limits, structure, native
capabilities) without solving and without taking the solve gate. Used by the
editor for live validation.

### `GET /api/kinds`

Returns the constraint kinds the native backend accepts, each as
`{"kind", "form", "vars_doc", "params_doc", "params_example"}` (`form` selects
the builder's parameter widget), plus `"heuristics"` (the `KNOWN_HEURISTICS`
list), `"consistency"` (the `KNOWN_CONSISTENCY` list) and `"engines"` (the `KNOWN_ENGINES` list).

## The `CpModel` JSON format

Defined in
[`crates/yanju-bridges/src/model.rs`](../../crates/yanju-bridges/src/model.rs).
All four top-level fields are required; `objective` may be `null`.

```json
{
  "vars":        [ { "name": "x", "min": 0, "max": 9 } ],
  "constraints": [ { "kind": "AllDifferent", "vars": [0, 1], "params": [] } ],
  "objective":   { "var": 2, "minimize": true },
  "search":      { "branching": [], "heuristic": "FirstFail", "consistency": "AC3" }
}
```

| Type | Fields |
|---|---|
| `VarSpec` | `name: string`, `min: i64`, `max: i64`. The domain is the range `[min, max]`; `min > max` is invalid. Variable *i* is referenced by its index in `vars`. |
| `ConstraintSpec` | `kind: string`, `vars: [u32]` (indices into `vars`, non-empty), `params: [i64]` (layout per kind, below). |
| `ObjectiveSpec` | `var: u32`, `minimize: bool` (`false` maximizes). |
| `SearchSpec` | `branching: [u32]`, `heuristic: string or null`, `consistency: string` (optional field), `engine: string` (optional field). |

`SearchSpec` on the native backend:

- `heuristic`: one of `InputOrder` (first unfixed variable, min value; also
  the default for `null`), `FirstFail`, `DomDeg`, `DomWDeg`, `RandomVar`,
  `RandomVal`, `ImpactBased`. `RandomVar` / `RandomVal` use a fixed seed. See
  [search.md](search.md).
- `consistency`: the default algorithm of the binary relation kinds: `AC3`, `AC4`, `AC6` or `AC2001` (default when absent);
  case-insensitive, `-` and `_` ignored (`"ac-2001"` is accepted). No effect on a model without binary kinds.
- `engine`: `Queue` (default when absent), `Simple`, `Event`, `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep` or `ArcNetwork`; same name matching. Native backend only.
- `branching`: validated (indices must exist) but **ignored** by the native
  backend, which branches on all variables.

### Constraint kinds

Every kind accepted by the native backend. *n* is `vars.len()`. Kinds not in
this table (including `SequenceVar`, which passes structural validation) are
rejected with `422` and the message "constraint `<kind>` is not supported by backend `native`".

| Kind | `vars` | `params` | Meaning |
|---|---|---|---|
| `AllDifferent` | >= 1 var | `[]` or `[0]`: value elimination (default); `[1]`: domain consistency (Régin, traced as `AllDifferentGac`) | Pairwise different. |
| `Element` | exactly 2: `[index, result]` | the array, non-empty | `result = array[index]`. |
| `Table` | the scope (arity *n*) | flattened allowed tuples, length a multiple of *n*; none = always false | The scope's tuple is one of the listed ones (Compact-Table). |
| `NegativeTable` | the scope (arity *n*) | flattened forbidden tuples, length a multiple of *n*; none = always true | The scope's tuple is none of the listed ones. |
| `Circuit` | successor variables, >= 1 | none | The successors form a single Hamiltonian circuit. |
| `Cumulative` | task starts (*n*) | `[capacity, d_1..d_n, r_1..r_n]`, all >= 0 | Resource usage of tasks (duration *d*, demand *r*) never exceeds capacity. |
| `Disjunctive` | task starts (*n*) | *n* durations, all >= 0 | Tasks do not overlap (unary resource: edge finding, not-first/not-last, precedences). |
| `Linear` | terms `x_1..x_n` | `[c_1..c_n, rhs]` | `sum(c_i * x_i) = rhs`. |
| `Sum` | terms | `[]` (rhs 0) or `[rhs]` | `sum(x_i) = rhs`. |
| `SlidingSequence` | sequence `x_1..x_n` | `[q, min, max, v_1..]`, `1 <= q <= n`, `min <= max` | Every window of `q` consecutive variables has between `min` and `max` variables taking a value in `{v_1..}` (one `Among` per window). |
| `LessOrEqual` | exactly 2: `[x, y]` | `[]` or `[c]` (default 0) | `x <= y + c`. |
| `Equal` | exactly 2: `[x, y]` | `[]` or `[c]` (default 0) | `x = y + c`. |
| `NotEqual` | exactly 2: `[x, y]` | `[]` or `[c]` (default 0) | `x != y + c`. |
| `Absolute` | exactly 2: `[x, y]` | none | `y = abs(x)`. |
| `Mul` | exactly 3: `[x, y, z]` | none | `z = x * y` (interval reasoning). |
| `Maximum` | `[x_1.., y]`, >= 2 | none | `y = max(x_i)`. |
| `Minimum` | `[x_1.., y]`, >= 2 | none | `y = min(x_i)`. |
| `IsEqual` | exactly 2: `[b, x]` | `[c]` | `b = 1` iff `x = c`; `b` in {0, 1}. |
| `IsLessOrEqual` | exactly 2: `[b, x]` | `[c]` | `b = 1` iff `x <= c`; `b` in {0, 1}. |
| `IsEqualVar` | exactly 3: `[b, x, y]` | none | `b = 1` iff `x = y`. |
| `IsLessOrEqualVar` | exactly 3: `[b, x, y]` | none | `b = 1` iff `x <= y`. |
| `Or` | Booleans `[b_1..]` | none | At least one `b_i` is 1 (all in {0, 1}). |
| `IsOr` | `[b, b_1..]`, >= 2 | none | `b = 1` iff some `b_i` is 1 (all in {0, 1}). |
| `Element2D` | exactly 3: `[i, j, z]` | `[rows, cols, m_00, m_01, ..]` row-major, `rows, cols >= 1`, exactly `rows * cols` entries | `z = m[i][j]` (posted as a `Table` over `(i, j, z)`). |
| `LexLeq` | `[x_1..x_n, y_1..y_n]`, even count | none | `x <=lex y`. |
| `Inverse` | `[f_1..f_n, g_1..g_n]`, even count | none | `f[i] = j` iff `g[j] = i` (0-based). |
| `Regular` | the word `[x_1..x_n]` | `[states, initial, k, acc_1..acc_k, (from, symbol, to)..]`, states in `0..states`, `0 <= initial < states` | The word is accepted by the automaton (may be non-deterministic). |
| `BinPacking` | `[items_1..items_n, loads_1..loads_m]`, `m >= 1` | the *n* item sizes, all >= 0 | Item *i* goes to bin `items_i` in `0..m`; `loads_b` is the total size in bin *b*. The number of items is `params.len()`. |
| `BinaryTable` | exactly 2 distinct: `[x, y]` | `[algo, a1, b1, a2, b2, ..]` (odd length; no pairs = infeasible) | `(x, y)` is one of the pairs. `algo`: 0 = the model default (`search.consistency`), 1 = AC3, 2 = AC4, 3 = AC6, 4 = AC2001. |
| `BinaryNegativeTable` | exactly 2 distinct: `[x, y]` | `[algo, a1, b1, ..]` (odd length; no pairs = no restriction) | `(x, y)` is none of the pairs. |
| `BinaryPredicate` | exactly 2 distinct: `[x, y]` | `[algo, op, k]` | `op` 0: `x = y + k`; 1: `x != y + k`; 2: `x < y + k`; 3: `x <= y + k`; 4: `\|x - y\| = k`; 5: `\|x - y\| != k`. |
| `GacTable` | >= 2 distinct: the scope | `[algo, t1.., t2.., ..]` (length `1 + k * arity`; no tuple = infeasible) | The scope takes one of the `k` tuples. `algo`: 0 = Compact-Table, 1 = GAC3, 2 = GAC2001, 3 = GACSCHEMA, 4 = STR2. |
| `GacNegativeTable` | >= 2 distinct: the scope | `[algo, t1.., t2.., ..]` (length `1 + k * arity`; no tuple = no restriction) | The scope takes none of the `k` tuples. `algo`: 0 = Compact-Table, 1 = GAC3, 2 = GAC2001, 4 = STR-N (3 is invalid). |

GAC3 and GAC2001 refuse a hull-size product above 2^20 (or `Last` storage above 2^24 words) with a resource-limit error; use 0 (Compact-Table) or 4 for large tables. GACSCHEMA over a forbidden table is not available here.

Validation also checks that every index in `vars`, `objective.var` and
`search.branching` exists, and that `heuristic` / `consistency` / `engine` are known
names.

### Model limits

`/api/solve` and `/api/validate` apply `ModelLimits::default()`; exceeding one
is a `422` with a `model exceeds resource limit: ...` message.

| Limit | Default | Counts |
|---|---|---|
| `max_vars` | 100 000 | model variables |
| `max_total_domain_bits` | 2^26 | sum of `max - min + 1` over all variables, plus `(n + 1) * states` per `Regular` |
| `max_constraints` | 100 000 | constraints |
| `max_table_tuples` | 1 000 000 | tuples over all `Table` and `NegativeTable` |
| `max_constraint_entries` | 4 000 000 | total `vars` + `params` entries over all constraints |
| `max_gac_alldiff_values` | 2^20 | value-graph size summed over `AllDifferent` with `params` `[1]` |

### Worked example

A small optimisation model: `x != y`, `x + y = 7`, `z = 2x + y`, minimise `z`.

```json
{
  "model": {
    "vars": [
      {"name": "x", "min": 0, "max": 5},
      {"name": "y", "min": 0, "max": 5},
      {"name": "z", "min": 0, "max": 10}
    ],
    "constraints": [
      {"kind": "AllDifferent", "vars": [0, 1], "params": []},
      {"kind": "Linear", "vars": [0, 1], "params": [1, 1, 7]},
      {"kind": "Linear", "vars": [0, 1, 2], "params": [2, 1, -1, 0]}
    ],
    "objective": {"var": 2, "minimize": true},
    "search": {"branching": [], "heuristic": "FirstFail", "consistency": "AC3"}
  },
  "config": {"time_limit_ms": 5000, "trace": {"domain_events": true}}
}
```

```sh
curl -s -X POST -H 'Content-Type: application/json' \
  --data @solve.json http://127.0.0.1:8080/api/solve
```

Response (wall time varies):

```json
{"status":"Sat","solutions":[[2,5,9]],"objective":9,
 "stats":{"nodes":3,"backtracks":2,"solutions_found":1,"wall_time_ms":0,
          "propagation_calls":3,"interrupted":false},
 "truncated":false,"optimal":true,"max_solutions":1000,
 "trace":{"first_step":0,"last_step":35}}
```

With `"objective": null` and `"config": {"all_solutions": true, "max_solutions": 10}`
the same model returns `"solutions": [[2,5,9],[3,4,10]]`.

## Browser UI

The page at `/` has three tabs. It is vanilla ES modules: `app.js` (UI),
`replay.js` (client-side replay cursor and timeline), `tree.js` (search-tree
builder and layout).

### Editor

- A textarea holding a JSON `CpModel` (the `model` part of `/api/solve`), with
  a line-number gutter. It edits JSON, not Rust source.
- **Templates**: n-queens (parameter *n*, 1 to 200), pigeonhole (unsat),
  a `Cumulative` scheduling model minimising the sum of starts, a 3x3 magic
  square, and a `Table` model maximising `z`. **Format** pretty-prints the JSON.
- **Live validation**: 400 ms after the last keystroke the model is posted to
  `/api/validate`; JSON syntax errors are reported locally with their position.
- **Run configuration**: time limit, node limit, all solutions, max solutions,
  Trace (sends `config.trace`), Domain events, snapshot interval. **Run** posts
  to `/api/solve`.
- **Results**: status badge, objective, `optimal` badge, truncation warning, the
  traced step range, the `stats`, and a solution table with variable names
  (200 rows at a time, "Show more").

### Builder

A form that generates JSON into the editor (one way: editing the JSON later
does not update the form). Add variables (name, min, max); add constraints by
picking a kind from `/api/kinds` (its `vars_doc` / `params_doc` are shown), an
ordered scope and parameters in a kind-specific widget; set an objective
(none / minimise / maximise), heuristic, consistency and an optional branching
order. **Generate JSON into editor** writes the model.

### Debugger

Consumes `/trace/stream` and shows the traced solves.

- **Connection**: on page load the UI connects without `since` (live events
  only). On disconnect it reconnects with exponential backoff (0.5 s doubling
  to 10 s) and `?since=<last step received>`, so nothing is missed while the
  server's trace file can supply it. The header pill shows the state.
- **Reconnect from step 0** clears the view, takes step 0 from
  `/trace/snapshot` (since `since=0` replays steps > 0 only) and reconnects
  with `?since=0`, replaying the whole trace file.
- **Load buffered (last 1000)** merges the ring buffer from `/trace/snapshot`.
- **Clear** empties the client state. Events are deduplicated by step.
- **Solves**: one group per `SearchStarted` (plus an implicit group when the
  client joined mid-search), labelled with the `/api/solve` run it belongs to
  (matched by the response's `trace` range), status, nodes, solutions, failures.
- **Step scrubber**: slider and buttons (first, -100, previous, next, +100,
  last) over the events of the selected solve. For the selected event it shows
  the decision path, the assignments with their depth, and the bounds and
  pruned values per variable. Replay is computed client-side by `Timeline`
  (checkpoints every 2000 events); an inconsistency (for example after a gap)
  is reported with the event index where replay stopped.
- **Search tree**: SVG, green for solutions, red for failures. Click or Enter
  jumps to a node; Shift+click or Space collapses / expands it. At most 5000
  nodes are drawn per client.
- **Event log**: virtualised list filterable by event type and variable,
  with a "follow" toggle.
- The client stores at most 400 000 events; beyond that it stops recording and
  says so.
- Server notice frames (below) are shown as banners; `lagged` frames are
  aggregated into one line.

## Trace streaming

`GET /trace/stream` upgrades to a WebSocket. Every frame is a JSON text
message: either one trace event, or one notice object.

Trace events use serde's externally tagged form, with `VarId` as a bare
integer:

```json
{"SearchPushRemove":{"depth":1,"decision_var":0,"decision_value":2,"step":31}}
{"PropagationFinished":{"propagator_name":"WeightedSum","result":"Failure","step":33}}
{"SearchEnded":{"step":35,"status":"Sat"}}
```

The event variants are listed in [tracing.md](tracing.md#trace-events). In
traces from `/api/solve`, model variable *i* is `VarId(i)`; helper variables
created by the translation (constants, negated objective, window counters)
have ids >= the number of model variables and should be ignored.

### Catch-up with `?since=`

`?since=N` first replays, from the `.cptrace` file, every event with
`step > N`, then continues live. The server subscribes to the live channel
before reading the file, and tracks the next step owed to each client, so
there are no duplicates and no gaps at the handover. When a client falls
behind the live broadcast (channel capacity 256 events), the missing steps are
refilled from the file the same way. At most `CP_WEB_CATCHUP_MAX` events are
replayed per catch-up or refill.

### Notice frames

| Frame | Meaning |
|---|---|
| `{"lagged": n}` | Exactly `n` events were missed and the file cannot supply them (no trace file, file full, or write failure). Events already replayed are never counted. |
| `{"truncated": {"cap", "skipped_from_step", "skipped_to_step"}}` | A catch-up or refill hit `CP_WEB_CATCHUP_MAX`; the events in that step range were not sent. |
| `{"catchup_error": "..."}` | `since` (or a refill) without a trace file (`"no trace file configured"`), or a read / corruption error. Later gaps are reported as `lagged`. |
| `{"trace_file_full": {"max_bytes", "at_step"}}` | Sent once per client when the file cap was reached. `at_step` is the first step missing from the file; catch-up can no longer supply steps >= `at_step`. Live streaming continues. |
| `{"snapshot_spill": {"memory_budget", "spilled", "disk_bytes", "exhausted", "error"}}` | Sent once when replay snapshots first overflow the memory budget to disk, and once more when the spill file is full or failed (`exhausted: true`; the oldest snapshots are then evicted). |

Notices are checked on connect, every 64 steps, and on each ping tick. The
server pings every 30 s and closes a client that sent nothing for 90 s, or
whose socket does not accept a frame within 90 s.

## Limits summary

| Item | Limit |
|---|---|
| Request body (`/api/solve`, `/api/validate`) | 1 MiB |
| Concurrent solves | 1 (`409` otherwise) |
| Time limit | default 10 s, max 60 s |
| Solutions per response | default 1000, max 10 000, and `solutions x vars <= 2 000 000` |
| Model size | `ModelLimits::default()` (see above) |
| Ring buffer (`/trace/snapshot`) | last 1000 events |
| Trace file | 1 GiB (explicit file) / 256 MiB (temporary file), `CP_WEB_TRACE_MAX_BYTES` |
| Catch-up per client | 100 000 events, `CP_WEB_CATCHUP_MAX` |
| WebSocket idle timeout | 90 s (ping every 30 s) |
| UI client | 400 000 events stored, 5000 tree nodes drawn |

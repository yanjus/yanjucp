# Tracing, `.cptrace` files and replay (`yanju-trace`)

`yanju-trace` records a search as a stream of [`TraceEvent`](#trace-events)s.
A [`Tracer`](#tracer) stamps each event with a consecutive step number, keeps
the most recent events in a ring buffer, broadcasts them to live subscribers
(the [web debugger](web-ui.md#trace-streaming)) and can append them to a
`.cptrace` file. A [`TraceObserver`](#traceobserver) connects a
`yanju_core::Solver` to a tracer. Recorded traces can be
[replayed](#replay) from the root or from stored snapshots.

Source: [`crates/yanju-trace/src/`](../../crates/yanju-trace/src/)
(`lib.rs`, `events.rs`, `observer.rs`, `snapshot.rs`); end-to-end tests in
[`crates/yanju-trace/tests/solver_trace.rs`](../../crates/yanju-trace/tests/solver_trace.rs).

## Example

Solve 6-queens with a `TraceObserver` writing to a `.cptrace` file, read the
file back, and replay it from the root and from a snapshot. Dependencies:
`yanju-core`, `yanju-propagators`, `yanju-search`, `yanju-trace`. The model
is the one of
[`crates/yanju-apps/examples/n_queens.rs`](../../crates/yanju-apps/examples/n_queens.rs).

```rust
use std::sync::{Arc, Mutex};
use yanju_core::{
    domain::Domain,
    solver::{SolveStatus, Solver},
    state::TrailingStateManager,
    variables::PropId,
};
use yanju_propagators::{AllDifferent, WeightedSum};
use yanju_search::heuristics::FirstFail;
use yanju_trace::{
    read_cptrace, replay_from, ReplayCursor, ReplayState, TraceEvent, TraceObserver, Tracer,
};

fn main() {
    // 1. A tracer that also writes every event to a .cptrace file.
    let path = std::env::temp_dir().join("queens6.cptrace");
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));

    // 2. A small model: 6-queens (AllDifferent on rows and both diagonals).
    let n = 6i64;
    let mut solver = Solver::<TrailingStateManager>::new();
    let q: Vec<_> = (0..n).map(|_| solver.add_int_var(Domain::from_range(0, n - 1))).collect();
    let d1: Vec<_> = (0..n).map(|i| solver.add_int_var(Domain::from_range(i, n - 1 + i))).collect();
    let d2: Vec<_> = (0..n).map(|i| solver.add_int_var(Domain::from_range(-i, n - 1 - i))).collect();
    let mut next = 0u32;
    let mut pid = || {
        next += 1;
        PropId(next - 1)
    };
    solver.add_constraint(AllDifferent::new(pid(), q.clone()));
    solver.add_constraint(AllDifferent::new(pid(), d1.clone()));
    solver.add_constraint(AllDifferent::new(pid(), d2.clone()));
    for i in 0..n as usize {
        let off = i as i64;
        solver.add_constraint(WeightedSum::new(pid(), vec![q[i], d1[i]], vec![1, -1], -off));
        solver.add_constraint(WeightedSum::new(pid(), vec![q[i], d2[i]], vec![1, -1], off));
    }
    solver.set_branching(FirstFail);

    // 3. Attach the observer: a replay snapshot every 2 nodes.
    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer)).with_snapshot_interval(2),
    ));
    let res = solver.solve();
    assert_eq!(res.status, SolveStatus::Sat);
    drop(solver.clear_observer()); // already flushed at SearchEnded

    // 4. Read the file back: steps are consecutive from 0.
    let events = read_cptrace(&path).unwrap();
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.step(), i as u64);
    }
    println!("{} events, {} nodes", events.len(), res.stats.nodes);

    // 5. Replay from the root: the final state is the solution.
    let mut cur = ReplayCursor::new(ReplayState::default());
    for ev in &events {
        cur.apply(ev).expect("consistent trace");
    }
    let sol = res.solution.unwrap();
    for x in &q {
        assert_eq!(cur.state.assigned.get(x), Some(&sol[x]));
    }

    // 6. Replay from the first snapshot to the end of the search call.
    let first = events.iter().find_map(|e| match e {
        TraceEvent::SnapshotTaken { snapshot_id, .. } => Some(*snapshot_id),
        _ => None,
    });
    if let Some(id) = first {
        let t = tracer.lock().unwrap();
        let end = replay_from(t.snapshots(), id).run(&events).unwrap();
        println!("replayed from snapshot {id}: depth {}", end.depth);
    }
    let _ = std::fs::remove_file(path);
}
```

It prints `329 events, 20 nodes` and `replayed from snapshot 0: depth 5`.
The integration test `solver_trace.rs` checks the same properties in more
depth (every snapshot equals the replayed state at its step, `solve_all` and
`minimize` traces, multi-call traces).

## Trace events

`TraceEvent` ([`events.rs`](../../crates/yanju-trace/src/events.rs)) is a
serde enum. Every variant carries `step: u64`, overwritten by
`Tracer::record`; `TraceEvent::step()` and `set_step()` access it. `VarId` is
`yanju_core::VarId(u32)`.

| Variant | Fields | Emitted by `TraceObserver` when |
|---|---|---|
| `DomainPruned` | `var`, `value` | a value is removed from a domain (domain events on) |
| `VarAssigned` | `var`, `value` | a variable becomes fixed (domain events on) |
| `MinUpdated` | `var`, `old_min`, `new_min` | never (available to other producers; replay checks it) |
| `MaxUpdated` | `var`, `old_max`, `new_max` | never (as above) |
| `PropagationStarted` | `propagator_name` | a node's fix-point starts; name `"fix_point"` (propagation events on) |
| `PropagationFinished` | `propagator_name`, `result: PropagResultTag` | a fix-point ends with `Changed` / `NoChange` (propagation events on, name `"fix_point"`); always on failure, with `result: Failure` and the failing propagator's `name()`, `"fix_point"` if unknown, `"decision"` or `"objective_cut"` |
| `SearchPush` | `depth`, `decision_var`, `decision_value` | an assignment decision `x = v` descends to `depth` |
| `SearchPushRemove` | `depth`, `decision_var`, `decision_value` | a removal decision `x != v` (typically a refutation) |
| `SearchPop` | `depth` | backtrack; `depth` is the depth being left |
| `SolutionFound` | `objective: Option<i64>` | a solution is found |
| `SnapshotTaken` | `snapshot_id`, `depth` | a replay snapshot was stored |
| `SnapshotSkipped` | `depth`, `reason` | a snapshot was refused (too large, allocation or spill failure) |
| `SearchStarted` | - | a search call (`solve`, `solve_all`, `minimize`, ...) starts |
| `SearchEnded` | `status` | a search call ends; `status` is the `Debug` form of `SolveStatus` (`"Sat"`, `"Unsat"`, `"Timeout"`, `"Unknown"`) |

`PropagResultTag` is `Changed | NoChange | Failure`.

Structured-variable decisions (`DecisionKind::Refine` / `Refute`) are traced as
`SearchPush` / `SearchPushRemove`: there is no dedicated event. With domain
events on, a `SearchPush` is followed by `VarAssigned` and a
`SearchPushRemove` by `DomainPruned` for the decision variable, unless the
node failed while applying it. No `SearchPop` is emitted for the solver's
cleanup unwind after the search stops, so replaying a trace ends in the state
where the search stopped (for `solve()`, the solution).

The variant order is part of the `.cptrace` format (bincode stores the
variant index): `SearchStarted`, `SearchEnded` and `SearchPushRemove` were
appended after the first eleven, which keep their indices, so older files
still decode.

## Tracer

```rust
pub type SharedTracer = Arc<Mutex<Tracer>>;
pub fn new_shared_tracer() -> SharedTracer;
```

| Method | Effect |
|---|---|
| `Tracer::new()` | Ring buffer of 1000 events, broadcast capacity 256, no file, snapshot spill to the system temp dir (1 GiB). Enabled. |
| `Tracer::with_file(path)` | As `new`, plus a `.cptrace` sink; the file is created or truncated and the header written. |
| `Tracer::with_open_file(file)` | As `with_file` on an already-opened, empty file (e.g. created with `create_new` and restricted permissions). |
| `record(event)` | Stamp the next step, push to the ring buffer, append to the file, broadcast. No-op while disabled (the step does not advance). |
| `enable()`, `disable()`, `is_enabled()` | Toggle recording. While disabled, `take_snapshot` also stores nothing. |
| `step()` | Next step to be assigned (= number of events recorded). |
| `subscribe()` | A `tokio::sync::broadcast::Receiver<TraceEvent>` of all future events. A receiver more than the channel capacity behind gets `RecvError::Lagged`. |
| `set_broadcast_capacity(n)` | Replace the channel (min 1, default 256). Existing subscribers are disconnected: call it before `subscribe`. |
| `buffer()`, `drain_events()` | The ring buffer (`SnapshotBuffer`, last 1000 events; `events()` returns them oldest first), or drain it. |
| `flush()` | Flush the buffered file sink. |
| `set_max_file_bytes(Option<u64>)` | Cap the file size (header and framing included). The first event that would exceed it, and every later one, is left out: the file stays a valid prefix; ring buffer and broadcast continue. |
| `file_bytes()`, `file_full()`, `file_full_at()` | Bytes written; whether the cap stopped the sink; step of the first event left out by the cap. |
| `file_missing_from()` | Step of the first event missing from the file for any reason (cap or write failure). |
| `file_offset_at_or_before(step)` | Byte offset of a record boundary at or before `step`'s record (one index entry per 4096 records; 0 = from the header), for `scan_cptrace_file_from`. |
| `take_snapshot(depth, bytes)`, `take_replay_snapshot(&ReplayState)` | Store a snapshot and record `SnapshotTaken` (returns the id), or record `SnapshotSkipped` and return `None`. |
| `set_max_snapshot_bytes(Option<usize>)` | Refuse snapshots larger than this (reported as `SnapshotSkipped`). |
| `set_snapshot_capacity(n)` | Keep at most `n` snapshots (min 1, default 1000); the oldest are evicted. |
| `set_snapshot_memory_budget(bytes)` | In-memory budget of snapshot payloads (default `DEFAULT_MAX_TOTAL_BYTES` = 256 MiB). Applies immediately. |
| `set_snapshot_spill(Option<SpillConfig>)` | Where over-budget snapshots go: `Some(SpillConfig { dir, max_disk_bytes })` (default `SpillConfig::temp()`: system temp dir, `DEFAULT_MAX_SPILL_BYTES` = 1 GiB) or `None` to evict them. |
| `snapshot_spill_status()` | `SpillStatus { spilled, disk_bytes, exhausted, error, path }`. |
| `snapshots()` | The `SnapshotStore`, for `replay_from`. |

File writes are buffered (`BufWriter`) and flushed on `SolutionFound`,
`SnapshotTaken` / `SnapshotSkipped`, `flush()` and drop. A write failure
drops the file sink only: tracing continues in memory, and
`file_missing_from()` reports where the file stops. An event whose encoding
exceeds 16 MiB is not written to the file.

### Snapshot store

`SnapshotStore` ([`snapshot.rs`](../../crates/yanju-trace/src/snapshot.rs))
holds `Snapshot { id, depth, step, data }` entries, bounded by count (default
1000) and by the in-memory byte budget. When the budget is exceeded the oldest
in-memory snapshots move to an append-only spill file (private: `create_new`,
mode 0600, unlinked right after creation on Unix; created on the first
overflow with a `tracing::warn!`). A snapshot larger than the whole memory
budget goes straight to disk when it fits. Once the spill file reaches
`max_disk_bytes` or fails, `exhausted` is set and the oldest snapshots are
evicted again. A snapshot that fits nowhere, or cannot be allocated, is
refused (`SnapshotError::Oom`, or `SnapshotError::Spill` when the spill write
failed); a refused snapshot evicts nothing. `get(id)` returns a
`Cow<Snapshot>` (read back from disk when spilled), `try_get(id)` also reports
I/O errors, `iter()` lists `SnapshotInfo { id, depth, step, bytes, on_disk }`.

## TraceObserver

`TraceObserver` implements `yanju_core::SearchObserver`. Install it with
`Solver::set_observer(Box<dyn SearchObserver<S>>)`; it then records every
later search call of that solver. `Solver::clear_observer()` removes it and
hands it back; `has_observer()` tells whether one is installed.

| Constructor / option | Default | Effect |
|---|---|---|
| `TraceObserver::new(tracer)` | | Domain and propagation events on, no snapshots, batches of `DEFAULT_FLUSH_EVERY` (256). |
| `TraceObserver::from_config(tracer, &SolveConfig)` | | As `new`, with a snapshot every `config.snapshot_interval` nodes (`SolveConfig::default()` has 100), and the tracer's snapshot capacity set to `config.snapshot_buffer_size` when non-zero. `trace_enabled` is not read. |
| `.with_domain_events(bool)` | on | Per-value `DomainPruned` / `VarAssigned`. Required for replay and snapshots; off, the solver also skips per-node domain bookkeeping. |
| `.with_propagation_events(bool)` | on | `PropagationStarted` / successful `PropagationFinished`. Failures are always recorded. |
| `.with_snapshot_interval(nodes)` | 0 (never) | Take a depth-aware replay snapshot at the first successful node once every `nodes` nodes. Requires domain events. |
| `.with_flush_every(events)` | 256 | Batch size (min 1). |
| `.flush()`, `.pending()`, `.tracer()` | | Hand buffered events to the tracer; number buffered; the tracer. |

The observer buffers events and hands them to the tracer in batches (one lock
per batch), and always at a solution, before a snapshot, at the end of each
search call (which also flushes the tracer's file, so the `.cptrace` is
complete when `solve` returns), on `flush()` and on drop. Steps are therefore
consecutive per tracer; events from several producers sharing a tracer
interleave at batch granularity, and live subscribers see events up to one
batch late.

`SolveConfig::trace_enabled`, `snapshot_interval` and `snapshot_buffer_size`
are advisory fields for solve runners: the core solver never reads them, and an
installed observer records whatever they say.

The native `CpModel` backend wires this up with
`NativeBackend::with_tracer(tracer, domain_events, snapshot_interval)`; see
[bridges.md](bridges.md). `yanju-web` uses it for `/api/solve`.

## The `.cptrace` file format

**v2** (written by this crate):

```text
magic   : 8 bytes  "CPTRACE2"
record* : len  : u32 LE      length of the payload
          hcrc : u32 LE      CRC-32 (IEEE) of the 4 len bytes
          payload : len bytes   bincode-encoded TraceEvent
          pcrc : u32 LE      CRC-32 (IEEE) of the payload
```

Reading rules:

- A truncated final record (writer crashed mid-write, or a torn header) is a
  clean end of stream.
- Any other damage is `TraceError::Corrupt`: header or payload checksum
  mismatch, a claimed length above 16 MiB, an undecodable payload or trailing
  bytes inside a record. The header checksum is what distinguishes a garbage
  length mid-file from a truncated tail.
- A wrong magic is `TraceError::BadMagic`; I/O errors are `TraceError::Io`.

**v1** (`CPTRACE1` followed by back-to-back unframed bincode events) is still
readable by `read_cptrace`, `read_cptrace_since` and `scan_cptrace_until`. In
v1, a garbage length within 16 MiB mid-file cannot be told apart from a
truncated tail. `scan_cptrace_file_from` reads v2 only.

## Reading `.cptrace` files

| Function | Use |
|---|---|
| `read_cptrace(path) -> Result<Vec<TraceEvent>, TraceError>` | Every complete event. |
| `read_cptrace_since(path, from_step) -> Result<Vec<TraceEvent>, TraceError>` | Events with `step >= from_step`; streams the file, keeps only matches. |
| `scan_cptrace_until(path, f: FnMut(TraceEvent) -> ControlFlow<()>)` | Constant-memory streaming; `f` returns `ControlFlow::Break(())` to stop early. |
| `scan_cptrace_file_from(&File, offset, f)` | Stream a v2 file held open, from byte `offset` (0 = whole file, header checked; otherwise a record boundary such as `Tracer::file_offset_at_or_before`). Positional reads: the `File` can be shared by concurrent scanners, and the path may be unlinked. Used by `yanju-web` catch-up. |

```rust
use std::ops::ControlFlow;
use yanju_trace::{scan_cptrace_until, TraceEvent};

fn count_solutions(path: &std::path::Path) -> Result<usize, yanju_trace::TraceError> {
    let mut n = 0;
    scan_cptrace_until(path, |ev| {
        if matches!(ev, TraceEvent::SolutionFound { .. }) {
            n += 1;
        }
        ControlFlow::Continue(())
    })?;
    Ok(n)
}
```

## Replay

`ReplayState { depth, step, assigned: HashMap<VarId, i64>, assigned_depth: HashMap<VarId, u32> }`
is the minimal state rebuilt from events: the current depth and the fixed
variables, with the depth at which each was fixed. It is also the snapshot
payload: `to_bytes()` gives a deterministic bincode encoding (assignments
sorted by id, then an optional depth trailer), `from_bytes()` decodes it and
accepts legacy payloads without the trailer. `assign(var, value)` records the
assignment at the current depth; `has_depths()` tells whether every assignment
has a known depth.

### `ReplayCursor`

Step-by-step replay: `ReplayCursor::new(state)`, then `apply(&event)` for each
event; the current state is `cursor.state`. It checks consistency and returns
`ReplayError::StateMismatch` on:

- a non-increasing step;
- a push to a depth other than `depth + 1`, or a pop at a depth other than
  the current one (or at depth 0);
- a `SearchPush` or `VarAssigned` contradicting a fixed variable;
- a `DomainPruned` removing a fixed variable's value, or a `MinUpdated` /
  `MaxUpdated` excluding it.

`SearchPop` undoes the assignments made at the depth being left.
`SearchStarted` resets the cursor to the state it was created with, so a trace
of several search calls (restarts, LNS, `solve` then `minimize`) replays as
one stream. If the starting state is depth-aware (`is_depth_aware()`, true for
`ReplayState::default()` and for observer snapshots) pops can backtrack above
the starting depth; otherwise popping above it is rejected.

### `replay_from`

```rust
pub fn replay_from(store: &SnapshotStore, snapshot_id: u64) -> Replay;
impl Replay {
    pub fn with_var_fixed(self, var: VarId, value: i64) -> Self;
    pub fn from_depth(self, depth: u32) -> Self;
    pub fn run(self, events: &[TraceEvent]) -> Result<ReplayState, ReplayError>;
}
```

`run` skips events with `step <=` the snapshot's step, applies the rest
through a `ReplayCursor`, and stops at the end of the snapshot's search call
(`SearchEnded` or `SearchStarted`).

- With a depth-aware snapshot (as taken by `TraceObserver`) replay continues
  past the snapshot's subtree, backtracking as needed; `from_depth(d)` stops
  when a pop would leave depth `d`.
- With a legacy payload (no depths) replay never leaves the snapshot's subtree:
  it stops when a pop would leave `max(d, snapshot depth)`.
- `from_depth(d)` with `d` deeper than the snapshot is a `StateMismatch`.
- `with_var_fixed(var, value)` forces an assignment at depth 0 (never undone);
  a conflict with the snapshot or later events is a `StateMismatch`.

`ReplayError` variants:

| Variant | Cause |
|---|---|
| `SnapshotNotFound(id)` | Evicted or never taken. |
| `StateMismatch(msg)` | Inconsistent event, bad payload, or invalid builder arguments. |
| `SnapshotUnreadable { id, reason }` | The snapshot was spilled and could not be read back. |

## Limits and defaults

| Item | Value |
|---|---|
| Event ring buffer (`Tracer::buffer`) | 1000 events (`snapshot::DEFAULT_CAPACITY`) |
| Broadcast channel | 256 events per subscriber (`set_broadcast_capacity`) |
| Observer batch | 256 events (`DEFAULT_FLUSH_EVERY`) |
| Snapshot count | 1000 (`set_snapshot_capacity`) |
| Snapshot memory budget | 256 MiB (`DEFAULT_MAX_TOTAL_BYTES`) |
| Snapshot spill file | 1 GiB in the system temp dir (`DEFAULT_MAX_SPILL_BYTES`) |
| `.cptrace` record | 16 MiB per encoded event |
| `.cptrace` file size | unlimited unless `set_max_file_bytes` |
| File seek index | one entry per 4096 records |

Events carry no timestamps or durations.

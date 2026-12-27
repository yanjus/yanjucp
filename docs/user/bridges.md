# Solver bridges (`yanju-bridges`)

`yanju-bridges` runs one solver-independent model, a [`CpModel`](../../crates/yanju-bridges/src/model.rs),
on four backends:

| Backend | Type | Mechanism | Cargo feature |
|---|---|---|---|
| Native | `NativeBackend` | this platform's solver (`yanju-core` + `yanju-propagators` + `yanju-search`) | none, always built |
| MaxiCP 1.0.0 | `MaxiCpBridge` | in-process JVM through `j4rs`, plus an embedded Java glue class compiled with `javac` on first use | `jvm-bridge` |
| OscaR 4.0.0 (`oscar-cp_3`) | `OscarBridge` | same as MaxiCP | `jvm-bridge` |
| Gecode 6.x | `GecodeBridge` | hand-written `extern "C"` C++ shim compiled by `build.rs` with the `cc` crate | `gecode-bridge` |

The external bridges are reference and baseline backends: the same model can be
solved by the native solver and by MaxiCP, OscaR or Gecode, and the results
compared. They produce no trace stream. The [web UI](web-ui.md) solves `CpModel`
JSON on the native backend only.

Sources: [`crates/yanju-bridges/src/`](../../crates/yanju-bridges/src/),
[`build.rs`](../../crates/yanju-bridges/build.rs),
[`java/`](../../crates/yanju-bridges/java/),
[`gecode-shim/`](../../crates/yanju-bridges/gecode-shim/).

## Quick example

Build a model and solve it on the native backend (compile-checked; the
`load_model` / `solve` pattern is the one used by the tests in
[`native.rs`](../../crates/yanju-bridges/src/native.rs)):

```rust
use yanju_bridges::{
    Backend, ConstraintSpec, CpModel, NativeBackend, ObjectiveSpec, SearchSpec, SolverBackend,
    VarSpec,
};
use yanju_core::{SolveConfig, SolveStatus, VarId};

fn main() -> Result<(), yanju_bridges::BridgeError> {
    // x0, x1, x2 in [0, 5], all different, x0 + x1 + x2 = 11, minimise x0.
    let model = CpModel {
        vars: (0..3)
            .map(|i| VarSpec { name: format!("x{i}"), min: 0, max: 5 })
            .collect(),
        constraints: vec![
            ConstraintSpec { kind: "AllDifferent".into(), vars: vec![0, 1, 2], params: vec![] },
            ConstraintSpec { kind: "Sum".into(), vars: vec![0, 1, 2], params: vec![11] },
        ],
        objective: Some(ObjectiveSpec { var: 0, minimize: true }),
        search: SearchSpec { heuristic: Some("FirstFail".into()), ..Default::default() },
    };

    // Optional: check the model against a backend's capability table first.
    Backend::Native.validate_model(&model)?;

    let mut backend = NativeBackend::new();
    backend.load_model(&model)?;
    let config = SolveConfig { time_limit_ms: Some(1_000), ..Default::default() };
    let result = backend.solve(&config)?;

    assert_eq!(result.status, SolveStatus::Sat);
    let sol = result.solution.as_ref().unwrap();
    let values: Vec<i64> = (0..3).map(|i| sol[&VarId(i)]).collect();
    println!("{values:?} objective={:?} nodes={}", result.objective_value, result.stats.nodes);
    Ok(())
}
```

Output: `[2, 4, 5] objective=Some(2) nodes=7`.

Dependencies: `yanju-bridges` and `yanju-core` (for `SolveConfig`, `SolveStatus`, `VarId`).

### Switching backend

All backends implement `SolverBackend`, so the same model runs on another solver
by changing the constructor. Constructors of the external bridges are fallible
(missing JDK, jars or Gecode). A run-time switch, compile-checked with and
without the features:

```rust
use yanju_bridges::{Backend, BridgeError, NativeBackend, SolverBackend};

/// Pick a backend at run time; bridges not compiled in report `Unavailable`.
pub fn make_backend(b: Backend) -> Result<Box<dyn SolverBackend>, BridgeError> {
    match b {
        Backend::Native => Ok(Box::new(NativeBackend::new())),
        #[cfg(feature = "jvm-bridge")]
        Backend::MaxiCp => Ok(Box::new(yanju_bridges::MaxiCpBridge::new()?)),
        #[cfg(feature = "jvm-bridge")]
        Backend::Oscar => Ok(Box::new(yanju_bridges::OscarBridge::new()?)),
        #[cfg(feature = "gecode-bridge")]
        Backend::Gecode => Ok(Box::new(yanju_bridges::GecodeBridge::new()?)),
        #[allow(unreachable_patterns)]
        other => Err(BridgeError::Unavailable(other.name().into())),
    }
}
```

The `#[cfg(feature = ...)]` attributes refer to features of the calling crate
that forward to `yanju-bridges/jvm-bridge` and `yanju-bridges/gecode-bridge`.
`BridgeInfo::available_bridges()` returns the names compiled into the build
(`"maxicp"`, `"oscar"`, `"gecode"`; empty without features; `"native"` is not listed).

## API

### `SolverBackend`

Defined in [`backend.rs`](../../crates/yanju-bridges/src/backend.rs):

```rust
pub trait SolverBackend: Send {
    fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError>;
    fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError>;
    fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send>;
}
```

- `load_model` checks the model against the backend's `ModelLimits`
  (`ResourceLimit`), validates it structurally and against the backend's
  capability table (`InvalidModel`, `UnsupportedFeature`), and translates it
  (native) or encodes it in the text format (external bridges).
- `solve` returns the first solution, or the proven optimum (best so far when a
  limit stops the search) when the model has an objective. Calling it before
  `load_model` is `NotReady("no model loaded")`.
- `stream_trace` yields the events of the last solve for `NativeBackend` built
  with `with_tracer` (see [tracing.md](tracing.md)); it is empty for every
  external bridge.

Inherent methods, identical on all four types (`NativeBackend`, `MaxiCpBridge`,
`OscarBridge`, `GecodeBridge`):

| Method | Effect |
|---|---|
| `with_limits(self, ModelLimits) -> Self` | replace the default limits applied by `load_model` |
| `set_cancel_flag(&mut self, Option<Arc<AtomicBool>>)` | raising the flag stops the solve; status `Unknown` (or `Sat` with the best solution so far) |
| `solve_all(&mut self, &SolveConfig) -> Result<(Vec<Vec<i64>>, SolveResult), _>` | enumerate every solution in model-variable order; `InvalidModel` if the model has an objective |
| `solve_all_limited(&mut self, &SolveConfig, Option<usize>)` | as `solve_all`, but stops once more than `max` solutions are found (returns at most `max + 1`, status `Sat`) |

`NativeBackend` also has `with_tracer(tracer, domain_events, snapshot_interval)`
and `last_trace_range()`.

### `Backend` and capability tables

`Backend` is `MaxiCp | Oscar | Gecode | Native`, with:

- `name()`: `"maxicp"`, `"oscar"`, `"gecode"`, `"native"`.
- `supported_constraints()` / `supports(kind)`: constraint kinds the backend translates.
- `supported_heuristics()`: `SearchSpec::heuristic` values the backend honours.
- `validate_model(&CpModel)`: `CpModel::validate`, then the capability check
  (an unsupported heuristic `h` is reported as
  `UnsupportedFeature { constraint: "heuristic:h", .. }`), then for MaxiCP the
  scheduling horizon check below.

**Constraint kinds.** All four backends accept the same 33 kinds (`ALL_KINDS`):
`AllDifferent`, `Element`, `Table`, `Circuit`, `Cumulative`, `Linear`, `Sum`,
`Disjunctive`, `SlidingSequence`, `LessOrEqual`, `Equal`, `NotEqual`, `Absolute`,
`Mul`, `Maximum`, `Minimum`, `IsEqual`, `IsLessOrEqual`, `IsEqualVar`,
`IsLessOrEqualVar`, `Or`, `IsOr`, `NegativeTable`, `Element2D`, `LexLeq`,
`Inverse`, `Regular`, `BinPacking`, `BinaryTable`, `BinaryNegativeTable`, `BinaryPredicate`, `GacTable`, `GacNegativeTable`. `SequenceVar` is accepted by none (the IR
has no sequence-variable layout). The `vars` / `params` layout of each kind is
documented on `CpModel::validate` and in the [web UI guide](web-ui.md); the
per-solver translation is listed at the top of each glue
([`MaxiCpGlue.java`](../../crates/yanju-bridges/java/MaxiCpGlue.java),
[`OscarGlue.java`](../../crates/yanju-bridges/java/OscarGlue.java),
[`gecode_shim.cpp`](../../crates/yanju-bridges/gecode-shim/gecode_shim.cpp)) and
in the module docs of [`native.rs`](../../crates/yanju-bridges/src/native.rs).
Notable translations: `Regular` is a table decomposition over state variables
in the three external solvers; `SlidingSequence` uses per-window sums in MaxiCP,
OscaR's `Sequence` (or one `Among` per window), Gecode's `sequence`, and one
native `Among` per window. The three binary kinds are one `BinaryAc` each on the native backend, and `GacTable` / `GacNegativeTable` are one `NaryAc` each (algorithm code 0: the `Table` / `NegativeTable` propagator); the external bridges receive all of them lowered to `Table` / `NegativeTable` (the GAC kinds just drop the algorithm code; a `BinaryPredicate` becomes the `Table` of the allowed pairs of the two hulls, bounded by `ModelLimits::max_binary_pairs`, 2^26). The `AllDifferent` level (`params` `[1]` = Régin
domain consistency) is honoured by the native backend only; the external
solvers post their own domain-consistent / strong `AllDifferent`.

**Heuristics.** `None` means `InputOrder` everywhere.

| Backend | Supported `heuristic` |
|---|---|
| Native | `InputOrder`, `FirstFail`, `DomDeg`, `DomWDeg`, `RandomVar`, `RandomVal`, `ImpactBased` |
| Gecode | `InputOrder`, `FirstFail`, `DomDeg`, `DomWDeg` (AFC), `RandomVar`, `RandomVal` (fixed seed) |
| MaxiCP, OscaR | `InputOrder`, `FirstFail` |

`SearchSpec::branching` is ignored by every backend (all variables are branched
on). `SearchSpec::consistency` (`AC2001` default, `AC3`, `AC4`, `AC6`: the default algorithm of the binary kinds) and `SearchSpec::engine` (`Queue` default, `Simple`, `Event`, `PropFifo`, `VarFifoStamped`, `PropCounterLifo`, `PropCyclicSweep`, `ArcNetwork`) are honoured by
the native backend only. Breaking change: `consistency` used to choose the engine.

**MaxiCP horizon.** MaxiCP interval variables live in `[0, MAXICP_HORIZON]`
(`10^8`). The glue shifts each `Cumulative` / `Disjunctive` by its smallest
start, so `Backend::MaxiCp.validate_model` rejects with `InvalidModel` a
constraint whose tasks span more than `10^8` time units (tasks with zero
duration or demand are ignored).

### `CpModel`

```rust
pub struct CpModel { pub vars: Vec<VarSpec>, pub constraints: Vec<ConstraintSpec>,
                     pub objective: Option<ObjectiveSpec>, pub search: SearchSpec }
pub struct VarSpec { pub name: String, pub min: i64, pub max: i64 }
pub struct ConstraintSpec { pub kind: String, pub vars: Vec<u32>, pub params: Vec<i64> }
pub struct ObjectiveSpec { pub var: u32, pub minimize: bool }
pub struct SearchSpec { pub branching: Vec<u32>, pub heuristic: Option<String>,
                        pub consistency: Option<String>, pub engine: Option<String> }
```

All types derive `Serialize` / `Deserialize` (`consistency` and `engine` are optional in JSON).
`ConstraintSpec::vars` and `ObjectiveSpec::var` index into `CpModel::vars`.
`minimize: false` maximises. Model variable `i` is `VarId(i)` in
`SolveResult::solution`; helper variables created by a translation are filtered
out of results.

`CpModel::validate()` checks non-empty domains, variable indices, per-kind
shapes, and heuristic / consistency names (`model::KNOWN_HEURISTICS`,
`model::KNOWN_CONSISTENCY`, `model::KNOWN_ENGINES`). Unknown kinds pass `validate` and are rejected by
the capability check.

### `ModelLimits`

`CpModel::check_limits(&ModelLimits)` runs first in every `load_model` and
returns `ResourceLimit` when a model would amplify a small JSON input into a
large solver. Defaults (`ModelLimits::default()`):

| Field | Default | Counts |
|---|---|---|
| `max_vars` | 100 000 | model variables |
| `max_total_domain_bits` | 2^26 | sum of domain widths, plus `(n + 1) * states` per `Regular` |
| `max_constraints` | 100 000 | constraints |
| `max_table_tuples` | 1 000 000 | tuples over all `Table`, `NegativeTable`, `GacTable` and `GacNegativeTable` |
| `max_constraint_entries` | 4 000 000 | `vars` + `params` entries over all constraints |
| `max_gac_alldiff_values` | 2^20 | value-graph size of domain-consistent `AllDifferent` (`params` `[1]`) |
| `max_binary_pairs` | 2^26 | sum of `\|hull(x)\| * \|hull(y)\|` over `BinaryTable`, `BinaryNegativeTable`, `BinaryPredicate`; the external bridges also charge each `BinaryPredicate` its hull product to `max_table_tuples` and `max_constraint_entries` (2 per tuple) before lowering it to a `Table` |

`ModelLimits::UNLIMITED` disables every check (trusted callers only).

### `SolveConfig` and results

`SolveConfig` and `SolveResult` come from `yanju-core`. The bridges read
`time_limit_ms` and `node_limit`; the trace fields (`trace_enabled`,
`snapshot_interval`, `snapshot_buffer_size`) do not affect the bridges
(native tracing is configured with `NativeBackend::with_tracer`).

`SolveResult { status, solution, objective_value, stats }`: `status` is `Sat`,
`Unsat`, `Timeout` or `Unknown`; `solution` is an `Assignment`
(`HashMap<VarId, i64>`); `objective_value` is set only when the status is `Sat`.
External bridges fill `stats.nodes`, `stats.backtracks` (solver failures),
`stats.solutions_found`, `stats.wall_time_ms`; `propagation_calls` is always 0
and `stats.interrupted` is always `false` (use the status instead).

**Time limits (external bridges).** The solver clock starts when the glue or
shim receives the model, so `time_limit_ms` covers posting, root propagation
and search, not the one-off JVM start and glue compilation. The deadline and the
cancel flag are checked between constraint posts and at every search node; a
single post's or node's fix-point (and Gecode's root propagation) cannot be
interrupted. As an outer guarantee, a timed solve runs on a worker thread and
the call returns at `time_limit_ms + WATCHDOG_GRACE_MS` (250 ms) at the latest
with status `Timeout` and no solution; the abandoned worker is told to stop and
is detached. At most `MAX_DETACHED_WORKERS` (64) such workers may be alive;
beyond that timed solves fail with `WorkerLimit`.

### `run_with_timeout` and `find_java`

- `run_with_timeout(limit_ms: Option<u64>, f)` runs `f` (a `'static + Send`
  closure returning `Result<T, BridgeError>`). `None` runs it inline;
  `Some(0)` returns `BridgeTimeout(0)` without running it; `Some(ms)` runs it on
  a worker thread and returns `BridgeTimeout(ms)` if it overruns (the worker is
  detached, bounded by `MAX_DETACHED_WORKERS`, else `WorkerLimit`). Panics in
  `f` become `FfiPanic` on both paths. To wrap a backend, share it with
  `Arc<Mutex<_>>`.
- `find_java()` returns the absolute path of `$JAVA_HOME/bin/java`, else of the
  first `java` on `PATH` (empty and relative entries skipped, exec bit required
  on Unix), else `JvmNotFound`.

## Requirements per bridge

### MaxiCP and OscaR (`jvm-bridge`)

- **JDK, not JRE.** The glue sources (`java/*.java`, embedded with
  `include_str!`) are compiled on first use with the `javac` next to the `java`
  found by `find_java`. A JRE without `javac` gives `JvmNotFound`. MaxiCP 1.0.0
  targets Java 21 (JDK 21+); OscaR needs JDK 11+. Both share one process JVM,
  so use JDK 21+ when both are used. CI uses Temurin 21. `libjvm` is located by
  `j4rs` through `JAVA_HOME` (or `java` on `PATH`).
- **One JVM per process.** Its class path is fixed when the first JVM bridge
  solves, with every solver class path known at that point. Set all `*_JAR`
  variables before the first solve; a bridge whose jar was not on the class path
  then fails with `NotReady`. A failed JVM creation is not retried.
- **Constructors** (`MaxiCpBridge::new()`, `OscarBridge::new()`) resolve the
  class path (downloading if needed) and locate `java`; the JVM starts lazily on
  the first solve.

Environment variables:

| Variable | Meaning |
|---|---|
| `JAVA_HOME` | JDK location (else `java` on `PATH`) |
| `MAXICP_JAR` | class path (`:`-separated on Unix) for MaxiCP: `org.maxicp:maxicp:1.0.0`; its declared dependencies are not needed |
| `OSCAR_JAR` | class path for OscaR: `io.github.pschaus:oscar-cp_3:4.0.0`, then `org.scala-lang:scala3-library_3:3.3.8` and `org.scala-lang:scala-library:2.13.18` |
| `CP_BRIDGES_OFFLINE` | any value other than empty or `0` disables the download; the `*_JAR` variable must then be set (`NotReady` otherwise) |
| `CP_BRIDGES_MAVEN_URL` | repository root replacing `https://repo1.maven.org/maven2` (hashes still checked) |
| `CP_BRIDGES_CACHE_DIR` | cache root (absolute); default `$XDG_CACHE_HOME/yanju-bridges`, else `$HOME/.cache/yanju-bridges` |
| `CP_BRIDGES_J4RS_BASE` | directory containing `jassets/j4rs-*.jar`; when unset it is searched next to the running executable and up to six ancestors (`<dir>/jassets` or `<dir>/build/jassets`) |

**Jar download.** When `MAXICP_JAR` / `OSCAR_JAR` is unset (or empty), the
pinned jars listed in [`jars.rs`](../../crates/yanju-bridges/src/jars.rs) are
downloaded with `curl` into `<cache root>/jars/`, each checked against a pinned
SHA-256 (a mismatching download is deleted and refused). Later runs re-hash a
jar only when its size or mtime differs from the `.verified` stamp next to it.
Every entry of a user-supplied class path must be an existing file (`NotReady`).

**Glue cache.** Compiled glue classes go to the same per-user cache root (never
a shared temp directory; no usable absolute `CP_BRIDGES_CACHE_DIR`,
`XDG_CACHE_HOME` or `HOME` is `NotReady`). On Unix the root is created with mode
0700 and must be a directory owned by the effective uid with no group/other
write bit; every directory and file of an entry must also be owned by the user,
not a symlink and not group/other-writable, otherwise the bridge refuses with
`NotReady`. Entries are built in a private temporary directory, published by an
atomic rename, and every class file is checked against a SHA-256 manifest
(`STAMP`) before each JVM start; a failing entry is deleted and rebuilt. The
entry key covers the glue source, the solver class path (paths, sizes, mtimes)
and the JDK identity (`javac` path and `javac -version`). Details:
[`glue_cache.rs`](../../crates/yanju-bridges/src/glue_cache.rs),
[`jvm.rs`](../../crates/yanju-bridges/src/jvm.rs).

### Gecode (`gecode-bridge`)

[`build.rs`](../../crates/yanju-bridges/build.rs) is a no-op without the
feature. With it, it looks for `gecode/support/config.hpp` under `GECODE_DIR`
(install prefix or include directory, `<dir>/` and `<dir>/include/`), then
`/usr/include`, `/usr/local/include`, `/opt/homebrew/include`. It reads
`GECODE_VERSION` from that header and requires major version 6 (the shim is
written against Gecode 6.2.0; CI uses Ubuntu's `libgecode-dev`). It never
fails the build:

| Build outcome | cfg set | `GecodeBridge::new()` returns |
|---|---|---|
| headers not found | `gecode_not_found` | `Unavailable("gecode (headers not found at build time; set GECODE_DIR)")` |
| major version is not 6 | `gecode_version_mismatch` | `GecodeVersionMismatch { expected: "6.x", found }` |
| shim fails to compile | `gecode_shim_failed` | `Unavailable(..)`, see the build warnings |
| shim compiled and linked | `gecode_shim` | the working bridge |

Each failure also prints a `cargo:warning`. `found` is `CP_GECODE_VERSION`, a
compile-time variable that `build.rs` sets (via `cargo:rustc-env`) to the
version read from the header (`"unknown"` if absent); it is an output of the
build script, not a setting. `gecode::linked_version()` returns the version the
shim reports, or `None` without the shim. So `cargo check --features
gecode-bridge` works on a machine without Gecode.

Link settings: `GECODE_LIB_DIR` (default `<prefix>/lib` or `lib64`),
`GECODE_LIBS` (comma/space separated; default `gecode` if `libgecode.*` exists,
else `gecodesearch gecodeint gecodekernel gecodesupport`), and `CXX`,
`CXXSTDLIB`, `CXXFLAGS` as honoured by the `cc` crate (`CXXSTDLIB=c++` when
Gecode was built against libc++; default `c++` on Apple, `stdc++` elsewhere).

## Errors

[`BridgeError`](../../crates/yanju-bridges/src/error.rs) (`Clone + PartialEq + Eq`):

| Variant | Raised when |
|---|---|
| `JvmNotFound(String)` | no `java` via `JAVA_HOME` / `PATH`; no `javac` next to it (JRE only); the JVM cannot start |
| `GecodeVersionMismatch { expected, found }` | built against Gecode headers whose major version is not 6 |
| `UnsupportedFeature { constraint, backend }` | a constraint kind or heuristic (`"heuristic:<name>"`) outside the backend's capability table |
| `BridgeTimeout(u64)` | `run_with_timeout` overran its limit (also `Some(0)`) |
| `InvalidModel(String)` | `CpModel::validate` fails; MaxiCP horizon exceeded; a value outside `±2^30` or a possible 32-bit overflow in an external bridge; the solver rejected the model as out of its numeric limits (`I` line); `solve_all` on a model with an objective |
| `ResourceLimit(String)` | `ModelLimits` exceeded in `load_model` |
| `Unavailable(String)` | Gecode headers missing or shim failed to compile |
| `FfiPanic(String)` | a Rust panic caught by `run_with_timeout` / the watchdog; a Java exception from the glue; an `E` line from the glue or shim; shim out of memory |
| `WorkerLimit(usize)` | 64 timed-out workers are still running |
| `NotReady(String)` | no model loaded; jar missing, not a file, offline or download/hash failure; cache directory refused; j4rs assets not found; JVM started without this bridge's jar |

## Text exchange format

Models and results cross the JVM / C++ boundary as line-based text
([`textproto.rs`](../../crates/yanju-bridges/src/textproto.rs)), one whole-model
call per solve:

```text
V <n> <lo_0> <hi_0> ... <lo_n-1> <hi_n-1>
C <kind> <k> <var..k> <m> <param..m>        one per constraint
O <var> <1 = minimize | 0 = maximize>       optional
H <heuristic>                               always present
```

Result: `R <SAT|UNSAT|TIMEOUT|UNKNOWN> <nodes> <failures> <solutions> <completed 0|1>`
followed by one or more `S <v_0> ... <v_n-1>` lines iff SAT, or a single
`E <message>` (`FfiPanic`) or `I <message>` (`InvalidModel`) line. Both external
solvers use 32-bit `int`, so `encode_model` rejects any bound or parameter
outside `[-2^30, 2^30]` (`MAX_ABS`) and models whose `Sum` / `Linear` partial
sums, task ends, `x op y + c` relations, `Mul` products or `BinPacking` sizes
could overflow.

## Building and testing

```sh
# Native backend only (default features)
cargo test -p yanju-bridges

# Compile checks of the bridge features (no JDK or Gecode needed), as in CI
cargo check -p yanju-bridges --features jvm-bridge
cargo check -p yanju-bridges --features gecode-bridge

# Real-solver tests (needs a JDK 21, Gecode 6 headers and libraries, and
# network access unless MAXICP_JAR / OSCAR_JAR are set), as in CI job bridges-solvers
cargo test -p yanju-bridges --features jvm-bridge,gecode-bridge -- --include-ignored
```

The real-solver tests are `#[ignore]`d by default (reasons: "requires a JDK
(and MAXICP_JAR or network)", "requires a JDK (and OSCAR_JAR or network)",
"requires libgecode"). They solve n-queens, exercise every supported kind
against an independent checker, and cross-check random models against
`NativeBackend` ([`testkit.rs`](../../crates/yanju-bridges/src/testkit.rs)).
The CI job ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml))
installs Temurin 21 and `libgecode-dev` and leaves the `*_JAR` variables unset,
so the pinned jars are downloaded.

## Upstream issues worked around

Defects found in the external solvers while bridging, and the workarounds in
the glues (for example MaxiCP's `Among` missing failures, the MaxiCP horizon,
`InversePerm` on wide domains, repeated tuples in MaxiCP's and OscaR's negative
tables, OscaR's `Maximum` / `Minimum` and `MulVar`), are
documented with reproducers in
[maxicp-issues.md](../dev/upstream/maxicp-issues.md) and
[oscar-issues.md](../dev/upstream/oscar-issues.md).

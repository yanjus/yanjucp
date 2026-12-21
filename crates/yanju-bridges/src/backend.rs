// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `SolverBackend` trait, capability tables, timeout handling and JVM detection.

use crate::error::BridgeError;
use crate::model::CpModel;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;
use yanju_core::{SolveConfig, SolveResult};
use yanju_trace::TraceEvent;

pub trait SolverBackend: Send {
    fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError>;
    fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError>;
    fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    MaxiCp,
    Oscar,
    Gecode,
    /// The platform's own solver (yanju-core / yanju-propagators / yanju-search); always available.
    Native,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::MaxiCp => "maxicp",
            Backend::Oscar => "oscar",
            Backend::Gecode => "gecode",
            Backend::Native => "native",
        }
    }

    /// Constraint kinds (as in `ConstraintSpec::kind`) the backend translates.
    ///
    /// Exact, not best-effort: each row is what the bridge in this crate
    /// translates, checked against the solver sources (versions below), and
    /// every kind is exercised by the ignored bridge tests against the real
    /// solver. All four backends cover the same kinds.
    ///
    /// `SequenceVar` is in no row: the `CpModel` IR only carries integer
    /// variables and defines no sequence-variable layout, so there is nothing
    /// to translate (MaxiCP does have a native `CPSeqVar`; exposing it needs an
    /// IR extension first). `SlidingSequence` is the sliding-window `among`.
    ///
    /// - **MaxiCP 1.0.0** (`org.maxicp.cp.CPFactory`; `java/MaxiCpGlue.java`):
    ///   AllDifferent = `allDifferentDC` (`AllDifferentDC`); Sum = `sum(x, rhs)`;
    ///   Linear = `sum` over `mul(x, a)` views; Element = `element(int[], y)`
    ///   (`Element1D`); Table = `table` (`TableCT`); Circuit = `circuit`;
    ///   Cumulative = `alwaysIn(sum(pulse(iv, h)..), 0, cap)`
    ///   (`GeneralizedCumulativeConstraint`) and Disjunctive = `noOverlap`
    ///   (`NoOverlap`), both over fixed-length interval variables linked to the
    ///   start variables by `IntervalVarStart` (shifted by the smallest start;
    ///   spans beyond `MAXICP_HORIZON` are `InvalidModel`); SlidingSequence =
    ///   per-window `sum` of `isEq` membership indicators (MaxiCP has no
    ///   sliding `sequence` global, and its `Among` misses failures when
    ///   several of its variables are fixed in one fix-point).
    /// - **OscaR 4.0.0** (`io.github.pschaus:oscar-cp_3`, package object
    ///   `oscar.cp`; `java/OscarGlue.java`): `allDifferent` (Strong),
    ///   `weightedSum` (Sum, Linear), `ElementCst`, `tables.TableCT`, `Circuit`,
    ///   `maxCumulativeResource`, `unaryResource` (Disjunctive),
    ///   `constraints.Sequence` (one `Among` per window when `q = n` or the
    ///   value set is empty, which `Sequence` rejects).
    /// - **Gecode 6.2.0** (`gecode/int.hh`; `gecode-shim/gecode_shim.cpp`):
    ///   `distinct` (IPL_DOM), `linear` (Sum, Linear), `element(IntArgs, ..)`,
    ///   `extensional` (`TupleSet`), `circuit`, `cumulative`, `unary`
    ///   (Disjunctive), `sequence` (SlidingSequence).
    /// - **Native**: what `NativeBackend` translates (Disjunctive = `Unary`
    ///   with edge finding, SlidingSequence = one Among per window, Table =
    ///   Compact-Table).
    ///
    /// The remaining kinds (relations, `Absolute`, `Mul`, `Maximum` /
    /// `Minimum`, reified relations, `Or` / `IsOr`, `NegativeTable`,
    /// `Element2D`, `LexLeq`, `Inverse`, `Regular`, `BinPacking`) maps to each
    /// solver's own constraint where one exists and is sound; the three binary
    /// relation kinds and the two GAC table kinds are lowered to `Table` / `NegativeTable` first
    /// ([`CpModel::lower_binary`]); the per-kind
    /// translation is listed at the top of each glue. `Regular` is a table
    /// decomposition over state variables in the three external solvers; the
    /// OscaR glue also decomposes `Maximum` / `Minimum` and small `Mul`
    /// (see `docs/dev/upstream/oscar-issues.md`).
    pub fn supported_constraints(self) -> &'static [&'static str] {
        ALL_KINDS
    }

    pub fn supports(self, kind: &str) -> bool {
        self.supported_constraints().contains(&kind)
    }

    /// `SearchSpec::heuristic` values the backend honours (`None` means
    /// `InputOrder` everywhere). MaxiCP: `Searches.staticOrderBinary` /
    /// `firstFailBinary`; OscaR: `binaryStatic` / `binaryFirstFail`; Gecode:
    /// `INT_VAR_NONE`, `INT_VAR_SIZE_MIN`, `INT_VAR_DEGREE_SIZE_MAX` (DomDeg),
    /// `INT_VAR_AFC_SIZE_MAX` (DomWDeg: Gecode's accumulated failure count is
    /// its weighted degree), `INT_VAR_RND` / `INT_VAL_RND` (fixed seed); values
    /// are min-first otherwise.
    pub fn supported_heuristics(self) -> &'static [&'static str] {
        match self {
            Backend::MaxiCp | Backend::Oscar => &["InputOrder", "FirstFail"],
            Backend::Gecode => &[
                "InputOrder",
                "FirstFail",
                "DomDeg",
                "DomWDeg",
                "RandomVar",
                "RandomVal",
            ],
            Backend::Native => crate::model::KNOWN_HEURISTICS,
        }
    }

    /// Validate `model` structurally and against this backend's capability
    /// table; an unsupported heuristic `h` is reported as
    /// `UnsupportedFeature { constraint: "heuristic:h", .. }`.
    pub fn validate_model(self, model: &CpModel) -> Result<(), BridgeError> {
        model.validate()?;
        let unsupported = |what: String| {
            Err(BridgeError::UnsupportedFeature {
                constraint: what,
                backend: self.name().to_string(),
            })
        };
        if let Some(c) = model.constraints.iter().find(|c| !self.supports(&c.kind)) {
            return unsupported(c.kind.clone());
        }
        match model.search.heuristic.as_deref() {
            Some(h) if !self.supported_heuristics().contains(&h) => {
                return unsupported(format!("heuristic:{h}"))
            }
            _ => {}
        }
        if self == Backend::MaxiCp {
            check_maxicp_horizon(model)?;
        }
        Ok(())
    }
}

/// Every constraint kind of [`CpModel`] (see [`CpModel::validate`] for the
/// layouts); all four backends accept all of them.
pub const ALL_KINDS: &[&str] = &[
    "AllDifferent",
    "Element",
    "Table",
    "Circuit",
    "Cumulative",
    "Linear",
    "Sum",
    "Disjunctive",
    "SlidingSequence",
    "LessOrEqual",
    "Equal",
    "NotEqual",
    "Absolute",
    "Mul",
    "Maximum",
    "Minimum",
    "IsEqual",
    "IsLessOrEqual",
    "IsEqualVar",
    "IsLessOrEqualVar",
    "Or",
    "IsOr",
    "NegativeTable",
    "Element2D",
    "LexLeq",
    "Inverse",
    "Regular",
    "BinPacking",
    "BinaryTable",
    "BinaryNegativeTable",
    "BinaryPredicate",
    "GacTable",
    "GacNegativeTable",
];

/// MaxiCP interval variables live in `[0, MAXICP_HORIZON]`
/// (`org.maxicp.Constants.HORIZON`).
pub const MAXICP_HORIZON: i64 = 100_000_000;

/// MaxiCP-specific check: the glue shifts the starts of each
/// `Cumulative`/`Disjunctive` by the smallest start lower bound over its
/// (non-trivial) tasks, so every task must end within `MAXICP_HORIZON` of it:
/// `max_k(start_k.max + d_k) - min_k(start_k.min) <= MAXICP_HORIZON`, else
/// `InvalidModel` (rather than a wrong `Unsat` from the solver).
fn check_maxicp_horizon(model: &CpModel) -> Result<(), BridgeError> {
    for (i, c) in model.constraints.iter().enumerate() {
        let n = c.vars.len();
        let task = |k: usize| -> Option<i64> {
            match c.kind.as_str() {
                // Same filter as MaxiCpGlue: tasks consuming nothing are dropped.
                "Cumulative" => {
                    (c.params[1 + k] > 0 && c.params[1 + n + k] > 0).then(|| c.params[1 + k])
                }
                "Disjunctive" => (c.params[k] > 0).then(|| c.params[k]),
                _ => None,
            }
        };
        let (mut lo, mut hi) = (i128::MAX, i128::MIN);
        for (k, &x) in c.vars.iter().enumerate() {
            if let Some(d) = task(k) {
                let v = &model.vars[x as usize];
                lo = lo.min(v.min as i128);
                hi = hi.max(v.max as i128 + d as i128);
            }
        }
        if hi > lo && hi - lo > MAXICP_HORIZON as i128 {
            return Err(BridgeError::InvalidModel(format!(
                "constraint #{i} ({}): tasks span {} time units, beyond the MaxiCP horizon {MAXICP_HORIZON}",
                c.kind,
                hi - lo
            )));
        }
    }
    Ok(())
}

/// Maximum number of live timed workers (running, or timed out and detached).
pub const MAX_DETACHED_WORKERS: usize = 64;
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Releases one reserved worker slot exactly once, when dropped.
struct Slot(&'static AtomicUsize);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn run_caught<T>(f: impl FnOnce() -> Result<T, BridgeError>) -> Result<T, BridgeError> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".into());
        Err(BridgeError::FfiPanic(msg))
    })
}

/// Run `f`; with `Some(ms)` it runs on a worker thread and `BridgeTimeout` is
/// returned if it exceeds `ms`.
///
/// - `Some(0)` returns `BridgeTimeout(0)` immediately without running `f`.
/// - Panics in `f` are caught on both paths and become `BridgeError::FfiPanic`.
/// - A timed-out worker is detached: it cannot be killed and keeps running
///   (and holding its resources) until `f` returns. To bound the leak, a slot
///   is reserved atomically before each timed worker is spawned and released
///   when the worker finishes; at most [`MAX_DETACHED_WORKERS`] timed workers
///   may be alive at once, beyond that timed runs fail with
///   `BridgeError::WorkerLimit`.
/// - `f` must be `'static`. To wrap a backend, share it:
///   `let b = Arc::new(Mutex::new(backend)); let b2 = Arc::clone(&b);`
///   then `run_with_timeout(Some(ms), move || b2.lock().unwrap().solve(&cfg))`.
pub fn run_with_timeout<T, F>(limit_ms: Option<u64>, f: F) -> Result<T, BridgeError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, BridgeError> + Send + 'static,
{
    run_with_slots(limit_ms, &LIVE, MAX_DETACHED_WORKERS, f)
}

pub(crate) fn run_with_slots<T, F>(
    limit_ms: Option<u64>,
    live: &'static AtomicUsize,
    cap: usize,
    f: F,
) -> Result<T, BridgeError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, BridgeError> + Send + 'static,
{
    let Some(ms) = limit_ms else {
        return run_caught(f);
    };
    if ms == 0 {
        return Err(BridgeError::BridgeTimeout(0));
    }
    // Atomic reserve: increment only while below the cap (CAS loop; `fetch_update`
    // is deprecated on newer toolchains and `try_update` is too new for our MSRV).
    let mut cur = live.load(Ordering::SeqCst);
    loop {
        if cur >= cap {
            return Err(BridgeError::WorkerLimit(cap));
        }
        match live.compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => break,
            Err(n) => cur = n,
        }
    }
    let slot = Slot(live);
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .spawn(move || {
            let _slot = slot;
            let r = run_caught(f);
            let _ = tx.send(r);
        })
        .map_err(|e| BridgeError::NotReady(format!("cannot spawn worker: {e}")))?;
    match rx.recv_timeout(Duration::from_millis(ms)) {
        Ok(r) => r,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            // The worker may have finished right at the deadline.
            rx.try_recv().unwrap_or(Err(BridgeError::BridgeTimeout(ms)))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(BridgeError::NotReady("worker thread vanished".into()))
        }
    }
}

/// Extra time the external bridges' outer watchdog grants past
/// `SolveConfig::time_limit_ms` before abandoning the solver call.
pub const WATCHDOG_GRACE_MS: u64 = 250;
#[cfg_attr(not(any(test, feature = "jvm-bridge", gecode_shim)), allow(dead_code))]
static WATCHDOG_LIVE: AtomicUsize = AtomicUsize::new(0);

/// Outer watchdog of the external bridges. Without a limit, `f` runs inline
/// (panics become `FfiPanic`). With `Some(ms)`, `f` runs on a worker thread
/// (see [`run_with_timeout`]); if it has not returned after
/// `ms + WATCHDOG_GRACE_MS`, the `abandon` flag passed to `f` is raised (the
/// solver stops at its next check), the worker is detached and `Ok(None)` is
/// returned (callers report `Timeout`). Watchdog workers have their own pool
/// of [`MAX_DETACHED_WORKERS`] slots (separate from [`run_with_timeout`]'s);
/// when it is exhausted by abandoned solves, timed solves fail with
/// `WorkerLimit`.
#[cfg_attr(not(any(test, feature = "jvm-bridge", gecode_shim)), allow(dead_code))]
pub(crate) fn watchdog<T, F>(limit_ms: Option<u64>, f: F) -> Result<Option<T>, BridgeError>
where
    T: Send + 'static,
    F: FnOnce(std::sync::Arc<std::sync::atomic::AtomicBool>) -> Result<T, BridgeError>
        + Send
        + 'static,
{
    let abandon = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let a2 = std::sync::Arc::clone(&abandon);
    let Some(ms) = limit_ms else {
        return run_caught(move || f(a2)).map(Some);
    };
    match run_with_slots(
        Some(ms.saturating_add(WATCHDOG_GRACE_MS)),
        &WATCHDOG_LIVE,
        MAX_DETACHED_WORKERS,
        move || f(a2),
    ) {
        Ok(v) => Ok(Some(v)),
        Err(BridgeError::BridgeTimeout(_)) => {
            abandon.store(true, Ordering::Release);
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

fn is_executable_file(p: &Path) -> bool {
    let Ok(md) = std::fs::metadata(p) else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        md.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    true
}

/// Locate a `java` executable via `JAVA_HOME`, then `PATH`.
/// Empty and relative entries are skipped; the result is an absolute path to
/// a regular file (with an exec bit on unix).
pub fn find_java() -> Result<PathBuf, BridgeError> {
    find_java_in(std::env::var_os("JAVA_HOME"), std::env::var_os("PATH"))
}

pub(crate) fn find_java_in(
    java_home: Option<std::ffi::OsString>,
    path: Option<std::ffi::OsString>,
) -> Result<PathBuf, BridgeError> {
    let exe = if cfg!(windows) { "java.exe" } else { "java" };
    if let Some(h) = java_home {
        let p = PathBuf::from(h).join("bin").join(exe);
        if p.is_absolute() && is_executable_file(&p) {
            return Ok(p);
        }
    }
    if let Some(path) = path {
        if let Some(p) = std::env::split_paths(&path)
            .filter(|d| d.is_absolute())
            .map(|d| d.join(exe))
            .find(|p| is_executable_file(p))
        {
            return Ok(p);
        }
    }
    Err(BridgeError::JvmNotFound(
        "set JAVA_HOME or put `java` on PATH".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ConstraintSpec, VarSpec};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn sched(kind: &str, doms: &[(i64, i64)], params: Vec<i64>) -> CpModel {
        CpModel {
            vars: doms
                .iter()
                .enumerate()
                .map(|(i, &(min, max))| VarSpec {
                    name: format!("s{i}"),
                    min,
                    max,
                })
                .collect(),
            constraints: vec![ConstraintSpec {
                kind: kind.into(),
                vars: (0..doms.len() as u32).collect(),
                params,
            }],
            ..Default::default()
        }
    }

    // MaxiCP intervals live in [0, 1e8]; the glue shifts by the minimum
    // start, and spans beyond the horizon are rejected up front.
    #[test]
    fn maxicp_horizon_is_checked_on_the_shifted_span() {
        let h = MAXICP_HORIZON;
        let ok = |m: &CpModel| Backend::MaxiCp.validate_model(m).is_ok();
        // Large positive offsets are fine once shifted (unshifted, MaxiCP would
        // report a wrong Unsat).
        let base = 1 << 29;
        assert!(ok(&sched(
            "Disjunctive",
            &[(base, base + 5), (base, base + 5)],
            vec![2, 3]
        )));
        assert!(ok(&sched(
            "Disjunctive",
            &[(-base, -base + 5), (-base, -base + 5)],
            vec![2, 3]
        )));
        // Span exactly the horizon: accepted; one more: rejected.
        assert!(ok(&sched("Disjunctive", &[(0, 0), (0, h - 3)], vec![1, 3])));
        let m = sched("Disjunctive", &[(0, 0), (0, h - 2)], vec![1, 3]);
        assert!(matches!(
            Backend::MaxiCp.validate_model(&m),
            Err(BridgeError::InvalidModel(_))
        ));
        // Other backends have no horizon.
        assert!(Backend::Gecode.validate_model(&m).is_ok());
        assert!(Backend::Native.validate_model(&m).is_ok());
        // Tasks dropped by the glue (zero duration / demand) do not count.
        assert!(ok(&sched("Disjunctive", &[(-h, -h), (0, 5)], vec![0, 3])));
        let m = sched("Cumulative", &[(-h, -h), (0, 5)], vec![1, 2, 3, 1, 1]);
        assert!(Backend::MaxiCp.validate_model(&m).is_err());
        let m = sched("Cumulative", &[(-h, -h), (0, 5)], vec![1, 2, 3, 0, 1]);
        assert!(ok(&m));
    }

    #[test]
    fn watchdog_returns_at_the_deadline_and_raises_abandon() {
        let seen = Arc::new(AtomicBool::new(false));
        let s2 = Arc::clone(&seen);
        let t0 = std::time::Instant::now();
        let r = watchdog(Some(10), move |abandon| {
            while !abandon.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            s2.store(true, Ordering::SeqCst);
            Ok(1u8)
        });
        assert_eq!(r, Ok(None));
        assert!(t0.elapsed() < Duration::from_millis(10 + WATCHDOG_GRACE_MS + 500));
        for _ in 0..200 {
            if seen.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            seen.load(Ordering::SeqCst),
            "the worker saw the abandon flag"
        );
        assert_eq!(watchdog(Some(1000), |_| Ok(3u8)), Ok(Some(3)));
        assert_eq!(watchdog(None, |_| Ok(4u8)), Ok(Some(4)));
        assert_eq!(
            watchdog::<u8, _>(None, |_| panic!("x")),
            Err(BridgeError::FfiPanic("x".into()))
        );
    }
}

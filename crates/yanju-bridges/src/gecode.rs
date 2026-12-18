// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Gecode bridge. Requires feature `gecode-bridge`.
//! Gecode: <https://www.gecode.org>.
//!
//! Mechanism: a hand-written `extern "C"` C++ shim (`gecode-shim/gecode_shim.cpp`)
//! compiled and linked by `build.rs` (`cc` crate) when the Gecode 6.x headers
//! are found, not bindgen: Gecode's API is C++ (templates, class hierarchies,
//! exceptions) that bindgen cannot bind usefully, and bindgen needs libclang
//! at build time. The shim exposes three functions:
//! `cpg_solve(model, time_ms, node_limit, max_solutions, cancel1, cancel2) -> char*` (the
//! [`crate::textproto`] formats in and out; C++ exceptions become an `E` line),
//! `cpg_free` and `cpg_version`.
//!
//! Setup: Gecode 6.x headers + libraries; `GECODE_DIR` = install prefix
//! (`$GECODE_DIR/include/gecode/...`, `$GECODE_DIR/lib`), optionally
//! `GECODE_LIB_DIR` / `GECODE_LIBS` (see `build.rs`), and `CXXSTDLIB=c++` if
//! Gecode was built against libc++. Without usable Gecode the crate still
//! builds: `build.rs` sets `gecode_not_found` / `gecode_version_mismatch` /
//! `gecode_shim_failed` and [`GecodeBridge::new`] returns the matching error.
//!
//! **Time limits and cancellation.** The shim's clock starts when the model
//! text reaches it, so `SolveConfig::time_limit_ms` covers parsing, posting,
//! root propagation and search. The deadline and the cancel flags are checked
//! between two constraint posts and, through a `Search::Stop`, at every
//! search node (node limit likewise). Not interruptible: Gecode's root
//! propagation (`Space::status()`, which runs the whole initial fix-point)
//! and a single node's fix-point. Outer guarantee: a timed solve runs on a
//! worker thread and the Rust call returns at `time_limit_ms +
//! WATCHDOG_GRACE_MS` at the latest with status `Timeout` (no solution); the
//! abandoned worker's stop flag is raised so it stops at its next check, and
//! it counts against `MAX_DETACHED_WORKERS` until then.
//! [`GecodeBridge::set_cancel_flag`] installs a caller flag read by the shim
//! directly (no polling): raising it stops the solve, status `Unknown` (or
//! `Sat` with the best solution so far). Statistics: `nodes`, failures as
//! `backtracks`, `solutions_found`; `propagation_calls` = 0. `stream_trace`
//! is empty. `SearchSpec::branching` / `consistency` are ignored.

use crate::backend::{Backend, SolverBackend};
use crate::error::BridgeError;
use crate::model::{CpModel, ModelLimits};
use crate::shim::{Loaded, ShimCall};
#[cfg(gecode_shim)]
use crate::textproto;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use yanju_core::{SolveConfig, SolveResult};
use yanju_trace::TraceEvent;

#[cfg(gecode_shim)]
mod ffi {
    use std::os::raw::{c_char, c_longlong};
    extern "C" {
        pub fn cpg_solve(
            model: *const c_char,
            time_ms: c_longlong,
            node_limit: c_longlong,
            max_solutions: c_longlong,
            cancel1: *const u8,
            cancel2: *const u8,
        ) -> *mut c_char;
        pub fn cpg_free(s: *mut c_char);
        pub fn cpg_version() -> *const c_char;
    }
}

/// Run the shim on an encoded model and return its result text.
#[cfg(gecode_shim)]
fn shim_solve(
    text: &str,
    (time, nodes, max): (i64, i64, i64),
    cancel: Option<&AtomicBool>,
    abandon: &AtomicBool,
) -> Result<String, BridgeError> {
    let c = std::ffi::CString::new(text)
        .map_err(|_| BridgeError::InvalidModel("model text contains NUL".into()))?;
    let c1 = cancel.map_or(std::ptr::null(), |f| f.as_ptr() as *const u8);
    let c2 = abandon.as_ptr() as *const u8;
    // SAFETY: `c` is a valid NUL-terminated string and `c1` / `c2` point to
    // live `AtomicBool`s (or are null) for the duration of the call; the shim
    // only reads the flags with atomic loads. `cpg_solve` catches every C++
    // exception and returns a malloc'd string (or NULL on OOM) that we copy
    // and release with `cpg_free`.
    unsafe {
        let p = ffi::cpg_solve(c.as_ptr(), time, nodes, max, c1, c2);
        if p.is_null() {
            return Err(BridgeError::FfiPanic("gecode: out of memory".into()));
        }
        let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
        ffi::cpg_free(p);
        Ok(s)
    }
}

/// The Gecode version the shim was compiled against, if it was built.
pub fn linked_version() -> Option<String> {
    #[cfg(gecode_shim)]
    {
        // SAFETY: returns a pointer to a static NUL-terminated literal.
        let v = unsafe { std::ffi::CStr::from_ptr(ffi::cpg_version()) };
        Some(v.to_string_lossy().into_owned())
    }
    #[cfg(not(gecode_shim))]
    None
}

#[derive(Debug)]
pub struct GecodeBridge {
    loaded: Option<Loaded>,
    limits: ModelLimits,
    #[cfg_attr(not(gecode_shim), allow(dead_code))]
    cancel: Option<Arc<AtomicBool>>,
}

impl GecodeBridge {
    pub fn new() -> Result<Self, BridgeError> {
        #[cfg(gecode_not_found)]
        return Err(BridgeError::Unavailable(
            "gecode (headers not found at build time; set GECODE_DIR)".into(),
        ));
        #[cfg(all(gecode_version_mismatch, not(gecode_not_found)))]
        return Err(BridgeError::GecodeVersionMismatch {
            expected: "6.x".into(),
            found: option_env!("CP_GECODE_VERSION").unwrap_or("unknown").into(),
        });
        #[cfg(all(not(any(gecode_not_found, gecode_version_mismatch)), not(gecode_shim)))]
        return Err(BridgeError::Unavailable(
            "gecode (C++ shim failed to compile; see the yanju-bridges build warnings)".into(),
        ));
        #[cfg(gecode_shim)]
        Ok(Self {
            loaded: None,
            limits: ModelLimits::default(),
            cancel: None,
        })
    }

    /// Replace the default [`ModelLimits`] applied by `load_model`.
    pub fn with_limits(mut self, limits: ModelLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Use `flag` as a cancel flag for every solve: raising it stops the
    /// solve at the next post / search node (status `Unknown`, or `Sat` with
    /// the best solution so far). See the module docs for what is bounded.
    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    /// Enumerate every solution (model-variable order); models without an
    /// objective only. Same contract as `NativeBackend::solve_all`.
    pub fn solve_all(
        &mut self,
        config: &SolveConfig,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        self.solve_all_limited(config, None)
    }

    /// Like [`solve_all`](Self::solve_all) but stops once more than `max`
    /// solutions are found (returns at most `max + 1`; status `Sat`).
    pub fn solve_all_limited(
        &mut self,
        config: &SolveConfig,
        max: Option<usize>,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        self.run_all(config, max)
    }
}

impl SolverBackend for GecodeBridge {
    fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError> {
        self.loaded = Some(Loaded::encode(model, Backend::Gecode, &self.limits)?);
        Ok(())
    }
    /// First solution, or the proven optimum (best so far on a limit) when
    /// the model has an objective.
    fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError> {
        self.run_first(config)
    }
    fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send> {
        Box::new(std::iter::empty())
    }
}

impl ShimCall for GecodeBridge {
    fn loaded_model(&self) -> Option<&Loaded> {
        self.loaded.as_ref()
    }

    /// One shim run (`max_solutions` <= 0: all / optimise to the end).
    #[cfg_attr(not(gecode_shim), allow(unused_variables))]
    fn call(
        &self,
        cfg: &SolveConfig,
        max_solutions: i64,
    ) -> Result<(crate::textproto::Decoded, u64), BridgeError> {
        let l = self.loaded()?;
        #[cfg(gecode_shim)]
        {
            let t0 = std::time::Instant::now();
            let (time, nodes) = textproto::limits(cfg);
            let (text, ext) = (Arc::clone(&l.text), self.cancel.clone());
            let out = crate::backend::watchdog(cfg.time_limit_ms, move |abandon| {
                shim_solve(
                    &text,
                    (time, nodes, max_solutions),
                    ext.as_deref(),
                    &abandon,
                )
            })?;
            let d = match out {
                Some(out) => textproto::decode_result(&out, l.n_vars, Backend::Gecode.name())?,
                None => textproto::Decoded::abandoned(),
            };
            Ok((
                d,
                u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            ))
        }
        #[cfg(not(gecode_shim))]
        {
            let _ = l;
            Err(BridgeError::Unavailable("gecode".into()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit;
    use yanju_core::SolveStatus;

    #[test]
    fn new_reports_build_state() {
        match GecodeBridge::new() {
            Ok(_) => assert!(linked_version().is_some_and(|v| v.starts_with("6."))),
            Err(e) => assert!(
                matches!(
                    e,
                    BridgeError::Unavailable(_) | BridgeError::GecodeVersionMismatch { .. }
                ),
                "{e:?}"
            ),
        }
    }

    fn mk() -> GecodeBridge {
        GecodeBridge::new().expect("requires libgecode (GECODE_DIR at build time)")
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn queens_8_first_solution_and_all_92() {
        let m = testkit::queens(8);
        let mut b = mk();
        b.load_model(&m).unwrap();
        let r = b.solve(&SolveConfig::default()).unwrap();
        assert_eq!(r.status, SolveStatus::Sat);
        let x = testkit::values(&r, m.vars.len());
        assert!(testkit::queens_ok(&x[..8], 8), "{x:?}");
        testkit::check_solution(&m, &x);
        let (all, r) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(all.len(), 92);
        assert_eq!(r.stats.solutions_found, 92);
        assert!(all.iter().all(|s| testkit::queens_ok(&s[..8], 8)));
        let (some, r) = b
            .solve_all_limited(&SolveConfig::default(), Some(3))
            .unwrap();
        assert_eq!(some.len(), 4);
        assert_eq!(r.status, SolveStatus::Sat);
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn each_supported_kind_solves() {
        testkit::solves_each_kind(mk);
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn optimum_matches_native_on_random_models() {
        let kinds = Backend::Gecode.supported_constraints();
        let (sat, unsat) = testkit::cross_check_with_native(37, 300, kinds, mk);
        assert!(sat > 40 && unsat > 10, "sat {sat} unsat {unsat}");
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn all_solutions_match_native_on_each_new_kind() {
        let (sat, unsat) = testkit::all_solutions_match_native(41, 40, testkit::NEW_KINDS, |m| {
            let mut b = mk();
            b.load_model(m).unwrap();
            b.solve_all(&SolveConfig::default()).unwrap().0
        });
        assert!(sat > 200 && unsat > 100, "sat {sat} unsat {unsat}");
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn edge_case_models_match_native() {
        testkit::edge_cases_match_native(mk);
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn cancel_flag_and_time_limit() {
        testkit::cancel_and_time_limit(mk, |b, f| b.set_cancel_flag(f), |b, c| b.solve_all(c));
    }

    // Gecode's Int::OutOfLimits is an invalid model, not a panic.
    #[cfg(gecode_shim)]
    #[test]
    #[ignore = "requires libgecode"]
    fn out_of_limits_is_invalid_model() {
        let flag = AtomicBool::new(false);
        let out = shim_solve(
            "V 1 -2147483647 0\nH InputOrder\n",
            (-1, -1, 1),
            None,
            &flag,
        )
        .unwrap();
        assert!(
            matches!(
                textproto::decode_result(&out, 1, "gecode"),
                Err(BridgeError::InvalidModel(_))
            ),
            "{out}"
        );
        let out = shim_solve(
            "V 2 0 3 0 3\nC Sum 2 0 1 1 2147483647\nH InputOrder\n",
            (-1, -1, 1),
            None,
            &flag,
        )
        .unwrap();
        assert!(
            matches!(
                textproto::decode_result(&out, 2, "gecode"),
                Err(BridgeError::InvalidModel(_))
            ),
            "{out}"
        );
    }

    #[test]
    #[ignore = "requires libgecode"]
    fn every_heuristic_and_limits() {
        for h in Backend::Gecode.supported_heuristics() {
            let mut m = testkit::queens(8);
            m.search.heuristic = Some(h.to_string());
            let mut b = mk();
            b.load_model(&m).unwrap();
            let r = b.solve(&SolveConfig::default()).unwrap();
            assert!(testkit::queens_ok(&testkit::values(&r, 8), 8), "{h}");
        }
        let mut b = mk();
        b.load_model(&testkit::queens(30)).unwrap();
        let cfg = SolveConfig {
            node_limit: Some(0),
            ..Default::default()
        };
        assert_eq!(b.solve(&cfg).unwrap().status, SolveStatus::Unknown);
        let cfg = SolveConfig {
            time_limit_ms: Some(0),
            ..Default::default()
        };
        assert_eq!(b.solve(&cfg).unwrap().status, SolveStatus::Timeout);
        b.load_model(&testkit::queens(3)).unwrap();
        assert_eq!(
            b.solve(&SolveConfig::default()).unwrap().status,
            SolveStatus::Unsat
        );
        let mut m = testkit::queens(3);
        m.search.heuristic = Some("ImpactBased".into());
        assert!(matches!(
            b.load_model(&m),
            Err(BridgeError::UnsupportedFeature { .. })
        ));
    }
}

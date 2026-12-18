// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-bridges: bridges to MaxiCP (<https://github.com/aia-uclouvain/maxicp>),
//! OscaR (<https://bitbucket.org/oscarlib/oscar>) and Gecode
//! (<https://www.gecode.org>) (specs.md Feature 4).
//!
//! The non-FFI logic (error enum, `CpModel` IR + validation, backend capability
//! tables, timeout handling, JVM detection) is always compiled and testable.
//! `NativeBackend` (always available) runs models on this platform's own solver.
//! External-solver bridges are behind features (setup in each module):
//!
//! - `jvm-bridge`: MaxiCpBridge (MaxiCP 1.0.0) and OscarBridge (OscaR 4.0.0),
//!   in-process JVM via j4rs plus a small Java glue class per solver
//!   (`java/*.java`, compiled at first use), see `jvm`.
//! - `gecode-bridge`: GecodeBridge (Gecode 6.x) through a hand-written
//!   `extern "C"` C++ shim (`gecode-shim/`) compiled by `build.rs` when the
//!   Gecode headers are found (`GECODE_DIR`); otherwise a stub returning
//!   `Unavailable`.
//!
//! All bridges share the line-based wire format of [`textproto`].

pub mod backend;
pub mod error;
#[cfg(any(test, feature = "jvm-bridge"))]
pub(crate) mod glue_cache;
#[cfg(any(test, feature = "jvm-bridge"))]
pub(crate) mod jars;
#[cfg(feature = "jvm-bridge")]
pub mod jvm;
pub mod model;
pub mod native;
#[cfg(any(feature = "jvm-bridge", feature = "gecode-bridge"))]
mod shim;
#[cfg(test)]
pub(crate) mod testkit;
pub mod textproto;

pub use backend::{find_java, run_with_timeout, Backend, SolverBackend};
pub use error::BridgeError;
pub use model::{ConstraintSpec, CpModel, ModelLimits, ObjectiveSpec, SearchSpec, VarSpec};
pub use native::NativeBackend;

#[cfg(feature = "gecode-bridge")]
pub mod gecode;
#[cfg(feature = "jvm-bridge")]
pub mod maxicp;
#[cfg(feature = "jvm-bridge")]
pub mod oscar;

#[cfg(feature = "gecode-bridge")]
pub use gecode::GecodeBridge;
#[cfg(feature = "jvm-bridge")]
pub use maxicp::MaxiCpBridge;
#[cfg(feature = "jvm-bridge")]
pub use oscar::OscarBridge;

/// Lists the native bridges compiled into this build.
pub struct BridgeInfo;

impl BridgeInfo {
    #[allow(unused_mut, clippy::vec_init_then_push)]
    pub fn available_bridges() -> Vec<&'static str> {
        let mut v = Vec::new();
        #[cfg(feature = "jvm-bridge")]
        {
            v.push("maxicp");
            v.push("oscar");
        }
        #[cfg(feature = "gecode-bridge")]
        v.push("gecode");
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(kind: &str) -> CpModel {
        CpModel {
            vars: vec![VarSpec {
                name: "x".into(),
                min: 0,
                max: 3,
            }],
            constraints: vec![ConstraintSpec {
                kind: kind.into(),
                vars: vec![0],
                params: if kind == "SlidingSequence" {
                    vec![1, 0, 1]
                } else {
                    vec![]
                },
            }],
            ..Default::default()
        }
    }

    #[test]
    fn error_display() {
        assert!(BridgeError::JvmNotFound("x".into())
            .to_string()
            .contains("JVM not found"));
        assert!(BridgeError::BridgeTimeout(5).to_string().contains("5 ms"));
        let e = BridgeError::GecodeVersionMismatch {
            expected: "6".into(),
            found: "5".into(),
        };
        assert!(e.to_string().contains("expected 6, found 5"));
        let e = BridgeError::UnsupportedFeature {
            constraint: "Sequence".into(),
            backend: "maxicp".into(),
        };
        assert_eq!(
            e.to_string(),
            "constraint `Sequence` is not supported by backend `maxicp`"
        );
    }

    #[test]
    fn capability_maps_to_unsupported_feature() {
        assert!(Backend::Oscar
            .validate_model(&model("SlidingSequence"))
            .is_ok());
        assert_eq!(
            Backend::MaxiCp.validate_model(&model("SequenceVar")),
            Err(BridgeError::UnsupportedFeature {
                constraint: "SequenceVar".into(),
                backend: "maxicp".into()
            })
        );
        let mut m = model("AllDifferent");
        m.search.heuristic = Some("DomWDeg".into());
        assert_eq!(
            Backend::MaxiCp.validate_model(&m),
            Err(BridgeError::UnsupportedFeature {
                constraint: "heuristic:DomWDeg".into(),
                backend: "maxicp".into()
            })
        );
        assert!(Backend::Gecode.validate_model(&m).is_ok());
        m.search.heuristic = Some("ImpactBased".into());
        assert!(Backend::Gecode.validate_model(&m).is_err());
        assert!(Backend::Native.validate_model(&m).is_ok());
        assert!(matches!(
            Backend::Gecode.validate_model(&model("Bogus")),
            Err(BridgeError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn invalid_models_rejected() {
        let mut m = model("AllDifferent");
        m.constraints[0].vars = vec![7];
        assert!(matches!(m.validate(), Err(BridgeError::InvalidModel(_))));
        let mut m = model("AllDifferent");
        m.vars[0].min = 9;
        assert!(matches!(m.validate(), Err(BridgeError::InvalidModel(_))));
        let mut m = model("AllDifferent");
        m.objective = Some(ObjectiveSpec {
            var: 3,
            minimize: true,
        });
        assert!(matches!(m.validate(), Err(BridgeError::InvalidModel(_))));
    }

    #[test]
    fn timeout_path() {
        let live: &'static std::sync::atomic::AtomicUsize =
            Box::leak(Box::new(std::sync::atomic::AtomicUsize::new(0)));
        let r: Result<u32, _> = backend::run_with_slots(Some(20), live, 64, || {
            std::thread::sleep(std::time::Duration::from_millis(500));
            Ok(1)
        });
        assert_eq!(r, Err(BridgeError::BridgeTimeout(20)));
        assert_eq!(
            backend::run_with_slots(Some(1000), live, 64, || Ok(7)),
            Ok(7)
        );
        assert_eq!(run_with_timeout(None, || Ok(8)), Ok(8));
    }

    #[test]
    fn jvm_not_found() {
        let r = backend::find_java_in(Some("/nonexistent".into()), Some("/nonexistent2".into()));
        assert!(matches!(r, Err(BridgeError::JvmNotFound(_))));
    }

    #[test]
    fn send_sync() {
        fn ok<T: Send + Sync>() {}
        ok::<BridgeError>();
        ok::<CpModel>();
        ok::<Backend>();
        fn send<T: Send>() {}
        send::<Box<dyn SolverBackend>>();
    }

    #[test]
    fn bridge_info_without_features() {
        let _ = BridgeInfo::available_bridges();
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    fn vs(n: usize) -> Vec<VarSpec> {
        (0..n)
            .map(|i| VarSpec {
                name: format!("v{i}"),
                min: 0,
                max: 9,
            })
            .collect()
    }
    fn cm(kind: &str, vars: Vec<u32>, params: Vec<i64>, n: usize) -> CpModel {
        CpModel {
            vars: vs(n),
            constraints: vec![ConstraintSpec {
                kind: kind.into(),
                vars,
                params,
            }],
            ..Default::default()
        }
    }
    fn invalid(m: &CpModel) -> bool {
        matches!(m.validate(), Err(BridgeError::InvalidModel(_)))
    }

    #[test]
    fn zero_limit_never_runs_f() {
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r2 = ran.clone();
        let r = run_with_timeout(Some(0), move || {
            r2.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(1u8)
        });
        assert_eq!(r, Err(BridgeError::BridgeTimeout(0)));
        assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn panics_caught_in_both_paths() {
        for lim in [None, Some(1000)] {
            let r = run_with_timeout::<u8, _>(lim, || panic!("boom"));
            assert_eq!(r, Err(BridgeError::FfiPanic("boom".into())));
        }
    }

    #[test]
    fn detached_workers_are_bounded() {
        use std::sync::{atomic::AtomicUsize, mpsc};
        // Test a private pool so the runner can execute the panic test
        // in parallel without starving the process-wide production pool.
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        const CAP: usize = 4;
        let mut releases = Vec::new();
        for _ in 0..CAP {
            let (release, wait) = mpsc::channel::<()>();
            releases.push(release);
            let result = backend::run_with_slots(Some(5), &LIVE, CAP, move || {
                // Keep the slot occupied after the outer timeout, until this
                // test drops the sender. A deadline also bounds test workers.
                let _ = wait.recv_timeout(std::time::Duration::from_secs(5));
                Ok(1u8)
            });
            assert_eq!(result, Err(BridgeError::BridgeTimeout(5)));
        }
        let result = backend::run_with_slots(Some(5), &LIVE, CAP, || Ok(1u8));
        assert_eq!(result, Err(BridgeError::WorkerLimit(CAP)));
        drop(releases);
    }

    #[test]
    fn worker_cap_holds_under_concurrency() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let live: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        let hs: Vec<_> = (0..200)
            .map(|_| {
                std::thread::spawn(move || {
                    backend::run_with_slots(Some(20), live, 64, || {
                        std::thread::sleep(std::time::Duration::from_millis(800));
                        Ok(1u8)
                    })
                })
            })
            .collect();
        let (mut timeouts, mut limited) = (0, 0);
        for h in hs {
            match h.join().unwrap() {
                Err(BridgeError::BridgeTimeout(_)) => timeouts += 1,
                Err(BridgeError::WorkerLimit(64)) => limited += 1,
                other => panic!("{other:?}"),
            }
        }
        assert!(timeouts <= 64, "{timeouts} detached");
        assert_eq!(timeouts + limited, 200);
        assert!(limited >= 136);
        // All slots are released exactly once (no leak, no underflow).
        for _ in 0..100 {
            if live.load(Ordering::SeqCst) == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn find_java_rejects_relative_empty_and_nonexec() {
        let d = std::env::temp_dir().join(format!("cpb-java-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let j = d.join("java");
        std::fs::write(&j, b"x").unwrap();
        let path = |p: &str| Some(std::ffi::OsString::from(p));
        // empty + relative entries, then a non-exec file
        assert!(backend::find_java_in(None, path(&format!(":rel:{}", d.display()))).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&j, std::fs::Permissions::from_mode(0o755)).unwrap();
            let found =
                backend::find_java_in(None, path(&format!(":rel:{}", d.display()))).unwrap();
            assert_eq!(found, j);
            assert!(found.is_absolute());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn per_kind_validation() {
        assert!(invalid(&cm("AllDifferent", vec![], vec![], 0)));
        assert!(!invalid(&cm("AllDifferent", vec![0, 1], vec![], 2)));
        assert!(!invalid(&cm("AllDifferent", vec![0, 1], vec![0], 2)));
        assert!(!invalid(&cm("AllDifferent", vec![0, 1], vec![1], 2)));
        assert!(invalid(&cm("AllDifferent", vec![0, 1], vec![2], 2)));
        assert!(invalid(&cm("AllDifferent", vec![0, 1], vec![1, 1], 2)));
        assert!(invalid(&cm("Element", vec![0], vec![1, 2], 2)));
        assert!(invalid(&cm("Element", vec![0, 1], vec![], 2)));
        assert!(!invalid(&cm("Element", vec![0, 1], vec![1, 2], 2)));
        assert!(invalid(&cm("Table", vec![0, 1], vec![1, 2, 3], 2)));
        assert!(!invalid(&cm("Table", vec![0, 1], vec![], 2)));
        assert!(!invalid(&cm("Table", vec![0, 1], vec![1, 2, 3, 4], 2)));
        assert!(invalid(&cm("Linear", vec![0, 1], vec![1, 1], 2)));
        assert!(!invalid(&cm("Linear", vec![0, 1], vec![1, 1, 5], 2)));
        // Cumulative: 2 tasks -> [cap, d1, d2, r1, r2]
        assert!(invalid(&cm("Cumulative", vec![0, 1], vec![], 2)));
        assert!(invalid(&cm("Cumulative", vec![0, 1], vec![3, 1, 1, 1], 2)));
        assert!(invalid(&cm(
            "Cumulative",
            vec![0, 1],
            vec![3, 1, -1, 1, 1],
            2
        )));
        assert!(!invalid(&cm(
            "Cumulative",
            vec![0, 1],
            vec![3, 1, 2, 1, 1],
            2
        )));
        assert!(invalid(&cm("Disjunctive", vec![0, 1], vec![1], 2)));
        assert!(invalid(&cm(
            "SlidingSequence",
            vec![0, 1],
            vec![3, 0, 1],
            2
        )));
        assert!(!invalid(&cm(
            "SlidingSequence",
            vec![0, 1],
            vec![2, 0, 1, 1],
            2
        )));
        // Relations, arithmetic, reified and further globals: (kind, vars, params, valid).
        let cases: &[(&str, &[u32], &[i64], bool)] = &[
            ("LessOrEqual", &[0, 1], &[], true),
            ("Equal", &[0, 1], &[-3], true),
            ("NotEqual", &[0], &[1], false),
            ("NotEqual", &[0, 1], &[1, 2], false),
            ("Absolute", &[0, 1], &[], true),
            ("Absolute", &[0, 1], &[1], false),
            ("Mul", &[0, 1], &[], false),
            ("Mul", &[0, 1, 2], &[], true),
            ("Maximum", &[0], &[], false),
            ("Minimum", &[0, 1, 2], &[], true),
            ("IsEqual", &[0, 1], &[], false),
            ("IsLessOrEqual", &[0, 1], &[2], true),
            ("IsEqualVar", &[0, 1], &[], false),
            ("IsLessOrEqualVar", &[0, 1, 2], &[], true),
            ("Or", &[0], &[], true),
            ("IsOr", &[0], &[], false),
            ("NegativeTable", &[0, 1], &[1, 2, 3], false),
            ("NegativeTable", &[0, 1], &[], true),
            ("Element2D", &[0, 1, 2], &[2, 2, 1, 2, 3, 4], true),
            ("Element2D", &[0, 1, 2], &[2, 2, 1, 2, 3], false),
            ("Element2D", &[0, 1, 2], &[0, 0], false),
            ("LexLeq", &[0, 1, 2], &[], false),
            ("Inverse", &[0, 1, 2, 3], &[], true),
            ("Regular", &[0, 1], &[2, 0, 1, 1, 0, 0, 1], true),
            ("Regular", &[0, 1], &[2, 2, 0], false),
            ("Regular", &[0, 1], &[2, 0, 1, 5], false),
            ("Regular", &[0, 1], &[2, 0, 0, 0, 0, 3], false),
            ("Regular", &[0, 1], &[2, 0, 0, 0, 0], false),
            ("BinPacking", &[0, 1, 2], &[3, 2], true),
            ("BinPacking", &[0, 1], &[3, 2], false),
            ("BinPacking", &[0, 1, 2], &[3, -1], false),
        ];
        for &(kind, vars, params, ok) in cases {
            let m = cm(kind, vars.to_vec(), params.to_vec(), 4);
            assert_eq!(!invalid(&m), ok, "{kind} {vars:?} {params:?}");
        }
        // duplicate-free unknown kinds still pass structural validation
        assert!(!invalid(&cm("Bogus", vec![0], vec![], 1)));
    }

    #[test]
    fn heuristic_validated() {
        let mut m = cm("AllDifferent", vec![0], vec![], 1);
        m.search.heuristic = Some("bogus".into());
        assert!(invalid(&m));
        m.search.heuristic = Some("FirstFail".into());
        assert!(m.validate().is_ok());
    }

    #[test]
    fn model_serde_u32_and_negative_index_rejected() {
        let bad = r#"{"vars":[],"constraints":[{"kind":"AllDifferent","vars":[-1],"params":[]}],"objective":null,"search":{"branching":[],"heuristic":null}}"#;
        assert!(serde_json::from_str::<CpModel>(bad).is_err());
    }

    #[test]
    fn sequence_capabilities_split() {
        // Verified tables: SlidingSequence is translated by every backend;
        // SequenceVar has no IR layout, so no backend accepts it.
        for b in [
            Backend::MaxiCp,
            Backend::Oscar,
            Backend::Gecode,
            Backend::Native,
        ] {
            assert!(b.supports("SlidingSequence"), "{b:?}");
            assert!(b.supports("Disjunctive"), "{b:?}");
            assert!(!b.supports("SequenceVar"), "{b:?}");
        }
    }
}

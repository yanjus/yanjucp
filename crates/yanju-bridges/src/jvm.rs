// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Process-wide JVM for the JVM bridges (feature `jvm-bridge`, via j4rs).
//!
//! JNI allows one JVM per process and its class path is fixed when it is
//! created, so the first bridge that needs it creates it with every solver
//! jar known at that point (`MAXICP_JAR`, `OSCAR_JAR`, plus the glue classes
//! compiled for them). Set all `*_JAR` variables before the first solve in a
//! process. Each variable is a path list (`:`-separated on Unix): the solver
//! jar first, then any runtime dependency jars (OscaR needs the Scala 3
//! runtime: `scala3-library_3` and `scala-library`). An unset variable means
//! the public release pinned in `jars.rs` (MaxiCP 1.0.0, OscaR 4.0.0 with
//! Scala 3.3.8 / 2.13.18), downloaded once from Maven Central into the
//! private cache below and checked against its SHA-256; `CP_BRIDGES_OFFLINE=1`
//! turns the download off, `CP_BRIDGES_MAVEN_URL` picks a mirror.
//!
//! **Glue classes** (`java/*.java`, embedded with `include_str!`) are compiled
//! on first use with the JDK's `javac` (next to the `java` found by
//! [`find_java`]) into a private per-user cache: `$CP_BRIDGES_CACHE_DIR`,
//! else `$XDG_CACHE_HOME/yanju-bridges`, else `$HOME/.cache/yanju-bridges` (never a
//! shared temp directory). The cache root must be owned by the current user
//! and not group/other-writable (created 0700; otherwise the bridge refuses
//! it with `NotReady`); entries are built in a private temporary directory,
//! published by an atomic rename, and every class file is checked against a
//! SHA-256 manifest before each JVM start (see `glue_cache.rs`). The entry key
//! covers the glue source, the solver class path (paths, sizes, mtimes) and
//! the JDK identity (`javac` path + `javac -version`). A JRE without `javac`
//! is not enough: `JvmNotFound` explains it.
//!
//! **j4rs assets**: j4rs needs its `jassets/j4rs-*.jar`, which its build
//! script copies into the cargo build directory. Set `CP_BRIDGES_J4RS_BASE`
//! to the directory that contains `jassets/` (passed to
//! `JvmBuilder::with_base_path`); when unset it is searched next to the
//! running executable and its ancestors (`<dir>/jassets` or
//! `<dir>/build/jassets`, which covers test binaries, examples and binaries
//! for both the classic `target/<profile>/deps` layout and cargo's
//! `build-dir` layout, `target/<profile>/build/<pkg>/<hash>/out`). Not found
//! is a clear `NotReady` error (j4rs' own search would loop). j4rs' native
//! callback library is not used, so it is not loaded (no "no j4rs in
//! java.library.path" noise on stderr). j4rs locates `libjvm` through
//! `JAVA_HOME` (or `java` on `PATH`) at run time.
//!
//! **Time limits and cancellation** (both JVM bridges; Gecode is analogous,
//! see `gecode.rs`): the glue's clock starts when it receives the model, so
//! `SolveConfig::time_limit_ms` covers model posting, root propagation and
//! search (but not the one-off JVM start / glue compilation, which happen
//! before the clock starts). The deadline and the cancel flag are checked
//! between two constraint posts and at every search node; what cannot be
//! interrupted is a single post's propagation fix-point (MaxiCP and OscaR
//! propagate on `post`) and a single node's fix-point. As an outer guarantee
//! a timed solve runs on a worker thread and the Rust call returns at
//! `time_limit_ms + WATCHDOG_GRACE_MS` at the latest with status `Timeout`
//! (no solution); the abandoned worker is told to stop (it stops at its next
//! check) and counts against `MAX_DETACHED_WORKERS` until it does. A
//! `set_cancel_flag` flag is forwarded to the glue (polled every few ms);
//! raising it stops the solve like a limit, status `Unknown` (or `Sat` with
//! the best solution so far).

use crate::backend::{find_java, Backend};
use crate::error::BridgeError;
use crate::glue_cache;
use crate::model::{CpModel, ModelLimits};
use crate::shim::{Loaded, ShimCall};
use crate::textproto;
use j4rs::InvocationArg;
use j4rs::{ClasspathEntry, Instance, Jvm, JvmBuilder};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};
use yanju_core::{SolveConfig, SolveResult};

/// A glue class source compiled against one solver jar.
#[derive(Debug)]
pub(crate) struct Glue {
    /// Fully-qualified glue class name.
    pub class: &'static str,
    /// Env var holding the solver class path.
    pub jar_env: &'static str,
    /// File name (`Foo.java`) and source text.
    pub file: &'static str,
    pub source: &'static str,
}

pub(crate) const MAXICP_GLUE: Glue = Glue {
    class: "cpbridges.MaxiCpGlue",
    jar_env: "MAXICP_JAR",
    file: "MaxiCpGlue.java",
    source: include_str!("../java/MaxiCpGlue.java"),
};

pub(crate) const OSCAR_GLUE: Glue = Glue {
    class: "cpbridges.OscarGlue",
    jar_env: "OSCAR_JAR",
    file: "OscarGlue.java",
    source: include_str!("../java/OscarGlue.java"),
};

const ALL_GLUE: &[Glue] = &[MAXICP_GLUE, OSCAR_GLUE];

/// `None`: not created yet; `Some(Ok(jars))`: created with these jar env vars
/// on the class path; `Some(Err)`: creation failed (never retried).
static STATE: Mutex<Option<Result<Vec<&'static str>, BridgeError>>> = Mutex::new(None);

/// `javac` next to `java`.
fn javac_for(java: &Path) -> Result<PathBuf, BridgeError> {
    let javac = java.with_file_name(if cfg!(windows) { "javac.exe" } else { "javac" });
    if !javac.is_file() {
        return Err(BridgeError::JvmNotFound(format!(
            "`{}` not found: the JVM bridges compile their glue class at first use and need a JDK (not a JRE)",
            javac.display()
        )));
    }
    Ok(std::fs::canonicalize(&javac).unwrap_or(javac))
}

/// Cache key: SHA-256 over the JDK identity, the solver class path (each
/// entry's path, size and mtime) and the glue source.
pub(crate) fn cache_key(javac: &Path, jdk_version: &str, cp: &str, g: &Glue) -> String {
    let mut s = format!("v2\0{}\0{jdk_version}\0", javac.display());
    for p in std::env::split_paths(cp) {
        let (len, mtime) = std::fs::metadata(&p)
            .map(|m| {
                let t = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                (m.len(), t)
            })
            .unwrap_or((0, 0));
        s.push_str(&format!("{}\0{len}\0{mtime}\0", p.display()));
    }
    s.push_str(&format!("{}\0{}", g.file, g.source));
    glue_cache::hex(&glue_cache::sha256(s.as_bytes())[..16])
}

/// Compile `g` against the class path `cp` (cached, see the module docs);
/// returns the verified class directory.
fn compile_glue(java: &Path, cp: &str, g: &Glue) -> Result<PathBuf, BridgeError> {
    let javac = javac_for(java)?;
    let v = std::process::Command::new(&javac)
        .arg("-version")
        .output()
        .map_err(|e| BridgeError::NotReady(format!("cannot run {}: {e}", javac.display())))?;
    let version = format!(
        "{}{}",
        String::from_utf8_lossy(&v.stdout),
        String::from_utf8_lossy(&v.stderr)
    );
    let key = cache_key(&javac, version.trim(), cp, g);
    let root = glue_cache::default_base()?;
    glue_cache::ensure_entry(&root, &key, glue_cache::current_uid(), |tmp| {
        let src_dir = tmp.join("src");
        std::fs::create_dir(&src_dir).map_err(|e| {
            BridgeError::NotReady(format!("cannot create {}: {e}", src_dir.display()))
        })?;
        let src = src_dir.join(g.file);
        std::fs::write(&src, g.source)
            .map_err(|e| BridgeError::NotReady(format!("cannot write {}: {e}", src.display())))?;
        let o = std::process::Command::new(&javac)
            .arg("-nowarn")
            .arg("-cp")
            .arg(cp)
            .arg("-d")
            .arg(tmp.join("classes"))
            .arg(&src)
            .output()
            .map_err(|e| BridgeError::NotReady(format!("cannot run javac: {e}")))?;
        if !o.status.success() {
            return Err(BridgeError::NotReady(format!(
                "javac failed on {} (is {} the right solver class path?): {}",
                g.file,
                cp,
                String::from_utf8_lossy(&o.stderr)
            )));
        }
        Ok(())
    })
}

/// The class path named by `env` (solver jar first, then dependencies),
/// every entry checked to be an existing file. When `env` is unset, the
/// pinned jars are fetched from Maven Central into the private cache (see
/// `jars.rs`; `CP_BRIDGES_OFFLINE=1` turns that off).
pub(crate) fn solver_jar(env: &str) -> Result<String, BridgeError> {
    let parts: Vec<PathBuf> = match std::env::var_os(env).filter(|v| !v.is_empty()) {
        Some(v) => std::env::split_paths(&v).collect(),
        None => {
            let pinned = crate::jars::for_env(env)
                .ok_or_else(|| BridgeError::NotReady(format!("{env} env var not set")))?;
            crate::jars::fetch_default(env, pinned)?
        }
    };
    if let Some(p) = parts.iter().find(|p| !p.is_file()) {
        return Err(BridgeError::NotReady(format!(
            "{env}: {} is not a file",
            p.display()
        )));
    }
    std::env::join_paths(&parts)
        .map(|s| s.to_string_lossy().into_owned())
        .map_err(|e| BridgeError::NotReady(format!("{env}: {e}")))
}

fn has_j4rs_jar(jassets: &Path) -> bool {
    std::fs::read_dir(jassets).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.starts_with("j4rs-") && n.ends_with(".jar")
        })
    })
}

/// The j4rs base directory (the one holding `jassets/`) for an executable at
/// `exe`: the nearest ancestor `a` (up to 6 levels) with `a/jassets` or
/// `a/build/jassets` holding the j4rs jar.
pub(crate) fn find_j4rs_base(exe: &Path) -> Option<PathBuf> {
    exe.ancestors()
        .skip(1)
        .take(6)
        .flat_map(|a| [a.to_path_buf(), a.join("build")])
        .find(|b| has_j4rs_jar(&b.join("jassets")))
}

/// `CP_BRIDGES_J4RS_BASE`, else [`find_j4rs_base`] of the current executable.
fn j4rs_base() -> Result<PathBuf, BridgeError> {
    if let Some(v) = std::env::var_os("CP_BRIDGES_J4RS_BASE").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(v);
        if !has_j4rs_jar(&p.join("jassets")) {
            return Err(BridgeError::NotReady(format!(
                "CP_BRIDGES_J4RS_BASE={}: no jassets/j4rs-*.jar there",
                p.display()
            )));
        }
        return Ok(p);
    }
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|e| BridgeError::NotReady(format!("cannot locate the executable: {e}")))?;
    find_j4rs_base(&exe).ok_or_else(|| {
        BridgeError::NotReady(format!(
            "j4rs assets (jassets/j4rs-*.jar) not found near {}; set CP_BRIDGES_J4RS_BASE to the directory holding `jassets/` (in the cargo build directory, e.g. target/debug or target/debug/build)",
            exe.display()
        ))
    })
}

fn create() -> Result<(Jvm, Vec<&'static str>), BridgeError> {
    let java = find_java()?;
    let base = j4rs_base()?;
    let mut entries: Vec<String> = Vec::new();
    let mut jars = Vec::new();
    for g in ALL_GLUE {
        let Ok(cp) = solver_jar(g.jar_env) else {
            continue;
        };
        let dir = compile_glue(&java, &cp, g)?;
        entries.extend(std::env::split_paths(&cp).map(|p| p.display().to_string()));
        entries.push(dir.display().to_string());
        jars.push(g.jar_env);
    }
    // One entry holding the whole path list (j4rs joins entries with the
    // platform separator anyway).
    let cp = std::env::join_paths(&entries)
        .map_err(|e| BridgeError::NotReady(format!("bad class path: {e}")))?
        .to_string_lossy()
        .into_owned();
    let base = base.to_string_lossy().into_owned();
    let mut b = JvmBuilder::new();
    let b = b.with_base_path(&base).skip_setting_native_lib();
    let jvm = if entries.is_empty() {
        b.build()
    } else {
        b.classpath_entry(ClasspathEntry::new(&cp)).build()
    }
    .map_err(|e| BridgeError::JvmNotFound(format!("cannot start the JVM: {e}")))?;
    Ok((jvm, jars))
}

/// A `Jvm` handle attached to the calling thread; the JVM is created on the
/// first call. Fails with `NotReady` if the JVM was created before
/// `required_jar` was set (its class path cannot change).
pub(crate) fn attach(required_jar: &'static str) -> Result<Jvm, BridgeError> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    match &*st {
        Some(Ok(jars)) => {
            if !jars.contains(&required_jar) {
                return Err(BridgeError::NotReady(format!(
                    "the process JVM was started without {required_jar} on its class path; set it before the first JVM bridge use"
                )));
            }
            Jvm::attach_thread()
                .map_err(|e| BridgeError::NotReady(format!("cannot attach to the JVM: {e}")))
        }
        Some(Err(e)) => Err(e.clone()),
        None => {
            let r = create();
            *st = Some(r.as_ref().map(|(_, j)| j.clone()).map_err(Clone::clone));
            let (jvm, jars) = r?;
            if !jars.contains(&required_jar) {
                return Err(BridgeError::NotReady(format!(
                    "{required_jar} env var not set"
                )));
            }
            Ok(jvm)
        }
    }
}

/// Map a j4rs error (usually a Java exception) to a bridge error.
pub(crate) fn java_err(backend: &str) -> impl Fn(j4rs::errors::J4RsError) -> BridgeError + '_ {
    move |e| BridgeError::FfiPanic(format!("{backend} (java): {e}"))
}

/// Poll period of the cancel watcher.
const WATCH_POLL: Duration = Duration::from_millis(5);

/// Forward `ext` / `abandon` to the glue's `cancel()` until `done`.
fn watch(done: &AtomicBool, ext: Option<&AtomicBool>, abandon: &AtomicBool, glue: Instance) {
    // Attached for the whole watch so dropping `glue` releases its global ref.
    let Ok(jvm) = Jvm::attach_thread() else {
        return;
    };
    while !done.load(Ordering::Acquire) {
        if abandon.load(Ordering::Acquire) || ext.is_some_and(|f| f.load(Ordering::Acquire)) {
            let _ = jvm.invoke(&glue, "cancel", InvocationArg::empty());
            break;
        }
        std::thread::sleep(WATCH_POLL);
    }
    drop(glue);
    drop(jvm);
}

/// One glue run on the calling thread: `run(model, timeMs, nodeLimit,
/// maxSolutions)` with a watcher thread forwarding cancellation.
#[allow(clippy::too_many_arguments)]
fn run_glue(
    glue: &'static Glue,
    name: &'static str,
    text: &str,
    limits: (i64, i64, i64),
    ext: Option<Arc<AtomicBool>>,
    abandon: Arc<AtomicBool>,
    watched: bool,
) -> Result<String, BridgeError> {
    let jvm = attach(glue.jar_env)?;
    let err = java_err(name);
    let inst = jvm
        .create_instance(glue.class, InvocationArg::empty())
        .map_err(&err)?;
    let prim = |v: i64| -> Result<InvocationArg, BridgeError> {
        InvocationArg::try_from(v)
            .and_then(|a| a.into_primitive())
            .map_err(&err)
    };
    let args = [
        InvocationArg::try_from(text).map_err(&err)?,
        prim(limits.0)?,
        prim(limits.1)?,
        prim(limits.2)?,
    ];
    if ext.as_deref().is_some_and(|f| f.load(Ordering::Acquire)) {
        // Already raised: deliver it before the run starts (no race with
        // the watcher's first poll).
        jvm.invoke(&inst, "cancel", InvocationArg::empty())
            .map_err(&err)?;
    }
    let out = if watched {
        let other = jvm.clone_instance(&inst).map_err(&err)?;
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| watch(&done, ext.as_deref(), &abandon, other));
            let r = jvm.invoke(&inst, "run", &args);
            done.store(true, Ordering::Release);
            r
        })
    } else {
        jvm.invoke(&inst, "run", &args)
    }
    .map_err(&err)?;
    jvm.to_rust(out).map_err(&err)
}

/// Shared implementation of the JVM bridges: validates and encodes the model
/// on load, then runs one glue instance per solve.
#[derive(Debug)]
pub(crate) struct GlueRunner {
    backend: Backend,
    glue: &'static Glue,
    loaded: Option<Loaded>,
    limits: ModelLimits,
    cancel: Option<Arc<AtomicBool>>,
}

impl GlueRunner {
    /// Checks that the glue's class path variable names existing files and
    /// that a JVM is installed; the JVM itself starts on the first solve.
    pub fn new(backend: Backend, glue: &'static Glue) -> Result<Self, BridgeError> {
        solver_jar(glue.jar_env)?;
        find_java()?;
        Ok(Self {
            backend,
            glue,
            loaded: None,
            limits: ModelLimits::default(),
            cancel: None,
        })
    }

    pub fn set_limits(&mut self, limits: ModelLimits) {
        self.limits = limits;
    }

    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    pub fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError> {
        self.loaded = Some(Loaded::encode(model, self.backend, &self.limits)?);
        Ok(())
    }

    /// First solution, or the optimum when the model has an objective.
    pub fn solve(&mut self, cfg: &SolveConfig) -> Result<SolveResult, BridgeError> {
        self.run_first(cfg)
    }

    pub fn solve_all_limited(
        &mut self,
        cfg: &SolveConfig,
        max: Option<usize>,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        self.run_all(cfg, max)
    }
}

impl ShimCall for GlueRunner {
    fn loaded_model(&self) -> Option<&Loaded> {
        self.loaded.as_ref()
    }

    fn call(
        &self,
        cfg: &SolveConfig,
        max_solutions: i64,
    ) -> Result<(textproto::Decoded, u64), BridgeError> {
        let l = self.loaded()?;
        let name = self.backend.name();
        // JVM start and glue compilation (first use only) happen here, on
        // the calling thread, before the solve clock starts.
        drop(attach(self.glue.jar_env)?);
        let t0 = Instant::now();
        let (time, nodes) = textproto::limits(cfg);
        let (glue, text, ext) = (self.glue, Arc::clone(&l.text), self.cancel.clone());
        let watched = ext.is_some() || cfg.time_limit_ms.is_some();
        let out = crate::backend::watchdog(cfg.time_limit_ms, move |abandon| {
            run_glue(
                glue,
                name,
                &text,
                (time, nodes, max_solutions),
                ext,
                abandon,
                watched,
            )
        })?;
        let d = match out {
            Some(text) => textproto::decode_result(&text, l.n_vars, name)?,
            None => textproto::Decoded::abandoned(),
        };
        Ok((
            d,
            u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        ))
    }
}

/// Defines a JVM bridge type over [`GlueRunner`] (used by `maxicp.rs` and
/// `oscar.rs`, which differ only in these arguments): the public struct, its
/// inherent methods, its [`SolverBackend`](crate::backend::SolverBackend)
/// impl and its ignored tests against the real solver.
macro_rules! glue_bridge {
    (
        name: $Name:ident,
        backend: $backend:expr,
        glue: $glue:expr,
        jar_env: $jar:literal,
        ignore: $ign:literal,
        cross_check_seed: $cross_seed:literal,
        all_solutions_seed: $all_seed:literal $(,)?
    ) => {
        use crate::backend::{Backend, SolverBackend};
        use crate::error::BridgeError;
        use crate::jvm::GlueRunner;
        use crate::model::{CpModel, ModelLimits};
        use yanju_core::{SolveConfig, SolveResult};
        use yanju_trace::TraceEvent;

        #[derive(Debug)]
        pub struct $Name(GlueRunner);

        impl $Name {
            #[doc = concat!("Requires a JDK and the solver jars: `", $jar, "` (existing files), or")]
            /// unset to download the pinned release from Maven Central (see
            /// `jvm.rs`). Also requires a JDK (`JAVA_HOME` / `java`
            /// on PATH). The JVM itself starts lazily on the first solve.
            pub fn new() -> Result<Self, BridgeError> {
                GlueRunner::new($backend, &$glue).map(Self)
            }

            /// Replace the default [`ModelLimits`] applied by `load_model`.
            pub fn with_limits(mut self, limits: ModelLimits) -> Self {
                self.0.set_limits(limits);
                self
            }

            /// Use `flag` as a cancel flag for every solve: raising it stops the
            /// solve at the next post / search node (status `Unknown`, or `Sat` with
            /// the best solution so far). Forwarded to the JVM by a watcher thread
            /// polling every 5 ms.
            pub fn set_cancel_flag(
                &mut self,
                flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
            ) {
                self.0.set_cancel_flag(flag);
            }

            /// Enumerate every solution (model-variable order); models without an
            /// objective only. Same contract as `NativeBackend::solve_all`.
            pub fn solve_all(
                &mut self,
                config: &SolveConfig,
            ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
                self.0.solve_all_limited(config, None)
            }

            /// Like [`solve_all`](Self::solve_all) but stops once more than `max`
            /// solutions are found (returns at most `max + 1`; status `Sat`).
            pub fn solve_all_limited(
                &mut self,
                config: &SolveConfig,
                max: Option<usize>,
            ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
                self.0.solve_all_limited(config, max)
            }
        }

        impl SolverBackend for $Name {
            fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError> {
                self.0.load_model(model)
            }
            /// First solution, or the proven optimum (best so far on a limit) when
            /// the model has an objective.
            fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError> {
                self.0.solve(config)
            }
            fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send> {
                Box::new(std::iter::empty())
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;
            use crate::testkit;
            use yanju_core::SolveStatus;

            #[test]
            fn new_fails_gracefully_without_jar() {
                // Without the variable the jar is downloaded, unless offline.
                let offline = std::env::var_os("CP_BRIDGES_OFFLINE")
                    .is_some_and(|v| !v.is_empty() && v != "0");
                if std::env::var_os($jar).is_none() && offline {
                    assert!(matches!($Name::new(), Err(BridgeError::NotReady(_))));
                }
            }

            fn mk() -> $Name {
                $Name::new().expect($ign)
            }

            #[test]
            #[ignore = $ign]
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
            #[ignore = $ign]
            fn each_supported_kind_solves() {
                testkit::solves_each_kind(mk);
            }

            #[test]
            #[ignore = $ign]
            fn optimum_matches_native_on_random_models() {
                let kinds = $backend.supported_constraints();
                let (sat, unsat) = testkit::cross_check_with_native($cross_seed, 150, kinds, mk);
                assert!(sat > 20 && unsat > 5, "sat {sat} unsat {unsat}");
            }

            #[test]
            #[ignore = $ign]
            fn all_solutions_match_native_on_each_new_kind() {
                let (sat, unsat) =
                    testkit::all_solutions_match_native($all_seed, 40, testkit::NEW_KINDS, |m| {
                        let mut b = mk();
                        b.load_model(m).unwrap();
                        b.solve_all(&SolveConfig::default()).unwrap().0
                    });
                assert!(sat > 200 && unsat > 100, "sat {sat} unsat {unsat}");
            }

            #[test]
            #[ignore = $ign]
            fn edge_case_models_match_native() {
                testkit::edge_cases_match_native(mk);
            }

            #[test]
            #[ignore = $ign]
            fn cancel_flag_and_time_limit() {
                testkit::cancel_and_time_limit(
                    mk,
                    |b, f| b.set_cancel_flag(f),
                    |b, c| b.solve_all(c),
                );
            }

            #[test]
            #[ignore = $ign]
            fn limits_unsat_and_unsupported() {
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
                let mut m = testkit::queens(3);
                m.search.heuristic = None;
                b.load_model(&m).unwrap();
                assert_eq!(
                    b.solve(&SolveConfig::default()).unwrap().status,
                    SolveStatus::Unsat
                );
                m.search.heuristic = Some("ImpactBased".into());
                assert!(matches!(
                    b.load_model(&m),
                    Err(BridgeError::UnsupportedFeature { .. })
                ));
                let mut m = testkit::queens(3);
                m.constraints[0].kind = "SequenceVar".into();
                assert!(matches!(
                    b.load_model(&m),
                    Err(BridgeError::UnsupportedFeature { .. })
                ));
            }
        }
    };
}
pub(crate) use glue_bridge;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn j4rs_base_is_found_in_both_layouts() {
        let top = std::env::temp_dir().join(format!("cpb-j4rs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        // Classic layout: target/debug/{deps/test-bin, jassets/}.
        let classic = top.join("a/debug");
        std::fs::create_dir_all(classic.join("deps")).unwrap();
        std::fs::create_dir_all(classic.join("jassets")).unwrap();
        std::fs::write(
            classic.join("jassets/j4rs-0.19.0-jar-with-dependencies.jar"),
            b"",
        )
        .unwrap();
        assert_eq!(
            find_j4rs_base(&classic.join("deps/t-123")),
            Some(classic.clone())
        );
        assert_eq!(find_j4rs_base(&classic.join("app")), Some(classic.clone()));
        // build-dir layout: debug/build/{jassets/, pkg/<hash>/out/test-bin},
        // examples in debug/examples/, binaries uplifted to debug/.
        let bd = top.join("b/debug");
        let build = bd.join("build");
        std::fs::create_dir_all(build.join("pkg/abc/out")).unwrap();
        std::fs::create_dir_all(bd.join("examples")).unwrap();
        std::fs::create_dir_all(build.join("jassets")).unwrap();
        std::fs::write(
            build.join("jassets/j4rs-0.19.0-jar-with-dependencies.jar"),
            b"",
        )
        .unwrap();
        assert_eq!(
            find_j4rs_base(&build.join("pkg/abc/out/t-1")),
            Some(build.clone())
        );
        assert_eq!(find_j4rs_base(&bd.join("examples/ex")), Some(build.clone()));
        assert_eq!(find_j4rs_base(&bd.join("app")), Some(build.clone()));
        // Nothing around: None (not an endless upward search).
        assert_eq!(find_j4rs_base(&top.join("c/x/y")), None);
        let _ = std::fs::remove_dir_all(&top);
    }

    #[test]
    fn cache_key_covers_jdk_classpath_and_source() {
        let d = std::env::temp_dir().join(format!("cpb-key-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let jar = d.join("s.jar");
        std::fs::write(&jar, b"1").unwrap();
        let cp = jar.display().to_string();
        let javac = Path::new("/jdk/bin/javac");
        let k = cache_key(javac, "javac 21", &cp, &MAXICP_GLUE);
        assert_eq!(k.len(), 32);
        assert_eq!(k, cache_key(javac, "javac 21", &cp, &MAXICP_GLUE));
        assert_ne!(k, cache_key(javac, "javac 22", &cp, &MAXICP_GLUE));
        assert_ne!(
            k,
            cache_key(Path::new("/other/javac"), "javac 21", &cp, &MAXICP_GLUE)
        );
        assert_ne!(k, cache_key(javac, "javac 21", &cp, &OSCAR_GLUE));
        std::fs::write(&jar, b"12").unwrap();
        assert_ne!(k, cache_key(javac, "javac 21", &cp, &MAXICP_GLUE));
        let _ = std::fs::remove_dir_all(&d);
    }
}

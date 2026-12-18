// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! OscaR bridge (JVM, j4rs). Requires feature `jvm-bridge`.
//! OscaR: <https://bitbucket.org/oscarlib/oscar>.
//!
//! Setup: a JDK 11+ (`javac` compiles the glue class once, see
//! [`crate::jvm`]) and `OSCAR_JAR` = a class path (`:`-separated on Unix)
//! holding `io.github.pschaus:oscar-cp_3:4.0.0` (Maven Central) and the
//! Scala 3 runtime it depends on: `org.scala-lang:scala3-library_3:3.3.8`
//! and `org.scala-lang:scala-library:2.13.18`.
//!
//! Flow: `load_model` checks [`ModelLimits`], validates the model against
//! [`Backend::Oscar`] and the 32-bit range, and encodes it with
//! [`crate::textproto`]. `solve` attaches to the process JVM ([`crate::jvm`]),
//! instantiates `cpbridges.OscarGlue` (`java/OscarGlue.java`, which documents the exact
//! translation of every kind) and calls `solve(timeMs, nodeLimit,
//! maxSolutions)`. Limits and cancellation (see [`crate::jvm`] for exactly
//! what is bounded): the time limit covers posting, root propagation and
//! search (checked between posts and at every node; a single post's / node's
//! fix-point is not interruptible), status `Timeout` or `Sat` with the best
//! solution so far; an outer watchdog returns `Timeout` at `time_limit_ms +
//! WATCHDOG_GRACE_MS` at the latest; `set_cancel_flag` stops the solve on
//! demand (status `Unknown`). Statistics: `nodes`,
//! failures as `backtracks`, `solutions_found`; `propagation_calls` is not
//! exposed (0). `stream_trace` is empty (no tracing across the JVM).
//! `SearchSpec::branching` and `consistency` are ignored, as in the native backend.

crate::jvm::glue_bridge! {
    name: OscarBridge,
    backend: Backend::Oscar,
    glue: crate::jvm::OSCAR_GLUE,
    jar_env: "OSCAR_JAR",
    ignore: "requires a JDK (and OSCAR_JAR or network)",
    cross_check_seed: 23,
    all_solutions_seed: 47,
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MaxiCP bridge (JVM, j4rs). Requires feature `jvm-bridge`.
//! MaxiCP: <https://github.com/aia-uclouvain/maxicp>.
//!
//! Setup: a JDK 21+ (MaxiCP 1.0.0 targets Java 21; `javac` compiles the glue
//! class once, see [`crate::jvm`]) and `MAXICP_JAR` = `org.maxicp:maxicp:1.0.0`
//! from Maven Central (`https://repo1.maven.org/maven2/org/maxicp/maxicp/1.0.0/maxicp-1.0.0.jar`;
//! its declared dependencies — json, xcsp3-tools, solvercheck — are not used
//! by the glue and need not be on the class path).
//!
//! Flow: `load_model` checks [`ModelLimits`], validates the model against
//! [`Backend::MaxiCp`] and the 32-bit range, and encodes it with
//! [`crate::textproto`]. `solve` attaches to the process JVM ([`crate::jvm`]),
//! instantiates `cpbridges.MaxiCpGlue` (`java/MaxiCpGlue.java`, which documents the exact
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
    name: MaxiCpBridge,
    backend: Backend::MaxiCp,
    glue: crate::jvm::MAXICP_GLUE,
    jar_env: "MAXICP_JAR",
    ignore: "requires a JDK (and MAXICP_JAR or network)",
    cross_check_seed: 11,
    all_solutions_seed: 43,
}

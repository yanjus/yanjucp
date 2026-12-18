// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-web: HTTP + WebSocket server for real-time trace streaming.
//! See specs.md § Feature 7 — Web Platform (trace debugger) and Feature 6.
//!
//! Endpoints:
//!   GET  /health          → 200 OK + JSON {status: "ok"}
//!   GET  /trace/stream    → WebSocket upgrade; streams TraceEvent JSON frames.
//!                           `?since=N` replays events with step > N from the
//!                           `.cptrace` sink first (reconnect catch-up).
//!   POST /trace/enable    → enable tracing
//!   POST /trace/disable   → disable tracing
//!   GET  /trace/snapshot  → JSON array of buffered events (last 1000)
//!   POST /api/solve       → solve a `yanju_bridges::CpModel` on the native solver.
//!                           Body (<= 1 MiB): `{"model": CpModel, "config": {"time_limit_ms"?,
//!                           "node_limit"?, "all_solutions"?, "max_solutions"?,
//!                           "trace"?: {"domain_events"?, "snapshot_interval"?}}}`.
//!                           200: `{"status": "Sat"|"Unsat"|"Unknown"|"Timeout", "solutions":
//!                           [[i64]], "objective", "stats", "truncated", "optimal",
//!                           "max_solutions" (effective cap), "trace":
//!                           {"first_step","last_step"}|null}`. `optimal` is true only with an
//!                           objective and a search that finished without hitting the time/node
//!                           limit (a limit hit reports false, conservatively). Errors are `{"error": msg}`:
//!                           422 invalid/unsupported model or body, model over the
//!                           resource limits (`yanju_bridges::ModelLimits::default()`: 100k vars,
//!                           2^26 total domain bits, 100k constraints, 1M table tuples), 413 body too large,
//!                           409 another solve is running (one at a time), 500 solver panic.
//!                           Limits: time limit default 10 s / max 60 s, max_solutions
//!                           default 1000 / max 10000. `max_solutions x vars` is also capped
//!                           at 2M values per response (max_solutions lowered, reported back).
//!                           The body is serialized directly (no JSON value tree).
//!                           With `trace`, events go to the shared
//!                           tracer, so `/trace/stream` clients see them live; the response
//!                           range says which steps belong to this solve. The solve runs on
//!                           `spawn_blocking`, never on the async runtime.
//!
//! Launch with: cargo run -p yanju-web -- --port 8080 (unknown args are rejected)
//! Env: CP_WEB_ADDR (default 127.0.0.1:8080; loopback only),
//!      CP_WEB_TRACE_FILE (.cptrace sink; enables `since` catch-up and the
//!      refill of events lost to broadcast lag; the file is truncated at
//!      startup. Unset: a private temporary file in the system temp dir
//!      (`create_new`, mode 0600; capped at 256 MiB unless
//!      CP_WEB_TRACE_MAX_BYTES is set). On Unix it is unlinked right after
//!      startup (the open descriptors keep it), so nothing is left behind on
//!      any exit; elsewhere it is removed on Ctrl-C / SIGTERM. An unwritable
//!      temp dir is a warning (no file), not a startup error. Set to the empty
//!      string: no file, so lagged events cannot be recovered and `since`
//!      catch-up is unavailable. Note: cmd `set X=` and PowerShell `$env:X=''`
//!      delete the variable instead of emptying it. Resync never reads past
//!      the first step missing from the file (cap or write failure) and seeks
//!      through a sparse step index instead of rescanning the whole file.
//!      Ctrl-C / SIGTERM / SIGHUP exit at once, even during a solve),
//!      CP_WEB_TRACE_MAX_BYTES (max `.cptrace` size incl. header/framing, default
//!      1 GiB = 1073741824; positive integer, invalid is a startup error. Once
//!      reached, writing to the file stops (the file stays a valid prefix; live
//!      streaming and the ring buffer continue) and each WS client gets one
//!      `{"trace_file_full":{"max_bytes":…,"at_step":…}}` frame, `at_step` being
//!      the first step missing from the file; `since` catch-up cannot
//!      supply steps >= at_step),
//!      CP_WEB_CATCHUP_MAX (max events replayed per `since` client, default 100000;
//!      an invalid value is a startup error),
//!      CP_WEB_SNAPSHOT_MEM_BYTES (in-memory budget of replay snapshots, default
//!      256 MiB = 268435456; positive integer), CP_WEB_SNAPSHOT_SPILL_MAX_BYTES
//!      (snapshots over the budget are spilled to a private temp file up to this
//!      size, default 1 GiB; 0 = no spill, the oldest are evicted). Invalid values
//!      are startup errors. Each WS client gets one
//!      `{"snapshot_spill":{"memory_budget","spilled","disk_bytes","exhausted","error"}}`
//!      frame at the first spill, and another once the spill file is full.
//!
//! Security: every request's `Host` must be a loopback name with the bound
//! port (anti DNS-rebinding); WS upgrades and non-GET requests carrying a
//! non-loopback `Origin` get 403 (anti cross-site WS hijacking / CSRF).
//!
//! Live/file handover: tracer steps are consecutive, so the server tracks the
//! next step each client is owed; a gap (broadcast lag, or the live channel not
//! being drained during catch-up) is refilled from the `.cptrace` file (same cap
//! rules). Only events the file cannot supply are reported, as `{"lagged":<n>}`
//! with the exact count; events already replayed are never re-sent or counted.
//! Catch-up problems are reported as `{"catchup_error":"…"}`; a capped replay
//! ends with `{"truncated":{"cap":…,"skipped_from_step":…,"skipped_to_step":…}}`.
//! The server pings every 30 s and drops clients silent for 90 s, or whose
//! socket does not accept a frame within that idle timeout (never-reading client).
//! Solvers must run on `tokio::task::spawn_blocking`, never on the async runtime.
//!
//! Web UI (embedded from `static/`, no external assets): `GET /`, `/app.js`,
//! `/replay.js`, `/tree.js`, `/app.css` (no-cache, strict CSP). The editor edits a
//! JSON `CpModel` (what `/api/solve` takes), not Rust source; the builder is
//! one-way (form -> JSON). `POST /api/validate` (model, no solve gate) and
//! `GET /api/kinds` (kinds, param layouts, heuristics) support them.

mod assets;
mod config;
mod solve;
#[cfg(test)]
mod tests;
mod ws;

use assets::{asset_router, kinds_handler, validate_handler};
use config::{
    create_temp_trace_file, parse_addr_from, parse_catchup_max, parse_snapshot_env,
    parse_trace_max_bytes, RemoveOnDrop,
};
use solve::{solve_handler, MAX_SOLVE_BODY};
use ws::ws_handler;

use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::{header, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tokio::sync::Semaphore;
use yanju_trace::{new_shared_tracer, SharedTracer, Tracer};

const DEFAULT_CATCHUP_MAX: usize = 100_000;
const DEFAULT_TRACE_MAX_BYTES: u64 = 1 << 30;
/// Default cap of the temporary trace file (smaller than for an explicit
/// file: `/tmp` is RAM-backed on many systems).
const TEMP_TRACE_MAX_BYTES: u64 = 256 << 20;

/// Application state shared across all Axum handlers.
#[derive(Clone)]
struct AppState {
    tracer: SharedTracer,
    /// Read handle on the `.cptrace` sink (catch-up and resync), if any.
    /// Opened once: positional reads, independent of the path (which is
    /// unlinked right away for the temporary file on Unix).
    trace_file: Option<Arc<std::fs::File>>,
    /// Port the server is bound to (Host/Origin validation).
    port: u16,
    /// Max events replayed to one client for `?since=`.
    catchup_max: usize,
    /// WS Ping interval and idle timeout (no frame at all from the client).
    ping_interval: Duration,
    idle_timeout: Duration,
    /// One permit: at most one `/api/solve` at a time (a second gets 409).
    solve_gate: Arc<Semaphore>,
    /// Cap applied to the `.cptrace` file (reported in `trace_file_full`).
    trace_max_bytes: u64,
}

impl AppState {
    fn new(tracer: SharedTracer, trace_path: Option<PathBuf>, port: u16) -> Self {
        let trace_file = trace_path.and_then(|p| match std::fs::File::open(&p) {
            Ok(f) => Some(Arc::new(f)),
            Err(e) => {
                eprintln!(
                    "yanju-web: warning: cannot open {} for reading: {e}",
                    p.display()
                );
                None
            }
        });
        Self {
            tracer,
            trace_file,
            port,
            trace_max_bytes: DEFAULT_TRACE_MAX_BYTES,
            catchup_max: DEFAULT_CATCHUP_MAX,
            ping_interval: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(90),
            solve_gate: Arc::new(Semaphore::new(1)),
        }
    }
}

/// Lock the tracer, recovering from a poisoned mutex (the tracer holds plain
/// data; a panicking holder cannot leave it unusable).
fn lock(t: &SharedTracer) -> MutexGuard<'_, Tracer> {
    t.lock().unwrap_or_else(PoisonError::into_inner)
}

fn build_router(state: AppState) -> Router {
    let state = Arc::new(state);
    Router::new()
        .route("/health", get(health_handler))
        .route("/trace/stream", get(ws_handler))
        .route("/trace/enable", post(enable_trace_handler))
        .route("/trace/disable", post(disable_trace_handler))
        .route("/trace/snapshot", get(snapshot_handler))
        .route(
            "/api/validate",
            post(validate_handler).layer(DefaultBodyLimit::max(MAX_SOLVE_BODY)),
        )
        .route("/api/kinds", get(kinds_handler))
        .merge(asset_router())
        .route(
            "/api/solve",
            post(solve_handler).layer(DefaultBodyLimit::max(MAX_SOLVE_BODY)),
        )
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

fn forbidden(msg: &str) -> Response {
    (StatusCode::FORBIDDEN, Json(json!({ "error": msg }))).into_response()
}

/// Loopback authorities for the bound port.
fn is_loopback_authority(a: &str, port: u16) -> bool {
    let a = a.to_ascii_lowercase();
    [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("[::1]:{port}"),
    ]
    .contains(&a)
}

/// Rejects DNS-rebinding (bad `Host`) and cross-site WebSocket/CSRF (bad
/// `Origin` on upgrades and state-changing requests). A missing `Origin`
/// (curl, native clients) is allowed; browsers always send it on those.
async fn guard(State(st): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let h = req.headers();
    if let Some(host) = h.get(header::HOST) {
        if !host
            .to_str()
            .is_ok_and(|v| is_loopback_authority(v, st.port))
        {
            return forbidden("invalid Host header");
        }
    }
    let is_upgrade = h.contains_key(header::UPGRADE);
    let safe = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    if is_upgrade || !safe {
        if let Some(origin) = h.get(header::ORIGIN) {
            let ok = origin.to_str().is_ok_and(|o| {
                let o = o.to_ascii_lowercase();
                o.strip_prefix("http://")
                    .or_else(|| o.strip_prefix("https://"))
                    .is_some_and(|a| is_loopback_authority(a, st.port))
            });
            if !ok {
                return forbidden("invalid Origin header");
            }
        }
    }
    next.run(req).await
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let addr = parse_addr_from(std::env::var("CP_WEB_ADDR").ok(), std::env::args().skip(1))?;
    // Every env error before any file is created.
    let max_env = std::env::var("CP_WEB_TRACE_MAX_BYTES");
    let explicit_max = !matches!(max_env, Err(std::env::VarError::NotPresent));
    let mut trace_max = parse_trace_max_bytes(max_env)?;
    let catchup_max = parse_catchup_max(std::env::var("CP_WEB_CATCHUP_MAX"))?;
    let mut temp_guard = None;
    let (tracer, trace_path) = match std::env::var_os("CP_WEB_TRACE_FILE") {
        Some(p) if p.is_empty() => (new_shared_tracer(), None),
        Some(p) => (
            Arc::new(Mutex::new(Tracer::with_file(&p)?)),
            Some(PathBuf::from(p)),
        ),
        None => match create_temp_trace_file(&std::env::temp_dir()) {
            Ok((file, path)) => {
                if !explicit_max {
                    trace_max = TEMP_TRACE_MAX_BYTES;
                }
                println!(
                    "yanju-web trace file (temporary, max {trace_max} bytes): {}",
                    path.display()
                );
                temp_guard = Some(RemoveOnDrop(path.clone()));
                (
                    Arc::new(Mutex::new(Tracer::with_open_file(file)?)),
                    Some(path),
                )
            }
            Err(e) => {
                eprintln!(
                    "yanju-web: warning: {e:#}; running without a trace file \
                     (lagged events cannot be recovered, no `since` catch-up)"
                );
                (new_shared_tracer(), None)
            }
        },
    };
    lock(&tracer).set_max_file_bytes(Some(trace_max));
    let (snap_mem, spill_max) = parse_snapshot_env(
        std::env::var("CP_WEB_SNAPSHOT_MEM_BYTES"),
        std::env::var("CP_WEB_SNAPSHOT_SPILL_MAX_BYTES"),
    )?;
    {
        let mut t = lock(&tracer);
        t.set_snapshot_memory_budget(snap_mem);
        t.set_snapshot_spill((spill_max > 0).then(|| yanju_trace::SpillConfig {
            dir: std::env::temp_dir(),
            max_disk_bytes: spill_max,
        }));
    }
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let local = listener.local_addr()?;
    let mut state = AppState::new(tracer, trace_path, local.port());
    state.trace_max_bytes = trace_max;
    if let Some(n) = catchup_max {
        state.catchup_max = n;
    }
    // Unix: the tracer's and the reader's descriptors keep the data alive, so
    // unlink the temporary file now; nothing is left behind on any exit.
    #[cfg(unix)]
    drop(temp_guard.take());
    println!("yanju-web listening on {local}");
    // Not a graceful shutdown: it would wait for long-lived WS clients and a
    // running solve (whose watchdog dies with the runtime). On a signal, clean
    // up and exit at once.
    tokio::select! {
        r = axum::serve(listener, build_router(state)) => r?,
        _ = shutdown_signal() => {
            drop(temp_guard);
            std::process::exit(0);
        }
    }
    drop(temp_guard);
    Ok(())
}

/// Resolves on Ctrl-C, or SIGTERM / SIGHUP on Unix.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match (
            signal(SignalKind::terminate()),
            signal(SignalKind::hangup()),
        ) {
            (Ok(mut term), Ok(mut hup)) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                    _ = hup.recv() => {}
                }
            }
            _ => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn health_handler() -> impl IntoResponse {
    Json(json!({ "status": "ok" }))
}

async fn enable_trace_handler(State(state): State<Arc<AppState>>) -> StatusCode {
    lock(&state.tracer).enable();
    StatusCode::OK
}

async fn disable_trace_handler(State(state): State<Arc<AppState>>) -> StatusCode {
    lock(&state.tracer).disable();
    StatusCode::OK
}

async fn snapshot_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let t = lock(&state.tracer);
    Json(serde_json::to_value(t.buffer().events()).unwrap_or_else(|_| json!([])))
}

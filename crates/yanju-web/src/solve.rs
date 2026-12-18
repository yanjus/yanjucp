// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `POST /api/solve`: request and response types, limits and the handler.

use crate::AppState;
use axum::{
    body::Bytes,
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use yanju_bridges::{Backend, BridgeError, CpModel, ModelLimits, NativeBackend, SolverBackend};
use yanju_core::{SolveConfig, SolveStatus, VarId};

/// Max `/api/solve` request body (bytes).
pub(crate) const MAX_SOLVE_BODY: usize = 1 << 20;
const DEFAULT_TIME_LIMIT_MS: u64 = 10_000;
const MAX_TIME_LIMIT_MS: u64 = 60_000;
const DEFAULT_MAX_SOLUTIONS: usize = 1_000;
const MAX_SOLUTIONS_CAP: usize = 10_000;
/// Cap on `solutions x model variables` values in one response (2M values =
/// 16 MiB of solutions, ~20-30 MB of JSON); `max_solutions` is lowered to fit.
pub(crate) const MAX_RESPONSE_VALUES: usize = 2_000_000;

/// Response body, serialized straight to bytes (no intermediate `Value` tree).
#[derive(serde::Serialize)]
struct SolveResponse {
    status: String,
    solutions: Vec<Vec<i64>>,
    objective: Option<i64>,
    stats: yanju_core::SolveStats,
    truncated: bool,
    /// `true` only with an objective, a found solution and a search that ran to
    /// completion (no time/node limit reached): the objective is proven optimal.
    optimal: bool,
    /// Effective solution cap (lowered so `max_solutions x vars` fits the response cap).
    max_solutions: usize,
    trace: Option<TraceRange>,
}

#[derive(serde::Serialize)]
struct TraceRange {
    first_step: u64,
    last_step: u64,
}

#[derive(Deserialize)]
struct SolveRequest {
    model: CpModel,
    #[serde(default)]
    config: SolveReqConfig,
}

#[derive(Deserialize, Default)]
struct SolveReqConfig {
    time_limit_ms: Option<u64>,
    node_limit: Option<u64>,
    #[serde(default)]
    all_solutions: bool,
    max_solutions: Option<usize>,
    trace: Option<TraceReq>,
}

#[derive(Deserialize)]
struct TraceReq {
    /// Per-value domain events (default true; needed to replay).
    #[serde(default = "yes")]
    domain_events: bool,
    /// Replay snapshot every N nodes (absent or 0: none).
    snapshot_interval: Option<u64>,
}

fn yes() -> bool {
    true
}

pub(crate) fn err_json(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({ "error": msg.to_string() }))).into_response()
}

pub(crate) fn bridge_err(e: BridgeError) -> Response {
    match e {
        BridgeError::InvalidModel(_)
        | BridgeError::ResourceLimit(_)
        | BridgeError::UnsupportedFeature { .. } => err_json(StatusCode::UNPROCESSABLE_ENTITY, e),
        e => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Run one solve on a blocking thread; see the module docs for the contract.
pub(crate) async fn solve_handler(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: SolveRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return err_json(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("invalid request: {e}"),
            )
        }
    };
    if let Err(e) = req
        .model
        .check_limits(&ModelLimits::default())
        .and_then(|()| Backend::Native.validate_model(&req.model))
    {
        return bridge_err(e);
    }
    let Ok(permit) = state.solve_gate.clone().try_acquire_owned() else {
        return err_json(StatusCode::CONFLICT, "another solve is already running");
    };
    let c = req.config;
    let cfg = SolveConfig {
        time_limit_ms: Some(
            c.time_limit_ms
                .unwrap_or(DEFAULT_TIME_LIMIT_MS)
                .min(MAX_TIME_LIMIT_MS),
        ),
        node_limit: c.node_limit,
        ..SolveConfig::default()
    };
    let max_solutions = c
        .max_solutions
        .unwrap_or(DEFAULT_MAX_SOLUTIONS)
        .min(MAX_SOLUTIONS_CAP)
        .min(MAX_RESPONSE_VALUES / req.model.vars.len().max(1))
        .max(1);
    let (all, trace, model) = (c.all_solutions, c.trace, req.model);
    let tracer = state.tracer.clone();
    // Watchdog: the solver polls `cancel` on every propagator revision, so
    // raising it at the time limit stops even a single long fix-point
    // (the solver's own clock check runs only every few revisions).
    let cancel = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    let watchdog = {
        let (cancel, timed_out) = (cancel.clone(), timed_out.clone());
        let limit = cfg.time_limit_ms.unwrap_or(MAX_TIME_LIMIT_MS);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(limit)).await;
            timed_out.store(true, Ordering::Relaxed);
            cancel.store(true, Ordering::Relaxed);
        })
    };
    let job = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, BridgeError> {
        let _permit = permit; // held until the solve finishes, even if the client left
        let mut b = NativeBackend::new();
        b.set_cancel_flag(Some(cancel));
        if let Some(t) = &trace {
            b = b.with_tracer(
                tracer,
                t.domain_events,
                t.snapshot_interval.filter(|n| *n > 0),
            );
        }
        b.load_model(&model)?;
        let (status, solutions, objective, stats, truncated) = if all {
            let (mut sols, r) = b.solve_all_limited(&cfg, Some(max_solutions))?;
            let truncated = sols.len() > max_solutions;
            sols.truncate(max_solutions);
            (r.status, sols, None, r.stats, truncated)
        } else {
            let r = b.solve(&cfg)?;
            let n = model.vars.len();
            let sols = r
                .solution
                .map(|s| vec![(0..n).map(|i| s[&VarId(i as u32)]).collect()])
                .unwrap_or_default();
            (r.status, sols, r.objective_value, r.stats, false)
        };
        // A watchdog stop surfaces as `Unknown`; report it as the timeout it is.
        let timed_out = timed_out.load(Ordering::Relaxed);
        let status = if timed_out && status == SolveStatus::Unknown {
            SolveStatus::Timeout
        } else {
            status
        };
        let range = b.last_trace_range();
        let has_obj = model.objective.is_some();
        let limit_hit = timed_out
            || cfg.node_limit.is_some_and(|l| stats.nodes >= l)
            || cfg.time_limit_ms.is_some_and(|l| stats.wall_time_ms >= l);
        let resp = SolveResponse {
            optimal: has_obj && status == SolveStatus::Sat && objective.is_some() && !limit_hit,
            status: format!("{status:?}"),
            solutions,
            objective,
            stats,
            truncated,
            max_solutions,
            trace: trace.and(range).map(|(first_step, last_step)| TraceRange {
                first_step,
                last_step,
            }),
        };
        Ok(serde_json::to_vec(&resp).unwrap_or_default())
    });
    let outcome = job.await;
    watchdog.abort();
    match outcome {
        Ok(Ok(bytes)) => ([(header::CONTENT_TYPE, "application/json")], bytes).into_response(),
        Ok(Err(e)) => bridge_err(e),
        Err(_) => err_json(StatusCode::INTERNAL_SERVER_ERROR, "solver panicked"),
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Web UI (Feature 7a/7b/7c): the embedded frontend assets, `POST
//! /api/validate` and `GET /api/kinds`.

use crate::solve::{bridge_err, err_json};
use crate::AppState;
use axum::{
    body::Bytes,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;
use yanju_bridges::{Backend, CpModel, ModelLimits};

/// Embedded single-page frontend: `(path, content-type, body)`.
pub(crate) const ASSETS: &[(&str, &str, &str)] = &[
    (
        "/",
        "text/html; charset=utf-8",
        include_str!("../static/index.html"),
    ),
    (
        "/app.js",
        "text/javascript; charset=utf-8",
        include_str!("../static/app.js"),
    ),
    (
        "/replay.js",
        "text/javascript; charset=utf-8",
        include_str!("../static/replay.js"),
    ),
    (
        "/tree.js",
        "text/javascript; charset=utf-8",
        include_str!("../static/tree.js"),
    ),
    (
        "/app.css",
        "text/css; charset=utf-8",
        include_str!("../static/app.css"),
    ),
];

/// No inline scripts/styles, same-origin assets, WebSocket to loopback only.
/// CSP host sources cannot express IPv6 literals (`ws://[::1]:*` is ignored by
/// browsers with a console error); on `[::1]` the same-origin WebSocket is
/// covered by `'self'` (CSP Level 3).
pub(crate) const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; \
img-src 'self' data:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; \
object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

pub(crate) fn asset_router() -> Router<Arc<AppState>> {
    ASSETS
        .iter()
        .fold(Router::new(), |r, &(path, ctype, body)| {
            r.route(
                path,
                get(move || async move {
                    (
                        [
                            (header::CONTENT_TYPE, ctype),
                            (header::CACHE_CONTROL, "no-cache"),
                            (header::CONTENT_SECURITY_POLICY, CSP),
                            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                        ],
                        body,
                    )
                }),
            )
        })
}

/// `/api/validate` body: `{"model": CpModel}` or a bare `CpModel`.
#[derive(Deserialize)]
#[serde(untagged)]
enum ValidateReq {
    Wrapped { model: CpModel },
    Bare(CpModel),
}

/// Structural + capability + resource-limit validation, without the solve gate.
pub(crate) async fn validate_handler(body: Bytes) -> Response {
    let model = match serde_json::from_slice::<ValidateReq>(&body) {
        Ok(ValidateReq::Wrapped { model } | ValidateReq::Bare(model)) => model,
        Err(e) => {
            return err_json(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("invalid request: {e}"),
            )
        }
    };
    match model
        .check_limits(&ModelLimits::default())
        .and_then(|()| Backend::Native.validate_model(&model))
    {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => bridge_err(e),
    }
}

/// Per-kind builder docs: `(kind, form, vars_doc, params_doc, params_example)`.
/// `form` selects the builder's parameter widget. Kept in sync with the
/// `NativeBackend` capability table by the `kinds_match_native_capabilities` test.
const KIND_DOCS: &[(&str, &str, &str, &str, &str)] = &[
    ("AllDifferent", "ints", "Pairwise different; at least 1 var.", "empty or [0]: value elimination (default); [1]: domain consistency (Régin, stronger, costlier per node; traced as AllDifferentGac; value graph budgeted by the model limits).", "0 or 1 (empty = 0)"),
    ("Element", "ints", "Exactly 2 vars [index, result].", "the array (non-empty): result = array[index].", "3, 1, 4, 1, 5"),
    ("Table", "ints", "The scope (arity n).", "flattened allowed tuples (length multiple of n; none = always false).", "0, 1, 1, 0"),
    ("Circuit", "none", "Successor variables; at least 1 var.", "none.", ""),
    ("Cumulative", "cumulative", "Task start variables.", "[capacity, durations.., demands..], all non-negative.", ""),
    ("Linear", "linear", "Terms.", "one coefficient per var, then the rhs: sum(c_i * x_i) = rhs.", ""),
    ("Sum", "ints", "Terms.", "empty, or [rhs]: sum(x_i) = rhs.", "10"),
    ("Disjunctive", "durations", "Task start variables.", "one non-negative duration per start.", ""),
    ("SlidingSequence", "ints", "Sequence variables.", "[q, min, max, values..]: every window of q has between min and max values in the set; 1 <= q <= n.", "3, 1, 2, 1"),
    ("LessOrEqual", "ints", "Exactly 2 vars [x, y].", "empty or [c] (default 0): x <= y + c.", "0"),
    ("Equal", "ints", "Exactly 2 vars [x, y].", "empty or [c] (default 0): x = y + c.", "0"),
    ("NotEqual", "ints", "Exactly 2 vars [x, y].", "empty or [c] (default 0): x != y + c.", "0"),
    ("Absolute", "none", "Exactly 2 vars [x, y].", "none: y = |x|.", ""),
    ("Mul", "none", "Exactly 3 vars [x, y, z].", "none: z = x * y (interval reasoning).", ""),
    ("Maximum", "none", "[x_1.., y], at least 2 vars.", "none: y = max(x_i).", ""),
    ("Minimum", "none", "[x_1.., y], at least 2 vars.", "none: y = min(x_i).", ""),
    ("IsEqual", "ints", "Exactly 2 vars [b, x].", "[c]: b = 1 iff x = c, b in {0, 1}.", "3"),
    ("IsLessOrEqual", "ints", "Exactly 2 vars [b, x].", "[c]: b = 1 iff x <= c, b in {0, 1}.", "3"),
    ("IsEqualVar", "none", "Exactly 3 vars [b, x, y].", "none: b = 1 iff x = y.", ""),
    ("IsLessOrEqualVar", "none", "Exactly 3 vars [b, x, y].", "none: b = 1 iff x <= y.", ""),
    ("Or", "none", "Booleans [b_1..].", "none: at least one b_i is 1 (all in {0, 1}).", ""),
    ("IsOr", "none", "[b, b_1..], at least 2 vars.", "none: b = 1 iff some b_i is 1.", ""),
    ("NegativeTable", "ints", "The scope (arity n).", "flattened forbidden tuples (length multiple of n; none = always true).", "0, 0, 1, 1"),
    ("Element2D", "ints", "Exactly 3 vars [i, j, z].", "[rows, cols, m_00, m_01, ..] (row-major): z = m[i][j].", "2, 2, 1, 2, 3, 4"),
    ("LexLeq", "none", "[x_1..x_n, y_1..y_n] (even count).", "none: x <=lex y.", ""),
    ("Inverse", "none", "[f_1..f_n, g_1..g_n] (even count).", "none: f[i] = j iff g[j] = i (0-based).", ""),
    ("Regular", "ints", "The word [x_1..x_n].", "[states, initial, k, accepting_1..k, then (from, symbol, to) triples]: the word is accepted (the automaton may be non-deterministic).", "2, 0, 2, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0"),
    ("BinPacking", "ints", "[items_1..items_n, loads_1..loads_m].", "the n non-negative item sizes; item i goes to bin items_i in 0..m, loads_b = total size in bin b.", "3, 2, 2"),
    ("BinaryTable", "ints", "Exactly 2 distinct vars [x, y].", "[algo, a1, b1, a2, b2, ..] (odd length; no pairs = infeasible): (x, y) is one of the pairs. algo: 0 = model default (consistency), 1 = AC3, 2 = AC4, 3 = AC6, 4 = AC2001.", "0, 0, 1, 1, 0"),
    ("BinaryNegativeTable", "ints", "Exactly 2 distinct vars [x, y].", "[algo, a1, b1, ..] (odd length; no pairs = no restriction): (x, y) is none of the pairs. algo as for BinaryTable.", "0, 0, 1, 1, 0"),
    ("BinaryPredicate", "ints", "Exactly 2 distinct vars [x, y].", "[algo, op, k]: op 0: x = y + k; 1: x != y + k; 2: x < y + k; 3: x <= y + k; 4: |x - y| = k; 5: |x - y| != k. algo as for BinaryTable.", "0, 1, 0"),
    ("GacTable", "ints", "The scope (arity n >= 2, distinct vars).", "[algo, t1.., t2.., ..] (length 1 + k * n; no tuple = infeasible): the scope takes one of the k tuples. algo: 0 = Compact-Table, 1 = GAC3, 2 = GAC2001, 3 = GACSCHEMA, 4 = STR2.", "1, 0, 1, 2, 2, 2, 0"),
    ("GacNegativeTable", "ints", "The scope (arity n >= 2, distinct vars).", "[algo, t1.., t2.., ..] (length 1 + k * n; no tuple = no restriction): the scope takes none of the k tuples. algo: 0 = Compact-Table, 1 = GAC3, 2 = GAC2001, 4 = STR-N (3 is refused).", "0, 0, 1, 2"),
];

/// `GET /api/kinds`: constraint kinds the native backend accepts, parameter layouts
/// and the accepted heuristic / consistency / engine names.
pub(crate) async fn kinds_handler() -> Json<serde_json::Value> {
    let kinds: Vec<_> = KIND_DOCS
        .iter()
        .map(|&(kind, form, vars_doc, params_doc, params_example)| {
            json!({ "kind": kind, "form": form, "vars_doc": vars_doc,
                    "params_doc": params_doc, "params_example": params_example })
        })
        .collect();
    Json(json!({
        "kinds": kinds,
        "heuristics": yanju_bridges::model::KNOWN_HEURISTICS,
        "consistency": yanju_bridges::model::KNOWN_CONSISTENCY,
        "engines": yanju_bridges::model::KNOWN_ENGINES,
    }))
}

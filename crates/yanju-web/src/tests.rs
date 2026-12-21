// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Server tests: HTTP handlers, `/api/solve`, the WebSocket stream and its
//! catch-up / lag boundaries, the security guard and the web UI.

use super::*;
use crate::assets::*;
use crate::config::*;
use crate::solve::*;
use axum::body::{to_bytes, Body};
use axum::http::Request;
use futures_util::StreamExt;
use std::net::SocketAddr;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tower::ServiceExt;
use yanju_bridges::Backend;
use yanju_trace::TraceEvent;

fn state() -> AppState {
    AppState::new(new_shared_tracer(), None, 0)
}

fn ev(step: u64) -> TraceEvent {
    TraceEvent::SearchPop { depth: 1, step }
}

async fn call(app: Router, method: &str, uri: &str) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn health_ok() {
    let (s, v) = call(build_router(state()), "GET", "/health").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["status"], "ok");
}

#[tokio::test]
async fn enable_disable_toggle_tracer() {
    let st = state();
    let app = build_router(st.clone());
    let (s, _) = call(app.clone(), "POST", "/trace/disable").await;
    assert_eq!(s, StatusCode::OK);
    assert!(!lock(&st.tracer).is_enabled());
    let (s, _) = call(app, "POST", "/trace/enable").await;
    assert_eq!(s, StatusCode::OK);
    assert!(lock(&st.tracer).is_enabled());
}

#[tokio::test]
async fn snapshot_returns_buffered_events() {
    let st = state();
    let app = build_router(st.clone());
    let (_, v) = call(app.clone(), "GET", "/trace/snapshot").await;
    assert_eq!(v, json!([]));
    lock(&st.tracer).record(ev(0));
    lock(&st.tracer).record(ev(0));
    let (_, v) = call(app, "GET", "/trace/snapshot").await;
    assert_eq!(v.as_array().unwrap().len(), 2);
}

// ---- /api/solve ----

fn queens(n: usize) -> serde_json::Value {
    let mut vars: Vec<_> = (0..n)
        .map(|i| json!({"name": format!("q{i}"), "min": 0, "max": n - 1}))
        .collect();
    let mut cons =
        vec![json!({"kind":"AllDifferent","vars":(0..n).collect::<Vec<_>>(),"params":[]})];
    for i in 0..n {
        vars.push(json!({"name": format!("d{i}"), "min": 0, "max": 2 * n}));
        vars.push(json!({"name": format!("e{i}"), "min": 0, "max": 2 * n}));
        cons.push(json!({"kind":"Linear","vars":[i, n + 2 * i],"params":[1, -1, -(i as i64)]}));
        cons.push(json!({"kind":"Linear","vars":[i, n + 2 * i + 1],"params":[1, -1, i as i64 - n as i64]}));
    }
    let d: Vec<usize> = (0..n).map(|i| n + 2 * i).collect();
    let e: Vec<usize> = (0..n).map(|i| n + 2 * i + 1).collect();
    cons.push(json!({"kind":"AllDifferent","vars":d,"params":[]}));
    cons.push(json!({"kind":"AllDifferent","vars":e,"params":[]}));
    json!({"vars": vars, "constraints": cons, "objective": null,
           "search": {"branching": [], "heuristic": "FirstFail"}})
}

fn alldiff(n: usize) -> serde_json::Value {
    json!({"vars": (0..n).map(|i| json!({"name": format!("x{i}"), "min": 0, "max": n - 1})).collect::<Vec<_>>(),
           "constraints": [{"kind":"AllDifferent","vars":(0..n).collect::<Vec<_>>(),"params":[]}],
           "objective": null, "search": {"branching": []}})
}

async fn post_raw(app: Router, body: Vec<u8>) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/api/solve")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

async fn solve(app: Router, v: serde_json::Value) -> (StatusCode, serde_json::Value) {
    post_raw(app, serde_json::to_vec(&v).unwrap()).await
}

#[tokio::test]
async fn solve_queens_sat() {
    let (s, v) = solve(build_router(state()), json!({"model": queens(6)})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "Sat");
    assert!(v["trace"].is_null());
    let sols = v["solutions"].as_array().unwrap();
    assert_eq!(sols.len(), 1);
    let q: Vec<i64> = sols[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    assert_eq!(q.len(), 6 + 12);
    for i in 0..6usize {
        for j in 0..i {
            assert_ne!(q[i], q[j]);
            assert_ne!((q[i] - q[j]).abs(), (i - j) as i64);
        }
    }
}

#[tokio::test]
async fn solve_all_queens_6_has_4() {
    let body = json!({"model": queens(6), "config": {"all_solutions": true}});
    let (s, v) = solve(build_router(state()), body).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["solutions"].as_array().unwrap().len(), 4);
    assert_eq!(v["truncated"], false);
    let body = json!({"model": queens(6), "config": {"all_solutions": true, "max_solutions": 2}});
    let (_, v) = solve(build_router(state()), body).await;
    assert_eq!(v["solutions"].as_array().unwrap().len(), 2);
    assert_eq!(v["truncated"], true);
}

#[tokio::test]
async fn solve_unsat() {
    let mut m = alldiff(3);
    m["vars"][0] = json!({"name": "x0", "min": 0, "max": 0});
    m["vars"][1] = json!({"name": "x1", "min": 0, "max": 0});
    let (s, v) = solve(build_router(state()), json!({"model": m})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["status"], "Unsat");
    assert_eq!(v["solutions"], json!([]));
}

#[tokio::test]
async fn solve_rejects_invalid_and_unsupported() {
    let app = build_router(state());
    let mut m = alldiff(3);
    m["constraints"][0]["kind"] = json!("SequenceVar");
    let (s, v) = solve(app.clone(), json!({"model": m})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].as_str().unwrap().contains("SequenceVar"), "{v}");
    let mut m = alldiff(3);
    m["constraints"][0]["vars"] = json!([0, 99]);
    let (s, v) = solve(app.clone(), json!({"model": m})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].is_string());
    let (s, v) = post_raw(app, b"{\"nope\":1}".to_vec()).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].is_string());
}

#[tokio::test]
async fn solve_resource_limits_are_422() {
    let vars: Vec<_> = (0..200)
        .map(|_| json!({"name": "", "min": 0, "max": (1i64 << 24) - 1}))
        .collect();
    let m =
        json!({"vars": vars, "constraints": [], "objective": null, "search": {"branching": []}});
    let (s, v) = solve(build_router(state()), json!({"model": m})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        v["error"].as_str().unwrap().contains("resource limit"),
        "{v}"
    );
}

#[tokio::test]
async fn solve_alldifferent_level_1_end_to_end() {
    // Same solutions with Régin; the wide-domain value-graph budget is a 422.
    let mut q = queens(6);
    for c in q["constraints"].as_array_mut().unwrap() {
        if c["kind"] == "AllDifferent" {
            c["params"] = json!([1]);
        }
    }
    let body = json!({"model": q, "config": {"all_solutions": true}});
    let (s, v) = solve(build_router(state()), body).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["solutions"].as_array().unwrap().len(), 4);
    let vars: Vec<_> = (0..4i64)
        .map(|k| json!({"name": "", "min": k << 22, "max": ((k + 1) << 22) - 1}))
        .collect();
    let m = json!({"vars": vars, "constraints": [{"kind": "AllDifferent", "vars": [0, 1, 2, 3], "params": [1]}],
                   "objective": null, "search": {"branching": []}});
    let (s, v) = solve(build_router(state()), json!({"model": m})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert!(v["error"].as_str().unwrap().contains("AllDifferent"), "{v}");
}

#[tokio::test]
async fn solve_all_response_is_capped_by_values() {
    // 14 free binary vars (16384 solutions) + 2000 fixed: 2014 values each.
    let mut vars: Vec<_> = (0..14)
        .map(|_| json!({"name":"","min":0,"max":1}))
        .collect();
    vars.extend((0..2000).map(|_| json!({"name":"","min":0,"max":0})));
    let n = vars.len();
    let m =
        json!({"vars": vars, "constraints": [], "objective": null, "search": {"branching": []}});
    let body = json!({"model": m, "config": {"all_solutions": true, "max_solutions": 10000}});
    let (s, v) = solve(build_router(state()), body).await;
    assert_eq!(s, StatusCode::OK);
    let cap = MAX_RESPONSE_VALUES / n;
    assert_eq!(v["max_solutions"], cap);
    assert_eq!(v["solutions"].as_array().unwrap().len(), cap);
    assert_eq!(v["truncated"], true);
    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(String::from));
    println!("{hwm:?}");
}

#[tokio::test]
async fn solve_reports_optimal_only_for_completed_optimisation() {
    let mut m = alldiff(4);
    m["objective"] = json!({"var": 0, "minimize": false});
    let (s, v) = solve(build_router(state()), json!({"model": m.clone()})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        (v["objective"].as_i64(), v["optimal"].as_bool()),
        (Some(3), Some(true)),
        "{v}"
    );
    let body = json!({"model": m, "config": {"node_limit": 1}});
    let (_, v) = solve(build_router(state()), body).await;
    assert_eq!(v["optimal"], false, "{v}");
    // No objective: never optimal.
    let (_, v) = solve(build_router(state()), json!({"model": alldiff(4)})).await;
    assert_eq!(v["optimal"], false);
}

#[tokio::test]
async fn solve_body_limit_is_413() {
    let big = vec![b' '; MAX_SOLVE_BODY + 1];
    let (s, _) = post_raw(build_router(state()), big).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn concurrent_solve_is_409_and_gate_is_released() {
    let st = state();
    let app = build_router(st.clone());
    let permit = st.solve_gate.clone().try_acquire_owned().unwrap();
    let (s, v) = solve(app.clone(), json!({"model": alldiff(3)})).await;
    assert_eq!(s, StatusCode::CONFLICT);
    assert!(v["error"].is_string());
    drop(permit);
    let (s, _) = solve(app.clone(), json!({"model": alldiff(3)})).await;
    assert_eq!(s, StatusCode::OK);
    // The permit is released after a finished solve too.
    let (s, _) = solve(app, json!({"model": alldiff(3)})).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn solve_time_limit_is_capped_and_reports_timeout() {
    // Hard unsat pigeonhole: 12 vars into 11 values; 50 ms limit.
    let mut m = alldiff(12);
    for v in m["vars"].as_array_mut().unwrap() {
        v["max"] = json!(10);
    }
    let t = std::time::Instant::now();
    let (s, v) = solve(
        build_router(state()),
        json!({"model": m, "config": {"time_limit_ms": 50}}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(matches!(
        v["status"].as_str(),
        Some("Timeout" | "Unknown" | "Unsat")
    ));
    assert!(t.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn time_limit_stops_a_single_long_fix_point() {
    // x = y + 1 and y = x + 1 over wide domains ping-pong for ~W slow
    // revisions inside ONE root fix-point (45 s at W = 2^17 if only the
    // solver's own clock were checked). The watchdog's cancel flag is polled
    // every revision, so the 100 ms limit holds up to one revision. W stays
    // at 2^17 so that one debug-build revision on a loaded CI runner cannot
    // exceed the bound.
    // Weights 2 (2x - 2y = 2): unit weights over intervals take the O(1)
    // interval path of the two-term linear equality, which would end the
    // ping-pong long before the limit.
    let w: i64 = 1 << 17;
    let m = json!({
        "vars": [{"name": "x", "min": 0, "max": w - 1}, {"name": "y", "min": 0, "max": w - 1}],
        "constraints": [
            {"kind": "Linear", "vars": [0, 1], "params": [2, -2, 2]},
            {"kind": "Linear", "vars": [1, 0], "params": [2, -2, 2]}
        ],
        "objective": null, "search": {"branching": []}
    });
    let st = state();
    let t = std::time::Instant::now();
    let (s, v) = solve(
        build_router(st.clone()),
        json!({"model": m, "config": {"time_limit_ms": 100}}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "Timeout", "{v}");
    assert!(
        t.elapsed() < Duration::from_millis(2500),
        "{:?}",
        t.elapsed()
    );
    // The solve gate is free again.
    let (s, _) = solve(build_router(st), json!({"model": alldiff(3)})).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn traced_solve_streams_to_ws_and_reports_range() {
    let st = state();
    let addr = serve(st.clone()).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    // Wait for the server-side subscription (see websocket_receives_broadcast_event).
    loop {
        lock(&st.tracer).record(ev(0));
        if tokio::time::timeout(Duration::from_millis(50), ws.next())
            .await
            .is_ok()
        {
            break;
        }
    }
    let reader = tokio::spawn(async move {
        let mut got = Vec::new();
        loop {
            let v = next_json(&mut ws).await;
            let done = v.get("SolutionFound").is_some();
            got.push(v);
            if done {
                return got;
            }
        }
    });
    let body = json!({"model": alldiff(5), "config": {"trace": {"domain_events": false}}});
    let (s, v) = solve(build_router(st.clone()), body).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (first, last) = (
        v["trace"]["first_step"].as_u64().unwrap(),
        v["trace"]["last_step"].as_u64().unwrap(),
    );
    assert!(first <= last);
    let got = tokio::time::timeout(Duration::from_secs(5), reader)
        .await
        .unwrap()
        .unwrap();
    let steps = |k: &str| -> Vec<u64> {
        got.iter()
            .filter_map(|e| e.get(k))
            .map(|e| e["step"].as_u64().unwrap())
            .collect()
    };
    assert!(!steps("SearchPush").is_empty());
    let sol = steps("SolutionFound");
    assert_eq!(sol.len(), 1);
    assert!((first..=last).contains(&sol[0]));
    for e in &got {
        if let Some(x) = e
            .as_object()
            .and_then(|o| o.values().next())
            .and_then(|b| b.get("step"))
        {
            assert!((first..=last).contains(&x.as_u64().unwrap()), "{e}");
        }
    }
}

async fn serve(mut st: AppState) -> SocketAddr {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    st.port = addr.port();
    tokio::spawn(async move { axum::serve(l, build_router(st)).await.unwrap() });
    addr
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws_connect(addr: SocketAddr, query: &str, origin: Option<&str>) -> Result<Ws, String> {
    let mut req = format!("ws://{addr}/trace/stream{query}")
        .into_client_request()
        .unwrap();
    if let Some(o) = origin {
        req.headers_mut().insert("Origin", o.parse().unwrap());
    }
    tokio_tungstenite::connect_async(req)
        .await
        .map(|(w, _)| w)
        .map_err(|e| e.to_string())
}

async fn next_json<S>(ws: &mut S) -> serde_json::Value
where
    S: StreamExt<
            Item = Result<
                tokio_tungstenite::tungstenite::Message,
                tokio_tungstenite::tungstenite::Error,
            >,
        > + Unpin,
{
    let m = tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .expect("timeout")
        .unwrap()
        .unwrap();
    serde_json::from_str(m.to_text().unwrap()).unwrap()
}

#[tokio::test]
async fn websocket_receives_broadcast_event() {
    let st = state();
    let addr = serve(st.clone()).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    // Re-send until the server-side subscription exists and one arrives.
    let v = loop {
        lock(&st.tracer).record(ev(0));
        if let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_millis(50), ws.next()).await {
            break serde_json::from_str::<serde_json::Value>(m.to_text().unwrap()).unwrap();
        }
    };
    assert!(v.get("SearchPop").is_some(), "{v}");
}

#[test]
fn trace_max_bytes_env_is_strict() {
    let nf = Err(std::env::VarError::NotPresent);
    assert_eq!(parse_trace_max_bytes(nf).unwrap(), 1 << 30);
    assert_eq!(parse_trace_max_bytes(Ok(" 4096 ".into())).unwrap(), 4096);
    for bad in ["", "0", "-1", "1k", "1.5", "abc"] {
        assert!(parse_trace_max_bytes(Ok(bad.into())).is_err(), "{bad}");
    }
}

#[test]
fn snapshot_env_is_strict() {
    let nf = || Err(std::env::VarError::NotPresent);
    assert_eq!(
        parse_snapshot_env(nf(), nf()).unwrap(),
        (
            yanju_trace::DEFAULT_MAX_TOTAL_BYTES,
            yanju_trace::DEFAULT_MAX_SPILL_BYTES
        )
    );
    assert_eq!(
        parse_snapshot_env(Ok(" 4096 ".into()), Ok("0".into())).unwrap(),
        (4096, 0)
    );
    for bad in ["", "0", "-1", "1k", "abc"] {
        assert!(
            parse_snapshot_env(Ok(bad.into()), nf()).is_err(),
            "mem {bad}"
        );
    }
    for bad in ["", "-1", "1k", "abc"] {
        assert!(
            parse_snapshot_env(nf(), Ok(bad.into())).is_err(),
            "spill {bad}"
        );
    }
}

#[tokio::test]
async fn snapshot_spill_notices_first_spill_and_full_file_once_each() {
    let dir = std::env::temp_dir().join(format!("yanju-web-spill-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tracer = new_shared_tracer();
    {
        let mut t = lock(&tracer);
        t.set_snapshot_memory_budget(10);
        t.set_snapshot_spill(Some(yanju_trace::SpillConfig {
            dir: dir.clone(),
            // Snapshots every 20 steps, notices checked every 64: the
            // first spill is seen at step 64, the full file at step 128.
            max_disk_bytes: 45,
        }));
    }
    let addr = serve(AppState::new(tracer.clone(), None, 0)).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    // Let the server subscribe before events are produced.
    tokio::time::sleep(Duration::from_millis(50)).await;
    // The first batch spills 4 snapshots (40 bytes); the second fills the file.
    let mut frames = Vec::new();
    for (lo, hi) in [(0u64, 100u64), (100, 200)] {
        let t2 = tracer.clone();
        tokio::task::spawn_blocking(move || {
            for i in lo..hi {
                let mut t = lock(&t2);
                if i % 20 == 0 {
                    t.take_snapshot(0, &[7u8; 10]);
                } else {
                    t.record(ev(0));
                }
            }
        })
        .await
        .unwrap();
        loop {
            let f = next_json(&mut ws).await;
            if let Some(n) = f.get("snapshot_spill") {
                frames.push(n.clone());
            }
            if f.get("SearchPop").is_some_and(|e| e["step"] == hi - 1) {
                break;
            }
        }
    }
    assert_eq!(frames.len(), 2, "{frames:?}");
    assert_eq!(frames[0]["exhausted"], false);
    assert_eq!(frames[0]["memory_budget"], 10);
    assert_eq!(frames[1]["exhausted"], true);
    assert_eq!(frames[1]["disk_bytes"], 40);
    drop(ws);
    drop(tracer);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn trace_file_full_notice_is_sent_once() {
    let path = std::env::temp_dir().join(format!("yanju-web-full-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    lock(&tracer).set_max_file_bytes(Some(8 + 3 * 21));
    let mut st = AppState::new(tracer.clone(), Some(path.clone()), 0);
    st.trace_max_bytes = 8 + 3 * 21;
    let addr = serve(st).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    let t2 = tracer.clone();
    tokio::task::spawn_blocking(move || {
        for _ in 0..130 {
            lock(&t2).record(ev(0));
        }
    })
    .await
    .unwrap();
    let at = lock(&tracer).file_full_at().expect("file capped");
    let mut notices = 0;
    for _ in 0..140 {
        let f = next_json(&mut ws).await;
        if let Some(n) = f.get("trace_file_full") {
            notices += 1;
            assert_eq!(n["max_bytes"], 8 + 3 * 21);
            assert_eq!(n["at_step"], at);
        }
        if f.get("SearchPop").is_some_and(|e| e["step"] == 129) {
            break;
        }
    }
    assert_eq!(notices, 1);
    let _ = std::fs::remove_file(path);
}

#[tokio::test]
async fn websocket_catches_up_since_step() {
    let path = std::env::temp_dir().join(format!("yanju-web-test-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    for _ in 0..4 {
        lock(&tracer).record(ev(0)); // steps 0..=3
    }
    let st = AppState::new(tracer, Some(path.clone()), 0);
    let addr = serve(st).await;
    let mut ws = ws_connect(addr, "?since=1", None).await.unwrap();
    let a = next_json(&mut ws).await;
    let b = next_json(&mut ws).await;
    assert_eq!(a["SearchPop"]["step"], 2);
    assert_eq!(b["SearchPop"]["step"], 3);
    let _ = std::fs::remove_file(path);
}

async fn http(addr: SocketAddr, method: &str, host: &str, origin: Option<&str>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let o = origin
        .map(|o| format!("Origin: {o}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} /trace/enable HTTP/1.1\r\nHost: {host}\r\n{o}Content-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).await.unwrap();
    out.lines().next().unwrap_or_default().to_string()
}

#[tokio::test]
async fn origin_and_host_validation() {
    let addr = serve(state()).await;
    let p = addr.port();
    // WS upgrade
    let err = ws_connect(addr, "", Some("http://evil.example"))
        .await
        .err()
        .unwrap();
    assert!(err.contains("403"), "{err}");
    assert!(ws_connect(addr, "", Some(&format!("http://localhost:{p}")))
        .await
        .is_ok());
    assert!(ws_connect(addr, "", Some(&format!("http://127.0.0.1:{p}")))
        .await
        .is_ok());
    assert!(ws_connect(addr, "", None).await.is_ok());
    // POST
    let good = format!("127.0.0.1:{p}");
    let r = http(addr, "POST", &good, Some("http://evil.example")).await;
    assert!(r.contains("403"), "{r}");
    let r = http(addr, "POST", &good, Some(&format!("http://[::1]:{p}"))).await;
    assert!(r.contains("200"), "{r}");
    let r = http(addr, "POST", &good, None).await;
    assert!(r.contains("200"), "{r}");
    // Host (DNS rebinding), incl. wrong port
    let r = http(addr, "POST", "attacker.example", None).await;
    assert!(r.contains("403"), "{r}");
    let r = http(
        addr,
        "GET",
        &format!("127.0.0.1:{}", p.wrapping_add(1)),
        None,
    )
    .await;
    assert!(r.contains("403"), "{r}");
    let r = http(addr, "GET", &format!("localhost:{p}"), None).await;
    assert!(!r.contains("403"), "{r}");
}

#[tokio::test]
async fn poisoned_mutex_is_recovered() {
    let st = state();
    let t = st.tracer.clone();
    let _ = std::thread::spawn(move || {
        let _g = t.lock().unwrap();
        panic!("poison");
    })
    .join();
    assert!(st.tracer.is_poisoned());
    let app = build_router(st);
    let (s, _) = call(app.clone(), "POST", "/trace/enable").await;
    assert_eq!(s, StatusCode::OK);
    let (s, v) = call(app, "GET", "/trace/snapshot").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v, json!([]));
}

#[tokio::test]
async fn since_without_trace_file_reports_error() {
    let addr = serve(state()).await;
    let mut ws = ws_connect(addr, "?since=0", None).await.unwrap();
    let v = next_json(&mut ws).await;
    assert!(v["catchup_error"].is_string(), "{v}");
}

#[tokio::test]
async fn catchup_is_capped_with_truncated_frame() {
    let path = std::env::temp_dir().join(format!("yanju-web-cap-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    for _ in 0..10 {
        lock(&tracer).record(ev(0)); // steps 0..=9
    }
    let mut st = AppState::new(tracer, Some(path.clone()), 0);
    st.catchup_max = 3;
    let addr = serve(st).await;
    let mut ws = ws_connect(addr, "?since=0", None).await.unwrap();
    // since=0 -> steps 1..=9; first 3 sent (1,2,3), then truncated 4..=9.
    for s in 1..=3 {
        assert_eq!(next_json(&mut ws).await["SearchPop"]["step"], s);
    }
    let t = next_json(&mut ws).await;
    assert_eq!(t["truncated"]["skipped_from_step"], 4);
    assert_eq!(t["truncated"]["skipped_to_step"], 9);
    assert_eq!(t["truncated"]["cap"], 3);
    let _ = std::fs::remove_file(path);
}

#[tokio::test]
async fn never_reading_catchup_client_is_dropped() {
    let path = std::env::temp_dir().join(format!("yanju-web-stuck-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    // ~40 MB of catch-up: far beyond loopback socket buffers.
    let name = "x".repeat(16 * 1024);
    for _ in 0..2500 {
        lock(&tracer).record(TraceEvent::PropagationStarted {
            propagator_name: name.clone().into(),
            step: 0,
        });
    }
    let mut st = AppState::new(tracer, Some(path.clone()), 0);
    st.catchup_max = usize::MAX;
    st.ping_interval = Duration::from_millis(50);
    st.idle_timeout = Duration::from_millis(300);
    let addr = serve(st).await;
    let mut ws = ws_connect(addr, "?since=0", None).await.unwrap();
    // Never read: the server's send must time out and drop us. Reading
    // afterwards must hit the end of the stream (error / close) before all
    // 2500 events could possibly be delivered.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let mut got = 0usize;
    let end = tokio::time::timeout(Duration::from_secs(20), async {
        while let Some(Ok(m)) = ws.next().await {
            if m.is_text() {
                got += 1;
            }
        }
    })
    .await;
    assert!(end.is_ok(), "server kept a stuck client open");
    assert!(got < 2499, "server delivered everything ({got})");
    let _ = std::fs::remove_file(path);
}

#[test]
fn temp_trace_file_is_private_unique_and_removed() {
    let dir = std::env::temp_dir().join(format!("yanju-web-tmp-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (f1, p1) = create_temp_trace_file(&dir).unwrap();
    let (_f2, p2) = create_temp_trace_file(&dir).unwrap();
    assert_ne!(p1, p2);
    assert!(p1.starts_with(&dir));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&p1).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "group/other must have no access: {mode:o}");
    }
    // The tracer writes a valid, readable trace into the handed file.
    let mut t = Tracer::with_open_file(f1).unwrap();
    t.record(TraceEvent::SearchStarted { step: 0 });
    t.flush().unwrap();
    assert_eq!(yanju_trace::read_cptrace(&p1).unwrap().len(), 1);
    drop(RemoveOnDrop(p1.clone()));
    drop(RemoveOnDrop(p2.clone()));
    assert!(!p1.exists() && !p2.exists());
    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn catchup_max_env_is_strict() {
    let ok = |s: &str| parse_catchup_max(Ok(s.to_string()));
    assert_eq!(ok("5").unwrap(), Some(5));
    assert_eq!(
        parse_catchup_max(Err(std::env::VarError::NotPresent)).unwrap(),
        None
    );
    assert!(ok("abc").is_err());
    assert!(ok("-1").is_err());
    assert!(ok("").is_err());
}

#[tokio::test]
async fn keepalive_pings_and_closes_idle_client() {
    use tokio_tungstenite::tungstenite::Message as M;
    let mut st = state();
    st.ping_interval = Duration::from_millis(50);
    st.idle_timeout = Duration::from_millis(200);
    let addr = serve(st).await;
    // Raw TCP handshake, then never read/write: no Pong can be sent, so
    // the server must Ping and then drop us. Use tungstenite but do not
    // poll the stream until the idle window has passed.
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    tokio::time::sleep(Duration::from_millis(600)).await;
    let mut saw_ping = false;
    let end = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match ws.next().await {
                Some(Ok(M::Ping(_))) => saw_ping = true,
                Some(Ok(M::Close(_))) | Some(Err(_)) | None => break,
                Some(Ok(_)) => {}
            }
        }
    })
    .await;
    assert!(end.is_ok(), "server never closed idle connection");
    assert!(saw_ping);
}

#[test]
fn unknown_cli_arg_rejected() {
    let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(parse_addr_from(None, a(&["--bogus"])).is_err());
    assert!(parse_addr_from(None, a(&["--port"])).is_err());
    assert_eq!(
        parse_addr_from(None, a(&["--port", "9"])).unwrap().port(),
        9
    );
}

// ---- live/file handover: catch-up, lag, file cap and no-file boundaries ----

use std::sync::atomic::{AtomicBool, Ordering};

/// What one client observed.
#[derive(Default)]
struct Seen {
    steps: Vec<u64>,
    lagged: u64,
    /// Inclusive step ranges declared skipped by `truncated` frames.
    skipped: Vec<(u64, u64)>,
    other: Vec<String>,
}

async fn client(addr: SocketAddr, since: u64, until: u64) -> Seen {
    let mut ws = ws_connect(addr, &format!("?since={since}"), None)
        .await
        .unwrap();
    let mut seen = Seen::default();
    while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_secs(5), ws.next()).await {
        let Ok(t) = m.to_text() else { continue };
        if t.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(t).unwrap();
        if let Some(n) = v.get("lagged") {
            seen.lagged += n.as_u64().unwrap();
        } else if let Some(s) = v.get("SearchPop").and_then(|p| p.get("step")) {
            let s = s.as_u64().unwrap();
            seen.steps.push(s);
            if s >= until {
                break;
            }
        } else if let Some(t) = v.get("truncated") {
            seen.skipped.push((
                t["skipped_from_step"].as_u64().unwrap(),
                t["skipped_to_step"].as_u64().unwrap(),
            ));
        } else {
            seen.other.push(t.to_string());
        }
    }
    seen
}

/// Asserts 0 duplicates, 0 out-of-order, 0 undeclared missing steps
/// (steps absent from `since+1..=until` must lie in a `truncated` range),
/// and no `lagged` report. Returns the number of declared-skipped steps seen.
fn assert_exact(name: &str, since: u64, until: u64, s: &Seen) {
    let mut expect = since + 1;
    for &x in &s.steps {
        assert!(
            x >= expect,
            "{name}: duplicate/out-of-order step {x} (expected >= {expect})"
        );
        for m in expect..x {
            assert!(
                s.skipped.iter().any(|&(a, b)| (a..=b).contains(&m)),
                "{name}: step {m} lost (since {since}, got {} events, lagged {}, ctl {:?})",
                s.steps.len(),
                s.lagged,
                s.other
            );
        }
        expect = x + 1;
    }
    assert!(
        expect > until || s.skipped.iter().any(|&(_, b)| b >= until),
        "{name}: stream ended at {expect}, wanted {until} (ctl {:?})",
        s.other
    );
    assert_eq!(s.lagged, 0, "{name}: events reported lost despite the file");
    assert!(s.other.is_empty(), "{name}: {:?}", s.other);
}

fn pop_ev() -> TraceEvent {
    TraceEvent::SearchPop { depth: 1, step: 0 }
}

async fn run(
    tag: &str,
    rate_us: u64,
    total: u64,
    pre: u64,
    clients: usize,
    cap: usize,
    bcast: usize,
) {
    let path = std::env::temp_dir().join(format!("yanju-web-{tag}-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    lock(&tracer).set_broadcast_capacity(bcast);
    for _ in 0..pre {
        lock(&tracer).record(pop_ev());
    }
    let mut st = AppState::new(tracer.clone(), Some(path.clone()), 0);
    st.catchup_max = cap;
    let addr = serve(st).await;
    let t2 = tracer.clone();
    let prod = std::thread::spawn(move || {
        for i in pre..pre + total {
            lock(&t2).record(pop_ev());
            if rate_us > 0 && i % 10 == 0 {
                std::thread::sleep(Duration::from_micros(rate_us * 10));
            }
        }
    });
    let until = pre + total - 1;
    let mut hs = vec![];
    for k in 0..clients {
        tokio::time::sleep(Duration::from_millis(3 + (k as u64 * 7) % 20)).await;
        let cur = lock(&tracer).step();
        let since = (cur * (k as u64 % 5)) / 5;
        hs.push(tokio::spawn(async move {
            (since, client(addr, since, until).await)
        }));
    }
    prod.join().unwrap();
    lock(&tracer).flush().unwrap();
    for h in hs {
        let (since, seen) = h.await.unwrap();
        assert_exact(tag, since, until, &seen);
        if cap >= 100_000 {
            assert!(seen.skipped.is_empty(), "{tag}: unexpected truncation");
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_slow_producer() {
    run("slow", 500, 3000, 2500, 8, usize::MAX, 256).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_fast_producer() {
    run("fast", 5, 60_000, 20_000, 8, usize::MAX, 256).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_burst() {
    for (i, rate) in [0u64, 1, 2].into_iter().enumerate() {
        run(
            &format!("burst{i}"),
            rate,
            150_000,
            1000,
            8,
            usize::MAX,
            256,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_capped() {
    // cap 50 (+ tiny live channel): gaps must be declared by `truncated`.
    run("capped", 500, 3000, 2000, 6, 50, 16).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_tiny_broadcast_capacity() {
    run("tiny", 0, 20_000, 500, 6, usize::MAX, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_unflushed_burst() {
    let path = std::env::temp_dir().join(format!("yanju-web-unfl-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    for _ in 0..150_000 {
        lock(&tracer).record(pop_ev());
    }
    let mut st = AppState::new(tracer.clone(), Some(path.clone()), 0);
    st.catchup_max = usize::MAX;
    let addr = serve(st).await;
    let h = tokio::spawn(async move { client(addr, 0, 150_299).await });
    tokio::time::sleep(Duration::from_millis(30)).await; // subscribed, catching up
    for _ in 0..300 {
        lock(&tracer).record(pop_ev()); // stays in the BufWriter
    }
    let seen = h.await.unwrap();
    assert_exact("unflushed", 0, 150_299, &seen);
    assert_eq!(seen.steps.len(), 150_299);
    let _ = std::fs::remove_file(&path);
}

/// Deterministic: the live channel (capacity 4) overflows while the client
/// is still being caught up; the missing events come from the file.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lag_during_catchup_is_refilled_from_file() {
    let path = std::env::temp_dir().join(format!("yanju-web-lag-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    lock(&tracer).set_broadcast_capacity(4);
    for _ in 0..50_000 {
        lock(&tracer).record(pop_ev());
    }
    let mut st = AppState::new(tracer.clone(), Some(path.clone()), 0);
    st.catchup_max = usize::MAX;
    let addr = serve(st).await;
    let h = tokio::spawn(async move { client(addr, 0, 50_099).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    for _ in 0..100 {
        lock(&tracer).record(pop_ev());
    }
    let seen = h.await.unwrap();
    assert_exact("lag", 0, 50_099, &seen);
    assert_eq!(seen.steps.len(), 50_099);
    let _ = std::fs::remove_file(&path);
}

/// File full: steps past the cap are never resynced from
/// the file; every step is either delivered once or counted as lagged,
/// and steps before the cap are still refilled.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lag_past_a_full_file_is_reported_not_rescanned() {
    let path =
        std::env::temp_dir().join(format!("yanju-web-fullag-{}.cptrace", std::process::id()));
    let tracer = Arc::new(Mutex::new(Tracer::with_file(&path).unwrap()));
    {
        let mut t = lock(&tracer);
        t.set_broadcast_capacity(4);
        t.set_max_file_bytes(Some(4096)); // ~150 events fit
    }
    let st = AppState::new(tracer.clone(), Some(path.clone()), 0);
    let addr = serve(st).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let t2 = tracer.clone();
    tokio::task::spawn_blocking(move || {
        for _ in 0..5000 {
            lock(&t2).record(pop_ev());
        }
    })
    .await
    .unwrap();
    let at = lock(&tracer).file_missing_from().expect("file capped");
    assert!(at > 50 && at < 1000, "{at}");
    let (mut steps, mut lagged) = (Vec::new(), 0u64);
    let t0 = std::time::Instant::now();
    loop {
        let f = next_json(&mut ws).await;
        if let Some(n) = f.get("lagged") {
            lagged += n.as_u64().unwrap();
        } else if let Some(s) = f.get("SearchPop").and_then(|p| p.get("step")) {
            let s = s.as_u64().unwrap();
            steps.push(s);
            if s == 4999 {
                break;
            }
        }
    }
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert!(
        steps.windows(2).all(|w| w[0] < w[1]),
        "ordered, no duplicates"
    );
    assert_eq!(
        steps.len() as u64 + lagged,
        5000,
        "each step delivered or counted"
    );
    assert!(
        (0..at).all(|k| steps.contains(&k)),
        "pre-cap steps refilled from the file"
    );
    let _ = std::fs::remove_file(&path);
}

/// No file: lost events cannot be refilled, but exactly the lost ones are
/// reported (never events already delivered).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lag_without_file_reports_exact_count() {
    let tracer = new_shared_tracer();
    lock(&tracer).set_broadcast_capacity(4);
    let addr = serve(AppState::new(tracer.clone(), None, 0)).await;
    let mut ws = ws_connect(addr, "", None).await.unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    // warm-up until the subscription exists and one event arrives
    let w0 = loop {
        lock(&tracer).record(pop_ev());
        if let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_millis(50), ws.next()).await {
            let v: serde_json::Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
            break v["SearchPop"]["step"].as_u64().unwrap();
        }
    };
    let t2 = tracer.clone();
    let s2 = stop.clone();
    let prod = std::thread::spawn(move || {
        for _ in 0..5000 {
            lock(&t2).record(pop_ev());
        }
        s2.store(true, Ordering::SeqCst);
    });
    prod.join().unwrap();
    let until = lock(&tracer).step() - 1;
    let (mut got, mut lagged, mut last) = (0u64, 0u64, w0);
    while last < until {
        let m = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
        if let Some(n) = v.get("lagged") {
            lagged += n.as_u64().unwrap();
        } else {
            let s = v["SearchPop"]["step"].as_u64().unwrap();
            assert!(s > last, "duplicate or reordered {s} after {last}");
            got += 1;
            last = s;
        }
    }
    assert_eq!(got + lagged, until - w0, "every event delivered or counted");
}

// ---- web UI ----

async fn get_raw(app: Router, uri: &str) -> Response {
    let req = Request::builder().uri(uri).body(Body::empty()).unwrap();
    app.oneshot(req).await.unwrap()
}

#[tokio::test]
async fn ui_assets_served_with_csp() {
    for (path, ctype) in [
        ("/", "text/html"),
        ("/app.js", "text/javascript"),
        ("/replay.js", "text/javascript"),
        ("/tree.js", "text/javascript"),
        ("/app.css", "text/css"),
    ] {
        let r = get_raw(build_router(state()), path).await;
        assert_eq!(r.status(), StatusCode::OK, "{path}");
        let h = r.headers();
        assert!(h[header::CONTENT_TYPE].to_str().unwrap().starts_with(ctype));
        assert_eq!(h[header::CACHE_CONTROL], "no-cache");
        let csp = h[header::CONTENT_SECURITY_POLICY].to_str().unwrap();
        assert!(csp.starts_with("default-src 'self'"), "{csp}");
        assert!(csp.contains("connect-src 'self' ws://127.0.0.1:*"), "{csp}");
        assert!(!csp.contains("[::1]"), "invalid CSP host source: {csp}");
        assert!(!csp.contains("unsafe-inline"), "{csp}");
        let body = to_bytes(r.into_body(), usize::MAX).await.unwrap();
        assert!(body.len() > 100, "{path}");
    }
}

#[test]
fn ui_has_no_external_urls_or_inline_code() {
    let html = include_str!("../static/index.html");
    assert!(!html.contains("http://") && !html.contains("https://"));
    assert!(!html.contains("//cdn") && !html.contains("<style"));
    // every script is an external same-origin module; no inline handlers
    for part in html.split("<script").skip(1) {
        let tag = &part[..part.find('>').unwrap()];
        assert!(tag.contains("src=\"/"), "inline script: {tag}");
    }
    assert!(!html.contains(" onclick=") && !html.contains(" style="));
    for (_, _, body) in ASSETS {
        assert!(!body.contains("https://") && !body.contains("@import"));
        assert!(!body.contains("innerHTML") && !body.contains("eval("));
    }
    // referenced assets all exist
    for needle in ["href=\"/app.css\"", "src=\"/app.js\""] {
        assert!(html.contains(needle));
    }
    // every "/x.js" import resolves to an embedded asset
    for (_, _, body) in ASSETS {
        for imp in body.split("from \"").skip(1) {
            let p = &imp[..imp.find('"').unwrap()];
            assert!(ASSETS.iter().any(|a| a.0 == p), "unresolved import {p}");
        }
    }
}

async fn raw_get(addr: SocketAddr, path: &str, host: &str, origin: Option<&str>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let o = origin
        .map(|o| format!("Origin: {o}\r\n"))
        .unwrap_or_default();
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n{o}Connection: close\r\n\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).await.unwrap();
    out.lines().next().unwrap_or_default().to_string()
}

#[tokio::test]
async fn ui_assets_respect_host_and_origin_checks() {
    let addr = serve(state()).await;
    let p = addr.port();
    for path in ["/", "/app.js", "/app.css"] {
        let r = raw_get(addr, path, &format!("127.0.0.1:{p}"), None).await;
        assert!(r.contains("200"), "{path}: {r}");
        // same-origin browser request (Origin present, loopback)
        let r = raw_get(
            addr,
            path,
            &format!("localhost:{p}"),
            Some(&format!("http://localhost:{p}")),
        )
        .await;
        assert!(r.contains("200"), "{path}: {r}");
        let r = raw_get(addr, path, "attacker.example", None).await;
        assert!(r.contains("403"), "{path}: {r}");
        let r = raw_get(
            addr,
            path,
            &format!("127.0.0.1:{}", p.wrapping_add(1)),
            None,
        )
        .await;
        assert!(r.contains("403"), "{path}: {r}");
    }
    // same-origin POST from the page passes; cross-site is rejected
    let ok = format!("http://127.0.0.1:{p}");
    for (origin, code) in [(ok.as_str(), "422"), ("http://evil.example", "403")] {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "POST /api/validate HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        s.write_all(req.as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        assert!(
            out.lines().next().unwrap().contains(code),
            "{origin}: {out}"
        );
    }
}

async fn post_to(app: Router, uri: &str, v: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&v).unwrap()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn validate_endpoint() {
    let app = || build_router(state());
    // wrapped and bare bodies are both accepted
    let (c, v) = post_to(app(), "/api/validate", json!({"model": queens(4)})).await;
    assert_eq!((c, v), (StatusCode::OK, json!({"ok": true})));
    let (c, v) = post_to(app(), "/api/validate", queens(4)).await;
    assert_eq!((c, v), (StatusCode::OK, json!({"ok": true})));
    // structural error -> 422 with the same message /api/solve gives
    let mut bad = queens(4);
    bad["constraints"][0]["vars"] = json!([99]);
    let (c, v) = post_to(app(), "/api/validate", json!({"model": bad.clone()})).await;
    assert_eq!(c, StatusCode::UNPROCESSABLE_ENTITY);
    let (_, s) = solve(app(), json!({"model": bad})).await;
    assert_eq!(v["error"], s["error"]);
    // unsupported kind, malformed body, resource limits
    let mut uns = alldiff(3);
    uns["constraints"][0]["kind"] = json!("SequenceVar");
    let (c, v) = post_to(app(), "/api/validate", json!({"model": uns})).await;
    assert_eq!(c, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].as_str().unwrap().contains("SequenceVar"));
    let (c, _) = post_to(app(), "/api/validate", json!({"nope": 1})).await;
    assert_eq!(c, StatusCode::UNPROCESSABLE_ENTITY);
    let huge = json!({"vars": [{"name":"x","min":0,"max":1_000_000_000}],
                      "constraints": [], "objective": null, "search": {"branching": []}});
    let (c, _) = post_to(app(), "/api/validate", json!({"model": huge})).await;
    assert_eq!(c, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn validate_does_not_take_the_solve_gate() {
    let st = state();
    let _held = st.solve_gate.clone().try_acquire_owned().unwrap();
    let (c, v) = post_to(
        build_router(st),
        "/api/validate",
        json!({"model": queens(4)}),
    )
    .await;
    assert_eq!((c, v), (StatusCode::OK, json!({"ok": true})));
}

#[tokio::test]
async fn kinds_match_native_capabilities() {
    let (c, v) = call(build_router(state()), "GET", "/api/kinds").await;
    assert_eq!(c, StatusCode::OK);
    let mut got: Vec<&str> = v["kinds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k["kind"].as_str().unwrap())
        .collect();
    let mut want = Backend::Native.supported_constraints().to_vec();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
    for k in v["kinds"].as_array().unwrap() {
        assert!(["none", "ints", "linear", "cumulative", "durations"]
            .contains(&k["form"].as_str().unwrap()));
        assert!(!k["params_doc"].as_str().unwrap().is_empty());
    }
    assert_eq!(
        v["heuristics"],
        json!(yanju_bridges::model::KNOWN_HEURISTICS)
    );
    assert_eq!(
        v["consistency"],
        json!(yanju_bridges::model::KNOWN_CONSISTENCY)
    );
    assert_eq!(v["engines"], json!(yanju_bridges::model::KNOWN_ENGINES));
}

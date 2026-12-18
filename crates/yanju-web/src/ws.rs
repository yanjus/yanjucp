// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `/trace/stream`: the WebSocket trace stream, with `since` catch-up from the
//! `.cptrace` file, lag refill, notices and keepalive (see the crate docs).

use crate::{lock, AppState};
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::{Query, State},
    response::IntoResponse,
};
use serde::Deserialize;
use serde_json::json;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;
use yanju_trace::{scan_cptrace_file_from, TraceEvent};

const CATCHUP_CHANNEL: usize = 1024;

#[derive(Deserialize, Default)]
pub(crate) struct StreamParams {
    /// Last step the client has seen; events with step > since are replayed.
    since: Option<u64>,
}

pub(crate) async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    Query(params): Query<StreamParams>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state, params.since))
}

/// Send one frame within `limit`; false means the client is gone or stuck.
async fn send_frame(socket: &mut WebSocket, m: Message, limit: Duration) -> bool {
    matches!(
        tokio::time::timeout(limit, socket.send(m)).await,
        Ok(Ok(()))
    )
}

/// Send `v` as a JSON text frame; false means the client is gone or did not
/// accept it within `limit`.
async fn send_json(socket: &mut WebSocket, v: &impl serde::Serialize, limit: Duration) -> bool {
    match serde_json::to_string(v) {
        Ok(t) => send_frame(socket, Message::Text(t), limit).await,
        Err(_) => true, // skip an unserializable value, keep the stream
    }
}

/// One-time notices already sent to a client.
#[derive(Default)]
struct Notified {
    file_full: bool,
    spill_started: bool,
    spill_exhausted: bool,
}

/// Send the one-time notices once their condition holds:
/// `{"trace_file_full": ...}` once the tracer's file sink has hit its cap, and
/// `{"snapshot_spill": ...}` when snapshots first overflow the memory budget
/// to disk and again when the spill file is full (or failed). False means the
/// client is gone.
async fn maybe_notices(
    socket: &mut WebSocket,
    st: &AppState,
    notified: &mut Notified,
    lim: Duration,
) -> bool {
    if notified.file_full && notified.spill_exhausted {
        return true;
    }
    // `try_lock`: this runs on the async runtime, and a solver may hold the
    // tracer lock during a large snapshot spill write. A busy lock just
    // postpones the check to the next one (every 64 steps / ping).
    let (full_at, spill, budget) = {
        let t = match st.tracer.try_lock() {
            Ok(t) => t,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return true,
        };
        let s = t.snapshot_spill_status();
        let spill = (s.spilled > 0 || s.exhausted).then(|| s.clone());
        (t.file_full_at(), spill, t.snapshots().max_total_bytes())
    };
    if let (false, Some(at_step)) = (notified.file_full, full_at) {
        notified.file_full = true;
        let f =
            json!({ "trace_file_full": { "max_bytes": st.trace_max_bytes, "at_step": at_step } });
        if !send_json(socket, &f, lim).await {
            return false;
        }
    }
    if let Some(s) = spill {
        let first = !notified.spill_started;
        let full = s.exhausted && !notified.spill_exhausted;
        if first || full {
            notified.spill_started = true;
            notified.spill_exhausted = s.exhausted;
            let f = json!({ "snapshot_spill": {
                "memory_budget": budget,
                "spilled": s.spilled,
                "disk_bytes": s.disk_bytes,
                "exhausted": s.exhausted,
                "error": s.error,
            } });
            if !send_json(socket, &f, lim).await {
                return false;
            }
        }
    }
    true
}

/// Messages from the blocking catch-up task to the socket loop.
enum Catch {
    Ev(TraceEvent),
    /// Replay was capped; events with steps `skipped_from_step..=skipped_to_step`
    /// (those in the file) were not sent. Sent after the scan, once the end is known.
    Truncated {
        cap: usize,
        skipped_from_step: u64,
        skipped_to_step: u64,
    },
    Error(String),
    /// Catch-up finished; `last` = highest file step covered.
    Done(Option<u64>),
}

/// Runs on the blocking pool: subscribe (before reading the file, so no event
/// falls in the gap) and report the tracer step at subscription time (every
/// event the receiver yields has a step >= it), flush the sink, then stream
/// catch-up events through the bounded channel.
fn catchup_task(
    st: Arc<AppState>,
    since: Option<u64>,
    sub_tx: oneshot::Sender<(tokio::sync::broadcast::Receiver<TraceEvent>, u64)>,
    tx: mpsc::Sender<Catch>,
) {
    let sub = {
        let mut t = lock(&st.tracer);
        let _ = t.flush();
        (t.subscribe(), t.step())
    };
    if sub_tx.send(sub).is_err() {
        return;
    }
    let Some(since) = since else { return };
    scan_range(&st, since.saturating_add(1), None, &tx);
}

/// Live/file handover: the live receiver lagged (or was not drained during
/// catch-up) and steps `from..=to` are missing. Flush the sink (every event
/// `<= to` was recorded before the caller saw event `to + 1`) and replay them
/// from the file under the usual cap rules.
fn resync_task(st: Arc<AppState>, from: u64, to: u64, tx: mpsc::Sender<Catch>) {
    let _ = lock(&st.tracer).flush();
    scan_range(&st, from, Some(to), &tx);
}

/// Stream file events with `from <= step <= to` to `tx`. Constant memory:
/// at most `catchup_max` events are sent, then the scan only learns the gap
/// end and the last step (so live events already in the file are not sent
/// twice); it stops as soon as the client is gone.
fn scan_range(st: &AppState, from: u64, to: Option<u64>, tx: &mpsc::Sender<Catch>) {
    let Some(file) = st.trace_file.clone() else {
        let _ = tx.blocking_send(Catch::Error("no trace file configured".into()));
        return;
    };
    let cap = st.catchup_max;
    let (mut sent, mut last, mut skipped_from, mut gone) = (0usize, None, None, false);
    // Seek close to `from` through the tracer's sparse index (the caller
    // flushed the sink, so every indexed offset is on disk).
    let offset = lock(&st.tracer).file_offset_at_or_before(from);
    let scanned = scan_cptrace_file_from(&file, offset, |ev| {
        if tx.is_closed() {
            gone = true;
            return ControlFlow::Break(());
        }
        let step = ev.step();
        if to.is_some_and(|t| step > t) {
            return ControlFlow::Break(());
        }
        if step < from {
            return ControlFlow::Continue(());
        }
        last = Some(step);
        if sent < cap {
            sent += 1;
            if tx.blocking_send(Catch::Ev(ev)).is_err() {
                gone = true;
                return ControlFlow::Break(());
            }
        } else if skipped_from.is_none() {
            skipped_from = Some(step);
        }
        ControlFlow::Continue(())
    });
    if gone {
        return;
    }
    if let Err(e) = scanned {
        let _ = tx.blocking_send(Catch::Error(e.to_string()));
        return;
    }
    if let (Some(from), Some(to)) = (skipped_from, last) {
        let t = Catch::Truncated {
            cap,
            skipped_from_step: from,
            skipped_to_step: to,
        };
        if tx.blocking_send(t).is_err() {
            return;
        }
    }
    let _ = tx.blocking_send(Catch::Done(last));
}

/// Per-client delivery. Tracer steps are consecutive, so `expected` (the next
/// step the client has not been given or told about) detects every gap: events
/// lost to broadcast lag, or never drained while catching up. A gap is refilled
/// from the `.cptrace` file ("resync"); only what the file cannot supply is
/// reported as `{"lagged":<exact count>}`. Events below `expected` (already
/// replayed) are dropped silently.
async fn handle_socket(mut socket: WebSocket, state: Arc<AppState>, since: Option<u64>) {
    let (tx, mut crx) = mpsc::channel(CATCHUP_CHANNEL);
    let (sub_tx, sub_rx) = oneshot::channel();
    let st = state.clone();
    tokio::task::spawn_blocking(move || catchup_task(st, since, sub_tx, tx));
    let Ok((mut rx, sub_step)) = sub_rx.await else {
        return;
    };

    let lim = state.idle_timeout;
    let mut catching = since.is_some();
    let mut notified = Notified::default();
    if !maybe_notices(&mut socket, &state, &mut notified, lim).await {
        return;
    }
    let mut expected = sub_step;
    // File usable for resync (false after a read error: report instead).
    let mut file_ok = state.trace_file.is_some();
    // Live event waiting for its gap to be refilled; `.1` = already resynced.
    let mut backlog: Option<(TraceEvent, bool)> = None;
    let mut pending: Option<TraceEvent> = None;
    let mut last_seen = Instant::now();
    let mut ping =
        tokio::time::interval_at(Instant::now() + state.ping_interval, state.ping_interval);
    loop {
        if let Some((ev, resynced)) = backlog.take() {
            let s = ev.step();
            // The file cannot supply steps from `missing` on (cap reached or
            // write failure): never resync into that range.
            let missing = if s > expected && file_ok && !resynced {
                lock(&state.tracer).file_missing_from()
            } else {
                None
            };
            if s < expected {
                // already delivered via catch-up
            } else if s > expected && file_ok && !resynced && missing.is_none_or(|m| expected < m) {
                let (tx2, rx2) = mpsc::channel(CATCHUP_CHANNEL);
                crx = rx2;
                let (st, from) = (state.clone(), expected);
                let to = missing.map_or(s - 1, |m| (s - 1).min(m - 1));
                tokio::task::spawn_blocking(move || resync_task(st, from, to, tx2));
                pending = Some(ev);
                catching = true;
            } else {
                if s > expected
                    && !send_json(&mut socket, &json!({ "lagged": s - expected }), lim).await
                {
                    return;
                }
                if !send_json(&mut socket, &ev, lim).await {
                    return;
                }
                expected = s + 1;
            }
            continue;
        }
        tokio::select! {
            c = crx.recv(), if catching => match c {
                Some(Catch::Ev(ev)) => {
                    expected = expected.max(ev.step() + 1);
                    if !send_json(&mut socket, &ev, lim).await { return; }
                }
                Some(Catch::Truncated { cap, skipped_from_step, skipped_to_step }) => {
                    let f = json!({ "truncated": { "cap": cap, "skipped_from_step": skipped_from_step, "skipped_to_step": skipped_to_step } });
                    if !send_json(&mut socket, &f, lim).await { return; }
                }
                Some(Catch::Error(e)) => {
                    if !send_json(&mut socket, &json!({ "catchup_error": e }), lim).await { return; }
                    file_ok = false;
                    catching = false;
                    backlog = pending.take().map(|ev| (ev, true));
                }
                Some(Catch::Done(last)) => {
                    expected = last.map_or(expected, |l| expected.max(l + 1));
                    catching = false;
                    backlog = pending.take().map(|ev| (ev, true));
                }
                None => {
                    catching = false;
                    backlog = pending.take().map(|ev| (ev, true));
                }
            },
            r = rx.recv(), if !catching => match r {
                Ok(ev) => {
                    let check = ev.step() % 64 == 0;
                    backlog = Some((ev, false));
                    if check && !maybe_notices(&mut socket, &state, &mut notified, lim).await { return; }
                }
                // The gap (if any) is detected from the next event's step.
                Err(RecvError::Lagged(_)) => {}
                Err(RecvError::Closed) => {
                    let _ = send_frame(&mut socket, Message::Close(None), lim).await;
                    return;
                }
            },
            m = socket.recv() => match m {
                None | Some(Err(_)) | Some(Ok(Message::Close(_))) => return,
                Some(Ok(_)) => last_seen = Instant::now(),
            },
            _ = ping.tick() => {
                if !maybe_notices(&mut socket, &state, &mut notified, lim).await { return; }
                if last_seen.elapsed() >= state.idle_timeout {
                    let _ = send_frame(&mut socket, Message::Close(None), lim).await;
                    return;
                }
                if !send_frame(&mut socket, Message::Ping(Vec::new()), lim).await { return; }
            }
        }
    }
}

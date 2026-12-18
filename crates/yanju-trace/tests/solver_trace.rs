// YAnJu CP Solver (Yet ANother JUstified) - yanju-trace
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end: a `yanju_core::Solver` traced by a `TraceObserver`, replayed
//! from the root and from depth-aware snapshots, and round-tripped through
//! the `.cptrace` file.

use std::sync::{Arc, Mutex};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveConfig, SolveStatus, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{Assignment, Variable, VariableStore},
    PropId, Propagator, VarId,
};
use yanju_trace::{
    read_cptrace, replay_from, ReplayCursor, ReplayState, SharedTracer, TraceEvent, TraceObserver,
    Tracer,
};

/// `a != b + c`.
struct NotEqOff {
    id: PropId,
    vars: [VarId; 2],
    c: i64,
}

impl<S: StateManager> Propagator<S> for NotEqOff {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [a, b] = self.vars;
        let mut out = PropagResult::NoChange;
        let (va, vb) = (store.get_int_var(a), store.get_int_var(b));
        let todo = [
            (va.is_fixed(), va.min(), b, -self.c),
            (vb.is_fixed(), vb.min(), a, self.c),
        ];
        for (fixed, v, other, off) in todo {
            if fixed {
                match store.get_int_var_mut(other).remove(v + off, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => out = PropagResult::Changed,
                    PropagResult::NoChange => {}
                }
            }
        }
        out
    }
    fn name(&self) -> &'static str {
        "NotEqOff"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.vars
    }
    fn is_stateless(&self) -> bool {
        true
    }
}

fn queens(n: usize) -> (Solver<TrailingStateManager>, Vec<VarId>) {
    let mut s = Solver::<TrailingStateManager>::new();
    let q: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, n as i64 - 1)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            let d = (j - i) as i64;
            for c in [0, d, -d] {
                s.add_constraint(NotEqOff {
                    id: PropId(id),
                    vars: [q[i], q[j]],
                    c,
                });
                id += 1;
            }
        }
    }
    (s, q)
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("cptrace-e2e-{}-{name}", std::process::id()))
}

fn file_tracer(name: &str) -> (SharedTracer, std::path::PathBuf) {
    let p = tmp(name);
    let mut t = Tracer::with_file(&p).unwrap();
    t.set_snapshot_capacity(1_000_000);
    (Arc::new(Mutex::new(t)), p)
}

fn as_state(st: &ReplayState) -> (u32, Vec<(VarId, i64, u32)>) {
    let mut v: Vec<_> = st
        .assigned
        .iter()
        .map(|(k, val)| (*k, *val, st.assigned_depth[k]))
        .collect();
    v.sort_by_key(|(k, _, _)| k.0);
    (st.depth, v)
}

/// Replays `events` from an empty root state, checking every snapshot
/// against the replayed state at that point; returns the final cursor.
fn replay_from_root(tracer: &SharedTracer, events: &[TraceEvent]) -> (ReplayCursor, usize) {
    let t = tracer.lock().unwrap();
    let mut cur = ReplayCursor::new(ReplayState::default());
    assert!(cur.is_depth_aware());
    let mut checked = 0;
    for ev in events {
        if let TraceEvent::SnapshotTaken {
            snapshot_id, depth, ..
        } = ev
        {
            let snap = t.snapshots().get(*snapshot_id).expect("snapshot kept");
            let st = ReplayState::from_bytes(&snap.data).unwrap();
            assert!(st.has_depths());
            assert_eq!(st.depth, *depth);
            assert_eq!(
                as_state(&st),
                as_state(&cur.state),
                "snapshot {snapshot_id} == replayed state"
            );
            checked += 1;
        }
        cur.apply(ev)
            .unwrap_or_else(|e| panic!("replay failed at {ev:?}: {e}"));
    }
    (cur, checked)
}

fn sorted(a: &Assignment) -> Vec<(VarId, i64)> {
    let mut v: Vec<_> = a.iter().map(|(k, v)| (*k, *v)).collect();
    v.sort_by_key(|(k, _)| k.0);
    v
}

fn assigned(st: &ReplayState) -> Vec<(VarId, i64)> {
    sorted(&st.assigned)
}

#[test]
fn traced_solve_replays_from_root_and_from_snapshots() {
    let (tracer, path) = file_tracer("solve");
    let (mut solver, _q) = queens(6);
    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer))
            .with_snapshot_interval(1)
            .with_flush_every(7),
    ));
    let res = solver.solve();
    assert_eq!(res.status, SolveStatus::Sat);
    let solution = res.solution.unwrap();
    drop(solver.clear_observer()); // nothing pending: flushed at search end

    // (c) the .cptrace file is the complete, consecutive event stream, and
    // its tail is exactly the tracer's ring buffer.
    let events = read_cptrace(&path).unwrap();
    assert!(events.len() > 100, "{} events", events.len());
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.step(), i as u64, "consecutive steps");
    }
    {
        let t = tracer.lock().unwrap();
        let ring: Vec<TraceEvent> = t.buffer().events().into_iter().cloned().collect();
        assert_eq!(ring[..], events[events.len() - ring.len()..]);
        assert_eq!(t.step(), events.len() as u64);
    }
    let count = |f: &dyn Fn(&TraceEvent) -> bool| events.iter().filter(|e| f(e)).count() as u64;
    assert_eq!(
        count(&|e| matches!(
            e,
            TraceEvent::SearchPush { .. } | TraceEvent::SearchPushRemove { .. }
        )),
        res.stats.nodes - 1
    );
    assert_eq!(
        count(&|e| matches!(e, TraceEvent::SearchPop { .. })),
        res.stats.backtracks
    );
    assert_eq!(count(&|e| matches!(e, TraceEvent::SolutionFound { .. })), 1);

    // (a) replay from the root: no mismatch, every snapshot equals the
    // replayed state, and the final state is the solution.
    let (root, checked) = replay_from_root(&tracer, &events);
    assert!(checked > 10, "{checked} snapshots checked");
    assert_eq!(assigned(&root.state), sorted(&solution));

    // (b) replay from a mid-search snapshot whose subtree is later left
    // (a pop above its depth): depth-aware replay continues past it to the
    // same final state; stopping at a later snapshot gives that snapshot.
    let t = tracer.lock().unwrap();
    let snaps: Vec<(u64, u32, usize)> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            TraceEvent::SnapshotTaken {
                snapshot_id, depth, ..
            } => Some((*snapshot_id, *depth, i)),
            _ => None,
        })
        .collect();
    let (id, depth, at) = *snaps
        .iter()
        .find(|(_, d, i)| {
            *d >= 2
                && events[*i..]
                    .iter()
                    .any(|e| matches!(e, TraceEvent::SearchPop { depth, .. } if depth < d))
        })
        .expect("a snapshot whose subtree is left later");
    let end = replay_from(t.snapshots(), id).run(&events).unwrap();
    assert_eq!(as_state(&end), as_state(&root.state));
    assert_eq!(assigned(&end), sorted(&solution));
    // ... and up to a later snapshot taken outside the first one's subtree.
    let (later_id, _, later_at) = *snaps
        .iter()
        .find(|(_, _, i)| {
            *i > at
                && events[at..*i]
                    .iter()
                    .any(|e| matches!(e, TraceEvent::SearchPop { depth: d, .. } if *d < depth))
        })
        .expect("a later snapshot outside the subtree");
    let mid = replay_from(t.snapshots(), id)
        .run(&events[..later_at])
        .unwrap();
    let later = ReplayState::from_bytes(&t.snapshots().get(later_id).unwrap().data).unwrap();
    assert_eq!(as_state(&mid), as_state(&later));
    // `from_depth` can also stop replay at the snapshot's subtree.
    let sub = replay_from(t.snapshots(), id)
        .from_depth(depth)
        .run(&events)
        .unwrap();
    assert!(sub.depth >= depth);
    drop(t);
    let _ = std::fs::remove_file(path);
}

#[test]
fn traced_solve_all_and_minimize_replay_cleanly() {
    let (tracer, path) = file_tracer("all");
    let (mut solver, q) = queens(5);
    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer)).with_snapshot_interval(5),
    ));
    let res = solver.solve_all(|_| {});
    assert_eq!(res.stats.solutions_found, 10);
    let events = read_cptrace(&path).unwrap();
    let (root, checked) = replay_from_root(&tracer, &events);
    assert!(checked > 0);
    assert_eq!(root.state.depth, 0, "tree exhausted: back at the root");
    let sols = events
        .iter()
        .filter(|e| matches!(e, TraceEvent::SolutionFound { .. }))
        .count();
    assert_eq!(sols, 10);
    let _ = std::fs::remove_file(path);

    // Minimisation: objective cut failures are recorded, objective values too.
    let (tracer, path) = file_tracer("min");
    let (mut solver, _) = queens(5);
    solver.set_observer(Box::new(TraceObserver::new(Arc::clone(&tracer))));
    let res = solver.minimize(q[4]);
    assert_eq!(res.objective_value, Some(0));
    let events = read_cptrace(&path).unwrap();
    replay_from_root(&tracer, &events);
    let objs: Vec<Option<i64>> = events
        .iter()
        .filter_map(|e| match e {
            TraceEvent::SolutionFound { objective, .. } => Some(*objective),
            _ => None,
        })
        .collect();
    assert_eq!(objs.last(), Some(&Some(0)));
    assert!(events.iter().any(|e| matches!(
        e,
        TraceEvent::PropagationFinished { propagator_name, .. } if propagator_name == "objective_cut"
    )));
    let _ = std::fs::remove_file(path);
}

#[test]
fn observer_does_not_change_the_search() {
    let (mut plain, _) = queens(7);
    let a = plain.solve_all(|_| {}).stats;
    let tracer = yanju_trace::new_shared_tracer();
    for observer in [
        TraceObserver::new(Arc::clone(&tracer)).with_snapshot_interval(3),
        TraceObserver::new(Arc::clone(&tracer))
            .with_domain_events(false)
            .with_propagation_events(false),
    ] {
        let (mut traced, _) = queens(7);
        traced.set_observer(Box::new(observer));
        let b = traced.solve_all(|_| {}).stats;
        assert_eq!(
            (
                a.nodes,
                a.backtracks,
                a.solutions_found,
                a.propagation_calls
            ),
            (
                b.nodes,
                b.backtracks,
                b.solutions_found,
                b.propagation_calls
            )
        );
    }
}

#[test]
fn skeleton_trace_without_domain_events() {
    let tracer = yanju_trace::new_shared_tracer();
    tracer.lock().unwrap().disable(); // nothing recorded while disabled
    let (mut solver, _) = queens(4);
    solver.set_observer(Box::new(TraceObserver::new(Arc::clone(&tracer))));
    solver.solve();
    assert_eq!(tracer.lock().unwrap().step(), 0);
    tracer.lock().unwrap().enable();

    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer))
            .with_domain_events(false)
            .with_snapshot_interval(1),
    ));
    let res = solver.solve();
    let t = tracer.lock().unwrap();
    let evs: Vec<&TraceEvent> = t.buffer().events();
    assert!(t.snapshots().is_empty(), "snapshots need domain events");
    assert!(!evs.iter().any(|e| matches!(
        e,
        TraceEvent::VarAssigned { .. } | TraceEvent::DomainPruned { .. }
    )));
    let pushes = evs
        .iter()
        .filter(|e| {
            matches!(
                e,
                TraceEvent::SearchPush { .. } | TraceEvent::SearchPushRemove { .. }
            )
        })
        .count();
    assert_eq!(pushes as u64, res.stats.nodes - 1);
    // Failures are always recorded, with the failing propagator's name.
    assert!(evs.iter().any(|e| matches!(
        e,
        TraceEvent::PropagationFinished { propagator_name, result: yanju_trace::PropagResultTag::Failure, .. }
            if propagator_name == "NotEqOff"
    )));
}

#[test]
fn events_are_batched_and_flushed_at_solutions() {
    let tracer = yanju_trace::new_shared_tracer();
    let (mut solver, _) = queens(6);
    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer)).with_flush_every(usize::MAX),
    ));
    let mut seen_at_solution = Vec::new();
    let res = solver.solve_all(|_| seen_at_solution.push(tracer.lock().unwrap().step()));
    assert_eq!(res.stats.solutions_found, 4);
    // The user callback runs before the observer's on_solution: at the first
    // solution nothing has reached the tracer yet (one batch, no lock per
    // event); each SolutionFound then flushes.
    assert_eq!(seen_at_solution[0], 0);
    assert!(seen_at_solution.windows(2).all(|w| w[0] < w[1]));
    let t = tracer.lock().unwrap();
    assert!(t.step() > seen_at_solution[3], "flushed at search end");
}

#[test]
fn from_config_uses_snapshot_settings() {
    let tracer = yanju_trace::new_shared_tracer();
    let cfg = SolveConfig {
        trace_enabled: true,
        snapshot_interval: 2,
        snapshot_buffer_size: 3,
        ..SolveConfig::default()
    };
    let (mut solver, _) = queens(6);
    solver.set_observer(Box::new(TraceObserver::from_config(
        Arc::clone(&tracer),
        &cfg,
    )));
    solver.solve_all(|_| {});
    let t = tracer.lock().unwrap();
    assert_eq!(t.snapshots().capacity(), 3);
    assert_eq!(t.snapshots().len(), 3, "ring of the 3 most recent");
    let taken = t
        .buffer()
        .events()
        .iter()
        .filter(|e| matches!(e, TraceEvent::SnapshotTaken { .. }))
        .count();
    assert!(taken >= 3);
}

#[test]
fn multi_call_trace_replays_call_by_call_and_as_one_stream() {
    let (mut s, q) = queens(5);
    let (tracer, path) = file_tracer("multi");
    s.set_observer(Box::new(
        TraceObserver::new(tracer.clone()).with_snapshot_interval(2),
    ));
    s.solve();
    let mut n = 0;
    s.solve_all(|_| n += 1);
    assert_eq!(n, 10);
    s.minimize(q[0]);
    drop(s);
    tracer.lock().unwrap().flush().unwrap();
    let evs = read_cptrace(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let starts = evs
        .iter()
        .filter(|e| matches!(e, TraceEvent::SearchStarted { .. }))
        .count();
    let ends: Vec<_> = evs
        .iter()
        .filter_map(|e| match e {
            TraceEvent::SearchEnded { status, .. } => Some(status.clone()),
            _ => None,
        })
        .collect();
    assert_eq!((starts, ends.len()), (3, 3));
    assert!(ends.iter().all(|s| !s.is_empty()), "{ends:?}");

    // One stream: SearchStarted resets to the root state.
    let mut cur = ReplayCursor::new(ReplayState::default());
    for ev in &evs {
        cur.apply(ev)
            .unwrap_or_else(|e| panic!("stream replay failed at {ev:?}: {e}"));
    }

    // Call by call, each from a fresh cursor.
    let mut calls: Vec<&[TraceEvent]> = Vec::new();
    let mut from = 0;
    for (i, ev) in evs.iter().enumerate() {
        if matches!(ev, TraceEvent::SearchEnded { .. }) {
            calls.push(&evs[from..=i]);
            from = i + 1;
        }
    }
    assert_eq!(calls.len(), 3);
    for call in calls {
        let mut cur = ReplayCursor::new(ReplayState::default());
        for ev in call {
            cur.apply(ev).unwrap();
        }
    }

    // A snapshot replay stops at the end of its own call.
    let t = tracer.lock().unwrap();
    let mut checked = 0;
    for snap in t.snapshots().iter() {
        let end = replay_from(t.snapshots(), snap.id).run(&evs).unwrap();
        assert!(end.step >= snap.step);
        let next_boundary = evs
            .iter()
            .find(|e| {
                e.step() > snap.step
                    && matches!(
                        e,
                        TraceEvent::SearchEnded { .. } | TraceEvent::SearchStarted { .. }
                    )
            })
            .map(|e| e.step())
            .unwrap();
        assert!(end.step < next_boundary, "replay crossed a call boundary");
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn search_started_resets_cursor_to_start_state() {
    let ev = |e: TraceEvent, step| {
        let mut e = e;
        e.set_step(step);
        e
    };
    let mut cur = ReplayCursor::new(ReplayState::default());
    for (i, e) in [
        TraceEvent::SearchStarted { step: 0 },
        TraceEvent::VarAssigned {
            var: VarId(0),
            value: 1,
            step: 0,
        },
        TraceEvent::SearchPush {
            depth: 1,
            decision_var: VarId(1),
            decision_value: 2,
            step: 0,
        },
        TraceEvent::SearchEnded {
            step: 0,
            status: "Sat".into(),
        },
    ]
    .into_iter()
    .enumerate()
    {
        cur.apply(&ev(e, i as u64)).unwrap();
    }
    assert_eq!(cur.state.depth, 1);
    cur.apply(&ev(TraceEvent::SearchStarted { step: 0 }, 4))
        .unwrap();
    assert_eq!(cur.state.depth, 0);
    assert!(cur.state.assigned.is_empty());
    // A push from the root is legal again.
    cur.apply(&ev(
        TraceEvent::SearchPush {
            depth: 1,
            decision_var: VarId(0),
            decision_value: 5,
            step: 0,
        },
        5,
    ))
    .unwrap();
}

#[test]
fn snapshots_over_the_memory_budget_spill_to_disk_and_still_replay() {
    let dir = tmp("spill-dir");
    std::fs::create_dir_all(&dir).unwrap();
    let (tracer, path) = file_tracer("spill");
    {
        let mut t = tracer.lock().unwrap();
        // A few snapshots' worth of memory: most of them must spill.
        t.set_snapshot_memory_budget(128);
        t.set_snapshot_spill(Some(yanju_trace::SpillConfig {
            dir: dir.clone(),
            max_disk_bytes: u64::MAX,
        }));
    }
    let (mut solver, _q) = queens(6);
    solver.set_observer(Box::new(
        TraceObserver::new(Arc::clone(&tracer)).with_snapshot_interval(1),
    ));
    let res = solver.solve();
    assert_eq!(res.status, SolveStatus::Sat);
    drop(solver.clear_observer());
    let events = read_cptrace(&path).unwrap();

    let spill_path = {
        let t = tracer.lock().unwrap();
        let st = t.snapshot_spill_status().clone();
        assert!(st.spilled > 5, "{st:?}");
        assert!(!st.exhausted && st.error.is_none(), "{st:?}");
        assert!(t.snapshots().total_bytes() <= 128);
        assert!(t.snapshots().iter().any(|s| s.on_disk));
        assert!(t.snapshots().iter().any(|s| !s.on_disk));
        let skipped = events
            .iter()
            .filter(|e| matches!(e, TraceEvent::SnapshotSkipped { .. }))
            .count();
        assert_eq!(skipped, 0, "nothing is lost while the disk has room");
        // A spilled snapshot replays like an in-memory one.
        let disk_id = t.snapshots().iter().find(|s| s.on_disk).unwrap().id;
        replay_from(t.snapshots(), disk_id).run(&events).unwrap();
        st.path.unwrap()
    };
    assert!(spill_path.starts_with(&dir));
    #[cfg(not(unix))]
    assert!(spill_path.exists());
    #[cfg(unix)]
    assert!(
        !spill_path.exists(),
        "unlinked on Unix right after creation"
    );
    // Every snapshot (memory or disk) equals the state replayed from the root.
    let (_, checked) = replay_from_root(&tracer, &events);
    assert!(checked > 10, "{checked}");

    drop(tracer); // the spill file goes with the tracer
    assert!(!spill_path.exists());
    std::fs::remove_dir(&dir).unwrap();
    let _ = std::fs::remove_file(path);
}

/// [`queens`] with every value and offset multiplied by `scale`: for a huge
/// scale the domains are Discrete (`Domain::from_values` picks it).
fn scaled_queens(n: usize, scale: i64) -> (Solver<TrailingStateManager>, Vec<VarId>) {
    let mut s = Solver::<TrailingStateManager>::new();
    let vals: Vec<i64> = (0..n as i64).map(|k| k * scale).collect();
    let q: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_values(&vals)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            let d = (j - i) as i64 * scale;
            for c in [0, d, -d] {
                s.add_constraint(NotEqOff {
                    id: PropId(id),
                    vars: [q[i], q[j]],
                    c,
                });
                id += 1;
            }
        }
    }
    (s, q)
}

/// Divide every value carried by `e` by `k` (so the streams of isomorphic
/// models can be compared; steps are equal when the streams are).
fn unscale(e: &TraceEvent, k: i64) -> TraceEvent {
    let mut e = e.clone();
    match &mut e {
        TraceEvent::DomainPruned { value, .. } | TraceEvent::VarAssigned { value, .. } => {
            *value /= k
        }
        TraceEvent::SearchPush { decision_value, .. }
        | TraceEvent::SearchPushRemove { decision_value, .. } => *decision_value /= k,
        TraceEvent::SolutionFound {
            objective: Some(o), ..
        } => *o /= k,
        _ => {}
    }
    e
}

/// Discrete domains: domain events carry real values (never ranks), the
/// trace replays to the solution from the root and from snapshots, and it is
/// event-for-event the trace of the dense model with values scaled.
#[test]
fn traced_solve_on_discrete_domains_replays_and_matches_dense() {
    const K: i64 = 1_000_000_000_000;
    let run = |scale: i64, name: &str| {
        let (tracer, path) = file_tracer(name);
        let (mut solver, q) = scaled_queens(6, scale);
        let want = if scale == 1 {
            yanju_core::DomainStorage::Bitset
        } else {
            yanju_core::DomainStorage::Discrete
        };
        assert_eq!(solver.store().get_int_var(q[0]).domain().storage(), want);
        solver.set_observer(Box::new(
            TraceObserver::new(Arc::clone(&tracer)).with_snapshot_interval(1),
        ));
        let res = solver.solve();
        assert_eq!(res.status, SolveStatus::Sat);
        drop(solver.clear_observer());
        let events = read_cptrace(&path).unwrap();
        let (root, checked) = replay_from_root(&tracer, &events);
        assert!(checked > 5, "{checked} snapshots checked");
        assert_eq!(assigned(&root.state), sorted(&res.solution.unwrap()));
        let _ = std::fs::remove_file(path);
        events
    };
    let dense = run(1, "dense");
    let sparse = run(K, "discrete");
    for e in &sparse {
        if let TraceEvent::DomainPruned { value, .. } | TraceEvent::VarAssigned { value, .. } = e {
            assert!(value % K == 0 && (0..6 * K).contains(value), "{e:?}");
        }
    }
    let a: Vec<TraceEvent> = dense.iter().map(|e| unscale(e, 1)).collect();
    let b: Vec<TraceEvent> = sparse.iter().map(|e| unscale(e, K)).collect();
    assert_eq!(a, b);
}

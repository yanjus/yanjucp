// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Distance` and `TransitionTimes` over `SeqVar` against brute force on
//! random small instances (Manhattan distances on a grid, so the triangle
//! inequality holds with any non-negative service times): every solution
//! (sequence and integer values) is found exactly once, and the solution
//! count equals the brute-force count.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::seqvar::{SeqStatus::*, SeqVar};
use yanju_core::variables::VarId;
use yanju_core::{
    CopyingStateManager, Domain, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager,
};
use yanju_propagators::seqvar::{
    add_seq_var, triangle_violation, Distance, Duration, TransitionTimes,
};
use yanju_search::SeqFirstFail;

#[derive(Clone, Debug)]
struct Inst {
    n: usize,
    dist: Vec<Vec<i64>>,
    service: Vec<i64>,
    /// Time window `[lo, hi]` per node.
    tw: Vec<(i64, i64)>,
    required: Vec<u32>,
    /// Inserted at the root, in this order, before `required` is applied.
    inserted: Vec<u32>,
    excluded: Vec<u32>,
    /// Maximum total distance.
    max_total: i64,
    /// Time constraint: `TransitionTimes`, `Duration` (with `service` as
    /// durations; meant for zero distances) or both.
    time_cons: TimeCons,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum TimeCons {
    #[default]
    Transition,
    Duration,
    Both,
}

impl Inst {
    fn start(&self) -> u32 {
        self.n as u32 - 2
    }
    fn end(&self) -> u32 {
        self.n as u32 - 1
    }
}

/// Windows from `(offset, width)` draws: start early, end late, the inner
/// nodes spread over `0..20` with widths up to 5.
fn windows(n: usize, draws: &[(i64, i64)]) -> Vec<(i64, i64)> {
    (0..n)
        .map(|i| {
            let (a, w) = draws[i];
            if i == n - 2 {
                (0, w % 3)
            } else if i == n - 1 {
                (14 + a % 8, 20 + a % 8 + w % 4)
            } else {
                (a, a + w)
            }
        })
        .collect()
}

fn arb_inst() -> impl Strategy<Value = Inst> {
    (3usize..=6).prop_flat_map(|n| {
        (
            prop::collection::vec((0i64..5, 0i64..5), n),
            prop::collection::vec(0i64..3, n),
            prop::collection::vec((0i64..20, 0i64..6), n),
            prop::collection::vec(0u8..6, n),
            0i64..30,
        )
            .prop_map(move |(pts, service, tw, status, max_total)| {
                let dist = pts
                    .iter()
                    .map(|a| {
                        pts.iter()
                            .map(|b| (a.0 - b.0).abs() + (a.1 - b.1).abs())
                            .collect()
                    })
                    .collect();
                let inner = n as u32 - 2;
                Inst {
                    n,
                    dist,
                    service,
                    tw: windows(n, &tw),
                    required: (0..inner).filter(|&i| status[i as usize] == 0).collect(),
                    inserted: (0..inner).filter(|&i| status[i as usize] == 2).collect(),
                    excluded: (0..inner).filter(|&i| status[i as usize] == 1).collect(),
                    max_total,
                    time_cons: TimeCons::Transition,
                }
            })
    })
}

/// Every sequence `start, .., end` over the inner nodes allowed by the
/// root statuses.
fn sequences(inst: &Inst) -> Vec<Vec<u32>> {
    fn rec(inst: &Inst, cur: &mut Vec<u32>, used: &mut Vec<bool>, out: &mut Vec<Vec<u32>>) {
        if inst.required.iter().all(|&r| used[r as usize]) {
            let mut s = cur.clone();
            s.push(inst.end());
            out.push(s);
        }
        for x in 0..inst.n as u32 - 2 {
            if !used[x as usize] && !inst.excluded.contains(&x) {
                used[x as usize] = true;
                cur.push(x);
                rec(inst, cur, used, out);
                cur.pop();
                used[x as usize] = false;
            }
        }
    }
    let mut out = Vec::new();
    let keep = |s: &Vec<u32>| {
        let pos: Vec<Option<usize>> = inst
            .inserted
            .iter()
            .map(|i| s.iter().position(|x| x == i))
            .collect();
        pos.iter().all(Option::is_some) && pos.windows(2).all(|w| w[0] < w[1])
    };
    rec(
        inst,
        &mut vec![inst.start()],
        &mut vec![false; inst.n],
        &mut out,
    );
    out.retain(keep);
    out
}

fn length(inst: &Inst, s: &[u32]) -> i64 {
    s.windows(2)
        .map(|w| inst.dist[w[0] as usize][w[1] as usize])
        .sum()
}

/// Number of time assignments (all nodes) consistent with sequence `s`.
fn count_times(inst: &Inst, s: &[u32]) -> u64 {
    let width = |i: usize| (inst.tw[i].1 - inst.tw[i].0 + 1) as u64;
    let mut free: u64 = 1;
    for i in 0..inst.n {
        if !s.contains(&(i as u32)) {
            free *= width(i);
        }
    }
    // DP over the chain: ways[t] for the current node's time t.
    let first = s[0] as usize;
    let mut ways: Vec<(i64, u64)> = (inst.tw[first].0..=inst.tw[first].1)
        .map(|t| (t, 1))
        .collect();
    for w in s.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        let gap = inst.service[a] + inst.dist[a][b];
        ways = (inst.tw[b].0..=inst.tw[b].1)
            .map(|t| {
                (
                    t,
                    ways.iter()
                        .filter(|&&(u, _)| u + gap <= t)
                        .map(|&(_, c)| c)
                        .sum(),
                )
            })
            .collect();
    }
    free * ways.iter().map(|&(_, c)| c).sum::<u64>()
}

fn post<S: StateManager>(
    s: &mut Solver<S>,
    inst: &Inst,
    with_time: bool,
    with_dist: bool,
) -> Option<(VarId, Vec<VarId>, Option<VarId>)> {
    let x = add_seq_var(s, inst.n, inst.start(), inst.end());
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<S>>(x).unwrap();
        for &i in &inst.inserted {
            let p = v.member_before(inst.end());
            if v.insert(p, i, sm) == PropagResult::Failure {
                return None;
            }
        }
        for &r in &inst.required {
            if v.require(r, sm) == PropagResult::Failure {
                return None;
            }
        }
        for &e in &inst.excluded {
            if v.exclude(e, sm) == PropagResult::Failure {
                return None;
            }
        }
    }
    let time: Vec<VarId> = if with_time {
        inst.tw
            .iter()
            .map(|&(a, b)| s.add_int_var(Domain::from_range(a, b)))
            .collect()
    } else {
        vec![]
    };
    let id = |s: &Solver<S>| yanju_core::variables::PropId(s.constraint_scopes().count() as u32);
    if with_time && inst.time_cons != TimeCons::Transition {
        let p = Duration::new(id(s), x, time.clone(), inst.service.clone());
        s.add_constraint(p);
    }
    if with_time && inst.time_cons != TimeCons::Duration {
        let p = TransitionTimes::new(
            id(s),
            x,
            time.clone(),
            inst.dist.clone(),
            Some(inst.service.clone()),
        );
        s.add_constraint(p);
    }
    let total = with_dist.then(|| {
        let t = s.add_int_var(Domain::from_range(0, inst.max_total));
        let p = Distance::new(id(s), x, inst.dist.clone(), t);
        s.add_constraint(p);
        t
    });
    Some((x, time, total))
}

/// A solution: sequence, times, total distance.
type Sol = (Vec<u32>, Vec<i64>, i64);

/// Solutions and node count.
fn solve<S: StateManager + Default>(
    inst: &Inst,
    with_time: bool,
    with_dist: bool,
) -> Option<(Vec<Sol>, u64)> {
    let mut s = Solver::<S>::new();
    let (x, time, total) = post(&mut s, inst, with_time, with_dist)?;
    s.set_branching(SeqFirstFail::new(vec![x]));
    let mut sols = Vec::new();
    let r = s.solve_all_with(|st| {
        let v = st.struct_var::<SeqVar<S>>(x).unwrap();
        assert!(StructVar::is_fixed(v));
        let times: Vec<i64> = if with_time {
            time.iter().map(|&t| st.get_int_var(t).min()).collect()
        } else {
            vec![]
        };
        let tot = total.map_or(0, |t| st.get_int_var(t).min());
        sols.push((v.members_ordered(), times, tot));
        SearchControl::Continue
    });
    Some((sols, r.stats.nodes))
}

/// After the root fix-point, no filtering rule of the two constraints can
/// fire any more (checked from its definition, independently of the code).
fn check_fixpoint(inst: &Inst, with_time: bool, with_dist: bool) {
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let Some((x, time, total)) = post(&mut s, inst, with_time, with_dist) else {
        return;
    };
    s.push_node();
    if s.propagate() == PropagResult::Failure {
        return;
    }
    let st = s.store();
    let v = st.struct_var::<SeqVar<T>>(x).unwrap();
    let d = |a: u32, b: u32| inst.dist[a as usize][b as usize];
    let svc = |a: u32| inst.service[a as usize];
    let members = v.members_ordered();
    let mut pts = vec![0; inst.n];
    if with_time {
        let lo = |a: u32| st.get_int_var(time[a as usize]).min();
        let hi = |a: u32| st.get_int_var(time[a as usize]).max();
        for w in members.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert!(lo(b) >= lo(a) + svc(a) + d(a, b), "forward bound {a}->{b}");
            assert!(hi(a) <= hi(b) - svc(a) - d(a, b), "backward bound {a}->{b}");
        }
        for node in v.nodes(Insertable) {
            let k = v.fill_insert(node, &mut pts);
            let (mut e, mut l) = (i64::MAX, i64::MIN);
            for &p in &pts[..k] {
                let q = v.member_after(p);
                let reach = lo(p) + svc(p) + d(p, node);
                assert!(reach <= hi(node), "unreachable insertion {p}->{node}");
                let dep = reach.max(lo(node)) + svc(node);
                assert!(dep + d(node, q) <= hi(q), "late insertion {p}->{node}->{q}");
                e = e.min(reach);
                l = l.max(hi(q) - svc(node) - d(node, q));
            }
            if v.is_node(node, Required) && k > 0 {
                assert!(lo(node) >= e && hi(node) <= l, "window of required {node}");
            }
        }
    }
    if with_time && inst.time_cons != TimeCons::Transition {
        check_duration_fixpoint(inst, v, &|a| st.get_int_var(time[a as usize]).min(), &|a| {
            st.get_int_var(time[a as usize]).max()
        });
    }
    if let Some(t) = total {
        let len: i64 = members.windows(2).map(|w| d(w[0], w[1])).sum();
        let (tmin, tmax) = (st.get_int_var(t).min(), st.get_int_var(t).max());
        assert!(tmin >= len);
        for node in v.nodes(Insertable) {
            let k = v.fill_insert(node, &mut pts);
            for &p in &pts[..k] {
                let q = v.member_after(p);
                assert!(
                    d(p, node) + d(node, q) - d(p, q) <= tmax - len,
                    "long detour"
                );
            }
        }
    }
}

fn check(inst: &Inst, with_time: bool, with_dist: bool) {
    check_fixpoint(inst, with_time, with_dist);
    assert!(triangle_violation(&inst.dist, Some(&inst.service)).is_none());
    let seqs: Vec<Vec<u32>> = sequences(inst)
        .into_iter()
        .filter(|s| !with_dist || length(inst, s) <= inst.max_total)
        .collect();
    let want_count: u64 = seqs
        .iter()
        .map(|s| if with_time { count_times(inst, s) } else { 1 })
        .sum();
    let want_seqs: BTreeSet<Vec<u32>> = seqs
        .iter()
        .filter(|s| !with_time || count_times(inst, s) > 0)
        .cloned()
        .collect();
    let t = solve::<TrailingStateManager>(inst, with_time, with_dist);
    let c = solve::<CopyingStateManager>(inst, with_time, with_dist);
    assert_eq!(t, c, "same search on both managers");
    let Some((sols, _)) = t else {
        assert_eq!(want_count, 0, "root failure with solutions");
        return;
    };
    let mut seen = BTreeSet::new();
    for (seq, times, tot) in &sols {
        assert!(
            seen.insert((seq.clone(), times.clone())),
            "duplicate solution"
        );
        if with_dist {
            assert_eq!(*tot, length(inst, seq));
        }
        if with_time {
            for w in seq.windows(2) {
                let (a, b) = (w[0] as usize, w[1] as usize);
                assert!(
                    times[a] + inst.service[a] + inst.dist[a][b] <= times[b],
                    "{seq:?} {times:?}"
                );
            }
        }
    }
    assert_eq!(sols.len() as u64, want_count, "solution count");
    let got_seqs: BTreeSet<Vec<u32>> = sols.iter().map(|s| s.0.clone()).collect();
    assert_eq!(got_seqs, want_seqs);
}

#[test]
fn tsptw_fixture() {
    // 4 customers on a line, tight windows: only 0 1 2 3 in order works.
    let pts = [1i64, 2, 3, 4, 0, 0];
    let dist = pts
        .iter()
        .map(|a| pts.iter().map(|b| (a - b).abs()).collect())
        .collect();
    let inst = Inst {
        n: 6,
        dist,
        service: vec![0; 6],
        tw: vec![(1, 1), (2, 2), (3, 3), (4, 4), (0, 0), (0, 20)],
        required: vec![0, 1, 2, 3],
        inserted: vec![],
        excluded: vec![],
        max_total: 8,
        time_cons: TimeCons::Transition,
    };
    let (sols, _) = solve::<TrailingStateManager>(&inst, true, true).unwrap();
    let seqs: BTreeSet<_> = sols.iter().map(|s| s.0.clone()).collect();
    assert_eq!(seqs, BTreeSet::from([vec![4, 0, 1, 2, 3, 5]]));
    check(&inst, true, true);
}

#[test]
fn propagation_at_the_root() {
    // Node 0 is unreachable before its deadline: excluded at the root;
    // node 1 is required and gets its window from its only insertion.
    let dist = vec![
        vec![0, 5, 10, 5],
        vec![5, 0, 5, 3],
        vec![10, 5, 0, 5],
        vec![5, 3, 5, 0],
    ];
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_seq_var(&mut s, 4, 2, 3);
    let time: Vec<VarId> = [(0, 3), (0, 100), (0, 0), (0, 100)]
        .iter()
        .map(|&(a, b)| s.add_int_var(Domain::from_range(a, b)))
        .collect();
    {
        let (sm, store) = s.parts_mut();
        let v = store
            .struct_var_mut::<SeqVar<TrailingStateManager>>(x)
            .unwrap();
        assert_eq!(v.require(1, sm), PropagResult::Changed);
    }
    s.add_constraint(TransitionTimes::new(
        yanju_core::variables::PropId(0),
        x,
        time.clone(),
        dist,
        None,
    ));
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s
        .store()
        .struct_var::<SeqVar<TrailingStateManager>>(x)
        .unwrap();
    assert!(v.is_node(0, Excluded), "{v:?}");
    assert_eq!(v.members_ordered(), vec![2, 1, 3]);
    assert_eq!(s.store().get_int_var(time[1]).min(), 5);
    assert_eq!(s.store().get_int_var(time[3]).min(), 8);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn random_transition_times(inst in arb_inst()) {
        check(&inst, true, false);
    }

    #[test]
    fn random_distance(inst in arb_inst()) {
        check(&inst, false, true);
    }

    #[test]
    fn random_duration(inst in arb_inst()) {
        let n = inst.n;
        let inst = Inst { dist: vec![vec![0; n]; n], time_cons: TimeCons::Duration, ..inst };
        check(&inst, true, false);
    }

    #[test]
    fn random_duration_with_transitions(inst in arb_inst()) {
        let inst = Inst { time_cons: TimeCons::Both, ..inst };
        check(&inst, true, true);
    }

    #[test]
    fn random_both(inst in arb_inst()) {
        check(&inst, true, true);
    }
}

/// Deterministic sweep that also checks the random instances are not
/// trivial (many have solutions, some with many time assignments).
#[test]
fn sweep_is_not_trivial() {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move |m: i64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as i64
    };
    let (mut with_sols, mut total) = (0, 0u64);
    for _ in 0..150 {
        let n = 3 + rnd(4) as usize;
        let pts: Vec<(i64, i64)> = (0..n).map(|_| (rnd(5), rnd(5))).collect();
        let dist = pts
            .iter()
            .map(|a| {
                pts.iter()
                    .map(|b| (a.0 - b.0).abs() + (a.1 - b.1).abs())
                    .collect()
            })
            .collect();
        let draws: Vec<(i64, i64)> = (0..n).map(|_| (rnd(20), rnd(6))).collect();
        let tw = windows(n, &draws);
        let inner = n as u32 - 2;
        let st: Vec<i64> = (0..inner).map(|_| rnd(6)).collect();
        let inst = Inst {
            n,
            dist,
            service: (0..n).map(|_| rnd(3)).collect(),
            tw,
            required: (0..inner).filter(|&i| st[i as usize] == 0).collect(),
            inserted: (0..inner).filter(|&i| st[i as usize] == 2).collect(),
            excluded: (0..inner).filter(|&i| st[i as usize] == 1).collect(),
            max_total: rnd(30),
            time_cons: TimeCons::Transition,
        };
        check(&inst, true, true);
        let c: u64 = sequences(&inst)
            .iter()
            .filter(|s| length(&inst, s) <= inst.max_total)
            .map(|s| count_times(&inst, s))
            .sum();
        with_sols += usize::from(c > 0);
        total += c;
    }
    eprintln!("instances with solutions: {with_sols}/150, solutions: {total}");
    assert!(with_sols >= 100, "{with_sols}");
    assert!(total >= 50_000, "{total}");
}

#[test]
fn required_node_with_two_insertions() {
    // start 3 -> 0 -> end 4 at the root; node 1 then required, insertable
    // after start or after 0; its earliest arrival (1, after start) lies
    // inside its window, so solutions visit it exactly at time 1.
    let pts = [5i64, 1, 3, 0, 0];
    let dist = pts
        .iter()
        .map(|a| pts.iter().map(|b| (a - b).abs()).collect())
        .collect();
    let inst = Inst {
        n: 5,
        dist,
        service: vec![0; 5],
        tw: vec![(10, 12), (0, 30), (0, 2), (0, 0), (10, 16)],
        required: vec![1],
        inserted: vec![0],
        excluded: vec![],
        max_total: 40,
        time_cons: TimeCons::Transition,
    };
    check(&inst, true, false);
    check(&inst, true, true);
    // Both insertions stay valid at the root: the window shrinks to the
    // earliest arrival / latest departure over them.
    let mut s = Solver::<TrailingStateManager>::new();
    let (x, time, _) = post(&mut s, &inst, true, false).unwrap();
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s
        .store()
        .struct_var::<SeqVar<TrailingStateManager>>(x)
        .unwrap();
    assert!(v.is_node(1, Insertable) && v.n_insert(1) == 2, "{v:?}");
    let t1 = s.store().get_int_var(time[1]);
    assert_eq!((t1.min(), t1.max()), (1, 15));
    let (sols, _) = solve::<TrailingStateManager>(&inst, true, false).unwrap();
    assert!(sols.iter().any(|(s, t, _)| s[1] == 1 && t[1] == 1));
}

/// Earliest completion of the tasks `(est, dur)`: max over tasks `t` of
/// `est(t) + ` the durations of the tasks starting no earlier.
fn ect(tasks: &[(i64, i64)]) -> i64 {
    tasks
        .iter()
        .map(|&(e, _)| e + tasks.iter().filter(|t| t.0 >= e).map(|t| t.1).sum::<i64>())
        .max()
        .unwrap_or(i64::MIN)
}

/// `Duration` edge finding at the fix-point, recomputed from its
/// definition: a member (a required insertable node) starts no earlier than
/// the completion of the members before it and the required nodes that
/// must be inserted before it; a node that is not required and cannot meet
/// that bound would have been excluded. Mirrored for the latest ends.
fn check_duration_fixpoint<S: StateManager>(
    inst: &Inst,
    v: &SeqVar<S>,
    lo: &dyn Fn(u32) -> i64,
    hi: &dyn Fn(u32) -> i64,
) {
    let dur = |a: u32| inst.service[a as usize];
    let members = v.members_ordered();
    let m = members.len();
    let mut pts = vec![0; inst.n];
    // Insertion positions (earliest pred, latest pred + 1), forward.
    let mut range = vec![(usize::MAX, 0); inst.n];
    for x in v.nodes(Insertable) {
        let k = v.fill_insert(x, &mut pts);
        for &p in &pts[..k] {
            let i = members.iter().position(|&y| y == p).unwrap();
            range[x as usize].0 = range[x as usize].0.min(i);
            range[x as usize].1 = range[x as usize].1.max(i + 1);
        }
    }
    let required = v.nodes(InsertableRequired);
    for backward in [false, true] {
        // Position in the scan order, and the tasks in mirrored time.
        let ord: Vec<u32> = if backward {
            members.iter().rev().copied().collect()
        } else {
            members.clone()
        };
        // Earliest pred position, latest pred position + 1, in scan order.
        let span = |x: u32| {
            let (e, l) = range[x as usize];
            if backward {
                (m - 1 - l, m - 1 - e)
            } else {
                (e, l)
            }
        };
        let task = |x: u32| {
            if backward {
                (-(hi(x) + dur(x)), dur(x))
            } else {
                (lo(x), dur(x))
            }
        };
        // The members before `pos` and the required nodes inserted before
        // the member at `lmax` at the latest.
        let before = |pos: usize, lmax: usize, skip: u32| -> Vec<(i64, i64)> {
            let mut t: Vec<(i64, i64)> = ord[..pos].iter().map(|&y| task(y)).collect();
            t.extend(
                required
                    .iter()
                    .filter(|&&y| y != skip && span(y).1 <= lmax)
                    .map(|&y| task(y)),
            );
            t
        };
        for (pos, &x) in ord.iter().enumerate().skip(1) {
            let b = ect(&before(pos, pos, x));
            assert!(
                task(x).0 >= b,
                "member {x} (backward {backward}): {} < {b}",
                task(x).0
            );
        }
        for x in v.nodes(Insertable) {
            if range[x as usize].0 == usize::MAX {
                continue;
            }
            let e = span(x).0;
            let b = ect(&before(e + 1, e, x));
            if v.is_node(x, Required) {
                assert!(task(x).0 >= b, "required {x} (backward {backward})");
            } else {
                let max = if backward { -(lo(x) + dur(x)) } else { hi(x) };
                assert!(
                    b <= max,
                    "possible {x} (backward {backward}) should be excluded"
                );
            }
        }
    }
}

#[test]
fn edge_finding_bounds_the_end() {
    // Members start 4 -> 0 -> end 5; 1 and 2 are required and can go after
    // the start or after 0, so both are before the end: the end starts
    // after 0 + 3 + 3 + 3 (start, 0, 1, 2), more than the chain bound.
    let n = 6;
    let inst = Inst {
        n,
        dist: vec![vec![0; n]; n],
        service: vec![3, 3, 3, 0, 0, 0],
        tw: vec![(0, 12), (0, 12), (0, 12), (0, 12), (0, 0), (0, 12)],
        required: vec![1, 2],
        inserted: vec![0],
        excluded: vec![3],
        max_total: 0,
        time_cons: TimeCons::Duration,
    };
    check(&inst, true, false);
    let mut s = Solver::<TrailingStateManager>::new();
    let (x, time, _) = post(&mut s, &inst, true, false).unwrap();
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s
        .store()
        .struct_var::<SeqVar<TrailingStateManager>>(x)
        .unwrap();
    assert_eq!((v.n_insert(1), v.n_insert(2)), (2, 2), "{v:?}");
    assert_eq!(s.store().get_int_var(time[5]).min(), 9);
}

#[test]
fn edge_finding_bounds_the_start() {
    // As above, mirrored: the start (duration 3) must end before 0, 1 and
    // 2 (3 each) are all done by the end's latest start 12, so it starts at
    // 0; the chain bound alone only gives 6.
    let n = 6;
    let inst = Inst {
        n,
        dist: vec![vec![0; n]; n],
        service: vec![3, 3, 3, 0, 3, 0],
        tw: vec![(0, 12), (0, 12), (0, 12), (0, 12), (0, 12), (0, 12)],
        required: vec![1, 2],
        inserted: vec![0],
        excluded: vec![3],
        max_total: 0,
        time_cons: TimeCons::Duration,
    };
    check(&inst, true, false);
    let mut s = Solver::<TrailingStateManager>::new();
    let (x, time, _) = post(&mut s, &inst, true, false).unwrap();
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s
        .store()
        .struct_var::<SeqVar<TrailingStateManager>>(x)
        .unwrap();
    assert_eq!((v.n_insert(1), v.n_insert(2)), (2, 2), "{v:?}");
    assert_eq!(s.store().get_int_var(time[4]).max(), 0);
}

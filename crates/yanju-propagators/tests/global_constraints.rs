// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Brute-force checks of `Regular`, `BinPacking` and `Unary` on random
//! small instances, some with a variable repeated in the scope:
//! * root propagation: every solution survives, failure only without one,
//!   a second call changes nothing; `Regular` is domain consistent;
//!   `BinPacking` keeps each load within its required and possible sizes;
//!   `Unary` prunes at least as much as a `Cumulative` of capacity 1;
//! * full search: the solutions are exactly the brute-force ones, on both
//!   state managers.

mod common;

use common::{doms_of, store_of, Rng};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::Solver,
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, VariableStore},
    Propagator,
};
use yanju_propagators::{Automaton, BinPacking, Cumulative, Regular, Unary};

#[derive(Clone, Debug)]
enum Kind {
    Regular(Vec<usize>, Automaton),
    BinPacking(Vec<usize>, Vec<i64>, Vec<usize>),
    Unary(Vec<usize>, Vec<i64>),
}

const KINDS: usize = 3;

fn holds(k: &Kind, a: &[i64]) -> bool {
    match k {
        Kind::Regular(xs, au) => au.accepts(&xs.iter().map(|&i| a[i]).collect::<Vec<_>>()),
        Kind::BinPacking(items, sizes, loads) => {
            let m = loads.len() as i64;
            if sizes.iter().any(|&s| s < 0) || items.iter().any(|&i| !(0..m).contains(&a[i])) {
                return false;
            }
            loads.iter().enumerate().all(|(b, &l)| {
                let sum: i64 = items
                    .iter()
                    .zip(sizes)
                    .filter(|(&i, _)| a[i] == b as i64)
                    .map(|(_, &s)| s)
                    .sum();
                a[l] == sum
            })
        }
        Kind::Unary(starts, durs) => {
            if durs.iter().any(|&d| d < 0) {
                return false;
            }
            let n = starts.len();
            (0..n).all(|i| {
                (i + 1..n).all(|j| {
                    durs[i] == 0
                        || durs[j] == 0
                        || a[starts[i]] + durs[i] <= a[starts[j]]
                        || a[starts[j]] + durs[j] <= a[starts[i]]
                })
            })
        }
    }
}

fn scope(k: &Kind) -> Vec<usize> {
    match k {
        Kind::Regular(xs, _) => xs.clone(),
        Kind::BinPacking(items, _, loads) => items.iter().chain(loads).copied().collect(),
        Kind::Unary(starts, _) => starts.clone(),
    }
}

fn make<S: StateManager>(k: &Kind, ids: &[VarId]) -> Box<dyn Propagator<S>> {
    let vs = |is: &[usize]| is.iter().map(|i| ids[*i]).collect::<Vec<_>>();
    let id = PropId(0);
    match k {
        Kind::Regular(xs, au) => Box::new(Regular::new(id, vs(xs), au)),
        Kind::BinPacking(items, sizes, loads) => {
            Box::new(BinPacking::new(id, vs(items), sizes.clone(), vs(loads)))
        }
        Kind::Unary(starts, durs) => Box::new(Unary::new(id, vs(starts), durs.clone())),
    }
}

fn random(r: &mut Rng, t: usize) -> (Vec<Vec<i64>>, Kind) {
    match t {
        0 => {
            let q = 1 + r.below(4);
            let mut transitions = Vec::new();
            for f in 0..q {
                for v in 0..3 {
                    for _ in 0..r.below(3) {
                        transitions.push((f, v, r.below(q)));
                    }
                }
            }
            let accepting = (0..q).filter(|_| r.chance(40)).collect();
            let au = Automaton {
                n_states: q,
                initial: r.below(q),
                accepting,
                transitions,
            };
            let n = r.below(5);
            let nv = n.max(1);
            let d = (0..nv).map(|_| r.dom(-1, 2, 60)).collect();
            (d, Kind::Regular(r.vars(nv, n), au))
        }
        1 => {
            let (ni, m) = (1 + r.below(3), 1 + r.below(3));
            let sizes: Vec<i64> = (0..ni)
                .map(|_| if r.chance(3) { -1 } else { r.range(0, 3) })
                .collect();
            let mut d: Vec<Vec<i64>> = (0..ni).map(|_| r.dom(-1, m as i64, 65)).collect();
            d.extend((0..m).map(|_| r.dom(0, 6, 45)));
            let v = r.vars(ni + m, ni + m);
            // Mostly keep items and loads apart.
            let (items, loads) = if r.chance(85) {
                ((0..ni).collect(), (ni..ni + m).collect())
            } else {
                (v[..ni].to_vec(), v[ni..].to_vec())
            };
            (d, Kind::BinPacking(items, sizes, loads))
        }
        _ => {
            let n = 1 + r.below(4);
            let durs: Vec<i64> = (0..n)
                .map(|_| match r.below(50) {
                    0 => -1,
                    1..=5 => 0,
                    _ => r.range(1, 3),
                })
                .collect();
            // A tight horizon, and mostly interval domains, so that the
            // bounds reasoning has something to do.
            let horizon = durs.iter().map(|&d| d.max(0)).sum::<i64>() + r.range(0, 3);
            let d = (0..n)
                .map(|i| {
                    let last = (horizon - durs[i].max(0)).max(0);
                    if r.chance(70) {
                        let lo = r.range(0, last.min(2));
                        let hi = r.range(lo, last);
                        (lo..=hi).collect()
                    } else {
                        r.dom(0, last, 60)
                    }
                })
                .collect();
            let starts = if r.chance(20) {
                r.vars(n, n)
            } else {
                (0..n).collect()
            };
            (d, Kind::Unary(starts, durs))
        }
    }
}

fn solutions(doms: &[Vec<i64>], k: &Kind) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut cur = vec![0; doms.len()];
    fn rec(d: &[Vec<i64>], k: &Kind, i: usize, cur: &mut Vec<i64>, out: &mut Vec<Vec<i64>>) {
        if i == d.len() {
            if holds(k, cur) {
                out.push(cur.clone());
            }
            return;
        }
        for &v in &d[i] {
            cur[i] = v;
            rec(d, k, i + 1, cur, out);
        }
    }
    rec(doms, k, 0, &mut cur, &mut out);
    out
}

type SM = TrailingStateManager;
type RootFn<'a> = dyn FnMut(&mut SM, &mut VariableStore<SM>, &[VarId]) -> PropagResult + 'a;

/// Root fix-point of `p` on `doms`: `None` on failure.
fn run(doms: &[Vec<i64>], p: &mut RootFn) -> Option<Vec<Vec<i64>>> {
    let (mut sm, mut st, ids) = store_of(doms);
    (p(&mut sm, &mut st, &ids) != PropagResult::Failure).then(|| doms_of(&st, &ids))
}

fn root(doms: &[Vec<i64>], k: &Kind) -> Option<Vec<Vec<i64>>> {
    run(doms, &mut |sm, st, ids| make(k, ids).propagate(sm, st))
}

#[derive(Default, Debug)]
struct Seen {
    sat: usize,
    unsat: usize,
    pruned: usize,
    repeats: usize,
}

#[test]
fn root_propagation_is_sound_strong_and_idempotent() {
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let mut seen: Vec<Seen> = (0..KINDS).map(|_| Seen::default()).collect();
    let mut unary_stronger = 0;
    for round in 0..30_000 {
        let t = round % KINDS;
        let (doms, k) = random(&mut r, t);
        let sols = solutions(&doms, &k);
        let ctx = || format!("{k:?} on {doms:?}");
        let sc = scope(&k);
        let repeats = (0..sc.len()).any(|i| sc[..i].contains(&sc[i]));
        let s = &mut seen[t];
        s.repeats += usize::from(repeats);
        if sols.is_empty() {
            s.unsat += 1;
        } else {
            s.sat += 1;
        }
        let (mut sm, mut st, ids) = store_of(&doms);
        let mut p = make(&k, &ids);
        if p.propagate(&mut sm, &mut st) == PropagResult::Failure {
            assert!(
                sols.is_empty(),
                "failure with solutions {sols:?}: {}",
                ctx()
            );
            continue;
        }
        let after = doms_of(&st, &ids);
        if after != doms {
            s.pruned += 1;
        }
        for sol in &sols {
            for (i, v) in sol.iter().enumerate() {
                assert!(
                    after[i].contains(v),
                    "solution {sol:?} lost, now {after:?}: {}",
                    ctx()
                );
            }
        }
        assert_eq!(
            p.propagate(&mut sm, &mut st),
            PropagResult::NoChange,
            "second call changed {after:?}: {}",
            ctx()
        );
        match &k {
            Kind::Regular(..) if !repeats => {
                assert!(!sols.is_empty(), "no solution, no failure: {}", ctx());
                for &i in &sc {
                    let mut proj: Vec<i64> = sols.iter().map(|s| s[i]).collect();
                    proj.sort_unstable();
                    proj.dedup();
                    assert_eq!(after[i], proj, "var {i} not domain consistent: {}", ctx());
                }
            }
            Kind::BinPacking(items, sizes, loads) => {
                for (b, &l) in loads.iter().enumerate() {
                    let b = b as i64;
                    let (mut req, mut pos) = (0, 0);
                    for (&i, &s) in items.iter().zip(sizes) {
                        if after[i] == [b] {
                            req += s;
                        }
                        if after[i].contains(&b) {
                            pos += s;
                        }
                    }
                    let lo = after[l][0];
                    let hi = *after[l].last().unwrap();
                    assert!(
                        req <= lo && hi <= pos,
                        "load {b} outside [{req}, {pos}]: {}",
                        ctx()
                    );
                }
            }
            Kind::Unary(starts, durs) => {
                let tt = run(&doms, &mut |sm, st, ids| {
                    let xs = starts.iter().map(|&i| ids[i]).collect();
                    let n = durs.len();
                    Cumulative::<SM>::new(PropId(1), xs, durs.clone(), vec![1; n], 1)
                        .propagate(sm, st)
                });
                let tt =
                    tt.unwrap_or_else(|| panic!("time-tabling fails, Unary does not: {}", ctx()));
                for i in 0..doms.len() {
                    assert!(
                        after[i][0] >= tt[i][0] && after[i].last() <= tt[i].last(),
                        "time-tabling prunes more on var {i}: {tt:?} vs {after:?}: {}",
                        ctx()
                    );
                }
                if after != tt {
                    unary_stronger += 1;
                }
            }
            _ => {}
        }
    }
    println!("{seen:?}; Unary stronger than time-tabling on {unary_stronger}");
    for (t, s) in seen.iter().enumerate() {
        assert!(
            s.sat > 500 && s.unsat > 200 && s.pruned > 500 && s.repeats > 200,
            "kind {t} too trivial: {s:?}"
        );
    }
    assert!(unary_stronger > 50, "{unary_stronger}");
}

struct Boxed<S: StateManager>(Box<dyn Propagator<S>>);
impl<S: StateManager> Propagator<S> for Boxed<S> {
    fn propagate(&mut self, sm: &mut S, st: &mut VariableStore<S>) -> PropagResult {
        self.0.propagate(sm, st)
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn id(&self) -> PropId {
        self.0.id()
    }
    fn scope(&self) -> &[VarId] {
        self.0.scope()
    }
    fn is_idempotent(&self) -> bool {
        self.0.is_idempotent()
    }
    fn is_stateless(&self) -> bool {
        self.0.is_stateless()
    }
}

fn search<S: StateManager + Default + 'static>(doms: &[Vec<i64>], k: &Kind) -> Vec<Vec<i64>> {
    let mut s = Solver::<S>::new();
    let ids: Vec<VarId> = doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    s.add_constraint(Boxed(make::<S>(k, &ids)));
    let mut sols = Vec::new();
    s.solve_all(|a: &Assignment| sols.push(ids.iter().map(|x| a[x]).collect::<Vec<i64>>()));
    sols.sort();
    sols
}

#[test]
fn search_finds_exactly_the_solutions() {
    let mut r = Rng(0x9E6C_63D0_676A_9A99);
    for round in 0..9_000 {
        let (doms, k) = random(&mut r, round % KINDS);
        let mut want = solutions(&doms, &k);
        want.sort();
        assert_eq!(
            search::<TrailingStateManager>(&doms, &k),
            want,
            "{k:?} on {doms:?}"
        );
        assert_eq!(
            search::<CopyingStateManager>(&doms, &k),
            want,
            "{k:?} on {doms:?}"
        );
    }
}

// ---- targeted ------------------------------------------------------------

fn range(lo: i64, hi: i64) -> Vec<i64> {
    (lo..=hi).collect()
}

#[test]
fn regular_no_two_consecutive_ones() {
    // States: 0 = last was 0 (or start), 1 = last was 1.
    let au = Automaton {
        n_states: 2,
        initial: 0,
        accepting: vec![0, 1],
        transitions: vec![(0, 0, 0), (0, 1, 1), (1, 0, 0)],
    };
    let k = Kind::Regular(vec![0, 1, 2], au);
    // x1 = 1 forces x0 = x2 = 0.
    let doms = vec![vec![0, 1], vec![1], vec![0, 1]];
    assert_eq!(root(&doms, &k), Some(vec![vec![0], vec![1], vec![0]]));
}

#[test]
fn bin_packing_commits_and_eliminates() {
    // Items of sizes 3, 2, 2 in two bins.
    let k = Kind::BinPacking(vec![0, 1, 2], vec![3, 2, 2], vec![3, 4]);
    // Load 1 is 2: item 0 (size 3) cannot go there; load 0 = 7 - 2.
    let doms = vec![range(0, 1), range(0, 1), range(0, 1), range(0, 9), vec![2]];
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![0], range(0, 1), range(0, 1), vec![5], vec![2]])
    );
    // Load 1 is 4 and only the two items of size 2 may go there.
    let doms = vec![vec![0], range(0, 1), range(0, 1), range(0, 9), vec![4]];
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![0], vec![1], vec![1], vec![3], vec![4]])
    );
}

#[test]
fn unary_edge_finding() {
    // Tasks 0 and 1 (p = 4, 3) must run within [0, 9); task 2 (p = 3)
    // could start at 2 by time-tabling (no compulsory parts), but 0 and 1
    // take 7 of the 9 time units, so 2 must follow both: est 7.
    let k = Kind::Unary(vec![0, 1, 2], vec![4, 3, 3]);
    let doms = vec![range(0, 5), range(0, 6), range(2, 12)];
    let after = root(&doms, &k).unwrap();
    assert_eq!(after[2][0], 7, "{after:?}");
    let tt = run(&doms, &mut |sm, st, ids| {
        Cumulative::<SM>::new(PropId(0), ids.to_vec(), vec![4, 3, 3], vec![1; 3], 1)
            .propagate(sm, st)
    })
    .unwrap();
    assert_eq!(tt[2][0], 2, "time-tabling does not see it: {tt:?}");
}

#[test]
fn unary_not_last() {
    // Task 0 (p = 2) starts in 0..=8; tasks 1, 2 (p = 3) fill [3, 9)
    // exactly. Task 0 cannot be last (3 + 6 > 8, not-last), nor between
    // them, so it runs before both (mirrored edge finding): start <= 1.
    let k = Kind::Unary(vec![0, 1, 2], vec![2, 3, 3]);
    let doms = vec![range(0, 8), range(3, 6), range(3, 6)];
    let after = root(&doms, &k).unwrap();
    // Brute force: task 0 must start in 0..=1 (before both).
    let mut want: Vec<i64> = solutions(&doms, &k).iter().map(|s| s[0]).collect();
    want.sort_unstable();
    want.dedup();
    assert_eq!(want, vec![0, 1]);
    assert_eq!(*after[0].last().unwrap(), 1, "{after:?}");
}

/// Each case needs the named rule: without it the bounds are weaker
/// (found by disabling the rule on random instances).
#[test]
fn unary_rule_cases() {
    // Not-first, i outside Ω: task 1 (p = 1) cannot precede Ω = {0, 2}
    // (1 + 1 + 5 > 6), so it starts after the earliest end in Ω; then
    // detectable precedences put it after both: start 5.
    let k = Kind::Unary(vec![0, 1, 2], vec![3, 1, 2]);
    let doms = vec![vec![1, 2, 3], vec![1, 3, 4, 5, 8], vec![0, 1, 3, 4]];
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![1, 2, 3], vec![5, 8], vec![0, 1, 3, 4]])
    );
    // Not-first, i inside Ω.
    let k = Kind::Unary(vec![2, 0, 1], vec![3, 2, 2]);
    let doms = vec![vec![0, 1, 2, 4], range(1, 5), range(0, 4)];
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![0], range(2, 5), range(2, 4)])
    );
    // Edge finding: task 2 ends after Ω = {0, 1, 3}.
    let k = Kind::Unary(vec![0, 1, 2, 3], vec![2, 1, 1, 3]);
    let doms = vec![
        vec![0, 2, 4],
        range(1, 3),
        vec![0, 2, 3, 4, 5, 7],
        range(0, 3),
    ];
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![0, 2, 4], vec![2, 3], vec![7], range(0, 3)])
    );
}

#[test]
fn bin_packing_commitment_alone() {
    // Sizes 2, 2, 3 over three bins; load 1 >= 4 and only items 0 and 1
    // (4 in all) may go to bin 1, so both go there. The total-load rule
    // leaves room for them elsewhere (7 - 4 = 3 >= 2), so elimination
    // alone does not see it.
    let k = Kind::BinPacking(vec![0, 1, 2], vec![2, 2, 3], vec![3, 4, 5]);
    let doms = vec![
        vec![0, 1],
        vec![1, 2],
        vec![0, 2],
        range(0, 9),
        range(4, 9),
        range(0, 9),
    ];
    let after = root(&doms, &k).unwrap();
    assert_eq!(&after[..2], &[vec![1], vec![1]], "{after:?}");
    assert_eq!(after[4], vec![4], "{after:?}");
}

#[test]
fn unary_overflow_and_repeats() {
    let (lo, hi) = (i64::MIN / 2, i64::MAX - 3);
    let k = Kind::Unary(vec![0, 1], vec![3, i64::MAX]);
    let _ = root(&[vec![lo, hi], vec![lo, hi]], &k);
    // A task repeated on its own start overlaps itself.
    let k = Kind::Unary(vec![0, 0], vec![1, 1]);
    assert_eq!(root(&[vec![0, 1, 2]], &k), None);
    // A zero-duration task does not.
    let k = Kind::Unary(vec![0, 0], vec![1, 0]);
    assert_eq!(root(&[vec![0, 1]], &k), Some(vec![vec![0, 1]]));
}

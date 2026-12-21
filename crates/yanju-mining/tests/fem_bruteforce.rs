// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Brute-force parity of the `fem` globals: exact solution sets of
//! `EpisodeSupport` / `EpisodeSupportT` (via `solve_all_with`) against a
//! naive enumeration of every episode with an independent support count
//! (start positions with some valid index tuple), on fixtures and
//! proptest-random long sequences, on both state managers and with the
//! default fix-point, AC-3 and AC-2001.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    variables::VarId, CopyingStateManager, Domain, PropId, SearchControl, Solver, StateManager,
    TrailingStateManager,
};
use yanju_mining::data::EventSequence;
use yanju_mining::fem::{self, EpisodeSupport, EpisodeSupportT, TimeOptions};
use yanju_propagators::{PropFifo, VarFifoStamped};
mod common;
use common::gen::{time_opts_free, times_of};

type Patterns = BTreeSet<Vec<u32>>;

/// Independent definition: the number of starts `i_1` with `s[i_1] = p_0`
/// and some `i_1 < .. < i_k` matching `p`, gaps in `[min_gap, max_gap]`,
/// span `<= max_span`, and span `>= min_span` when `k >= 2` (unless
/// `relaxed`).
fn sup(seq: &EventSequence, p: &[u32], o: &TimeOptions, relaxed: bool) -> usize {
    #[allow(clippy::too_many_arguments)] // plain recursive definition
    fn rec(
        s: &[u32],
        t: &[u64],
        p: &[u32],
        o: &TimeOptions,
        relaxed: bool,
        first: usize,
        prev: usize,
        j: usize,
    ) -> bool {
        if j == p.len() {
            return relaxed || p.len() < 2 || t[prev] - t[first] >= o.min_span;
        }
        (prev + 1..s.len()).any(|u| {
            s[u] == p[j]
                && t[u] - t[prev] >= o.min_gap
                && t[u] - t[prev] <= o.max_gap
                && t[u] - t[first] <= o.max_span
                && rec(s, t, p, o, relaxed, first, u, j + 1)
        })
    }
    let s = seq.items();
    let t = seq.times_or_positions();
    (0..s.len())
        .filter(|&f| s[f] == p[0] && rec(s, &t, p, o, relaxed, f, f, 1))
        .count()
}

/// Every episode of length `1..=max_len` over the items of `seq` with
/// support `>= minsup` (prefixes extended while their relaxed support, which
/// is anti-monotone, reaches `minsup`, or always if `exhaustive`).
fn brute(
    seq: &EventSequence,
    max_len: usize,
    minsup: usize,
    o: &TimeOptions,
    exhaustive: bool,
) -> Patterns {
    let items = seq.frequent_items(1);
    let mut out = Patterns::new();
    let mut stack: Vec<Vec<u32>> = items.iter().map(|&i| vec![i]).collect();
    while let Some(p) = stack.pop() {
        let extend = exhaustive || sup(seq, &p, o, true) >= minsup;
        if sup(seq, &p, o, false) >= minsup {
            out.insert(p.clone());
        }
        if extend && p.len() < max_len {
            for &i in &items {
                let mut q = p.clone();
                q.push(i);
                stack.push(q);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Algo {
    Default,
    PropFifo,
    VarFifoStamped,
}

fn mine<S: StateManager + Default>(
    algo: Algo,
    seq: &EventSequence,
    max_len: usize,
    minsup: usize,
    opts: Option<TimeOptions>,
    raw: bool,
) -> Patterns {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::<S>::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::<S>::new()),
    }
    let vars: Vec<VarId> = if raw {
        let hi = seq.n_items() as i64;
        let vars: Vec<VarId> = (0..max_len)
            .map(|_| s.add_int_var(Domain::from_range(-1, hi)))
            .collect();
        let v = vars.clone();
        let sm = s.state_manager_mut();
        match opts {
            None => {
                let c = EpisodeSupport::new(PropId(0), v, minsup, seq, sm);
                s.add_constraint(c);
            }
            Some(o) => {
                let c = EpisodeSupportT::new(PropId(0), v, minsup, seq, o, sm);
                s.add_constraint(c);
            }
        }
        vars
    } else {
        match opts {
            None => fem::post_episode_support(&mut s, max_len, minsup, seq),
            Some(o) => fem::post_episode_support_t(&mut s, max_len, minsup, seq, o),
        }
    };
    let mut out = Patterns::new();
    let r = s.solve_all_with(|st| {
        let p = fem::decode(st, &vars);
        assert!(vars[p.len()..]
            .iter()
            .all(|&x| st.get_int_var(x).min() == 0));
        assert!(out.insert(p), "episode found twice");
        SearchControl::Continue
    });
    assert_eq!(r.stats.solutions_found as usize, out.len());
    out
}

fn check(seq: &EventSequence, max_len: usize, minsup: usize, opts: Option<TimeOptions>) {
    let o = opts.unwrap_or_default();
    let expected = brute(seq, max_len, minsup, &o, max_len <= 4);
    for algo in [Algo::Default, Algo::PropFifo, Algo::VarFifoStamped] {
        for raw in [false, true] {
            if raw && minsup == 0 {
                continue;
            }
            let a = mine::<TrailingStateManager>(algo, seq, max_len, minsup, opts, raw);
            assert_eq!(a, expected, "{opts:?} {algo:?} raw={raw} trailing {seq:?}");
            let b = mine::<CopyingStateManager>(algo, seq, max_len, minsup, opts, raw);
            assert_eq!(b, expected, "{opts:?} {algo:?} raw={raw} copying {seq:?}");
        }
    }
    for p in &expected {
        let s = match opts {
            None => fem::support(seq, p),
            Some(o) => fem::support_with_time(seq, p, &o),
        };
        assert_eq!(s, sup(seq, p, &o, false));
    }
}

#[test]
fn fixture_python_port_long_sequence() {
    // LS_RAW of the Python port's test_fem_and_api.py.
    let seq = EventSequence::new(vec![1, 2, 3, 1, 2, 1, 3, 2, 1], None).unwrap();
    for minsup in 1..=4 {
        check(&seq, 4, minsup, None);
        check(&seq, 4, minsup, Some(TimeOptions::default()));
        check(&seq, 4, minsup, Some(TimeOptions::new(2, 5, 1, 2)));
    }
    // test_impossible_minsup
    assert!(mine::<TrailingStateManager>(Algo::Default, &seq, 2, 100, None, false).is_empty());
}

#[test]
fn fixture_timed_sequences() {
    // OscaR fem/test/input/test.time.txt and the ubilog sequence.
    let a =
        EventSequence::new(vec![1, 2, 1, 3, 2, 1, 2], Some(vec![1, 3, 5, 6, 7, 8, 14])).unwrap();
    for o in [
        TimeOptions::new(1, 10, 2, 7),
        TimeOptions::new(0, 6, 0, 3),
        TimeOptions::new(4, u64::MAX, 1, u64::MAX),
        TimeOptions::new(3, 8, 0, u64::MAX),
    ] {
        for minsup in 1..=3 {
            check(&a, 5, minsup, Some(o));
        }
    }
}

#[test]
fn rare_event_ends_frequent_episode() {
    // <A B> has support 3 in A A A B although B occurs once: the posting
    // helper keeps B at positions >= 1 (OscaR's examples would not).
    let seq = EventSequence::new(vec![1, 1, 1, 2], None).unwrap();
    let mut s = Solver::<TrailingStateManager>::new();
    let vars = fem::post_episode_support(&mut s, 3, 3, &seq);
    let mut got = Patterns::new();
    s.solve_all_with(|st| {
        got.insert(fem::decode(st, &vars));
        SearchControl::Continue
    });
    let expected: Patterns = [vec![1], vec![1, 2]].into_iter().collect();
    assert_eq!(got, expected);
    check(&seq, 3, 3, None);
}

#[test]
fn edge_cases() {
    let empty = EventSequence::new(vec![], None).unwrap();
    check(&empty, 2, 1, None);
    check(&empty, 2, 1, Some(TimeOptions::new(1, 2, 0, 1)));
    let one = EventSequence::new(vec![3], Some(vec![4])).unwrap();
    check(&one, 3, 1, None);
    check(&one, 3, 0, None);
    check(&one, 1, 1, Some(TimeOptions::new(5, 6, 0, 0)));
    // Simultaneous events with min_gap 0: distinct positions only.
    let same = EventSequence::new(vec![1, 1, 2], Some(vec![3, 3, 3])).unwrap();
    check(&same, 3, 1, Some(TimeOptions::new(0, 0, 0, 0)));
    assert_eq!(
        fem::support_with_time(&same, &[2, 2], &TimeOptions::default()),
        0
    );
}

fn arb_seq() -> impl Strategy<Value = EventSequence> {
    (
        prop::collection::vec((1u32..=4, 0u64..=3), 0..=14),
        any::<bool>(),
    )
        .prop_map(|(ev, timed)| {
            let items = ev.iter().map(|e| e.0).collect();
            let times = timed.then(|| times_of(&ev));
            EventSequence::new(items, times).unwrap()
        })
}

fn arb_opts() -> impl Strategy<Value = TimeOptions> {
    time_opts_free(5, 8, 3)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn random_sequence_parity(seq in arb_seq(), max_len in 1usize..=4, minsup in 1usize..=4,
                              o in arb_opts()) {
        check(&seq, max_len, minsup, None);
        check(&seq, max_len, minsup, Some(o));
    }
}

/// Apply `steps` assignments one by one, propagating twice after each: the
/// second call at the fix-point must change nothing (honest
/// `is_idempotent`).
fn idempotence_walk(
    seq: &EventSequence,
    max_len: usize,
    minsup: usize,
    opts: Option<TimeOptions>,
    steps: &[(usize, i64)],
) {
    use yanju_core::{PropagResult, Propagator};
    let mut s = Solver::<TrailingStateManager>::new();
    let all: Vec<u32> = (1..seq.n_items() as u32).collect();
    let vars = fem::pattern_vars(&mut s, max_len, &all);
    let v = vars.clone();
    let sm = s.state_manager_mut();
    let mut p: Box<dyn Propagator<TrailingStateManager>> = match opts {
        None => Box::new(EpisodeSupport::new(PropId(0), v, minsup, seq, sm)),
        Some(o) => Box::new(EpisodeSupportT::new(PropId(0), v, minsup, seq, o, sm)),
    };
    assert!(p.is_idempotent() && !p.is_stateless() && p.scope() == &vars[..]);
    let (sm, store) = s.parts_mut();
    if p.propagate(sm, store) == PropagResult::Failure {
        return;
    }
    assert_eq!(p.propagate(sm, store), PropagResult::NoChange);
    for &(pos, val) in steps {
        let x = vars[pos % max_len];
        if !store.get_int_var(x).contains(val) {
            continue;
        }
        if store.get_int_var_mut(x).assign(val, sm) == PropagResult::Failure
            || p.propagate(sm, store) == PropagResult::Failure
        {
            return;
        }
        assert_eq!(
            p.propagate(sm, store),
            PropagResult::NoChange,
            "{opts:?} {steps:?}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn idempotent_at_fix_point(seq in arb_seq(), max_len in 1usize..=4, minsup in 1usize..=4,
                               o in arb_opts(),
                               steps in prop::collection::vec((0usize..4, 0i64..=4), 0..6)) {
        idempotence_walk(&seq, max_len, minsup, None, &steps);
        idempotence_walk(&seq, max_len, minsup, Some(o), &steps);
    }
}

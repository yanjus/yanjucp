// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Brute-force parity of the `spm` globals: the exact solution sets of
//! `Ppic`, `Ppdc`, `PpMixed` and `PpicT` (via `solve_all_with`) against a
//! naive enumeration of every pattern with an independent occurrence check
//! (all index tuples), on fixtures and proptest-random databases, on both
//! state managers and with the default fix-point, AC-3 and AC-2001.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    variables::VarId, CopyingStateManager, Domain, PropId, SearchControl, Solver, StateManager,
    TrailingStateManager,
};
use yanju_mining::data::{Format, SequenceDb};
use yanju_mining::spm::{self, PpMixed, Ppdc, Ppic, PpicT, TimeOptions};
use yanju_propagators::{PropFifo, VarFifoStamped};
mod common;
use common::gen::{rows_to_sdb, time_opts_free};

type Patterns = BTreeSet<Vec<u32>>;

/// Independent definition: some `i_1 < .. < i_k` with `s[i_j] = p_j`, every
/// consecutive gap in `[min_gap, max_gap]`, span `<= max_span`, and span
/// `>= min_span` when `k >= 2` (unless `relaxed`).
fn occurs(s: &[u32], t: &[u64], p: &[u32], o: &TimeOptions, relaxed: bool) -> bool {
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
            let span = t[prev] - t[first];
            return relaxed || p.len() < 2 || span >= o.min_span;
        }
        (prev + 1..s.len()).any(|u| {
            s[u] == p[j]
                && t[u] - t[prev] >= o.min_gap
                && t[u] - t[prev] <= o.max_gap
                && t[u] - t[first] <= o.max_span
                && rec(s, t, p, o, relaxed, first, u, j + 1)
        })
    }
    (0..s.len()).any(|f| s[f] == p[0] && rec(s, t, p, o, relaxed, f, f, 1))
}

fn sup(db: &SequenceDb, p: &[u32], o: &TimeOptions, relaxed: bool) -> usize {
    let times = db.times_or_positions();
    db.sequences()
        .iter()
        .zip(&times)
        .filter(|(s, t)| occurs(s, t, p, o, relaxed))
        .count()
}

/// Every pattern of length `1..=max_len` over the items present in `db`
/// (the posting helpers' domains; an absent item has support 0) whose
/// support reaches `minsup`. `exhaustive`: try every pattern; otherwise only extend
/// prefixes whose relaxed (no min span, anti-monotone) support reaches it.
fn brute(
    db: &SequenceDb,
    max_len: usize,
    minsup: usize,
    o: &TimeOptions,
    exhaustive: bool,
) -> Patterns {
    let mut out = Patterns::new();
    let items: Vec<u32> = db.frequent_items(1);
    let mut stack: Vec<Vec<u32>> = items.iter().map(|&i| vec![i]).collect();
    while let Some(p) = stack.pop() {
        let extend = exhaustive || sup(db, &p, o, true) >= minsup;
        if sup(db, &p, o, false) >= minsup {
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
const ALGOS: [Algo; 3] = [Algo::Default, Algo::PropFifo, Algo::VarFifoStamped];

#[derive(Clone, Copy, Debug)]
enum Kind {
    Ppic,
    Ppdc,
    PpMixed,
    PpicT(TimeOptions),
}

/// `raw`: build the pattern variables by hand over `[-1, n_items]` (negative
/// value, epsilon everywhere, an id absent from the database) instead of the
/// posting helpers' frequent-item domains.
fn mine<S: StateManager + Default>(
    algo: Algo,
    kind: Kind,
    db: &SequenceDb,
    max_len: usize,
    minsup: usize,
    raw: bool,
) -> Patterns {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::<S>::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::<S>::new()),
    }
    let vars: Vec<VarId> = if raw {
        let hi = db.n_items() as i64;
        let vars: Vec<VarId> = (0..max_len)
            .map(|_| s.add_int_var(Domain::from_range(-1, hi)))
            .collect();
        let v = vars.clone();
        let id = PropId(0);
        let sm = s.state_manager_mut();
        match kind {
            Kind::Ppic => {
                let c = Ppic::new(id, v, minsup, db, sm);
                s.add_constraint(c)
            }
            Kind::Ppdc => {
                let c = Ppdc::new(id, v, minsup, db, sm);
                s.add_constraint(c)
            }
            Kind::PpMixed => {
                let c = PpMixed::new(id, v, minsup, db, sm);
                s.add_constraint(c)
            }
            Kind::PpicT(o) => {
                let c = PpicT::new(id, v, minsup, db, o, sm).unwrap();
                s.add_constraint(c)
            }
        }
        vars
    } else {
        match kind {
            Kind::Ppic => spm::post_ppic(&mut s, max_len, minsup, db),
            Kind::Ppdc => spm::post_ppdc(&mut s, max_len, minsup, db),
            Kind::PpMixed => spm::post_ppmixed(&mut s, max_len, minsup, db),
            Kind::PpicT(o) => spm::post_ppict(&mut s, max_len, minsup, db, o).unwrap(),
        }
    };
    let mut out = Patterns::new();
    let r = s.solve_all_with(|st| {
        let p = spm::decode(st, &vars);
        // The epsilon tail is fully fixed: one solution per pattern.
        assert!(vars[p.len()..]
            .iter()
            .all(|&x| st.get_int_var(x).min() == 0));
        assert!(out.insert(p), "pattern found twice");
        SearchControl::Continue
    });
    assert_eq!(r.stats.solutions_found as usize, out.len());
    out
}

fn check(db: &SequenceDb, max_len: usize, minsup: usize, kinds: &[Kind], exhaustive: bool) {
    for &kind in kinds {
        let o = match kind {
            Kind::PpicT(o) => o,
            _ => TimeOptions::default(),
        };
        let expected = brute(db, max_len, minsup, &o, exhaustive);
        for algo in ALGOS {
            for raw in [false, true] {
                if raw && minsup == 0 {
                    continue; // every sequence over [1, n_items] would be a solution
                }
                let a = mine::<TrailingStateManager>(algo, kind, db, max_len, minsup, raw);
                assert_eq!(a, expected, "{kind:?} {algo:?} raw={raw} trailing, {db:?}");
                let b = mine::<CopyingStateManager>(algo, kind, db, max_len, minsup, raw);
                assert_eq!(b, expected, "{kind:?} {algo:?} raw={raw} copying, {db:?}");
            }
        }
        // The library's reference supports agree with the brute force.
        for p in &expected {
            let s = match kind {
                Kind::PpicT(o) => spm::support_with_time(db, p, &o),
                _ => spm::support(db, p),
            };
            assert_eq!(s, sup(db, p, &o, false));
        }
    }
}

fn untimed_and_timed(opts: &[TimeOptions]) -> Vec<Kind> {
    let mut v = vec![Kind::Ppic, Kind::Ppdc, Kind::PpMixed];
    v.extend(opts.iter().map(|&o| Kind::PpicT(o)));
    v
}

const TEST_TIME: &str = "<2> 1 -1 <5> 2 -1 <6> 4 -1 <10> 3 -1 <11> 2 -1 -2
<1> 2 -1 <2> 1 -1 <9> 1 -1 <12> 4 -1 <15> 3 -1 <18> 1 -1 <24> 2 -1 -2
<2> 1 -1 <4> 2 -1 <6> 4 -1 <8> 4 -1 <10> 2 -1 <12> 5 -1 <14> 3 -1 -2
<1> 1 -1 <2> 3 -1 <3> 3 -1 <4> 2 -1 -2";

#[test]
fn fixture_test_time_spmf() {
    // OscaR's test.time.spmf, every support threshold, several time windows.
    let db = Format::SpmfWithTime
        .read_str(TEST_TIME)
        .unwrap()
        .into_sequences()
        .unwrap();
    let opts = [
        TimeOptions::default(),
        TimeOptions::new(0, 6, 0, 3),
        TimeOptions::new(3, 12, 2, 6),
        TimeOptions::new(5, u64::MAX, 0, 4),
        TimeOptions::new(4, 9, 1, u64::MAX),
        TimeOptions::new(0, u64::MAX, 3, u64::MAX),
    ];
    for minsup in 1..=4 {
        check(&db, 4, minsup, &untimed_and_timed(&opts), false);
    }
}

#[test]
fn fixture_python_port_sdb() {
    // SDB of the Python port's test_spm_parity.py.
    let db = SequenceDb::new(
        vec![vec![1, 2, 3], vec![1, 3], vec![2, 3], vec![1, 2]],
        None,
    )
    .unwrap();
    for minsup in 1..=5 {
        for max_len in 1..=3 {
            check(&db, max_len, minsup, &untimed_and_timed(&[]), true);
        }
    }
}

#[test]
fn edge_cases() {
    let kinds = untimed_and_timed(&[TimeOptions::new(1, 3, 0, 2)]);
    // Empty database, empty sequences, minsup 0 with frequent-item domains.
    let empty = SequenceDb::new(vec![], None).unwrap();
    check(&empty, 2, 1, &kinds, true);
    let blanks = SequenceDb::new(vec![vec![], vec![2, 2], vec![]], None).unwrap();
    check(&blanks, 3, 1, &kinds, true);
    check(&blanks, 3, 0, &kinds, true);
    // Single-position pattern.
    check(&blanks, 1, 1, &kinds, true);
}

#[test]
fn equal_timestamps_and_min_gap_zero() {
    // Simultaneous events: min_gap 0 allows them in a row (OscaR would not).
    let db = SequenceDb::new(
        vec![vec![1, 2, 1, 3], vec![2, 1, 3, 3]],
        Some(vec![vec![5, 5, 5, 7], vec![1, 1, 2, 2]]),
    )
    .unwrap();
    let o = TimeOptions::new(0, 0, 0, 0);
    let mut s = Solver::<TrailingStateManager>::new();
    let vars = spm::post_ppict(&mut s, 3, 2, &db, o).unwrap();
    let mut got = Patterns::new();
    s.solve_all_with(|st| {
        got.insert(spm::decode(st, &vars));
        SearchControl::Continue
    });
    let expected: Patterns = [vec![1], vec![2], vec![3], vec![2, 1]]
        .into_iter()
        .collect();
    assert_eq!(got, expected);
    check(
        &db,
        3,
        1,
        &untimed_and_timed(&[o, TimeOptions::new(0, 1, 1, 1)]),
        true,
    );
}

#[test]
fn decreasing_times_are_rejected() {
    let db = SequenceDb::new(vec![vec![1, 2]], Some(vec![vec![3, 1]])).unwrap();
    let mut s = Solver::<TrailingStateManager>::new();
    assert!(spm::post_ppict(&mut s, 2, 1, &db, TimeOptions::default()).is_err());
    assert!(spm::post_ppict(&mut s, 0, 1, &db, TimeOptions::default()).is_err());
}

fn arb_db() -> impl Strategy<Value = SequenceDb> {
    (1usize..=5, any::<bool>()).prop_flat_map(|(n, timed)| {
        prop::collection::vec(prop::collection::vec((1u32..=4, 0u64..=3), 0..=9), n)
            .prop_map(move |rows| rows_to_sdb(&rows, timed))
    })
}

fn arb_opts() -> impl Strategy<Value = TimeOptions> {
    time_opts_free(4, 6, 2)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn random_sdb_parity(db in arb_db(), max_len in 1usize..=4, minsup in 1usize..=3,
                         o in arb_opts()) {
        check(&db, max_len, minsup, &untimed_and_timed(&[o]), true);
    }
}

/// Apply `steps` (position, value) assignments one by one, propagating twice
/// after each: the second call at the fix-point must change nothing
/// (honest `is_idempotent`).
fn idempotence_walk(
    kind: Kind,
    db: &SequenceDb,
    max_len: usize,
    minsup: usize,
    steps: &[(usize, i64)],
) {
    use yanju_core::{PropagResult, Propagator};
    let mut s = Solver::<TrailingStateManager>::new();
    let all: Vec<u32> = (1..db.n_items() as u32).collect();
    let vars = spm::pattern_vars(&mut s, max_len, &all);
    let v = vars.clone();
    let sm = s.state_manager_mut();
    let mut p: Box<dyn Propagator<TrailingStateManager>> = match kind {
        Kind::Ppic => Box::new(Ppic::new(PropId(0), v, minsup, db, sm)),
        Kind::Ppdc => Box::new(Ppdc::new(PropId(0), v, minsup, db, sm)),
        Kind::PpMixed => Box::new(PpMixed::new(PropId(0), v, minsup, db, sm)),
        Kind::PpicT(o) => Box::new(PpicT::new(PropId(0), v, minsup, db, o, sm).unwrap()),
    };
    assert!(p.is_idempotent() && !p.is_stateless() && p.scope() == &vars[..]);
    let (sm, store) = s.parts_mut();
    if p.propagate(sm, store) == PropagResult::Failure {
        return;
    }
    assert_eq!(p.propagate(sm, store), PropagResult::NoChange, "{kind:?}");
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
            "{kind:?} {steps:?}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn idempotent_at_fix_point(db in arb_db(), max_len in 1usize..=4, minsup in 1usize..=3,
                               o in arb_opts(),
                               steps in prop::collection::vec((0usize..4, 0i64..=4), 0..6)) {
        for kind in untimed_and_timed(&[o]) {
            idempotence_walk(kind, &db, max_len, minsup, &steps);
        }
    }
}

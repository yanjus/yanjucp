// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The time-constrained sequence pattern variable
//! (PPICt kernel, complete support for the minimum span).
//! * frequent time-constrained patterns, with their supports, equal a brute
//!   force over `spm::support_with_time` and the native-variable `PpicT`
//!   solutions, with every consistency algorithm, both managers, every
//!   selector and both branch orders;
//! * without constraints the timed variable explores the plain variable's
//!   tree;
//! * random domain walks: the anti-monotone supports (gaps and maximum span)
//!   and the complete support (minimum span too) match the definitions
//!   after every update and restore.

mod fim_common;

use fim_common::{solver, Algo, ALGOS};
use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    CopyingStateManager, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager,
};
use yanju_mining::data::SequenceDb;
use yanju_mining::pattern::{
    add_sequence_var, add_timed_sequence_var, post_min_support, post_sequence_length, sequence_of,
    PatternBranching, PatternVar, Selector, SequencePatternVar, Status,
};
use yanju_mining::spm::{self, TimeOptions};
mod common;
use common::gen::{time_opts, timed_sdb};

type Sv<S> = SequencePatternVar<S>;
type Row = (Vec<u32>, usize);

/// Every distinct subsequence of the database (and the empty pattern).
fn subsequences(db: &SequenceDb) -> BTreeSet<Vec<u32>> {
    let mut set = BTreeSet::new();
    set.insert(vec![]);
    for s in db.sequences() {
        for mask in 1u32..(1 << s.len()) {
            set.insert(
                (0..s.len())
                    .filter(|j| mask & (1 << j) != 0)
                    .map(|j| s[j])
                    .collect(),
            );
        }
    }
    set
}

/// Patterns with a time-constrained support `>= max(minsup, 1)` (the empty
/// pattern: support `n_seqs`, kept when `>= minsup`), with that support.
fn bf(db: &SequenceDb, o: &TimeOptions, minsup: usize, max_len: usize) -> Vec<Row> {
    subsequences(db)
        .into_iter()
        .filter(|p| p.len() <= max_len)
        .filter_map(|p| {
            let s = if p.is_empty() {
                db.n_seqs()
            } else {
                spm::support_with_time(db, &p, o)
            };
            let ok = if p.is_empty() {
                s >= minsup
            } else {
                s >= minsup.max(1)
            };
            ok.then_some((p, s))
        })
        .collect()
}

fn run<S: StateManager + Default>(
    algo: Algo,
    selector: Selector,
    commit_first: bool,
    db: &SequenceDb,
    o: Option<TimeOptions>,
    minsup: usize,
    max_len: usize,
) -> (Vec<Row>, u64, u64) {
    let mut s = solver::<S>(algo);
    let x = match o {
        Some(o) => add_timed_sequence_var(&mut s, db, o).unwrap(),
        None => add_sequence_var(&mut s, db),
    };
    post_min_support::<_, Sv<_>>(&mut s, x, minsup);
    if max_len < db.len_seq_max() {
        post_sequence_length(&mut s, x, 0, max_len);
    }
    let b = PatternBranching::<Sv<S>>::new(x, selector);
    if commit_first {
        s.set_branching(b);
    } else {
        s.set_branching(b.refute_first());
    }
    let mut rows = Vec::new();
    let r = s.solve_all_with(|store| {
        let v = store.struct_var::<Sv<S>>(x).unwrap();
        assert!(v.is_fixed());
        rows.push((sequence_of(store, x), v.complete_support()));
        SearchControl::Continue
    });
    let n = rows.len();
    rows.sort();
    rows.dedup();
    assert_eq!(n, rows.len(), "a pattern was enumerated twice");
    (rows, r.stats.nodes, r.stats.backtracks)
}

fn selectors() -> [Selector; 3] {
    [
        Selector::Smallest,
        Selector::MinExtensionSupport,
        Selector::MaxExtensionSupport,
    ]
}

fn check(db: &SequenceDb, o: TimeOptions, minsup: usize, max_len: usize, exhaustive: bool) {
    let want = bf(db, &o, minsup, max_len);
    let algos: &[Algo] = if exhaustive { &ALGOS } else { &ALGOS[..1] };
    for &algo in algos {
        for sel in selectors() {
            for commit_first in [true, false] {
                let t = run::<TrailingStateManager>(
                    algo,
                    sel.clone(),
                    commit_first,
                    db,
                    Some(o),
                    minsup,
                    max_len,
                );
                assert_eq!(t.0, want, "Trailing {algo:?} {sel:?} {commit_first} {o:?}");
                let c = run::<CopyingStateManager>(
                    algo,
                    sel.clone(),
                    commit_first,
                    db,
                    Some(o),
                    minsup,
                    max_len,
                );
                assert_eq!(c.0, want, "Copying {algo:?} {sel:?} {commit_first} {o:?}");
                assert_eq!((t.1, t.2), (c.1, c.2), "same tree on both managers");
            }
        }
    }
    // The native-variable PpicT (non-empty patterns of at most max_len).
    if minsup >= 1 && max_len >= 1 {
        let mut s = Solver::<TrailingStateManager>::new();
        let vars = spm::post_ppict(&mut s, max_len, minsup, db, o).unwrap();
        let mut got = BTreeSet::new();
        s.solve_all_with(|st| {
            got.insert(spm::decode(st, &vars));
            SearchControl::Continue
        });
        let nonempty: BTreeSet<Vec<u32>> = want
            .iter()
            .map(|r| r.0.clone())
            .filter(|p| !p.is_empty())
            .collect();
        assert_eq!(got, nonempty, "NV PpicT {o:?} minsup {minsup}");
    }
}

fn options() -> Vec<TimeOptions> {
    vec![
        TimeOptions::default(),
        TimeOptions::new(0, u64::MAX, 0, 1),
        TimeOptions::new(0, 2, 0, u64::MAX),
        TimeOptions::new(2, u64::MAX, 0, u64::MAX),
        TimeOptions::new(1, 3, 1, 2),
        TimeOptions::new(0, 0, 0, 0),
        TimeOptions::new(3, 5, 2, 3),
    ]
}

/// Timed database of OscaR's `test.time.spmf` shape.
fn fixture() -> SequenceDb {
    SequenceDb::new(
        vec![
            vec![1, 2, 4, 3, 2],
            vec![2, 1, 1, 4, 3, 1, 2],
            vec![1, 2, 4, 4, 2, 5, 3],
            vec![1, 3, 3, 2],
        ],
        Some(vec![
            vec![1, 2, 4, 5, 9],
            vec![1, 1, 3, 6, 7, 8, 10],
            vec![2, 3, 3, 4, 7, 8, 12],
            vec![0, 4, 5, 9],
        ]),
    )
    .unwrap()
}

#[test]
fn fixture_every_option() {
    let db = fixture();
    for o in options() {
        for minsup in 1..=4 {
            check(&db, o, minsup, db.len_seq_max(), true);
        }
        check(&db, o, 0, db.len_seq_max(), false);
        check(&db, o, 2, 3, false);
    }
}

#[test]
fn equal_timestamps() {
    let db = SequenceDb::new(
        vec![vec![1, 2, 1, 3], vec![2, 1, 3, 3]],
        Some(vec![vec![5, 5, 5, 7], vec![1, 1, 2, 2]]),
    )
    .unwrap();
    for o in [TimeOptions::new(0, 0, 0, 0), TimeOptions::new(0, 1, 1, 1)] {
        for minsup in 1..=2 {
            check(&db, o, minsup, 4, true);
        }
    }
}

#[test]
fn unconstrained_timed_equals_plain() {
    let db = fixture();
    for minsup in 0..=4 {
        for sel in selectors() {
            let t = run::<TrailingStateManager>(
                Algo::Default,
                sel.clone(),
                true,
                &db,
                Some(TimeOptions::default()),
                minsup,
                7,
            );
            let p = run::<TrailingStateManager>(Algo::Default, sel, true, &db, None, minsup, 7);
            assert_eq!(t, p, "minsup {minsup}");
        }
    }
}

#[test]
fn decreasing_times_are_rejected() {
    let db = SequenceDb::new(vec![vec![1, 2]], Some(vec![vec![3, 1]])).unwrap();
    let mut s = Solver::<TrailingStateManager>::new();
    assert!(add_timed_sequence_var(&mut s, &db, TimeOptions::default()).is_err());
}

#[test]
fn min_span_forbids_termination() {
    // <1 2> occurs in both sequences, but with span >= 3 only in the
    // second: with minsup 2 it may not end, and no extension is frequent.
    let db = SequenceDb::new(
        vec![vec![1, 2], vec![1, 2]],
        Some(vec![vec![0, 1], vec![0, 5]]),
    )
    .unwrap();
    let o = TimeOptions::new(3, u64::MAX, 0, u64::MAX);
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_timed_sequence_var(&mut s, &db, o).unwrap();
    post_min_support::<_, Sv<_>>(&mut s, x, 2);
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<Sv<_>>(x).unwrap();
        assert_eq!(v.append(1, sm), PropagResult::Changed);
    }
    let r = s.propagate();
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<Sv<_>>(x).unwrap();
        assert_ne!(r, PropagResult::Failure);
        assert_eq!(v.append(2, sm), PropagResult::Changed);
        assert_eq!((v.support(), v.complete_support()), (2, 1));
        // Nothing follows 2: <1 2> ends by itself (it occurs once with the
        // minimum span, so the variable accepts it)...
        assert_eq!(v.status(), Status::Terminated);
    }
    // ... and MinSupport rejects its complete support.
    assert_eq!(s.propagate(), PropagResult::Failure);
    s.pop_node();
}

// ------------------------------------------------- domain random walks

type State = (Vec<u32>, Status, Vec<u32>, usize, usize, Vec<usize>);

fn state<S: StateManager>(v: &Sv<S>) -> State {
    let mut f = v.frontier().to_vec();
    f.sort_unstable();
    let ext = f.iter().map(|&a| v.ext_support(a)).collect();
    (
        v.prefix().to_vec(),
        v.status(),
        f,
        v.support(),
        v.complete_support(),
        ext,
    )
}

fn anti(o: &TimeOptions) -> TimeOptions {
    TimeOptions { min_span: 0, ..*o }
}

fn check_invariants<S: StateManager>(db: &SequenceDb, o: &TimeOptions, v: &Sv<S>) {
    let p = v.prefix().to_vec();
    let sup = |q: &[u32], o: &TimeOptions| {
        if q.is_empty() {
            db.n_seqs()
        } else {
            spm::support_with_time(db, q, o)
        }
    };
    assert_eq!(v.support(), sup(&p, &anti(o)), "support of {p:?}");
    let complete = if p.len() <= 1 {
        sup(&p, &anti(o))
    } else {
        sup(&p, o)
    };
    assert_eq!(v.complete_support(), complete, "complete support of {p:?}");
    for &a in v.frontier() {
        let mut q = p.clone();
        q.push(a);
        let s = sup(&q, &anti(o));
        assert!(s > 0, "unsupported candidate {a} after {p:?}");
        assert_eq!(v.ext_support(a), s, "ext support of {a} after {p:?}");
    }
    if v.is_terminated() {
        assert!(v.frontier().is_empty());
        assert!(
            p.is_empty() || v.complete_support() > 0,
            "ended without occurrence"
        );
    } else {
        assert!(!v.frontier().is_empty(), "unfixed with an empty frontier");
    }
}

fn walk<S: StateManager + Default>(db: &SequenceDb, o: TimeOptions, ops: &[(u8, u8, bool)]) {
    let mut sm = S::default();
    let mut v = Sv::<S>::timed(db, o, &mut sm).unwrap();
    let mut stack: Vec<State> = Vec::new();
    check_invariants(db, &o, &v);
    for &(kind, x, push) in ops {
        if push {
            stack.push(state(&v));
            sm.push();
        }
        let before = state(&v);
        let f = v.frontier().to_vec();
        let pick = |x: u8| {
            if f.is_empty() {
                u32::from(x) % 6
            } else {
                f[x as usize % f.len()]
            }
        };
        let r = match kind % 6 {
            0 | 1 => v.append(pick(x), &mut sm),
            2 | 3 => v.exclude_next(pick(x), &mut sm),
            4 => v.terminate(&mut sm),
            _ => v.forbid_terminate(&mut sm),
        };
        if r == PropagResult::Failure {
            match stack.pop() {
                Some(s) => {
                    sm.pop();
                    assert_eq!(state(&v), s, "restore after failure");
                }
                None => return,
            }
        } else if r == PropagResult::NoChange {
            assert_eq!(state(&v), before, "NoChange changed the state");
        }
        check_invariants(db, &o, &v);
        if kind >= 12 {
            if let Some(s) = stack.pop() {
                sm.pop();
                assert_eq!(state(&v), s, "restore");
                check_invariants(db, &o, &v);
            }
        }
    }
    while let Some(s) = stack.pop() {
        sm.pop();
        assert_eq!(state(&v), s, "final restore");
    }
}

fn arb_db() -> impl Strategy<Value = SequenceDb> {
    timed_sdb(1..=5, 0..=7)
}

fn arb_opts() -> impl Strategy<Value = TimeOptions> {
    time_opts(0..=4, 0..=3)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn random_walks(
        db in arb_db(),
        o in arb_opts(),
        ops in prop::collection::vec((0u8..14, any::<u8>(), any::<bool>()), 0..40),
    ) {
        walk::<TrailingStateManager>(&db, o, &ops);
        walk::<CopyingStateManager>(&db, o, &ops);
    }

    #[test]
    fn random_timed_patterns(db in arb_db(), o in arb_opts(), minsup in 0usize..4) {
        let l = db.len_seq_max();
        check(&db, o, minsup, l, false);
    }
}

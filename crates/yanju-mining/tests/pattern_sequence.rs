// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The sequence pattern variable `SequencePatternVar` and the sequence
//! constraints.
//! * domain and kernel invariants under random appends / refutations /
//!   terminations and restores, on both state managers (the per-depth
//!   frontiers are rewritten without a trail: this checks the LIFO
//!   argument);
//! * frequent sequential patterns (with their supports) equal a brute-force
//!   enumeration, with every consistency algorithm, both managers, every
//!   selector and both branch orders, and equal the native-variable
//!   `Ppic` / `Ppdc` / `PpMixed` solutions;
//! * `SequenceLength`, `PrefixAutomaton`, `SymbolCount` equal the brute
//!   force filtered by their definition.

mod fim_common;

use fim_common::{solver, Algo, ALGOS};
use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    CopyingStateManager, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager, VarId,
};
use yanju_mining::data::SequenceDb;
use yanju_mining::pattern::{
    add_sequence_var, post_min_support, post_prefix_automaton, post_sequence_length,
    post_symbol_count, sequence_of, Dfa, PatternBranching, PatternVar, Selector,
    SequencePatternVar, Status,
};
use yanju_mining::spm;

type Sv<S> = SequencePatternVar<S>;
type Row = (Vec<u32>, usize);

/// Every pattern occurring in some sequence (all distinct subsequences),
/// plus the empty pattern, with its support.
fn all_patterns(db: &SequenceDb) -> Vec<Row> {
    let mut set = BTreeSet::new();
    set.insert(vec![]);
    for s in db.sequences() {
        assert!(s.len() <= 12, "brute force over a sequence of {}", s.len());
        for mask in 1u32..(1 << s.len()) {
            let p: Vec<u32> = (0..s.len())
                .filter(|j| mask & (1 << j) != 0)
                .map(|j| s[j])
                .collect();
            set.insert(p);
        }
    }
    set.into_iter()
        .map(|p| {
            let sup = spm::support(db, &p);
            (p, sup)
        })
        .collect()
}

fn bf(db: &SequenceDb, minsup: usize, keep: &dyn Fn(&[u32]) -> bool) -> Vec<Row> {
    all_patterns(db)
        .into_iter()
        .filter(|(p, s)| *s >= minsup && keep(p))
        .collect()
}

/// Enumerate with a pattern-variable model; `build` posts the constraints.
fn run<S: StateManager + Default>(
    algo: Algo,
    selector: Selector,
    commit_first: bool,
    db: &SequenceDb,
    build: &dyn Fn(&mut Solver<S>, VarId),
) -> (Vec<Row>, u64, u64) {
    let mut s = solver::<S>(algo);
    let x = add_sequence_var(&mut s, db);
    build(&mut s, x);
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
        rows.push((sequence_of(store, x), v.support()));
        SearchControl::Continue
    });
    let n = rows.len();
    rows.sort();
    rows.dedup();
    assert_eq!(n, rows.len(), "a pattern was enumerated twice");
    (rows, r.stats.nodes, r.stats.backtracks)
}

fn selectors(db: &SequenceDb) -> Vec<Selector> {
    let mut order: Vec<u32> = (1..db.n_items() as u32).collect();
    order.reverse();
    vec![
        Selector::Smallest,
        Selector::Static(order),
        Selector::MinExtensionSupport,
        Selector::MaxExtensionSupport,
    ]
}

fn check_everywhere(
    db: &SequenceDb,
    want: &[Row],
    bt: &dyn Fn(&mut Solver<TrailingStateManager>, VarId),
    bc: &dyn Fn(&mut Solver<CopyingStateManager>, VarId),
) {
    for algo in ALGOS {
        for sel in selectors(db) {
            for commit_first in [true, false] {
                let t = run(algo, sel.clone(), commit_first, db, bt);
                assert_eq!(t.0, want, "Trailing {algo:?} {sel:?} {commit_first}");
                let c = run(algo, sel.clone(), commit_first, db, bc);
                assert_eq!(c.0, want, "Copying {algo:?} {sel:?} {commit_first}");
                assert_eq!((t.1, t.2), (c.1, c.2), "same tree on both managers");
            }
        }
    }
}

// ----------------------------------------------------------- frequent

fn check_frequent(db: &SequenceDb, minsup: usize) {
    let want = bf(db, minsup, &|_| true);
    check_everywhere(
        db,
        &want,
        &|s, x| post_min_support::<_, Sv<_>>(s, x, minsup),
        &|s, x| post_min_support::<_, Sv<_>>(s, x, minsup),
    );
    // The native-variable globals (non-empty patterns, bounded length).
    if minsup >= 1 && db.len_seq_max() >= 1 {
        let nonempty: BTreeSet<Vec<u32>> = want
            .iter()
            .map(|r| r.0.clone())
            .filter(|p| !p.is_empty())
            .collect();
        let l = db.len_seq_max();
        for kind in 0..3 {
            let mut s = Solver::<TrailingStateManager>::new();
            let vars = match kind {
                0 => spm::post_ppic(&mut s, l, minsup, db),
                1 => spm::post_ppdc(&mut s, l, minsup, db),
                _ => spm::post_ppmixed(&mut s, l, minsup, db),
            };
            let mut got = BTreeSet::new();
            s.solve_all_with(|st| {
                got.insert(spm::decode(st, &vars));
                SearchControl::Continue
            });
            assert_eq!(got, nonempty, "NV kind {kind}, minsup {minsup}");
        }
    }
}

const TEST_SPMF: [&[u32]; 4] = [
    &[1, 2, 4, 3, 2],
    &[2, 1, 1, 4, 3, 1, 2],
    &[1, 2, 4, 4, 2, 5, 3],
    &[1, 3, 3, 2],
];

fn fixture() -> SequenceDb {
    SequenceDb::new(TEST_SPMF.iter().map(|s| s.to_vec()).collect(), None).unwrap()
}

#[test]
fn frequent_fixture_every_minsup() {
    let db = fixture();
    for minsup in 0..=db.n_seqs() + 1 {
        check_frequent(&db, minsup);
    }
}

#[test]
fn oscar_counts() {
    // OscaR PPICTest: 27 patterns at minsup 2 (non-empty), 6 at minsup 3
    // ... on the cleaned database; the PV model mines the raw one, which
    // has the same frequent patterns.
    let db = fixture();
    let n = |m| bf(&db, m, &|p| !p.is_empty()).len();
    let (r2, _, _) = run::<TrailingStateManager>(
        Algo::Default,
        Selector::MaxExtensionSupport,
        true,
        &db,
        &|s, x| post_min_support::<_, Sv<_>>(s, x, 2),
    );
    assert_eq!(r2.len(), n(2) + 1);
    assert_eq!(n(2), 27);
}

#[test]
fn degenerate_databases() {
    for seqs in [
        vec![],
        vec![vec![]],
        vec![vec![], vec![2, 2], vec![]],
        vec![vec![3]],
    ] {
        let db = SequenceDb::new(seqs, None).unwrap();
        for minsup in 0..=3 {
            check_frequent(&db, minsup);
        }
    }
}

// -------------------------------------------------------- constraints

fn check_length(db: &SequenceDb, minsup: usize, lo: usize, hi: usize) {
    let want = bf(db, minsup, &|p| p.len() >= lo && p.len() <= hi);
    let b = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_sequence_length(s, x, lo, hi);
    };
    let c = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_sequence_length(s, x, lo, hi);
    };
    check_everywhere(db, &want, &b, &c);
}

fn check_count(db: &SequenceDb, minsup: usize, sym: u32, lo: usize, hi: usize) {
    let cnt = |p: &[u32]| p.iter().filter(|&&a| a == sym).count();
    let want = bf(db, minsup, &|p| cnt(p) >= lo && cnt(p) <= hi);
    let b = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_symbol_count(s, x, sym, lo, hi);
    };
    let c = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_symbol_count(s, x, sym, lo, hi);
    };
    check_everywhere(db, &want, &b, &c);
}

fn check_dfa(db: &SequenceDb, minsup: usize, dfa: &Dfa) {
    let want = bf(db, minsup, &|p| dfa.accepts(p));
    let (d1, d2) = (dfa.clone(), dfa.clone());
    let b = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_prefix_automaton(s, x, d1.clone());
    };
    let c = move |s: &mut Solver<_>, x| {
        post_min_support::<_, Sv<_>>(s, x, minsup);
        post_prefix_automaton(s, x, d2.clone());
    };
    check_everywhere(db, &want, &b, &c);
}

/// Small automata over symbols 0..6: starts with 1; even length; no two
/// equal consecutive symbols (states = last symbol); contains 2 then 3.
fn automata() -> Vec<Dfa> {
    let n = 6;
    let starts_with_1 = Dfa::new(2, n, 0, &[1], &{
        let mut t = vec![(0, 1, 1)];
        t.extend((1..n as u32).map(|a| (1, a, 1)));
        t
    })
    .unwrap();
    let even = Dfa::new(2, n, 0, &[0], &{
        let mut t = Vec::new();
        for a in 1..n as u32 {
            t.push((0, a, 1));
            t.push((1, a, 0));
        }
        t
    })
    .unwrap();
    let no_repeat = Dfa::new(n, n, 0, &(0..n as u32).collect::<Vec<_>>(), &{
        let mut t = Vec::new();
        for s in 0..n as u32 {
            for a in 1..n as u32 {
                if a != s {
                    t.push((s, a, a));
                }
            }
        }
        t
    })
    .unwrap();
    let two_then_three = Dfa::new(3, n, 0, &[2], &{
        let mut t = Vec::new();
        for a in 1..n as u32 {
            t.push((0, a, if a == 2 { 1 } else { 0 }));
            t.push((1, a, if a == 3 { 2 } else { 1 }));
            t.push((2, a, 2));
        }
        t
    })
    .unwrap();
    vec![starts_with_1, even, no_repeat, two_then_three]
}

#[test]
fn constraints_fixture() {
    let db = fixture();
    for minsup in [1, 2, 3] {
        for (lo, hi) in [(0, 0), (0, 1), (1, 1), (2, 3), (3, 7), (5, 9), (2, 1)] {
            check_length(&db, minsup, lo, hi);
        }
        for sym in [1, 2, 5, 9] {
            for (lo, hi) in [(0, 0), (1, 1), (1, 2), (2, 2), (0, 3), (3, 4)] {
                check_count(&db, minsup, sym, lo, hi);
            }
        }
        for dfa in automata() {
            check_dfa(&db, minsup, &dfa);
        }
    }
}

#[test]
fn dfa_basics() {
    let a = &automata();
    assert!(a[0].accepts(&[1, 4]) && !a[0].accepts(&[2, 1]) && !a[0].accepts(&[]));
    assert!(a[1].accepts(&[]) && a[1].accepts(&[3, 3]) && !a[1].accepts(&[3]));
    assert_eq!(a[3].min_steps_to_accepting(0), 2);
    assert_eq!(a[3].next(0, 9), Dfa::DEAD);
    assert!(Dfa::new(1, 2, 0, &[0], &[(0, 1, 0), (0, 1, 0)]).is_ok());
    assert!(Dfa::new(2, 2, 0, &[0], &[(0, 1, 0), (0, 1, 1)]).is_err());
    assert!(Dfa::new(1, 2, 0, &[3], &[]).is_err());
}

// ------------------------------------------------- domain random walks

/// Observable state: prefix, status, sorted frontier, support, and the
/// extension supports of the frontier.
type State = (Vec<u32>, Status, Vec<u32>, usize, Vec<usize>);

fn state<S: StateManager>(v: &Sv<S>) -> State {
    let mut f = v.frontier().to_vec();
    f.sort_unstable();
    let ext = f.iter().map(|&a| v.ext_support(a)).collect();
    (v.prefix().to_vec(), v.status(), f, v.support(), ext)
}

/// Invariants against the definitions: support of the prefix, frontier
/// symbols all supported with exact extension supports.
fn check_invariants<S: StateManager>(db: &SequenceDb, v: &Sv<S>, banned: &[(usize, u32)]) {
    let p = v.prefix().to_vec();
    for &(_, a) in banned {
        assert!(!v.is_candidate(a), "forbidden symbol {a} is a candidate");
    }
    assert_eq!(v.support(), spm::support(db, &p), "support of {p:?}");
    for &a in v.frontier() {
        let mut q = p.clone();
        q.push(a);
        let s = spm::support(db, &q);
        assert!(s > 0, "unsupported candidate {a} after {p:?}");
        assert_eq!(v.ext_support(a), s, "ext support of {a} after {p:?}");
        assert!(v.is_candidate(a));
    }
    if v.is_terminated() {
        assert!(v.frontier().is_empty());
    } else {
        assert!(!v.frontier().is_empty(), "unfixed with an empty frontier");
    }
}

fn walk<S: StateManager + Default>(db: &SequenceDb, ops: &[(u8, u8, bool)]) {
    let mut sm = S::default();
    let mut v = Sv::<S>::new(db, &mut sm);
    // A second variable over the same database must not interfere.
    let mut stack: Vec<State> = Vec::new();
    // Symbols forbidden everywhere, with the level they were forbidden at.
    let mut banned: Vec<(usize, u32)> = Vec::new();
    check_invariants(db, &v, &banned);
    for &(kind, x, push) in ops {
        if push {
            stack.push(state(&v));
            sm.push();
        }
        let before = state(&v);
        let r = match kind % 7 {
            0 | 1 => {
                let f = v.frontier().to_vec();
                if f.is_empty() {
                    v.append(u32::from(x) % 8, &mut sm)
                } else {
                    v.append(f[x as usize % f.len()], &mut sm)
                }
            }
            2 | 3 => {
                let f = v.frontier().to_vec();
                let a = if f.is_empty() {
                    u32::from(x)
                } else {
                    f[x as usize % f.len()]
                };
                v.exclude_next(a, &mut sm)
            }
            4 => v.terminate(&mut sm),
            5 => v.forbid_terminate(&mut sm),
            _ => {
                let a = u32::from(x) % 6;
                let r = v.forbid_everywhere(a, &mut sm);
                if r != PropagResult::Failure {
                    banned.push((sm.level(), a));
                }
                r
            }
        };
        if r == PropagResult::Failure {
            // A failed operation leaves the state as it was, except for an
            // exclusion emptying a forbidden frontier: restore if we can.
            if let Some(s) = stack.pop() {
                sm.pop();
                banned.retain(|&(l, _)| l <= sm.level());
                assert_eq!(state(&v), s, "restore after failure");
            } else {
                return;
            }
        } else if r == PropagResult::NoChange {
            assert_eq!(state(&v), before, "NoChange changed the state");
        }
        check_invariants(db, &v, &banned);
        if kind >= 12 {
            if let Some(s) = stack.pop() {
                sm.pop();
                banned.retain(|&(l, _)| l <= sm.level());
                assert_eq!(state(&v), s, "restore");
                check_invariants(db, &v, &banned);
            }
        }
    }
    while let Some(s) = stack.pop() {
        sm.pop();
        assert_eq!(state(&v), s, "final restore");
    }
}

fn arb_db() -> impl Strategy<Value = SequenceDb> {
    prop::collection::vec(prop::collection::vec(1u32..=4, 0..=7), 0..=5)
        .prop_map(|seqs| SequenceDb::new(seqs, None).unwrap())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn random_domain_walks(
        db in arb_db(),
        ops in prop::collection::vec((0u8..14, any::<u8>(), any::<bool>()), 0..40),
    ) {
        walk::<TrailingStateManager>(&db, &ops);
        walk::<CopyingStateManager>(&db, &ops);
    }

    #[test]
    fn random_frequent(db in arb_db(), minsup in 0usize..4) {
        check_frequent(&db, minsup);
    }

    #[test]
    fn random_constraints(
        db in arb_db(),
        minsup in 1usize..3,
        lo in 0usize..4,
        hi in 0usize..5,
        sym in 1u32..5,
        k in 0usize..4,
    ) {
        check_length(&db, minsup, lo, hi);
        check_count(&db, minsup, sym, lo.min(2), hi.min(3));
        check_dfa(&db, minsup, &automata()[k]);
    }
}

#[test]
fn length_forbids_termination_at_the_root() {
    // min length 1: the empty pattern is ruled out by the root fix-point,
    // not only once the variable terminates.
    let db = fixture();
    let mut s = Solver::<TrailingStateManager>::new();
    let x = add_sequence_var(&mut s, &db);
    post_sequence_length(&mut s, x, 1, 3);
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s.store().struct_var::<Sv<_>>(x).unwrap();
    assert_eq!(v.status(), Status::Forbidden);
    s.pop_node();
}

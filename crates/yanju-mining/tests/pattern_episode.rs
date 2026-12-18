// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Episode pattern variables (one long event sequence,
//! occurrences counted by start), plain and time-constrained.
//! * frequent episodes, with their supports, equal a brute force over
//!   `fem::support` / `fem::support_with_time` and the native-variable
//!   `EpisodeSupport` / `EpisodeSupportT` solutions, with every consistency
//!   algorithm, both managers, every selector and both branch orders;
//! * without time constraints the timed variable explores the plain one's
//!   tree;
//! * random domain walks: anti-monotone and complete supports and the
//!   extension supports match the definitions after every update and
//!   restore.

mod fim_common;

use fim_common::{solver, Algo, ALGOS};
use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{
    CopyingStateManager, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager,
};
use yanju_mining::data::EventSequence;
use yanju_mining::fem::{self, TimeOptions};
use yanju_mining::pattern::{
    add_episode_var, add_timed_episode_var, post_min_support, post_sequence_length, sequence_of,
    PatternBranching, PatternVar, Selector, SequencePatternVar, Status,
};

type Sv<S> = SequencePatternVar<S>;
type Row = (Vec<u32>, usize);

/// Every distinct subsequence of the event sequence (and the empty one).
fn subsequences(seq: &EventSequence) -> BTreeSet<Vec<u32>> {
    let s = seq.items();
    let mut set = BTreeSet::new();
    for mask in 0u32..(1 << s.len()) {
        set.insert(
            (0..s.len())
                .filter(|j| mask & (1 << j) != 0)
                .map(|j| s[j])
                .collect(),
        );
    }
    set
}

/// Support of `p`: the reference definitions, `seq.len()` for the empty
/// episode.
fn sup(seq: &EventSequence, p: &[u32], o: Option<&TimeOptions>) -> usize {
    match (p.is_empty(), o) {
        (true, _) => seq.len(),
        (false, None) => fem::support(seq, p),
        (false, Some(o)) => fem::support_with_time(seq, p, o),
    }
}

fn bf(seq: &EventSequence, o: Option<&TimeOptions>, minsup: usize, max_len: usize) -> Vec<Row> {
    subsequences(seq)
        .into_iter()
        .filter(|p| p.len() <= max_len)
        .filter_map(|p| {
            let s = sup(seq, &p, o);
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
    seq: &EventSequence,
    o: Option<TimeOptions>,
    minsup: usize,
    max_len: usize,
) -> (Vec<Row>, u64, u64) {
    let mut s = solver::<S>(algo);
    let x = match o {
        Some(o) => add_timed_episode_var(&mut s, seq, o),
        None => add_episode_var(&mut s, seq),
    };
    post_min_support::<_, Sv<_>>(&mut s, x, minsup);
    if max_len < seq.len() {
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
    assert_eq!(n, rows.len(), "an episode was enumerated twice");
    (rows, r.stats.nodes, r.stats.backtracks)
}

fn selectors() -> [Selector; 3] {
    [
        Selector::Smallest,
        Selector::MinExtensionSupport,
        Selector::MaxExtensionSupport,
    ]
}

fn check(seq: &EventSequence, o: Option<TimeOptions>, minsup: usize, max_len: usize, all: bool) {
    let want = bf(seq, o.as_ref(), minsup, max_len);
    let algos: &[Algo] = if all { &ALGOS } else { &ALGOS[..1] };
    for &algo in algos {
        for sel in selectors() {
            for commit_first in [true, false] {
                let t = run::<TrailingStateManager>(
                    algo,
                    sel.clone(),
                    commit_first,
                    seq,
                    o,
                    minsup,
                    max_len,
                );
                assert_eq!(t.0, want, "Trailing {algo:?} {sel:?} {commit_first} {o:?}");
                let c = run::<CopyingStateManager>(
                    algo,
                    sel.clone(),
                    commit_first,
                    seq,
                    o,
                    minsup,
                    max_len,
                );
                assert_eq!(c.0, want, "Copying {algo:?} {sel:?} {commit_first} {o:?}");
                assert_eq!((t.1, t.2), (c.1, c.2), "same tree on both managers");
            }
        }
    }
    // The native-variable globals (non-empty episodes of at most max_len).
    if minsup >= 1 && max_len >= 1 && !seq.is_empty() {
        let mut s = Solver::<TrailingStateManager>::new();
        let vars = match o {
            Some(o) => fem::post_episode_support_t(&mut s, max_len, minsup, seq, o),
            None => fem::post_episode_support(&mut s, max_len, minsup, seq),
        };
        let mut got = BTreeSet::new();
        s.solve_all_with(|st| {
            got.insert(fem::decode(st, &vars));
            SearchControl::Continue
        });
        let nonempty: BTreeSet<Vec<u32>> = want
            .iter()
            .map(|r| r.0.clone())
            .filter(|p| !p.is_empty())
            .collect();
        assert_eq!(got, nonempty, "NV episodes {o:?} minsup {minsup}");
    }
}

fn options() -> Vec<TimeOptions> {
    vec![
        TimeOptions::default(),
        TimeOptions::new(0, u64::MAX, 0, 1),
        TimeOptions::new(0, 3, 0, u64::MAX),
        TimeOptions::new(2, u64::MAX, 0, u64::MAX),
        TimeOptions::new(1, 10, 2, 7),
        TimeOptions::new(0, 0, 0, 0),
        TimeOptions::new(3, 5, 1, 3),
    ]
}

/// OscaR's `test.ubilog.name.time.txt` (A B C = 1 2 3).
fn ubilog() -> EventSequence {
    EventSequence::new(vec![1, 2, 1, 3, 2, 1, 2], Some(vec![1, 3, 5, 6, 7, 8, 14])).unwrap()
}

#[test]
fn ubilog_untimed() {
    let seq = ubilog();
    for minsup in 0..=4 {
        check(&seq, None, minsup, seq.len(), true);
    }
    check(&seq, None, 1, 3, false);
}

#[test]
fn ubilog_every_option() {
    let seq = ubilog();
    for o in options() {
        for minsup in 1..=3 {
            check(&seq, Some(o), minsup, seq.len(), minsup == 2);
        }
        check(&seq, Some(o), 0, seq.len(), false);
        check(&seq, Some(o), 1, 3, false);
    }
}

#[test]
fn oscar_ubilog_reference() {
    // OscaR's output test_ubilog_sols_1_1_10_2_7: minsup 1, L 10,
    // TimeOption(1, 10, 2, 7); our PV adds the empty episode.
    let seq = ubilog();
    let o = TimeOptions::new(1, 10, 2, 7);
    let got =
        run::<TrailingStateManager>(Algo::Default, Selector::Smallest, true, &seq, Some(o), 1, 7).0;
    let empty = (vec![], seq.len());
    assert!(got.contains(&empty));
    assert!(got.contains(&(vec![1, 2], 3)));
    assert!(got.contains(&(vec![1, 2, 3, 1], 1)));
    assert_eq!(got, bf(&seq, Some(&o), 1, 7));
}

#[test]
fn equal_timestamps() {
    let seq = EventSequence::new(vec![1, 2, 1, 3, 3, 2], Some(vec![5, 5, 5, 7, 7, 8])).unwrap();
    for o in [
        TimeOptions::new(0, 0, 0, 0),
        TimeOptions::new(0, 2, 0, 1),
        TimeOptions::new(1, 3, 0, 2),
    ] {
        for minsup in 1..=2 {
            check(&seq, Some(o), minsup, seq.len(), true);
        }
    }
}

#[test]
fn unconstrained_timed_equals_plain() {
    let seq = ubilog();
    for minsup in 0..=4 {
        for sel in selectors() {
            let t = run::<TrailingStateManager>(
                Algo::Default,
                sel.clone(),
                true,
                &seq,
                Some(TimeOptions::default()),
                minsup,
                7,
            );
            let p = run::<TrailingStateManager>(Algo::Default, sel, true, &seq, None, minsup, 7);
            assert_eq!(t, p, "minsup {minsup}");
        }
    }
}

#[test]
fn empty_sequence() {
    let seq = EventSequence::new(vec![], None).unwrap();
    let got =
        run::<TrailingStateManager>(Algo::Default, Selector::Smallest, true, &seq, None, 0, 0);
    assert_eq!(got.0, vec![(vec![], 0)]);
    let got =
        run::<TrailingStateManager>(Algo::Default, Selector::Smallest, true, &seq, None, 1, 0);
    assert!(got.0.is_empty());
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

fn check_invariants<S: StateManager>(seq: &EventSequence, o: Option<&TimeOptions>, v: &Sv<S>) {
    let anti = o.map(|o| TimeOptions { min_span: 0, ..*o });
    let p = v.prefix().to_vec();
    assert_eq!(v.support(), sup(seq, &p, anti.as_ref()), "support of {p:?}");
    let complete = if p.len() <= 1 {
        sup(seq, &p, anti.as_ref())
    } else {
        sup(seq, &p, o)
    };
    assert_eq!(v.complete_support(), complete, "complete support of {p:?}");
    for &a in v.frontier() {
        let mut q = p.clone();
        q.push(a);
        let s = sup(seq, &q, anti.as_ref());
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

fn walk<S: StateManager + Default>(
    seq: &EventSequence,
    o: Option<TimeOptions>,
    ops: &[(u8, u8, bool)],
) {
    let mut sm = S::default();
    let mut v = match o {
        Some(o) => Sv::<S>::timed_episode(seq, o, &mut sm),
        None => Sv::<S>::episode(seq, &mut sm),
    };
    assert!(v.is_episode());
    let mut stack: Vec<State> = Vec::new();
    check_invariants(seq, o.as_ref(), &v);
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
        let r = match kind % 7 {
            0..=2 => v.append(pick(x), &mut sm),
            3 => v.exclude_next(pick(x), &mut sm),
            4 => v.terminate(&mut sm),
            5 => v.forbid_terminate(&mut sm),
            _ => v.forbid_everywhere(pick(x), &mut sm),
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
        check_invariants(seq, o.as_ref(), &v);
        if kind >= 14 {
            if let Some(s) = stack.pop() {
                sm.pop();
                assert_eq!(state(&v), s, "restore");
                check_invariants(seq, o.as_ref(), &v);
            }
        }
    }
    while let Some(s) = stack.pop() {
        sm.pop();
        assert_eq!(state(&v), s, "final restore");
    }
}

fn arb_seq() -> impl Strategy<Value = EventSequence> {
    prop::collection::vec((1u32..=4, 0u64..=3), 0..=9).prop_map(|r| {
        let items = r.iter().map(|e| e.0).collect();
        let times = r
            .iter()
            .scan(0u64, |t, e| {
                *t += e.1;
                Some(*t)
            })
            .collect();
        EventSequence::new(items, Some(times)).unwrap()
    })
}

fn arb_opts() -> impl Strategy<Value = Option<TimeOptions>> {
    prop::option::of(
        (
            0u64..=4,
            0u64..=6,
            0u64..=3,
            0u64..=4,
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(
                |(min_span, dspan, min_gap, dgap, inf_span, inf_gap)| TimeOptions {
                    min_span,
                    max_span: if inf_span { u64::MAX } else { min_span + dspan },
                    min_gap,
                    max_gap: if inf_gap { u64::MAX } else { min_gap + dgap },
                },
            ),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn random_walks(
        seq in arb_seq(),
        o in arb_opts(),
        ops in prop::collection::vec((0u8..16, any::<u8>(), any::<bool>()), 0..40),
    ) {
        walk::<TrailingStateManager>(&seq, o, &ops);
        walk::<CopyingStateManager>(&seq, o, &ops);
    }

    #[test]
    fn random_episodes(seq in arb_seq(), o in arb_opts(), minsup in 0usize..4) {
        let l = seq.len();
        check(&seq, o, minsup, l, false);
    }
}

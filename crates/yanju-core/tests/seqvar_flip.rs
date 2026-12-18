// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The reversed view `Flip` (MaxiCP `CPSeqVarViewFlip`): every read through
//! the view is the mirror of the same read on the variable, and every
//! operation applied through the view, on random operation sequences,
//! leaves the variable exactly as the mirrored operation applied directly.

use proptest::prelude::*;
use yanju_core::seqvar::{SeqStatus, SeqStatus::*, SeqVar};
use yanju_core::{Flip, PropagResult, SeqView, SeqViewMut, TrailingStateManager};

type T = TrailingStateManager;
const N: usize = 9;
const START: u32 = 7;
const END: u32 = 8;

const STATUSES: [SeqStatus; 8] = [
    Required,
    Member,
    MemberOrdered,
    Possible,
    Excluded,
    NotExcluded,
    Insertable,
    InsertableRequired,
];

fn fresh() -> (T, SeqVar<T>) {
    let mut sm = T::default();
    let v = SeqVar::new(N, START, END, &mut sm);
    (sm, v)
}

fn fill(f: impl Fn(&mut [u32]) -> usize) -> Vec<u32> {
    let mut d = vec![0; N];
    let k = f(&mut d);
    d.truncate(k);
    d
}

fn sorted(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v
}

/// The flipped view reads as the mirror of the variable.
fn check_mirror(v: &SeqVar<T>) {
    let f = Flip(v);
    assert_eq!((f.start(), f.end()), (v.end(), v.start()));
    let mut members = v.members_ordered();
    members.reverse();
    assert_eq!(SeqView::members_ordered(&f), members);
    for x in 0..N as u32 {
        if v.is_node(x, Member) {
            assert_eq!(f.member_after(x), v.member_before(x));
            assert_eq!(f.member_before(x), v.member_after(x));
        }
        for s in STATUSES {
            assert_eq!(f.is_node(x, s), v.is_node(x, s));
            if s == MemberOrdered {
                // Ordered: the mirror of the original order.
                let mut p = fill(|d| v.fill_succ(x, d, s));
                p.reverse();
                assert_eq!(fill(|d| f.fill_pred(x, d, s)), p);
                let mut q = fill(|d| v.fill_pred(x, d, s));
                q.reverse();
                assert_eq!(fill(|d| f.fill_succ(x, d, s)), q);
            } else {
                assert_eq!(
                    sorted(fill(|d| f.fill_pred(x, d, s))),
                    sorted(fill(|d| v.fill_succ(x, d, s)))
                );
                assert_eq!(
                    sorted(fill(|d| f.fill_succ(x, d, s))),
                    sorted(fill(|d| v.fill_pred(x, d, s)))
                );
                assert_eq!(
                    sorted(fill(|d| f.fill_node(d, s))),
                    sorted(fill(|d| v.fill_node(d, s)))
                );
            }
        }
        assert_eq!((f.n_pred(x), f.n_succ(x)), (v.n_succ(x), v.n_pred(x)));
        assert_eq!(f.n_insert(x), v.n_insert(x));
        // Insertion after p in the view = before p in the variable.
        let ins: Vec<u32> = fill(|d| v.fill_insert(x, d))
            .into_iter()
            .map(|p| v.member_after(p))
            .collect();
        assert_eq!(sorted(fill(|d| f.fill_insert(x, d))), sorted(ins));
        for y in 0..N as u32 {
            assert_eq!(f.has_edge(x, y), v.has_edge(y, x));
            let direct =
                v.is_node(y, Member) && y != v.start() && v.has_insert(v.member_before(y), x);
            assert_eq!(f.has_insert(y, x), direct, "has_insert({y}, {x})");
        }
    }
    // Flipping twice is the identity.
    let ff = Flip(Flip(v));
    assert_eq!(SeqView::members_ordered(&ff), v.members_ordered());
}

/// Members in order, statuses, edges and insertion counts.
type State = (Vec<u32>, Vec<Vec<bool>>, Vec<Vec<bool>>, Vec<usize>);

/// The full observable state.
fn state(v: &SeqVar<T>) -> State {
    let status = (0..N as u32)
        .map(|x| STATUSES.iter().map(|&s| v.is_node(x, s)).collect())
        .collect();
    let edges = (0..N as u32)
        .map(|x| (0..N as u32).map(|y| v.has_edge(x, y)).collect())
        .collect();
    let ins = (0..N as u32).map(|x| v.n_insert(x)).collect();
    (v.members_ordered(), status, edges, ins)
}

#[derive(Clone, Debug)]
enum Op {
    Insert(u32, usize),
    Exclude(u32),
    Require(u32),
    NotBetween(u32, usize, usize),
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0..START, any::<usize>()).prop_map(|(x, i)| Op::Insert(x, i)),
        1 => (0..START).prop_map(Op::Exclude),
        1 => (0..START).prop_map(Op::Require),
        3 => (0..START, any::<usize>(), any::<usize>()).prop_map(|(x, i, j)| Op::NotBetween(x, i, j)),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn operations_through_the_view(ops in prop::collection::vec(arb_op(), 1..14)) {
        let (mut sa, mut a) = fresh();
        let (mut sb, mut b) = fresh();
        for op in ops {
            check_mirror(&a);
            let members = a.members_ordered();
            let (ra, rb) = match op {
                Op::Insert(x, i) => {
                    // Any member but the end as the predecessor (valid or not).
                    let p = members[i % (members.len() - 1)];
                    let q = a.member_after(p);
                    let ra = a.insert(p, x, &mut sa);
                    let rb = Flip(&mut b).insert(q, x, &mut sb);
                    (ra, rb)
                }
                Op::Exclude(x) => (a.exclude(x, &mut sa), Flip(&mut b).exclude(x, &mut sb)),
                Op::Require(x) => (a.require(x, &mut sa), Flip(&mut b).require(x, &mut sb)),
                Op::NotBetween(x, i, j) => {
                    let (i, j) = (i % members.len(), j % members.len());
                    let (p, q) = (members[i.min(j)], members[i.max(j)]);
                    let ra = a.not_between(p, x, q, &mut sa);
                    let rb = Flip(&mut b).not_between(q, x, p, &mut sb);
                    (ra, rb)
                }
            };
            prop_assert_eq!(ra, rb);
            if ra == PropagResult::Failure {
                break;
            }
            prop_assert_eq!(state(&a), state(&b));
        }
    }
}

#[test]
fn insertion_after_the_flipped_end_fails() {
    let (mut sm, mut v) = fresh();
    // The flipped end is the original start.
    assert_eq!(
        Flip(&mut v).insert(START, 0, &mut sm),
        PropagResult::Failure
    );
    // A non-member predecessor fails too.
    assert_eq!(Flip(&mut v).insert(1, 0, &mut sm), PropagResult::Failure);
    // Inserting after the flipped start (the original end) puts the node
    // just before the original end.
    assert_eq!(Flip(&mut v).insert(END, 0, &mut sm), PropagResult::Changed);
    assert_eq!(v.members_ordered(), vec![START, 0, END]);
}

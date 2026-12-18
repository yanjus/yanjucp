// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `SeqVar` (MaxiCP `CPSeqVarImpl`): the MaxiCP `CPSeqVarTest` cases on 12
//! nodes (start 10, end 11), on both state managers, and random operation
//! sequences checking the insertion counters and the restoration. MaxiCP:
//! <https://github.com/aia-uclouvain/maxicp>.

use proptest::prelude::*;
use yanju_core::seqvar::{SeqStatus::*, SeqVar};
use yanju_core::{
    CopyingStateManager, PropagResult, StateManager, StructVar, TrailingStateManager,
};

const N: usize = 12;
const START: u32 = 10;
const END: u32 = 11;

fn sorted(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v
}

fn inserts<S: StateManager>(v: &SeqVar<S>, node: u32) -> Vec<u32> {
    let mut d = vec![0; v.n_node()];
    let k = v.fill_insert(node, &mut d);
    d.truncate(k);
    sorted(d)
}

/// The insertion points of every node, recomputed from the edges.
fn expected_inserts<S: StateManager>(v: &SeqVar<S>, node: u32) -> Vec<u32> {
    if !v.is_node(node, Insertable) {
        return vec![];
    }
    let mut r: Vec<u32> = v
        .members_ordered()
        .into_iter()
        .filter(|&p| p != v.end() && v.has_edge(p, node) && v.has_edge(node, v.member_after(p)))
        .collect();
    r.sort_unstable();
    r
}

/// Counter and status invariants (MaxiCP `assertCounterInvariant` and the
/// derived checks of `assertSeqVar`).
fn check_invariants<S: StateManager>(v: &SeqVar<S>) {
    let n = v.n_node() as u32;
    let members = v.members_ordered();
    assert_eq!(members.first(), Some(&v.start()));
    assert_eq!(members.last(), Some(&v.end()));
    assert_eq!(members.len(), v.n_node_with(Member));
    for w in members.windows(2) {
        assert_eq!(v.member_after(w[0]), w[1]);
        assert_eq!(v.member_before(w[1]), w[0]);
        assert!(
            v.has_edge(w[0], w[1]),
            "consecutive members {w:?} without edge"
        );
    }
    for status in [
        Required,
        Member,
        Possible,
        Excluded,
        NotExcluded,
        Insertable,
        InsertableRequired,
    ] {
        let got = sorted(v.nodes(status));
        let want: Vec<u32> = (0..n).filter(|&i| v.is_node(i, status)).collect();
        assert_eq!(got, want, "{status:?}");
        assert_eq!(v.n_node_with(status), want.len(), "{status:?} count");
    }
    for i in 0..n {
        let member = v.is_node(i, Member);
        assert!(!member || v.is_node(i, Required));
        assert_eq!(v.is_node(i, Insertable), !member && !v.is_node(i, Excluded));
        let e = expected_inserts(v, i);
        assert_eq!(inserts(v, i), e, "inserts of {i}");
        assert_eq!(v.n_insert(i), e.len(), "insert counter of {i}");
        for j in 0..n {
            let mut d = vec![0; N.max(v.n_node())];
            let k = v.fill_succ(i, &mut d, NotExcluded);
            assert_eq!(d[..k].contains(&j), v.has_edge(i, j));
            if v.is_node(i, Excluded) || v.is_node(j, Excluded) {
                assert!(!v.has_edge(i, j), "edge {i} -> {j} with an excluded end");
            }
        }
        if v.is_node(i, Insertable) && v.is_node(i, Required) {
            assert!(v.n_insert(i) >= 1, "required node {i} without insertion");
        }
    }
    let fixed = v.n_node_with(Possible) == 0 && v.n_node_with(InsertableRequired) == 0;
    assert_eq!(StructVar::is_fixed(v), fixed);
}

/// MaxiCP `assertSeqVar(member, required, possible, excluded, inserts)`.
fn assert_seq<S: StateManager>(
    v: &SeqVar<S>,
    member: &[u32],
    required: Option<&[u32]>,
    possible: &[u32],
    excluded: &[u32],
    preds: Option<&[&[u32]]>,
) {
    assert_eq!(v.members_ordered(), member);
    let req = required.unwrap_or(member);
    assert_eq!(sorted(v.nodes(Required)), sorted(req.to_vec()));
    assert_eq!(sorted(v.nodes(Possible)), sorted(possible.to_vec()));
    assert_eq!(sorted(v.nodes(Excluded)), sorted(excluded.to_vec()));
    if let Some(p) = preds {
        for (i, want) in p.iter().enumerate() {
            assert_eq!(
                inserts(v, i as u32),
                sorted(want.to_vec()),
                "inserts of {i}"
            );
        }
    }
    check_invariants(v);
}

fn fresh<S: StateManager + Default>() -> (S, SeqVar<S>) {
    let mut sm = S::default();
    let v = SeqVar::new(N, START, END, &mut sm);
    (sm, v)
}

const S0: u32 = START;

macro_rules! both {
    ($($name:ident),*) => {
        mod trailing { $( #[test] fn $name() { super::$name::<yanju_core::TrailingStateManager>(); } )* }
        mod copying { $( #[test] fn $name() { super::$name::<yanju_core::CopyingStateManager>(); } )* }
    };
}

both!(
    constructor,
    insert,
    exclude,
    not_between,
    remove_not_between_following,
    remove_all_insert_means_exclude,
    exclude_and_insert,
    insert_and_remove_edge,
    require,
    maintain_counter,
    double_operations,
    inconsistencies,
    not_between_ignored,
    not_between_excluding_required_node,
    decisions
);

fn constructor<S: StateManager + Default>() {
    let (_sm, v) = fresh::<S>();
    let all: Vec<u32> = (0..10).collect();
    let p: Vec<&[u32]> = (0..10)
        .map(|_| &[S0][..])
        .chain([&[][..], &[][..]])
        .collect();
    assert_seq(&v, &[START, END], None, &all, &[], Some(&p));
    assert!(!StructVar::is_fixed(&v));
}

fn insert<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    sm.push();
    assert_eq!(v.insert(START, 0, &mut sm), PropagResult::Changed);
    assert_eq!(v.member_after(START), 0);
    assert_eq!(v.member_before(END), 0);
    assert!(!v.has_edge(START, END));
    assert!(v.is_node(0, Member) && v.is_node(2, Insertable));
    assert!(v.has_edge(0, 2) && v.has_edge(2, END) && v.has_insert(0, 2));
    v.insert(0, 2, &mut sm);
    assert!(!v.has_edge(0, END) && !v.has_edge(START, 2) && !v.has_edge(2, 0));
    let a: &[u32] = &[0, 2, S0];
    let p1: [&[u32]; 12] = [&[], a, &[], a, a, a, a, a, a, a, &[], &[]];
    let m1 = [START, 0, 2, END];
    let pos1 = [1, 3, 4, 5, 6, 7, 8, 9];
    assert_seq(&v, &m1, None, &pos1, &[], Some(&p1));
    sm.push();
    v.insert(START, 5, &mut sm);
    assert!(!v.has_edge(START, 0) && !v.has_edge(5, 2) && !v.has_edge(5, END));
    v.insert(2, 7, &mut sm);
    assert!(!v.has_edge(2, END) && !v.has_edge(START, 7) && !v.has_edge(5, 7) && !v.has_edge(0, 7));
    let b: &[u32] = &[S0, 5, 0, 2, 7];
    let p2: [&[u32]; 12] = [&[], b, &[], b, b, &[], b, &[], b, b, &[], &[]];
    let m2 = [START, 5, 0, 2, 7, END];
    let pos2 = [1, 3, 4, 6, 8, 9];
    assert_seq(&v, &m2, None, &pos2, &[], Some(&p2));
    sm.push();
    for (p, x) in [(START, 1), (7, 9), (2, 6), (1, 8), (8, 3), (2, 4)] {
        assert_eq!(v.insert(p, x, &mut sm), PropagResult::Changed);
    }
    let m3 = [START, 1, 8, 3, 5, 0, 2, 4, 6, 7, 9, END];
    let none: [&[u32]; 12] = [&[]; 12];
    assert_seq(&v, &m3, None, &[], &[], Some(&none));
    assert!(StructVar::is_fixed(&v));
    sm.pop();
    assert_seq(&v, &m2, None, &pos2, &[], Some(&p2));
    sm.pop();
    assert_seq(&v, &m1, None, &pos1, &[], Some(&p1));
}

fn exclude<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    v.exclude(8, &mut sm);
    let m = [START, END];
    let pos1 = [0, 1, 2, 3, 4, 5, 6, 7, 9];
    assert_seq(&v, &m, None, &pos1, &[8], None);
    sm.push();
    v.exclude(2, &mut sm);
    v.exclude(0, &mut sm);
    let pos2 = [1, 3, 4, 5, 6, 7, 9];
    assert_seq(&v, &m, None, &pos2, &[8, 2, 0], None);
    sm.push();
    for x in [1, 9, 4, 5, 7, 6, 3] {
        v.exclude(x, &mut sm);
    }
    assert_seq(&v, &m, None, &[], &[8, 2, 0, 1, 3, 4, 5, 6, 7, 9], None);
    assert!(StructVar::is_fixed(&v));
    sm.pop();
    assert_seq(&v, &m, None, &pos2, &[8, 2, 0], None);
    sm.pop();
    assert_seq(&v, &m, None, &pos1, &[8], None);
}

fn not_between<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    let after = |v: &SeqVar<S>, p| v.member_after(p);
    let nb = |v: &mut SeqVar<S>, sm: &mut S, p, x| {
        let q = after(v, p);
        v.not_between(p, x, q, sm)
    };
    nb(&mut v, &mut sm, START, 2);
    nb(&mut v, &mut sm, START, 4);
    let s: &[u32] = &[S0];
    let p1: [&[u32]; 12] = [s, s, &[], s, &[], s, s, s, s, s, &[], &[]];
    let m1 = [START, END];
    let pos1 = [0, 1, 3, 5, 6, 7, 8, 9];
    assert_seq(&v, &m1, None, &pos1, &[2, 4], Some(&p1));
    sm.push();
    v.insert(START, 6, &mut sm);
    nb(&mut v, &mut sm, START, 3);
    nb(&mut v, &mut sm, START, 7);
    nb(&mut v, &mut sm, 6, 8);
    let both: &[u32] = &[S0, 6];
    let p2: [&[u32]; 12] = [
        both,
        both,
        &[],
        &[6],
        &[],
        both,
        &[],
        &[6],
        s,
        both,
        &[],
        &[],
    ];
    let m2 = [START, 6, END];
    let pos2 = [0, 1, 3, 5, 7, 8, 9];
    assert_seq(&v, &m2, None, &pos2, &[2, 4], Some(&p2));
    sm.push();
    for (p, x) in [(6, 5), (START, 5), (START, 8), (START, 1), (6, 0)] {
        nb(&mut v, &mut sm, p, x);
    }
    let p3: [&[u32]; 12] = [s, &[6], &[], &[6], &[], &[], &[], &[6], &[], both, &[], &[]];
    assert_seq(&v, &m2, None, &[0, 1, 3, 7, 9], &[2, 4, 8, 5], Some(&p3));
    sm.pop();
    assert_seq(&v, &m2, None, &pos2, &[2, 4], Some(&p2));
    sm.pop();
    assert_seq(&v, &m1, None, &pos1, &[2, 4], Some(&p1));
}

fn remove_not_between_following<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    v.insert(START, 1, &mut sm);
    v.insert(1, 2, &mut sm);
    v.insert(2, 3, &mut sm);
    assert_eq!(v.not_between(1, 4, 3, &mut sm), PropagResult::Changed);
    let a: &[u32] = &[S0, 1, 2, 3];
    let p: [&[u32]; 12] = [a, &[], &[], &[], &[S0, 3], a, a, a, a, a, &[], &[]];
    assert_seq(
        &v,
        &[START, 1, 2, 3, END],
        None,
        &[0, 4, 5, 6, 7, 8, 9],
        &[],
        Some(&p),
    );
}

fn remove_all_insert_means_exclude<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    for (p, x) in [(START, 0), (0, 1), (1, 2), (2, 3), (3, 4)] {
        v.insert(p, x, &mut sm);
    }
    let m = [START, 0, 1, 2, 3, 4, END];
    for (node, excluded) in [(5u32, vec![5u32]), (6, vec![5, 6])] {
        for (i, &p) in m[..m.len() - 1].iter().enumerate() {
            let q = v.member_after(p);
            v.not_between(p, node, q, &mut sm);
            if i < m.len() - 2 {
                let want: Vec<u32> = sorted(m[i + 1..m.len() - 1].to_vec());
                assert_eq!(inserts(&v, node), want);
                assert!(!v.is_node(node, Excluded));
            }
        }
        assert!(v.is_node(node, Excluded));
        let possible: Vec<u32> = (5..10).filter(|x| !excluded.contains(x)).collect();
        assert_seq(&v, &m, None, &possible, &excluded, None);
    }
}

fn exclude_and_insert<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    v.insert(START, 0, &mut sm);
    v.insert(0, 2, &mut sm);
    v.exclude(5, &mut sm);
    let m1 = [START, 0, 2, END];
    assert_seq(&v, &m1, None, &[1, 3, 4, 6, 7, 8, 9], &[5], None);
    sm.push();
    v.insert(0, 4, &mut sm);
    v.insert(START, 9, &mut sm);
    v.exclude(7, &mut sm);
    let m2 = [START, 9, 0, 4, 2, END];
    assert_seq(&v, &m2, None, &[1, 3, 6, 8], &[5, 7], None);
    sm.push();
    v.insert(4, 3, &mut sm);
    v.exclude(6, &mut sm);
    v.insert(2, 1, &mut sm);
    assert_seq(
        &v,
        &[START, 9, 0, 4, 3, 2, 1, END],
        None,
        &[8],
        &[5, 7, 6],
        None,
    );
    sm.pop();
    assert_seq(&v, &m2, None, &[1, 3, 6, 8], &[5, 7], None);
    sm.pop();
    assert_seq(&v, &m1, None, &[1, 3, 4, 6, 7, 8, 9], &[5], None);
}

fn insert_and_remove_edge<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    v.insert(START, 0, &mut sm);
    v.insert(0, 2, &mut sm);
    for (p, x) in [(0, 5), (START, 7), (2, 8), (0, 3)] {
        let q = v.member_after(p);
        v.not_between(p, x, q, &mut sm);
    }
    let a: &[u32] = &[S0, 0, 2];
    let b: &[u32] = &[S0, 2];
    let p: [&[u32]; 12] = [&[], a, &[], b, a, b, a, &[0, 2], &[S0, 0], a, &[], &[]];
    assert_seq(
        &v,
        &[START, 0, 2, END],
        None,
        &[1, 3, 4, 5, 6, 7, 8, 9],
        &[],
        Some(&p),
    );
}

fn require<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    let all: Vec<u32> = (0..10).collect();
    assert_seq(&v, &[START, END], None, &all, &[], None);
    sm.push();
    v.require(7, &mut sm); // a single insertion point: inserted
    let m = [START, 7, END];
    assert_seq(
        &v,
        &m,
        Some(&[START, END, 7]),
        &[0, 1, 2, 3, 4, 5, 6, 8, 9],
        &[],
        None,
    );
    sm.push();
    for x in [3, 0, 1] {
        v.require(x, &mut sm);
    }
    let r1 = [START, END, 7, 3, 0, 1];
    assert_seq(&v, &m, Some(&r1), &[2, 4, 5, 6, 8, 9], &[], None);
    sm.push();
    for x in [4, 5, 9, 2, 6, 8] {
        v.require(x, &mut sm);
    }
    let r3 = [START, END, 7, 3, 0, 1, 4, 5, 9, 2, 6, 8];
    assert_seq(&v, &m, Some(&r3), &[], &[], None);
    assert!(!StructVar::is_fixed(&v));
    sm.pop();
    assert_seq(&v, &m, Some(&r1), &[2, 4, 5, 6, 8, 9], &[], None);
    sm.pop();
    assert_seq(
        &v,
        &m,
        Some(&[START, END, 7]),
        &[0, 1, 2, 3, 4, 5, 6, 8, 9],
        &[],
        None,
    );
    sm.pop();
    assert_seq(&v, &[START, END], None, &all, &[], None);
}

fn maintain_counter<S: StateManager + Default>() {
    let mut sm = S::default();
    let mut v = SeqVar::new(5, 0, 3, &mut sm);
    v.insert(0, 1, &mut sm); // 0 -> 1 -> 3
    assert_eq!(v.n_insert(4), 2);
    v.insert(1, 2, &mut sm); // 0 -> 1 -> 2 -> 3
    assert_eq!(inserts(&v, 4), vec![0, 1, 2]);
    assert_eq!(v.n_insert(4), 3);
    let q = v.member_after(1);
    v.not_between(1, 4, q, &mut sm);
    assert_eq!(inserts(&v, 4), vec![0, 2]);
    let q = v.member_after(2);
    v.not_between(2, 4, q, &mut sm);
    assert_eq!(inserts(&v, 4), vec![0]);
    assert_eq!(v.n_insert(4), 1);
}

fn double_operations<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    assert_eq!(v.insert(START, 8, &mut sm), PropagResult::Changed);
    assert_eq!(v.insert(START, 8, &mut sm), PropagResult::NoChange);
    assert_eq!(v.require(8, &mut sm), PropagResult::NoChange);
    assert_eq!(v.exclude(4, &mut sm), PropagResult::Changed);
    assert_eq!(v.exclude(4, &mut sm), PropagResult::NoChange);
    assert_eq!(v.require(5, &mut sm), PropagResult::Changed);
    assert_eq!(v.require(5, &mut sm), PropagResult::NoChange);
    check_invariants(&v);
}

fn inconsistencies<S: StateManager + Default>() {
    type Op<S> = fn(&mut SeqVar<S>, &mut S) -> PropagResult;
    let cases: Vec<(&str, Op<S>, Op<S>)> = vec![
        (
            "insert out of order (MaxiCP: illegal argument)",
            |v, sm| {
                v.insert(START, 4, sm);
                v.insert(START, 8, sm)
            },
            |v, sm| v.insert(4, 8, sm),
        ),
        (
            "exclude then insert",
            |v, sm| v.exclude(8, sm),
            |v, sm| v.insert(START, 8, sm),
        ),
        (
            "insert then exclude",
            |v, sm| v.insert(START, 8, sm),
            |v, sm| v.exclude(8, sm),
        ),
        (
            "insert after a non-member",
            |_, _| PropagResult::NoChange,
            |v, sm| v.insert(2, 8, sm),
        ),
        (
            "insert after end",
            |_, _| PropagResult::NoChange,
            |v, sm| v.insert(END, 8, sm),
        ),
        (
            "insert on a removed edge",
            |v, sm| {
                let q = v.member_after(START);
                v.not_between(START, 8, q, sm);
                // 8 is excluded (no insertion left)
                PropagResult::Changed
            },
            |v, sm| v.insert(START, 8, sm),
        ),
        (
            "require then exclude",
            |v, sm| v.require(8, sm),
            |v, sm| v.exclude(8, sm),
        ),
        (
            "exclude then require",
            |v, sm| v.exclude(8, sm),
            |v, sm| v.require(8, sm),
        ),
        (
            "exclude start",
            |_, _| PropagResult::NoChange,
            |v, sm| v.exclude(START, sm),
        ),
    ];
    for (name, setup, op) in cases {
        let (mut sm, mut v) = fresh::<S>();
        assert_ne!(
            setup(&mut v, &mut sm),
            PropagResult::Failure,
            "{name}: setup"
        );
        assert_eq!(op(&mut v, &mut sm), PropagResult::Failure, "{name}");
    }
}

fn not_between_ignored<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    assert_eq!(
        v.not_between(START, END, END, &mut sm),
        PropagResult::NoChange
    );
    v.insert(START, 1, &mut sm);
    v.insert(1, 2, &mut sm);
    v.insert(2, 3, &mut sm);
    for (p, x, q) in [(START, 1, 1), (1, 2, 2), (2, 3, 3)] {
        sm.push();
        assert_eq!(v.not_between(p, x, q, &mut sm), PropagResult::NoChange);
        sm.pop();
    }
    // A member between the two endpoints.
    assert_eq!(v.not_between(START, 2, 3, &mut sm), PropagResult::Failure);
}

fn not_between_excluding_required_node<S: StateManager + Default>() {
    let (mut sm, mut v) = fresh::<S>();
    v.insert(START, 1, &mut sm);
    v.require(2, &mut sm);
    assert_eq!(v.not_between(START, 2, END, &mut sm), PropagResult::Failure);
}

fn decisions<S: StateManager + Default>() {
    use yanju_core::seqvar::{OP_INSERT, OP_REQUIRE};
    let (mut sm, mut v) = fresh::<S>();
    let a = SeqVar::<S>::insert_arg(START, 3);
    assert_eq!(SeqVar::<S>::split_insert_arg(a), Some((START, 3)));
    assert_eq!(v.apply(OP_INSERT, a, true, &mut sm), PropagResult::Changed);
    assert_eq!(v.members_ordered(), vec![START, 3, END]);
    let b = SeqVar::<S>::insert_arg(3, 4);
    assert_eq!(v.apply(OP_INSERT, b, false, &mut sm), PropagResult::Changed);
    assert!(!v.has_insert(3, 4));
    assert_eq!(
        v.apply(OP_REQUIRE, 5, false, &mut sm),
        PropagResult::Changed
    );
    assert!(v.is_node(5, Excluded));
    assert_eq!(v.apply(OP_REQUIRE, 6, true, &mut sm), PropagResult::Changed);
    assert!(v.is_node(6, Required));
    assert_eq!(
        v.apply(OP_REQUIRE, 99, true, &mut sm),
        PropagResult::Failure
    );
    assert_eq!(v.apply(7, 0, true, &mut sm), PropagResult::Failure);
    check_invariants(&v);
}

// ------------------------------------------------------------ random

type Snapshot = (
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<Vec<u32>>,
    Vec<Vec<u32>>,
);

fn snapshot<S: StateManager>(v: &SeqVar<S>) -> Snapshot {
    let n = v.n_node() as u32;
    let edges = (0..n)
        .map(|i| (0..n).filter(|&j| v.has_edge(i, j)).collect())
        .collect();
    (
        v.members_ordered(),
        sorted(v.nodes(Required)),
        sorted(v.nodes(Possible)),
        sorted(v.nodes(Excluded)),
        (0..n).map(|i| inserts(v, i)).collect(),
        edges,
    )
}

fn walk<S: StateManager + Default>(n: usize, ops: &[(u8, u16, u16, bool)]) {
    let mut sm = S::default();
    let (start, end) = (n as u32 - 2, n as u32 - 1);
    let mut v = SeqVar::new(n, start, end, &mut sm);
    let mut stack: Vec<Snapshot> = Vec::new();
    check_invariants(&v);
    for &(kind, a, b, push) in ops {
        if push {
            stack.push(snapshot(&v));
            sm.push();
        }
        let before = snapshot(&v);
        let insertable = v.nodes(Insertable);
        let members = v.members_ordered();
        let r = if insertable.is_empty() {
            PropagResult::NoChange
        } else {
            let x = insertable[a as usize % insertable.len()];
            let ins = inserts(&v, x);
            match kind % 5 {
                0 | 1 if !ins.is_empty() => v.insert(ins[b as usize % ins.len()], x, &mut sm),
                2 => {
                    let p = members[b as usize % (members.len() - 1)];
                    let span = 1 + (a as usize / 7) % 3;
                    let i = members.iter().position(|&m| m == p).unwrap();
                    let q = members[(i + span).min(members.len() - 1)];
                    v.not_between(p, x, q, &mut sm)
                }
                3 => v.exclude(x, &mut sm),
                _ => v.require(x, &mut sm),
            }
        };
        match r {
            PropagResult::Failure => match stack.pop() {
                Some(s) => {
                    sm.pop();
                    assert_eq!(snapshot(&v), s, "restore after failure");
                }
                None => return,
            },
            PropagResult::NoChange => {
                assert_eq!(snapshot(&v), before, "NoChange changed the domain")
            }
            PropagResult::Changed => assert_ne!(snapshot(&v), before, "Changed without change"),
        }
        check_invariants(&v);
        if kind >= 12 {
            if let Some(s) = stack.pop() {
                sm.pop();
                assert_eq!(snapshot(&v), s, "restore");
                check_invariants(&v);
            }
        }
    }
    while let Some(s) = stack.pop() {
        sm.pop();
        assert_eq!(snapshot(&v), s, "final restore");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn random_operations(
        n in 2usize..=10,
        ops in prop::collection::vec((0u8..15, any::<u16>(), any::<u16>(), any::<bool>()), 0..60),
    ) {
        walk::<TrailingStateManager>(n, &ops);
        walk::<CopyingStateManager>(n, &ops);
    }
}

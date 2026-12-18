// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Precedence`, `SubSequence`, `relaxed_sequence` and `Cumulative` over
//! `SeqVar`
//! against brute force: on random small instances (root statuses, several
//! constraints), the search finds exactly the sequences (or pairs of
//! sequences) that satisfy the constraints, each once, with the same tree on
//! both state managers; the root fix-point leaves no filtering rule able to
//! fire.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::seqvar::{SeqStatus::*, SeqVar};
use yanju_core::variables::{PropId, VarId};
use yanju_core::{
    CopyingStateManager, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager,
};
use yanju_propagators::seqvar::{
    add_cumulative, add_seq_var, relaxed_sequence, Precedence, SubSequence, VisitOnce,
};
use yanju_search::SeqFirstFail;

/// Root statuses of the inner nodes `0..n-2` (start `n-2`, end `n-1`).
#[derive(Clone, Debug, Default)]
struct Roots {
    required: Vec<u32>,
    excluded: Vec<u32>,
    /// Inserted in this order before the end, before `required` applies.
    inserted: Vec<u32>,
}

impl Roots {
    fn from_codes(codes: &[u8]) -> Self {
        let pick = |c| {
            (0..codes.len() as u32)
                .filter(|&i| codes[i as usize] == c)
                .collect()
        };
        Roots {
            required: pick(0),
            excluded: pick(1),
            inserted: pick(2),
        }
    }

    fn apply<S: StateManager>(&self, v: &mut SeqVar<S>, sm: &mut S) -> bool {
        for &i in &self.inserted {
            let p = v.member_before(v.end());
            if v.insert(p, i, sm) == PropagResult::Failure {
                return false;
            }
        }
        for &r in &self.required {
            if v.require(r, sm) == PropagResult::Failure {
                return false;
            }
        }
        for &e in &self.excluded {
            if v.exclude(e, sm) == PropagResult::Failure {
                return false;
            }
        }
        true
    }

    /// Every sequence `start, .., end` allowed by the statuses.
    fn sequences(&self, n: usize) -> Vec<Vec<u32>> {
        fn rec(
            r: &Roots,
            n: usize,
            cur: &mut Vec<u32>,
            used: &mut [bool],
            out: &mut Vec<Vec<u32>>,
        ) {
            if r.required
                .iter()
                .chain(&r.inserted)
                .all(|&x| used[x as usize])
            {
                let mut s = cur.clone();
                s.push(n as u32 - 1);
                out.push(s);
            }
            for x in 0..n as u32 - 2 {
                if !used[x as usize] && !r.excluded.contains(&x) {
                    used[x as usize] = true;
                    cur.push(x);
                    rec(r, n, cur, used, out);
                    cur.pop();
                    used[x as usize] = false;
                }
            }
        }
        let mut out = Vec::new();
        rec(
            self,
            n,
            &mut vec![n as u32 - 2],
            &mut vec![false; n],
            &mut out,
        );
        out.retain(|s| in_order(s, &self.inserted));
        out
    }
}

/// The nodes of `order` present in `s` appear in that order.
fn in_order(s: &[u32], order: &[u32]) -> bool {
    let pos: Vec<usize> = order
        .iter()
        .filter_map(|x| s.iter().position(|y| y == x))
        .collect();
    pos.windows(2).all(|w| w[0] < w[1])
}

/// `sub` is a subsequence of `main`.
fn is_subsequence(sub: &[u32], main: &[u32]) -> bool {
    let mut it = main.iter();
    sub.iter().all(|x| it.any(|y| y == x))
}

type Post<'a, S> = dyn Fn(&mut Solver<S>, &[VarId]) -> bool + 'a;

/// All solutions (members of each sequence variable) and the node count.
fn solve<S: StateManager + Default>(
    n: usize,
    roots: &[Roots],
    post: &Post<'_, S>,
) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
    let mut s = Solver::<S>::new();
    let xs: Vec<VarId> = roots
        .iter()
        .map(|_| add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1))
        .collect();
    for (r, &x) in roots.iter().zip(&xs) {
        let (sm, store) = s.parts_mut();
        if !r.apply(store.struct_var_mut::<SeqVar<S>>(x).unwrap(), sm) {
            return None;
        }
    }
    if !post(&mut s, &xs) {
        return None;
    }
    s.set_branching(SeqFirstFail::new(xs.clone()));
    let mut sols = Vec::new();
    let r = s.solve_all_with(|st| {
        sols.push(
            xs.iter()
                .map(|&x| {
                    let v = st.struct_var::<SeqVar<S>>(x).unwrap();
                    assert!(StructVar::is_fixed(v));
                    v.members_ordered()
                })
                .collect(),
        );
        SearchControl::Continue
    });
    Some((sols, r.stats.nodes))
}

fn pid<S: StateManager>(s: &Solver<S>) -> PropId {
    PropId(s.constraint_scopes().count() as u32)
}

/// After the root fix-point, no precedence rule fires (from the
/// definition): members of `order` in order, insertable nodes between the
/// members around them, required nodes bounding the others.
fn check_precedence_fixpoint(n: usize, roots: &Roots, orders: &[(Vec<u32>, bool)]) {
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let x = add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1);
    {
        let (sm, store) = s.parts_mut();
        if !roots.apply(store.struct_var_mut::<SeqVar<T>>(x).unwrap(), sm) {
            return;
        }
    }
    for (o, t) in orders {
        let p = Precedence::new(pid(&s), x, o.clone(), *t);
        s.add_constraint(p);
    }
    s.push_node();
    if s.propagate() == PropagResult::Failure {
        return;
    }
    let v = s.store().struct_var::<SeqVar<T>>(x).unwrap();
    let members = v.members_ordered();
    let pos = |m: u32| members.iter().position(|&y| y == m).unwrap();
    let mut pts = vec![0; n];
    for (order, together) in orders {
        if *together {
            let req = order.iter().any(|&y| v.is_node(y, Required));
            let exc = order.iter().any(|&y| v.is_node(y, Excluded));
            assert!(!req || order.iter().all(|&y| v.is_node(y, Required)));
            assert!(!exc || order.iter().all(|&y| v.is_node(y, Excluded)));
        }
        assert!(in_order(&members, order), "{order:?} in {members:?}");
        if order.iter().filter(|&&y| v.is_node(y, NotExcluded)).count() <= 1 {
            continue;
        }
        for (i, &node) in order.iter().enumerate() {
            if !v.is_node(node, Insertable) {
                continue;
            }
            let k = v.fill_insert(node, &mut pts);
            // Members of order before / after node in order bound its
            // insertions.
            let lo = order[..i]
                .iter()
                .filter(|&&y| v.is_node(y, Member))
                .map(|&y| pos(y))
                .max();
            let hi = order[i + 1..]
                .iter()
                .filter(|&&y| v.is_node(y, Member))
                .map(|&y| pos(y))
                .min();
            for &p in &pts[..k] {
                if let Some(lo) = lo {
                    assert!(pos(p) >= lo, "{node} after {p}, before member of {order:?}");
                }
                if let Some(hi) = hi {
                    assert!(pos(p) < hi, "{node} after {p}, past member of {order:?}");
                }
            }
            let bounding = v.is_node(node, Required) || *together;
            if !bounding {
                continue;
            }
            assert!(k > 0, "bounding node {node} without insertion point");
            let first = pts[..k].iter().map(|&p| pos(p)).min().unwrap();
            // The last member `node` has an edge to.
            let last = members
                .iter()
                .filter(|&&m| v.has_edge(node, m))
                .map(|&m| pos(m))
                .max()
                .unwrap();
            for &later in &order[i + 1..] {
                let kl = v.fill_insert(later, &mut pts);
                assert!(
                    pts[..kl].iter().all(|&p| pos(p) >= first),
                    "{later} before {node}"
                );
            }
            for &earlier in &order[..i] {
                let ke = v.fill_insert(earlier, &mut pts);
                assert!(
                    pts[..ke].iter().all(|&p| pos(p) < last),
                    "{earlier} after {node}"
                );
            }
        }
    }
}

fn arb_roots(inner: usize) -> impl Strategy<Value = Roots> {
    prop::collection::vec(
        prop_oneof![3 => Just(0u8), 2 => Just(1), 3 => Just(2), 5 => Just(3)],
        inner,
    )
    .prop_map(|c| Roots::from_codes(&c))
}

fn arb_order(inner: u32) -> impl Strategy<Value = (Vec<u32>, bool)> {
    (
        Just((0..inner).collect::<Vec<u32>>()).prop_shuffle(),
        2..=inner as usize,
        prop::bool::weighted(0.3),
    )
        .prop_map(|(p, k, t)| (p[..k].to_vec(), t))
}

fn precedence_case(inner: usize, roots: Roots, orders: Vec<(Vec<u32>, bool)>) -> usize {
    let n = inner + 2;
    let expected = roots
        .sequences(n)
        .into_iter()
        .filter(|s| {
            orders.iter().all(|(o, t)| {
                in_order(s, o)
                    && (!t || {
                        let c = o.iter().filter(|x| s.contains(x)).count();
                        c == 0 || c == o.len()
                    })
            })
        })
        .map(|s| vec![s])
        .collect();
    fn run<S: StateManager + Default>(
        n: usize,
        roots: &Roots,
        orders: &[(Vec<u32>, bool)],
    ) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
        solve::<S>(n, std::slice::from_ref(roots), &|s, xs| {
            for (o, t) in orders {
                let p = Precedence::new(pid(s), xs[0], o.clone(), *t);
                s.add_constraint(p);
            }
            true
        })
    }
    let k = compare(
        run::<TrailingStateManager>(n, &roots, &orders),
        run::<CopyingStateManager>(n, &roots, &orders),
        expected,
    );
    check_precedence_fixpoint(n, &roots, &orders);
    k
}

fn compare(
    t: Option<(Vec<Vec<Vec<u32>>>, u64)>,
    c: Option<(Vec<Vec<Vec<u32>>>, u64)>,
    expected: BTreeSet<Vec<Vec<u32>>>,
) -> usize {
    assert_eq!(t, c, "managers differ");
    let found = t.map(|(s, _)| s).unwrap_or_default();
    let set: BTreeSet<_> = found.iter().cloned().collect();
    assert_eq!(set.len(), found.len(), "duplicate solution");
    assert_eq!(set, expected);
    set.len()
}

fn subsequence_case(inner: usize, main: Roots, sub: Roots, orders: Vec<(Vec<u32>, bool)>) -> usize {
    let n = inner + 2;
    let subs = sub.sequences(n);
    let mut expected = BTreeSet::new();
    for m in main.sequences(n) {
        if !orders.iter().all(|(o, _)| in_order(&m, o)) {
            continue;
        }
        for s in &subs {
            if is_subsequence(s, &m) {
                expected.insert(vec![m.clone(), s.clone()]);
            }
        }
    }
    fn run<S: StateManager + Default>(
        n: usize,
        roots: &[Roots],
        orders: &[(Vec<u32>, bool)],
    ) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
        solve::<S>(n, roots, &|s, xs| {
            let p = SubSequence::new(pid(s), xs[0], xs[1]);
            s.add_constraint(p);
            for (o, _) in orders {
                let p = Precedence::new(pid(s), xs[0], o.clone(), false);
                s.add_constraint(p);
            }
            true
        })
    }
    let roots = [main, sub];
    let k = compare(
        run::<TrailingStateManager>(n, &roots, &orders),
        run::<CopyingStateManager>(n, &roots, &orders),
        expected,
    );
    check_subsequence_fixpoint(n, &roots);
    k
}

/// Every insertable node of `list` (in `v`) can only go between the members
/// of `list` around it.
fn assert_between<S: StateManager>(v: &SeqVar<S>, list: &[u32]) {
    let members = v.members_ordered();
    let pos = |m: u32| members.iter().position(|&y| y == m).unwrap();
    let mut pts = vec![0; v.n_node()];
    for (i, &node) in list.iter().enumerate() {
        if !v.is_node(node, Insertable) {
            continue;
        }
        let lo = list[..i]
            .iter()
            .filter(|&&y| v.is_node(y, Member))
            .map(|&y| pos(y))
            .max();
        let hi = list[i + 1..]
            .iter()
            .filter(|&&y| v.is_node(y, Member))
            .map(|&y| pos(y))
            .min();
        let k = v.fill_insert(node, &mut pts);
        for &p in &pts[..k] {
            assert!(
                lo.is_none_or(|lo| pos(p) >= lo),
                "{node} after {p}: {list:?} in {members:?}"
            );
            assert!(
                hi.is_none_or(|hi| pos(p) < hi),
                "{node} after {p}: {list:?} in {members:?}"
            );
        }
    }
}

/// After the root fix-point of `SubSequence` alone: presence implications,
/// common members in the same order, each sequence's insertable nodes
/// between the other's members around them.
fn check_subsequence_fixpoint(n: usize, roots: &[Roots]) {
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let xs: Vec<VarId> = roots
        .iter()
        .map(|_| add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1))
        .collect();
    for (r, &x) in roots.iter().zip(&xs) {
        let (sm, store) = s.parts_mut();
        if !r.apply(store.struct_var_mut::<SeqVar<T>>(x).unwrap(), sm) {
            return;
        }
    }
    let p = SubSequence::new(pid(&s), xs[0], xs[1]);
    s.add_constraint(p);
    s.push_node();
    if s.propagate() == PropagResult::Failure {
        return;
    }
    let main = s.store().struct_var::<SeqVar<T>>(xs[0]).unwrap();
    let sub = s.store().struct_var::<SeqVar<T>>(xs[1]).unwrap();
    for x in 0..n as u32 {
        assert!(
            !sub.is_node(x, Required) || main.is_node(x, Required),
            "{x} required"
        );
        assert!(
            !main.is_node(x, Excluded) || sub.is_node(x, Excluded),
            "{x} excluded"
        );
    }
    let (mm, sm) = (main.members_ordered(), sub.members_ordered());
    let common: Vec<u32> = sm.iter().copied().filter(|x| mm.contains(x)).collect();
    assert!(is_subsequence(&common, &mm));
    assert_between(sub, &mm);
    assert_between(main, &sm);
}

fn relaxed_case(inner: usize, roots: Roots, ordered_inner: Vec<u32>, relaxed: Vec<bool>) -> usize {
    let n = inner + 2;
    let mut ordered = vec![n as u32 - 2];
    ordered.extend(&ordered_inner);
    ordered.push(n as u32 - 1);
    // Simulate: the root members, then each kept node right after the
    // previous kept one (a member already there must follow it).
    // (A required node with one insertion point is inserted by `require`,
    // so the root members are read from the variable.)
    let mut members = {
        type T = TrailingStateManager;
        let mut s = Solver::<T>::new();
        let x = add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1);
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<T>>(x).unwrap();
        if !roots.apply(v, sm) {
            return 0;
        }
        v.members_ordered()
    };
    let mut cur = 0;
    let mut feasible = true;
    for &x in ordered_inner.iter().filter(|&&x| !relaxed[x as usize]) {
        match members.iter().position(|&y| y == x) {
            Some(i) if i > cur => cur = i,
            Some(_) => feasible = false,
            None => {
                cur += 1;
                members.insert(cur, x);
            }
        }
    }
    let expected = roots
        .sequences(n)
        .into_iter()
        .filter(|s| feasible && members.iter().all(|x| s.contains(x)) && in_order(s, &members))
        .map(|s| vec![s])
        .collect();
    fn run<S: StateManager + Default>(
        n: usize,
        roots: &Roots,
        ordered: &[u32],
        relaxed: &[bool],
    ) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
        solve::<S>(n, std::slice::from_ref(roots), &|s, xs| {
            let (sm, store) = s.parts_mut();
            let v = store.struct_var_mut::<SeqVar<S>>(xs[0]).unwrap();
            relaxed_sequence(v, ordered, |x| relaxed[x as usize], sm) != PropagResult::Failure
        })
    }
    compare(
        run::<TrailingStateManager>(n, &roots, &ordered, &relaxed),
        run::<CopyingStateManager>(n, &roots, &ordered, &relaxed),
        expected,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(250))]

    #[test]
    fn precedence(
        (inner, roots, orders) in (3usize..=5).prop_flat_map(|inner| (
            Just(inner),
            arb_roots(inner),
            prop::collection::vec(arb_order(inner as u32), 1..=2),
        ))
    ) {
        precedence_case(inner, roots, orders);
    }

    #[test]
    fn subsequence(
        (inner, main, sub, orders) in (2usize..=4).prop_flat_map(|inner| (
            Just(inner),
            arb_roots(inner),
            arb_roots(inner),
            prop::collection::vec(arb_order(inner as u32), 0..=1),
        ))
    ) {
        subsequence_case(inner, main, sub, orders);
    }

    #[test]
    fn relaxed(
        (inner, roots, ordered, relaxed) in (2usize..=5).prop_flat_map(|inner| (
            Just(inner),
            arb_roots(inner),
            (Just((0..inner as u32).collect::<Vec<u32>>()).prop_shuffle(), 0..=inner)
                .prop_map(|(p, k)| p[..k].to_vec()),
            prop::collection::vec(prop::bool::weighted(0.4), inner + 2),
        ))
    ) {
        relaxed_case(inner, roots, ordered, relaxed);
    }
}

#[test]
fn maxicp_examples() {
    // Precedence doc: order [1, 3, 5] holds in 1 -> 2 -> 3 -> 4 -> 5 ...
    let n = 8; // inner 0..6, start 6, end 7
    let order = vec![1, 3, 5];
    let ok = vec![6, 1, 2, 3, 4, 5, 7];
    let bad = vec![6, 5, 2, 4, 1, 7];
    assert!(in_order(&ok, &order) && !in_order(&bad, &order));
    for (seq, sat) in [(ok, true), (bad, false)] {
        type T = TrailingStateManager;
        let mut s = Solver::<T>::new();
        let x = add_seq_var(&mut s, n, 6, 7);
        let p = Precedence::new(pid(&s), x, order.clone(), false);
        s.add_constraint(p);
        s.push_node();
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<T>>(x).unwrap();
        let ins = relaxed_sequence(v, &seq, |_| false, sm);
        assert_ne!(ins, PropagResult::Failure);
        let ok = s.propagate() != PropagResult::Failure;
        assert_eq!(ok, sat, "{seq:?}");
    }
    // SubSequence doc: main 0 -> 1 -> 2 -> 3 -> 4, sub 0 -> 2 -> 4.
    let main = Roots {
        inserted: vec![0, 1, 2],
        ..Roots::default()
    };
    let sub = Roots {
        inserted: vec![1],
        ..Roots::default()
    };
    let r = solve::<TrailingStateManager>(5, &[main, sub], &|s, xs| {
        let p = SubSequence::new(pid(s), xs[0], xs[1]);
        s.add_constraint(p);
        true
    })
    .unwrap();
    // main may add nothing (it has all inner nodes); sub may add 0 and/or 2
    // around 1, in main's order.
    let subs: BTreeSet<Vec<u32>> = r.0.iter().map(|p| p[1].clone()).collect();
    let want: BTreeSet<Vec<u32>> = [
        vec![3, 1, 4],
        vec![3, 0, 1, 4],
        vec![3, 1, 2, 4],
        vec![3, 0, 1, 2, 4],
    ]
    .into_iter()
    .collect();
    assert_eq!(subs, want);
    assert!(r.0.iter().all(|p| p[0] == vec![3, 0, 1, 2, 4]));
}

#[test]
fn sweep_is_not_trivial() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let roots = |inner: usize, rnd: &mut dyn FnMut(u64) -> u64| {
        let codes: Vec<u8> = (0..inner)
            .map(|_| [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3][rnd(13) as usize])
            .collect();
        Roots::from_codes(&codes)
    };
    let order = |inner: usize, rnd: &mut dyn FnMut(u64) -> u64| {
        let mut p: Vec<u32> = (0..inner as u32).collect();
        for i in (1..p.len()).rev() {
            p.swap(i, rnd(i as u64 + 1) as usize);
        }
        let k = 2 + rnd(inner as u64 - 1) as usize;
        (p[..k].to_vec(), rnd(10) < 3)
    };
    let (mut cases, mut sat, mut total) = ([0usize; 3], [0usize; 3], [0usize; 3]);
    for it in 0..300 {
        let inner = 3 + it % 3;
        let r = roots(inner, &mut rnd);
        let o = (0..1 + rnd(2)).map(|_| order(inner, &mut rnd)).collect();
        let k = precedence_case(inner, r, o);
        let inner = 2 + it % 3;
        let (m, s2) = (roots(inner, &mut rnd), roots(inner, &mut rnd));
        let o = (0..rnd(2)).map(|_| order(inner, &mut rnd)).collect();
        let k2 = subsequence_case(inner, m, s2, o);
        let inner = 2 + it % 4;
        let r = roots(inner, &mut rnd);
        let (ord, _) = order(inner, &mut rnd);
        let rel = (0..inner + 2).map(|_| rnd(10) < 4).collect();
        let k3 = relaxed_case(inner, r, ord, rel);
        for (i, k) in [k, k2, k3].into_iter().enumerate() {
            cases[i] += 1;
            sat[i] += usize::from(k > 0);
            total[i] += k;
        }
    }
    eprintln!("cases {cases:?}, with solutions {sat:?}, solutions {total:?}");
    for i in 0..3 {
        assert!(sat[i] * 2 >= cases[i], "{i}: {sat:?}");
        assert!(total[i] >= 1_000, "{i}: {total:?}");
    }
}

#[test]
fn required_node_bounds_later_nodes() {
    // Members start 4 -> 0 -> 3 -> end 5; 1 is required and, by the order
    // [0, 1], goes after 0 or after 3 (two places, so not inserted); by
    // [1, 2], 2 then cannot go right after the start.
    let roots = Roots {
        required: vec![1],
        inserted: vec![0, 3],
        ..Roots::default()
    };
    let orders = vec![(vec![0, 1], false), (vec![1, 2], false)];
    assert!(precedence_case(4, roots.clone(), orders.clone()) > 0);
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let x = add_seq_var(&mut s, 6, 4, 5);
    {
        let (sm, store) = s.parts_mut();
        assert!(roots.apply(store.struct_var_mut::<SeqVar<T>>(x).unwrap(), sm));
    }
    for (o, t) in orders {
        let p = Precedence::new(pid(&s), x, o, t);
        s.add_constraint(p);
    }
    s.push_node();
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s.store().struct_var::<SeqVar<T>>(x).unwrap();
    assert_eq!(v.n_insert(1), 2, "{v:?}");
    assert!(!v.has_insert(4, 2), "{v:?}");
    assert!(v.has_insert(0, 2) && v.has_insert(3, 2), "{v:?}");
}

/// Activities (pickup, delivery, load) and a capacity.
type Acts = (Vec<(u32, u32, i64)>, i64);

/// The sequence meets the activities: each one wholly in (pickup first) or
/// out, and at every position the load of the activities open there
/// (picked up, not yet delivered) is at most the capacity.
fn cumulative_ok(s: &[u32], acts: &Acts) -> bool {
    let pos = |x: u32| s.iter().position(|&y| y == x);
    let mut spans = Vec::new();
    for &(a, b, l) in &acts.0 {
        match (pos(a), pos(b)) {
            (None, None) => {}
            (Some(i), Some(j)) if i < j => spans.push((i, j, l)),
            _ => return false,
        }
    }
    (0..s.len()).all(|i| {
        spans
            .iter()
            .filter(|&&(a, b, _)| a <= i && i < b)
            .map(|&(_, _, l)| l)
            .sum::<i64>()
            <= acts.1
    })
}

fn cumulative_case(inner: usize, roots: Roots, acts: Acts, orders: Vec<(Vec<u32>, bool)>) -> usize {
    let n = inner + 2;
    let expected = roots
        .sequences(n)
        .into_iter()
        .filter(|s| cumulative_ok(s, &acts) && orders.iter().all(|(o, _)| in_order(s, o)))
        .map(|s| vec![s])
        .collect();
    fn run<S: StateManager + Default>(
        n: usize,
        roots: &Roots,
        acts: &Acts,
        orders: &[(Vec<u32>, bool)],
    ) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
        solve::<S>(n, std::slice::from_ref(roots), &|s, xs| {
            let starts: Vec<u32> = acts.0.iter().map(|a| a.0).collect();
            let ends: Vec<u32> = acts.0.iter().map(|a| a.1).collect();
            let load: Vec<i64> = acts.0.iter().map(|a| a.2).collect();
            add_cumulative(s, xs[0], &starts, &ends, &load, acts.1);
            for (o, _) in orders {
                let p = Precedence::new(pid(s), xs[0], o.clone(), false);
                s.add_constraint(p);
            }
            true
        })
    }
    let k = compare(
        run::<TrailingStateManager>(n, &roots, &acts, &orders),
        run::<CopyingStateManager>(n, &roots, &acts, &orders),
        expected,
    );
    check_cumulative_fixpoint(n, &roots, &acts);
    k
}

/// After the root fix-point of `Cumulative`, recomputed from the activities
/// already in the sequence (a lower bound of the constraint's own profile,
/// so the checks are implied by its rules):
/// * the missing half of a partial activity has no insertion that would
///   overload a visit or arc it covers;
/// * for an activity not yet inserted, every pickup (delivery) insertion
///   has a matching delivery (pickup) insertion with no overloaded arc
///   between them.
fn check_cumulative_fixpoint(n: usize, roots: &Roots, acts: &Acts) {
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let x = add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1);
    {
        let (sm, store) = s.parts_mut();
        if !roots.apply(store.struct_var_mut::<SeqVar<T>>(x).unwrap(), sm) {
            return;
        }
    }
    let starts: Vec<u32> = acts.0.iter().map(|a| a.0).collect();
    let ends: Vec<u32> = acts.0.iter().map(|a| a.1).collect();
    let load: Vec<i64> = acts.0.iter().map(|a| a.2).collect();
    add_cumulative(&mut s, x, &starts, &ends, &load, acts.1);
    s.push_node();
    if s.propagate() == PropagResult::Failure {
        return;
    }
    let v = s.store().struct_var::<SeqVar<T>>(x).unwrap();
    let members = v.members_ordered();
    let m = members.len();
    let pos = |y: u32| members.iter().position(|&z| z == y);
    // Load at the visit / on the arc into each position, from the fully
    // inserted activities (at == the arc out of the position).
    let (mut at, mut into) = (vec![0i64; m], vec![0i64; m]);
    for &(a, b, l) in &acts.0 {
        if let (Some(i), Some(j)) = (pos(a), pos(b)) {
            for k in i..j {
                at[k] += l;
                into[k + 1] += l;
            }
        }
    }
    let cap = acts.1;
    let mut pts = vec![0; n];
    for &(a, b, l) in &acts.0 {
        match (pos(a), pos(b)) {
            (Some(i), None) => {
                // Delivery after p: covers visits i..=pos(p), arcs into them.
                let k = v.fill_insert(b, &mut pts);
                for &p in &pts[..k] {
                    let j = pos(p).unwrap();
                    for y in i..=j {
                        assert!(at[y] + l <= cap, "delivery {b} after {p} overloads {y}");
                        assert!(y == i || into[y] + l <= cap, "delivery {b} after {p}");
                    }
                }
            }
            (None, Some(j)) => {
                // Pickup after p: covers visits pos(p)+1..j, arcs into
                // pos(p)+1..=j.
                let k = v.fill_insert(a, &mut pts);
                for &p in &pts[..k] {
                    let i = pos(p).unwrap();
                    for y in i + 1..=j {
                        assert!(
                            y == j || at[y] + l <= cap,
                            "pickup {a} after {p} overloads {y}"
                        );
                        assert!(into[y] + l <= cap, "pickup {a} after {p}");
                    }
                }
            }
            (None, None) => {
                // A pickup after member i closes with a delivery after
                // member j >= i when the arcs out of i..=j can take l.
                let ins = |y: u32| {
                    let mut buf = vec![0; n];
                    let k = v.fill_insert(y, &mut buf);
                    buf[..k]
                        .iter()
                        .map(|&p| pos(p).unwrap())
                        .collect::<Vec<_>>()
                };
                let (pa, pb) = (ins(a), ins(b));
                let ok = |i: usize, j: usize| (i..=j).all(|y| at[y] + l <= cap);
                for &i in &pa {
                    assert!(
                        pb.iter().any(|&j| j >= i && ok(i, j)),
                        "pickup {a} after {i} unclosable"
                    );
                }
                for &j in &pb {
                    assert!(
                        pa.iter().any(|&i| i <= j && ok(i, j)),
                        "delivery {b} after {j} unopenable"
                    );
                }
            }
            (Some(_), Some(_)) => {}
        }
    }
}

/// Activities over disjoint pairs of a shuffled `0..inner`, loads `1..=2`,
/// capacity `1..=3`.
fn arb_acts(inner: u32) -> impl Strategy<Value = Acts> {
    (
        Just((0..inner).collect::<Vec<u32>>()).prop_shuffle(),
        prop::collection::vec(1i64..=2, inner as usize / 2),
        1..=inner as usize / 2,
        1i64..=3,
    )
        .prop_map(|(p, loads, k, cap)| {
            (
                (0..k).map(|i| (p[2 * i], p[2 * i + 1], loads[i])).collect(),
                cap,
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn cumulative(
        (inner, roots, acts, orders) in (4usize..=6).prop_flat_map(|inner| (
            Just(inner),
            arb_roots(inner),
            arb_acts(inner as u32),
            prop::collection::vec(arb_order(inner as u32), 0..=1),
        ))
    ) {
        cumulative_case(inner, roots, acts, orders);
    }
}

#[test]
fn cumulative_sweep_is_not_trivial() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let (mut sat, mut total, mut pruned) = (0, 0, 0);
    let cases = 300;
    for it in 0..cases {
        let inner = 4 + it % 3;
        let codes: Vec<u8> = (0..inner)
            .map(|_| [0, 0, 1, 2, 2, 2, 3, 3, 3, 3][rnd(10) as usize])
            .collect();
        let roots = Roots::from_codes(&codes);
        let mut p: Vec<u32> = (0..inner as u32).collect();
        for i in (1..p.len()).rev() {
            p.swap(i, rnd(i as u64 + 1) as usize);
        }
        let k = 1 + rnd(inner as u64 / 2) as usize;
        let acts: Acts = (
            (0..k)
                .map(|i| (p[2 * i], p[2 * i + 1], 1 + rnd(2) as i64))
                .collect(),
            1 + rnd(3) as i64,
        );
        // Instances where the capacity matters.
        let all = roots.sequences(inner + 2);
        let loose = all
            .iter()
            .filter(|s| cumulative_ok(s, &(acts.0.clone(), i64::MAX)))
            .count();
        let c = cumulative_case(inner, roots, acts, vec![]);
        sat += usize::from(c > 0);
        total += c;
        pruned += usize::from(c < loose);
    }
    eprintln!("cases {cases}, with solutions {sat}, capacity binding {pruned}, solutions {total}");
    assert!(sat * 2 >= cases && pruned >= 60 && total >= 2_000);
}

fn visit_once_case(inner: usize, roots: Vec<Roots>) -> usize {
    let n = inner + 2;
    let seqs: Vec<Vec<Vec<u32>>> = roots.iter().map(|r| r.sequences(n)).collect();
    // Every inner node in exactly one sequence.
    let mut expected = BTreeSet::new();
    let mut idx = vec![0; roots.len()];
    'outer: loop {
        let pick: Vec<Vec<u32>> = (0..roots.len()).map(|r| seqs[r][idx[r]].clone()).collect();
        if (0..inner as u32).all(|x| pick.iter().filter(|s| s.contains(&x)).count() == 1) {
            expected.insert(pick);
        }
        for r in 0..roots.len() {
            idx[r] += 1;
            if idx[r] < seqs[r].len() {
                continue 'outer;
            }
            idx[r] = 0;
        }
        break;
    }
    fn run<S: StateManager + Default>(
        n: usize,
        roots: &[Roots],
    ) -> Option<(Vec<Vec<Vec<u32>>>, u64)> {
        solve::<S>(n, roots, &|s, xs| {
            let p = VisitOnce::new(pid(s), xs.to_vec(), (0..n as u32 - 2).collect());
            s.add_constraint(p);
            true
        })
    }
    let k = compare(
        run::<TrailingStateManager>(n, &roots),
        run::<CopyingStateManager>(n, &roots),
        expected,
    );
    // Root fix-point: a node required in a route is excluded from the
    // others; a node excluded from all routes but one is required there.
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let xs: Vec<VarId> = roots
        .iter()
        .map(|_| add_seq_var(&mut s, n, n as u32 - 2, n as u32 - 1))
        .collect();
    for (r, &x) in roots.iter().zip(&xs) {
        let (sm, store) = s.parts_mut();
        if !r.apply(store.struct_var_mut::<SeqVar<T>>(x).unwrap(), sm) {
            return k;
        }
    }
    let p = VisitOnce::new(pid(&s), xs.clone(), (0..inner as u32).collect());
    s.add_constraint(p);
    s.push_node();
    if s.propagate() == PropagResult::Failure {
        return k;
    }
    let vs: Vec<&SeqVar<T>> = xs
        .iter()
        .map(|&x| s.store().struct_var::<SeqVar<T>>(x).unwrap())
        .collect();
    for x in 0..inner as u32 {
        let req = vs.iter().filter(|v| v.is_node(x, Required)).count();
        let open = vs.iter().filter(|v| v.is_node(x, NotExcluded)).count();
        assert!(req <= 1 && open >= 1);
        assert!(req == 0 || open == 1, "{x} required but open elsewhere");
        assert!(
            open > 1 || req == 1,
            "{x} only open in one route, not required"
        );
    }
    k
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn visit_once(
        (inner, roots) in (2usize..=4).prop_flat_map(|inner| (
            Just(inner),
            prop::collection::vec(arb_roots(inner), 2..=3),
        ))
    ) {
        visit_once_case(inner, roots);
    }
}

#[test]
fn visit_once_is_not_trivial() {
    let free = Roots::default();
    // 3 inner nodes over 2 free routes: each node on one route, any order.
    let k = visit_once_case(3, vec![free.clone(), free]);
    // Splits: sum over subsets A of |A|! * (3-|A|)! = 6 + 3*2 + 3*2 + 6.
    assert_eq!(k, 24);
}

#[test]
fn minimize_with_reports_improving_solutions() {
    type T = TrailingStateManager;
    let mut s = Solver::<T>::new();
    let x = add_seq_var(&mut s, 5, 3, 4);
    let len = s.add_int_var(yanju_core::Domain::from_range(0, 10));
    // Length = number of inner nodes visited, at least 2 (nodes 0, 1, 2).
    let dist: Vec<Vec<i64>> = (0..5)
        .map(|i| {
            (0..5)
                .map(|j| i64::from(i < 3) + i64::from(j < 3))
                .collect()
        })
        .collect();
    let p = yanju_propagators::seqvar::Distance::new(pid(&s), x, dist.clone(), len);
    s.add_constraint(p);
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<T>>(x).unwrap();
        assert_ne!(v.require(0, sm), PropagResult::Failure);
    }
    s.set_branching(SeqFirstFail::new(vec![x]));
    let mut seen = Vec::new();
    let r = s.minimize_with(len, |st| {
        let v = st.struct_var::<SeqVar<T>>(x).unwrap();
        let m = v.members_ordered();
        let l: i64 = m
            .windows(2)
            .map(|w| dist[w[0] as usize][w[1] as usize])
            .sum();
        assert_eq!(l, st.get_int_var(len).min());
        seen.push(l);
        SearchControl::Continue
    });
    assert!(
        !seen.is_empty() && seen.windows(2).all(|w| w[1] < w[0]),
        "{seen:?}"
    );
    assert_eq!(r.objective_value, seen.last().copied());
    assert_eq!(r.objective_value, Some(2));
}

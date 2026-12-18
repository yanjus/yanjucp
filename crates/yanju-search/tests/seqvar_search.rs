// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `SeqFirstFail` over `SeqVar`: the binary insertion tree enumerates every
//! sequence of the domain exactly once, as MaxiCP's n-ary `firstFailBinary`
//! (insert at each insertion point, or exclude) does.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::seqvar::{SeqStatus::*, SeqVar};
use yanju_core::{
    CopyingStateManager, PropagResult, SearchControl, Solver, StateManager, StructVar,
    TrailingStateManager,
};
use yanju_search::SeqFirstFail;

/// Root operations: `(kind, a, b)` applied while they do not fail.
type Ops = [(u8, u16, u16)];

fn apply_ops<S: StateManager>(v: &mut SeqVar<S>, sm: &mut S, ops: &Ops) -> bool {
    for &(kind, a, b) in ops {
        let ins = v.nodes(Insertable);
        if ins.is_empty() {
            break;
        }
        let x = ins[a as usize % ins.len()];
        let mut pts = vec![0; v.n_node()];
        let k = v.fill_insert(x, &mut pts);
        let r = match kind % 4 {
            0 if k > 0 => v.insert(pts[b as usize % k], x, sm),
            1 if k > 0 => {
                let p = pts[b as usize % k];
                let q = v.member_after(p);
                v.not_between(p, x, q, sm)
            }
            2 => v.exclude(x, sm),
            _ => v.require(x, sm),
        };
        if r == PropagResult::Failure {
            return false;
        }
    }
    true
}

/// MaxiCP's n-ary first-fail enumeration, directly on the variable.
fn nary<S: StateManager>(v: &mut SeqVar<S>, sm: &mut S, out: &mut Vec<Vec<u32>>) {
    if StructVar::is_fixed(v) {
        out.push(v.members_ordered());
        return;
    }
    let ins = v.nodes(Insertable);
    let mut node = ins[0];
    let mut min = v.n_insert(node);
    for &x in &ins[1..] {
        let c = v.n_insert(x);
        if c < min && (c > 0 || !v.is_node(x, Required)) {
            min = c;
            node = x;
        }
    }
    let mut pts = vec![0; v.n_node()];
    let k = v.fill_insert(node, &mut pts);
    for &p in &pts[..k] {
        sm.push();
        if v.insert(p, node, sm) != PropagResult::Failure {
            nary(v, sm, out);
        }
        sm.pop();
    }
    if !v.is_node(node, Required) {
        sm.push();
        if v.exclude(node, sm) != PropagResult::Failure {
            nary(v, sm, out);
        }
        sm.pop();
    }
}

fn binary<S: StateManager + Default>(n: usize, ops: &Ops) -> Option<(Vec<Vec<u32>>, u64)> {
    let mut s = Solver::<S>::new();
    let (start, end) = (n as u32 - 2, n as u32 - 1);
    let v = SeqVar::new(n, start, end, s.state_manager_mut());
    let id = s.store_mut().add_struct_var(Box::new(v));
    {
        let (sm, store) = s.parts_mut();
        let v = store.struct_var_mut::<SeqVar<S>>(id).unwrap();
        if !apply_ops(v, sm, ops) {
            return None;
        }
    }
    s.set_branching(SeqFirstFail::new(vec![id]));
    let mut sols = Vec::new();
    let r = s.solve_all_with(|store| {
        let v = store.struct_var::<SeqVar<S>>(id).unwrap();
        assert!(StructVar::is_fixed(v));
        assert_eq!(v.n_node_with(Member), v.n_node_with(Required));
        sols.push(v.members_ordered());
        SearchControl::Continue
    });
    Some((sols, r.stats.nodes))
}

fn reference<S: StateManager + Default>(n: usize, ops: &Ops) -> Option<Vec<Vec<u32>>> {
    let mut sm = S::default();
    let mut v = SeqVar::new(n, n as u32 - 2, n as u32 - 1, &mut sm);
    if !apply_ops(&mut v, &mut sm, ops) {
        return None;
    }
    let mut out = Vec::new();
    nary(&mut v, &mut sm, &mut out);
    Some(out)
}

fn check<S: StateManager + Default>(n: usize, ops: &Ops) {
    let b = binary::<S>(n, ops);
    let r = reference::<S>(n, ops);
    match (b, r) {
        (None, None) => {}
        (Some((sols, _)), Some(want)) => {
            let set: BTreeSet<_> = sols.iter().cloned().collect();
            assert_eq!(set.len(), sols.len(), "a sequence was enumerated twice");
            let wset: BTreeSet<_> = want.iter().cloned().collect();
            assert_eq!(wset.len(), want.len(), "n-ary reference enumerated twice");
            assert_eq!(set, wset);
        }
        _ => panic!("root operations failed in one model only"),
    }
}

fn fact(i: u64) -> u64 {
    (1..=i).product()
}

#[test]
fn branching_counts_all_sequences() {
    // MaxiCP testBranchingMaintainsState: 7 nodes, every arrangement of
    // every subset of the 5 inner nodes.
    for n in 2..=7u64 {
        let want: u64 = (0..=n - 2)
            .map(|k| fact(n - 2) / (fact(k) * fact(n - 2 - k)) * fact(k))
            .sum();
        for (sols, _) in [
            binary::<TrailingStateManager>(n as usize, &[]),
            binary::<CopyingStateManager>(n as usize, &[]),
        ]
        .into_iter()
        .flatten()
        {
            assert_eq!(sols.len() as u64, want, "n = {n}");
            let set: BTreeSet<_> = sols.iter().collect();
            assert_eq!(set.len(), sols.len());
            for s in &sols {
                assert_eq!(s.first(), Some(&(n as u32 - 2)));
                assert_eq!(s.last(), Some(&(n as u32 - 1)));
            }
        }
    }
}

#[test]
fn same_tree_on_both_managers() {
    let t = binary::<TrailingStateManager>(7, &[(0, 1, 0), (1, 3, 0), (3, 2, 0)]).unwrap();
    let c = binary::<CopyingStateManager>(7, &[(0, 1, 0), (1, 3, 0), (3, 2, 0)]).unwrap();
    assert_eq!(t, c);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn binary_equals_nary(
        n in 2usize..=7,
        ops in prop::collection::vec((0u8..4, any::<u16>(), any::<u16>()), 0..8),
    ) {
        check::<TrailingStateManager>(n, &ops);
        check::<CopyingStateManager>(n, &ops);
    }
}

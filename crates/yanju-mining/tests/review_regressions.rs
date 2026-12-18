// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Regression tests for edge cases of the pattern variables and of the
//! native and decomposed models they are compared with:
//! * `PpicSup`: a threshold rise that binds the next position must be
//!   projected before the support is read;
//! * `PatternSupport` on sequence variables: `sup` is the exact support of
//!   a terminated pattern (plain, timed with a minimum span, itemsets);
//! * `ItemMembership` with a repeated item reaches its fix-point;
//! * NV association rules with a huge fixed-point confidence;
//! * the STD sequence model never accepts the empty pattern;
//! * `min_span_support` / `oscar_ppict_occurs` on decreasing times and the
//!   empty pattern;
//! * `MinAverage` accepts the empty itemset (documented);
//! * `LexLess` with the same variable on both sides.

use std::collections::BTreeSet;
use yanju_core::variables::Variable;
use yanju_core::{
    CopyingStateManager, Decision, DecisionKind, Domain, PropagResult, SearchControl, Solver,
    StateManager, TrailingStateManager,
};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::pattern::*;
use yanju_mining::{decomp, fim, spm};
use yanju_search::{StaticOrder, ValueOrder};

type S = TrailingStateManager;

struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

// ---- PpicSup --------------------------------------------------------------

fn ppic_sup_run<M: StateManager + Default>(
    db: &SequenceDb,
    l: usize,
    sup_vals: &[i64],
    sup_first: bool,
) -> BTreeSet<(Vec<u32>, i64)> {
    let mut s = Solver::<M>::new();
    let ps = spm::pattern_vars(&mut s, l, &db.frequent_items(1));
    let sup = s.add_int_var(Domain::from_values(sup_vals));
    spm::post_ppic_sup(&mut s, &ps, sup, db);
    let mut order = if sup_first { vec![sup] } else { vec![] };
    order.extend(ps.iter().copied());
    if !sup_first {
        order.push(sup);
    }
    s.set_branching(StaticOrder::new(order, ValueOrder::Max));
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        let v = st.get_int_var(sup);
        assert_eq!(v.min(), v.max(), "sup not fixed");
        out.insert((spm::decode(st, &ps), v.min()));
        SearchControl::Continue
    });
    out
}

/// db `[[1,2],[1,2],[1,2,3]]`, `P0 = {1}`, `P1 = {2,3}`, `sup ∈ {1,2}`,
/// branching on `sup` first: `sup = 2` re-prunes `P1` to the items of
/// extension support >= 2, i.e. `{2}`, without projecting it; `<1 2>` must
/// not be accepted with support 2 (its support is 3).
fn ppic_sup_reprune<M: StateManager + Default>() {
    let db = SequenceDb::new(vec![vec![1, 2], vec![1, 2], vec![1, 2, 3]], None).unwrap();
    let mut s = Solver::<M>::new();
    let p0 = s.add_int_var(Domain::from_values(&[1]));
    let p1 = s.add_int_var(Domain::from_values(&[2, 3]));
    let sup = s.add_int_var(Domain::from_values(&[1, 2]));
    spm::post_ppic_sup(&mut s, &[p0, p1], sup, &db);
    s.set_branching(StaticOrder::new(vec![sup, p1], ValueOrder::Min));
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        let v = st.get_int_var(sup);
        assert_eq!(v.min(), v.max());
        out.insert((spm::decode(st, &[p0, p1]), v.min()));
        SearchControl::Continue
    });
    assert_eq!(out, [(vec![1, 3], 1)].into_iter().collect());
}

#[test]
fn ppic_sup_reprune_projects_trailing() {
    ppic_sup_reprune::<TrailingStateManager>();
}

#[test]
fn ppic_sup_reprune_projects_copying() {
    ppic_sup_reprune::<CopyingStateManager>();
}

/// Random databases, support domains and branching orders against brute
/// force.
#[test]
fn ppic_sup_matches_brute_force() {
    let mut g = Lcg(3);
    for _ in 0..1500 {
        let n = 1 + g.below(5) as usize;
        let seqs: Vec<Vec<u32>> = (0..n)
            .map(|_| (0..g.below(7)).map(|_| 1 + g.below(3) as u32).collect())
            .collect();
        let db = SequenceDb::new(seqs, None).unwrap();
        let l = 1 + g.below(3) as usize;
        let sup_vals: Vec<i64> = (0..=n as i64).filter(|_| g.below(3) != 0).collect();
        if sup_vals.is_empty() {
            continue;
        }
        let sup_first = g.below(2) == 0;
        let items = db.frequent_items(1);
        let mut want = BTreeSet::new();
        let mut stack: Vec<Vec<u32>> = items.iter().map(|&i| vec![i]).collect();
        while let Some(p) = stack.pop() {
            let sp = spm::support(&db, &p) as i64;
            if sup_vals.contains(&sp) {
                want.insert((p.clone(), sp));
            }
            if p.len() < l {
                for &i in &items {
                    let mut q = p.clone();
                    q.push(i);
                    stack.push(q);
                }
            }
        }
        assert_eq!(
            ppic_sup_run::<TrailingStateManager>(&db, l, &sup_vals, sup_first),
            want
        );
        assert_eq!(
            ppic_sup_run::<CopyingStateManager>(&db, l, &sup_vals, sup_first),
            want
        );
    }
}

// ---- PatternSupport on sequence variables ---------------------------------

#[test]
fn sequence_support_var_is_exact() {
    let db = SequenceDb::new(vec![vec![1, 2], vec![1], vec![2, 1, 2]], None).unwrap();
    let mut s = Solver::<S>::new();
    let x = add_sequence_var(&mut s, &db);
    let sup = add_support_var::<S, SequencePatternVar<S>>(&mut s, x);
    s.set_branching(
        BranchingChain::new()
            .then(PatternBranching::<SequencePatternVar<S>>::new(
                x,
                Selector::Smallest,
            ))
            .finally(StaticOrder::new(vec![sup], ValueOrder::Min)),
    );
    let mut n = 0;
    s.solve_all_with(|st| {
        let p = sequence_of(st, x);
        let v = st.get_int_var(sup);
        assert!(v.is_fixed(), "{p:?}: sup not fixed");
        assert_eq!(v.min() as usize, spm::support(&db, &p), "{p:?}");
        n += 1;
        SearchControl::Continue
    });
    assert!(n > 3);
}

/// Timed variable with a minimum span: the support of a terminated pattern
/// is its complete support (below the anti-monotone one).
#[test]
fn timed_sequence_support_var_is_exact() {
    let seqs = vec![vec![1, 2, 1], vec![1, 2], vec![2, 1, 2, 2]];
    let times = vec![vec![0, 1, 5], vec![0, 4], vec![0, 1, 2, 6]];
    let db = SequenceDb::new(seqs, Some(times)).unwrap();
    let opts = spm::TimeOptions::new(3, 10, 0, 10);
    let mut s = Solver::<S>::new();
    let x = add_timed_sequence_var(&mut s, &db, opts).unwrap();
    let sup = add_support_var::<S, SequencePatternVar<S>>(&mut s, x);
    s.set_branching(
        BranchingChain::new()
            .then(PatternBranching::<SequencePatternVar<S>>::new(
                x,
                Selector::Smallest,
            ))
            .finally(StaticOrder::new(vec![sup], ValueOrder::Min)),
    );
    let mut n = 0;
    s.solve_all_with(|st| {
        let p = sequence_of(st, x);
        let v = st.get_int_var(sup);
        assert!(v.is_fixed(), "{p:?}: sup not fixed");
        if !p.is_empty() {
            assert_eq!(
                v.min() as usize,
                spm::support_with_time(&db, &p, &opts),
                "{p:?}"
            );
        }
        n += 1;
        SearchControl::Continue
    });
    assert!(n > 3);
}

#[test]
fn itemset_sequence_support_var_is_exact() {
    type Isp = ItemsetSequencePatternVar<S>;
    let mut g = Lcg(11);
    for _ in 0..200 {
        let n_items = 2 + g.below(3);
        let seqs: Vec<Vec<Vec<u32>>> = (0..1 + g.below(6))
            .map(|_| {
                (0..g.below(4))
                    .map(|_| {
                        (0..1 + g.below(2))
                            .map(|_| 1 + g.below(n_items) as u32)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let db = ItemsetSeqDb::new(seqs);
        let mut s = Solver::<S>::new();
        let v = ItemsetSequencePatternVar::new(&db, s.state_manager_mut());
        let x = s.store_mut().add_struct_var(Box::new(v));
        post_min_support::<S, Isp>(&mut s, x, 1);
        let sup = add_support_var::<S, Isp>(&mut s, x);
        s.set_branching(
            BranchingChain::new()
                .then(PatternBranching::<Isp>::new(x, Selector::Smallest))
                .finally(StaticOrder::new(vec![sup], ValueOrder::Min)),
        );
        s.solve_all_with(|st| {
            let p = st.struct_var::<Isp>(x).unwrap();
            let got = st.get_int_var(sup);
            assert!(got.is_fixed());
            assert_eq!(
                got.min() as usize,
                db.support(&p.itemsets()),
                "{:?}",
                p.itemsets()
            );
            SearchControl::Continue
        });
    }
}

// ---- ItemMembership --------------------------------------------------------

#[test]
fn membership_repeated_item_reaches_fixpoint() {
    let db = TransactionDb::with_n_items(vec![vec![1, 2], vec![1]], Some(3)).unwrap();
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, &db);
    let b = add_membership_vars(&mut s, x, &[1, 1]);
    assert_ne!(s.propagate(), PropagResult::Failure);
    s.push_node();
    let d = Decision {
        var_id: b[1],
        value: 1,
        kind: DecisionKind::Assign,
    };
    assert_ne!(s.apply(&d), PropagResult::Failure);
    assert_ne!(s.propagate(), PropagResult::Failure);
    let v = s.store().struct_var::<ItemsetPatternVar<S>>(x).unwrap();
    assert!(v.is_required(1));
    assert!(s.store().get_int_var(b[0]).is_fixed());
}

// ---- NV association rules ---------------------------------------------------

type Rule = (Vec<u32>, Vec<u32>);

fn rules_brute(db: &TransactionDb, minsup: usize, num: u64, den: u64) -> BTreeSet<Rule> {
    let cover = |x: &[u32]| {
        (0..db.n_trans())
            .filter(|&t| x.iter().all(|i| db.transaction(t).unwrap().contains(i)))
            .count() as u128
    };
    let n = db.n_items() as u32;
    let mut out = BTreeSet::new();
    for mx in 1u32..(1 << (n - 1)) {
        for my in 1u32..(1 << (n - 1)) {
            if mx & my != 0 {
                continue;
            }
            let x: Vec<u32> = (1..n).filter(|&i| mx >> (i - 1) & 1 == 1).collect();
            let y: Vec<u32> = (1..n).filter(|&i| my >> (i - 1) & 1 == 1).collect();
            let mut z = x.clone();
            z.extend(&y);
            z.sort();
            let (sx, sxy) = (cover(&x), cover(&z));
            if (sxy as usize) >= minsup
                && (num == 0 || u128::from(den) * sxy >= u128::from(num) * sx)
            {
                out.insert((x, y));
            }
        }
    }
    out
}

fn rules_nv(db: &TransactionDb, minsup: usize, num: u64, den: u64) -> BTreeSet<Rule> {
    let mut s = Solver::<S>::new();
    let (x, y) = fim::post_association_rule_nv(&mut s, db, minsup, num, den).unwrap();
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        out.insert((fim::itemset(st, &x), fim::itemset(st, &y)));
        SearchControl::Continue
    });
    out
}

#[test]
fn nv_rules_with_huge_confidence_denominators() {
    let db = TransactionDb::new(vec![
        vec![1, 2],
        vec![1, 2, 3],
        vec![1, 3],
        vec![2, 3],
        vec![1, 2],
    ])
    .unwrap();
    let big = 1u64 << 62;
    for (num, den) in [
        (3 * (big / 4), big),
        (u64::MAX / 2, u64::MAX),
        (u64::MAX, 1),
        (1, u64::MAX),
        (2, 3),
        (5, 1),
        (1, 0),
    ] {
        assert_eq!(
            rules_nv(&db, 1, num, den),
            rules_brute(&db, 1, num, den),
            "{num}/{den}"
        );
    }
}

// ---- STD sequences ----------------------------------------------------------

#[test]
fn std_sequence_rejects_the_empty_pattern() {
    let db = SequenceDb::new(vec![], None).unwrap();
    let mut s = Solver::<S>::new();
    let _m = decomp::post_std_sequence(&mut s, 3, 0, &db, None).unwrap();
    let mut n = 0;
    s.solve_all_with(|_| {
        n += 1;
        SearchControl::Continue
    });
    assert_eq!(n, 0);
}

// ---- spm helpers --------------------------------------------------------------

#[test]
fn spm_helpers_on_decreasing_times_and_empty_patterns() {
    let db = SequenceDb::new(vec![vec![1, 2]], Some(vec![vec![5, 3]])).unwrap();
    assert_eq!(spm::min_span_support(&db, &[1, 2], 0), 1);
    assert_eq!(spm::min_span_support(&db, &[1, 2], 1), 0);
    let o = spm::TimeOptions::new(0, 10, 0, 10);
    assert!(!spm::oscar_ppict_occurs(&[1, 2], &[0, 1], &[], &o));
    assert!(spm::oscar_ppict_occurs(&[1, 2], &[5, 3], &[1, 2], &o));
}

// ---- MinAverage ---------------------------------------------------------------

/// The average constraint does not reject the empty itemset (documented on
/// `post_min_average`): with every weight below `v`, it is the only
/// solution.
#[test]
fn min_average_accepts_only_the_empty_itemset() {
    let db = TransactionDb::with_n_items(vec![vec![1, 2], vec![1]], Some(3)).unwrap();
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, &db);
    post_min_average(&mut s, x, &[0, 1, 1], 5);
    s.set_branching(PatternBranching::<ItemsetPatternVar<S>>::new(
        x,
        Selector::Smallest,
    ));
    let mut got = Vec::new();
    s.solve_all_with(|st| {
        got.push(itemset_of(st, x));
        SearchControl::Continue
    });
    assert_eq!(got, vec![Vec::<u32>::new()]);
}

// ---- sets::LexLess with the same variable on both sides ------------------

fn lexless_same_var<S: StateManager + Default>(strict: bool) -> Vec<Vec<u32>> {
    let db = TransactionDb::with_n_items(vec![vec![1, 2]], Some(3)).unwrap();
    let mut s = Solver::<S>::new();
    let a = add_itemset_var(&mut s, &db);
    let id = s.next_prop_id();
    s.add_constraint(LexLess::new(id, a, a, strict));
    s.set_branching(PatternBranching::<ItemsetPatternVar<S>>::new(
        a,
        Selector::Smallest,
    ));
    let mut out = Vec::new();
    s.solve_all_with(|st| {
        out.push(itemset_of(st, a));
        SearchControl::Continue
    });
    out.sort();
    out
}

/// `a <lex a` has no solution and `a <=lex a` keeps every itemset: when
/// the filtering excludes an item on the x side and requires it on the y
/// side, the require must fail rather than be skipped (skipping it would
/// accept `[[1], []]`).
#[test]
fn lexless_same_variable_on_both_sides() {
    assert!(lexless_same_var::<TrailingStateManager>(true).is_empty());
    assert!(lexless_same_var::<CopyingStateManager>(true).is_empty());
    let all = vec![vec![], vec![1], vec![1, 2], vec![2]];
    assert_eq!(lexless_same_var::<TrailingStateManager>(false), all);
    assert_eq!(lexless_same_var::<CopyingStateManager>(false), all);
}

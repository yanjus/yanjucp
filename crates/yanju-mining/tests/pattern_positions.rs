// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The bounded symbol view of a sequence pattern variable
//! (`add_symbol_view`, `SequencePositions`) and the generic `Regular`
//! propagator on positional variables (the prefix-array-view versus
//! direct-automaton comparison of the report, §10.7):
//! * PV + view + `Regular` = PV + `PrefixAutomaton` = brute force, with
//!   pattern branching and with branching on the view only (the view must
//!   drive the variable to a fixed pattern by itself);
//! * NV (`Ppic` positions) + `Regular` and STD + `Regular` = brute force;
//! * view + `Among` = `SymbolCount`.

use proptest::prelude::*;
use std::collections::BTreeSet;
use std::sync::Arc;
use yanju_core::variables::VariableStore;
use yanju_core::{
    CopyingStateManager, Domain, PropId, PropagResult, Propagator, SearchControl, Solver,
    StateManager, StructVar, TrailingStateManager, VarId,
};
use yanju_mining::data::SequenceDb;
use yanju_mining::decomp::post_std_sequence;
use yanju_mining::pattern::{
    add_sequence_var, add_symbol_view, post_min_support, post_prefix_automaton,
    post_sequence_length, post_symbol_count, post_unit_append, sequence_of, Dfa, PatternBranching,
    Selector, SequencePatternVar, SequencePositions,
};
use yanju_mining::spm;
use yanju_propagators::{regular::Regular, Among};
use yanju_search::{StaticOrder, ValueOrder};

type Sv<S> = SequencePatternVar<S>;
type Pat = Vec<u32>;

const N: usize = 6; // symbols 1..6 (0 = epsilon)

fn all_frequent(db: &SequenceDb, minsup: usize, max_len: usize) -> BTreeSet<Pat> {
    let mut set = BTreeSet::new();
    set.insert(vec![]);
    for s in db.sequences() {
        for mask in 1u32..(1 << s.len()) {
            let p: Pat = (0..s.len())
                .filter(|j| mask & (1 << j) != 0)
                .map(|j| s[j])
                .collect();
            set.insert(p);
        }
    }
    set.into_iter()
        .filter(|p| p.len() <= max_len && spm::support(db, p) >= minsup)
        .collect()
}

fn pid<S: StateManager>(s: &Solver<S>) -> PropId {
    s.next_prop_id()
}

#[derive(Clone)]
enum Q {
    Dfa(Dfa),
    /// symbol, lo, hi
    Count(u32, usize, usize),
}

impl Q {
    fn keep(&self, p: &[u32]) -> bool {
        match self {
            Q::Dfa(d) => d.accepts(p),
            Q::Count(a, lo, hi) => {
                let c = p.iter().filter(|&&x| x == *a).count();
                c >= *lo && c <= *hi
            }
        }
    }
}

/// Post `q` natively on positional variables.
fn post_native<S: StateManager>(s: &mut Solver<S>, ps: &[VarId], q: &Q) {
    match q {
        Q::Dfa(d) => {
            let id = pid(s);
            s.add_constraint(Regular::<S>::new(id, ps.to_vec(), Arc::new(d.padded())));
        }
        Q::Count(a, lo, hi) => {
            let c = s.add_int_var(Domain::from_range(*lo as i64, *hi as i64));
            let id = pid(s);
            s.add_constraint(Among::<S>::new(id, ps.to_vec(), vec![*a as i64], c));
        }
    }
}

/// PV model; `view`: post `q` through the symbol view (else directly on the
/// variable); `branch_view`: branch on the view variables only; `unit`:
/// post `UnitAppend`.
fn pv<S: StateManager + Default>(
    db: &SequenceDb,
    minsup: usize,
    l: usize,
    q: &Q,
    view: bool,
    branch_view: bool,
    unit: bool,
) -> (BTreeSet<Pat>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_sequence_var(&mut s, db);
    post_min_support::<S, Sv<S>>(&mut s, x, minsup);
    if unit {
        post_unit_append(&mut s, x);
    }
    let ps = if view || branch_view {
        add_symbol_view(&mut s, x, l)
    } else {
        post_sequence_length(&mut s, x, 0, l);
        vec![]
    };
    if view {
        post_native(&mut s, &ps, q);
    } else {
        match q {
            Q::Dfa(d) => post_prefix_automaton(&mut s, x, d.clone()),
            Q::Count(a, lo, hi) => post_symbol_count(&mut s, x, *a, *lo, *hi),
        }
    }
    if branch_view {
        s.set_branching(StaticOrder::new(ps.clone(), ValueOrder::Min));
    } else {
        s.set_branching(PatternBranching::<Sv<S>>::new(
            x,
            Selector::MaxExtensionSupport,
        ));
    }
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        assert!(st.struct_var::<Sv<S>>(x).unwrap().is_fixed(), "unfixed PV");
        let p = sequence_of(st, x);
        for (j, &v) in ps.iter().enumerate() {
            let want = p.get(j).map_or(0, |&a| a as i64);
            let xv = st.get_int_var(v);
            assert_eq!((xv.min(), xv.max()), (want, want), "view position {j}");
        }
        assert!(out.insert(p), "duplicate");
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn nv(db: &SequenceDb, minsup: usize, l: usize, q: &Q, std: bool) -> BTreeSet<Pat> {
    let mut s = Solver::<TrailingStateManager>::new();
    let ps = if std {
        post_std_sequence(&mut s, l, minsup, db, None)
            .unwrap()
            .pattern
    } else {
        spm::post_ppic(&mut s, l, minsup, db)
    };
    post_native(&mut s, &ps, q);
    let mut out = BTreeSet::new();
    s.solve_all_with(|st| {
        out.insert(spm::decode(st, &ps));
        SearchControl::Continue
    });
    out
}

fn check(db: &SequenceDb, minsup: usize, l: usize, q: &Q) {
    let want: BTreeSet<Pat> = all_frequent(db, minsup, l)
        .into_iter()
        .filter(|p| q.keep(p))
        .collect();
    let (direct, n_direct) = pv::<TrailingStateManager>(db, minsup, l, q, false, false, false);
    assert_eq!(direct, want, "PV direct");
    let (viewed, n_view) = pv::<TrailingStateManager>(db, minsup, l, q, true, false, false);
    assert_eq!(viewed, want, "PV view");
    let (unit, n_unit) = pv::<TrailingStateManager>(db, minsup, l, q, false, false, true);
    assert_eq!(unit, want, "PV direct + unit append");
    assert!(
        n_unit <= n_direct,
        "unit {n_unit} > direct {n_direct} nodes"
    );
    let (unit_view, _) = pv::<CopyingStateManager>(db, minsup, l, q, true, false, true);
    assert_eq!(unit_view, want, "PV view + unit append");
    eprintln!(
        "NODES direct={n_direct} unit={n_unit} view={n_view} l={l} max={}",
        db.len_seq_max()
    );
    assert_eq!(
        pv::<CopyingStateManager>(db, minsup, l, q, true, false, false).0,
        want,
        "PV view copying"
    );
    assert_eq!(
        pv::<TrailingStateManager>(db, minsup, l, q, true, true, false).0,
        want,
        "PV branch on view"
    );
    // With L = the longest sequence, the view + native constraint is at
    // least as strong as the direct propagator (same next-symbol filtering,
    // plus the view appends a forced symbol by propagation where the
    // variable spends a decision). L larger: the lazy view can be weaker.
    if l == db.len_seq_max() {
        assert!(
            n_view <= n_direct,
            "view {n_view} > direct {n_direct} nodes"
        );
    }
    let nonempty: BTreeSet<Pat> = want.iter().filter(|p| !p.is_empty()).cloned().collect();
    if minsup >= 1 {
        assert_eq!(nv(db, minsup, l, q, false), nonempty, "NV");
        assert_eq!(nv(db, minsup, l, q, true), nonempty, "STD");
    }
}

fn automata() -> Vec<Dfa> {
    let n = N + 1;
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
    vec![
        Dfa::contains_subsequence(n, &[2, 3]).unwrap(),
        Dfa::contains_subsequence(n, &[1]).unwrap(),
        even,
        no_repeat,
    ]
}

fn fixture() -> SequenceDb {
    SequenceDb::new(
        vec![
            vec![1, 2, 3, 4],
            vec![2, 1, 3, 2, 3],
            vec![1, 3, 2],
            vec![4, 2, 5, 3],
            vec![1, 2, 6, 3, 1],
        ],
        None,
    )
    .unwrap()
}

#[test]
fn fixture_regular_and_count() {
    let db = fixture();
    for minsup in 1..4 {
        for l in [1, 2, 3, 5, 6] {
            for d in automata() {
                check(&db, minsup, l, &Q::Dfa(d));
            }
            check(&db, minsup, l, &Q::Count(2, 1, 1));
            check(&db, minsup, l, &Q::Count(3, 0, 1));
        }
    }
    check(&db, 0, 3, &Q::Dfa(automata()[0].clone()));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn random_regular_and_count(
        seqs in prop::collection::vec(prop::collection::vec(1u32..=N as u32, 0..=6), 1..=5),
        minsup in 1usize..3,
        l in 1usize..8,
        k in 0usize..4,
        a in 1u32..=N as u32, lo in 0usize..2, span in 0usize..2,
    ) {
        let db = SequenceDb::new(seqs, None).unwrap();
        check(&db, minsup, l, &Q::Dfa(automata()[k].clone()));
        check(&db, minsup, l, &Q::Count(a, lo, lo + span));
    }
}

/// Fix-point invariants of `SequencePositions` (its filtering strength),
/// checked directly after random reductions on both sides.
fn view_walk(db: &SequenceDb, l: usize, ops: &[(u8, u8, u8)]) {
    let mut sm = TrailingStateManager::default();
    let mut store = VariableStore::<TrailingStateManager>::new();
    let x = store.add_struct_var(Box::new(Sv::new(db, &mut sm)));
    let ps: Vec<VarId> = (0..l)
        .map(|_| store.add_int_var(Domain::from_range(0, db.n_items() as i64)))
        .collect();
    let mut p = SequencePositions::new(PropId(0), x, ps.clone());
    for &(op, a, j) in ops {
        if p.propagate(&mut sm, &mut store) == PropagResult::Failure {
            return;
        }
        // invariants at the fix-point
        let v = store.struct_var::<Sv<TrailingStateManager>>(x).unwrap();
        let len = v.prefix().len();
        assert!(len <= l);
        for (k, &a) in v.prefix().iter().enumerate() {
            let d = store.get_int_var(ps[k]);
            assert_eq!(
                (d.min(), d.max()),
                (a as i64, a as i64),
                "prefix position {k}"
            );
        }
        if v.is_terminated() {
            for &q in &ps[len..] {
                assert_eq!(store.get_int_var(q).max(), 0, "tail after termination");
            }
        } else {
            assert!(len < l, "prefix reached L without termination");
            let d: BTreeSet<i64> = store.get_int_var(ps[len]).domain().iter().collect();
            let mut want: BTreeSet<i64> = v.frontier().iter().map(|&a| a as i64).collect();
            if v.may_terminate() {
                want.insert(0);
            }
            assert_eq!(
                d, want,
                "next position = frontier (+ 0 iff the pattern may end)"
            );
            let lo = d.iter().next().copied();
            assert!(
                !(d.len() == 1 && lo.is_some()),
                "fixed next position not applied"
            );
        }
        for w in ps.windows(2) {
            let (a, b) = (store.get_int_var(w[0]), store.get_int_var(w[1]));
            if a.max() == 0 {
                assert_eq!(b.max(), 0, "epsilon tail");
            }
            if !b.contains(0) {
                assert!(!a.contains(0), "symbol before a symbol");
            }
        }
        // a random reduction
        let v = store.struct_var_mut::<Sv<TrailingStateManager>>(x).unwrap();
        let fr = v.frontier().to_vec();
        let r = match op % 6 {
            0 if !fr.is_empty() => v.append(fr[a as usize % fr.len()], &mut sm),
            1 if !fr.is_empty() => v.exclude_next(fr[a as usize % fr.len()], &mut sm),
            2 => v.forbid_terminate(&mut sm),
            _ => {
                let q = ps[j as usize % l];
                let val = (a as usize % (db.n_items() + 1)) as i64;
                store.get_int_var_mut(q).remove(val, &mut sm)
            }
        };
        if r == PropagResult::Failure {
            return;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn view_fixpoint_invariants(
        seqs in prop::collection::vec(prop::collection::vec(1u32..=4, 0..=6), 1..=5),
        l in 1usize..7,
        ops in prop::collection::vec((0u8..6, any::<u8>(), any::<u8>()), 0..30),
    ) {
        let db = SequenceDb::new(seqs, None).unwrap();
        view_walk(&db, l, &ops);
    }
}

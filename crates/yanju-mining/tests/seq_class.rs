// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Class supports of sequential patterns. The PV model (one projected
//! database, `SeqClassSupports`) and the NV model (positional variables,
//! PPIC on the whole database, one `PpicSup` per class) enumerate exactly
//! the brute-force patterns with support `>= θ` and class supports `>=
//! (θ1, θ0)`, with the class supports, and explore the same tree under
//! aligned models and branchings (PV: non-empty, unit append, terminate
//! first, smallest symbol; NV: epsilon first, smallest symbol).

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::SequenceDb;
use yanju_mining::pattern::{
    add_seq_class_support_vars, add_sequence_var, post_min_support, post_sequence_length,
    post_unit_append, sequence_of, BranchingChain, PatternBranching, Selector, SequencePatternVar,
};
use yanju_mining::spm;
use yanju_search::{StaticOrder, ValueOrder};

type S = TrailingStateManager;
type Sp = SequencePatternVar<S>;
type Row = (Vec<u32>, i64, i64);

fn is_sub(p: &[u32], s: &[u32]) -> bool {
    let mut k = 0;
    for &x in s {
        if k < p.len() && x == p[k] {
            k += 1;
        }
    }
    k == p.len()
}

fn brute(db: &SequenceDb, labels: &[u8], theta: usize, t1: usize, t0: usize) -> BTreeSet<Row> {
    let mut cands = BTreeSet::new();
    for s in db.sequences() {
        for mask in 1u32..(1 << s.len()) {
            cands.insert(
                (0..s.len())
                    .filter(|j| mask >> j & 1 == 1)
                    .map(|j| s[j])
                    .collect::<Vec<u32>>(),
            );
        }
    }
    cands
        .into_iter()
        .filter_map(|p| {
            let (mut pos, mut neg) = (0, 0);
            for (sid, s) in db.sequences().iter().enumerate() {
                if is_sub(&p, s) {
                    if labels[sid] == 1 {
                        pos += 1
                    } else {
                        neg += 1
                    }
                }
            }
            (pos + neg >= theta && pos >= t1 && neg >= t0).then_some((p, pos as i64, neg as i64))
        })
        .collect()
}

fn pv(db: &SequenceDb, labels: &[u8], theta: usize, t1: usize, t0: usize) -> (BTreeSet<Row>, u64) {
    let mut s = Solver::<S>::new();
    let x = add_sequence_var(&mut s, db);
    post_min_support::<S, Sp>(&mut s, x, theta);
    // Aligned with the positional model: non-empty, a forced next symbol
    // appended by propagation (a singleton domain there).
    post_sequence_length(&mut s, x, 1, db.len_seq_max().max(1));
    post_unit_append(&mut s, x);
    let (p, n) = add_seq_class_support_vars(&mut s, x, labels).unwrap();
    {
        let (sm, st) = s.parts_mut();
        let _ = st.get_int_var_mut(p).update_min(t1 as i64, sm);
        let _ = st.get_int_var_mut(n).update_min(t0 as i64, sm);
    }
    s.set_branching(
        BranchingChain::new()
            .then(PatternBranching::<Sp>::new(x, Selector::Smallest).terminate_first())
            .finally(StaticOrder::new(vec![p, n], ValueOrder::Min)),
    );
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        let q = sequence_of(st, x);
        if !q.is_empty() {
            out.insert((q, st.get_int_var(p).min(), st.get_int_var(n).min()));
        }
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn nv(db: &SequenceDb, labels: &[u8], theta: usize, t1: usize, t0: usize) -> (BTreeSet<Row>, u64) {
    let split = |c: u8| {
        let seqs: Vec<Vec<u32>> = db
            .sequences()
            .iter()
            .zip(labels)
            .filter(|(_, &l)| l == c)
            .map(|(s, _)| s.to_vec())
            .collect();
        SequenceDb::with_n_items(seqs, None, Some(db.n_items())).unwrap()
    };
    let (dpos, dneg) = (split(1), split(0));
    let mut s = Solver::<S>::new();
    let l = db.len_seq_max().max(1);
    let ps = spm::post_ppic(&mut s, l, theta, db);
    let p = s.add_int_var(Domain::from_range(t1 as i64, dpos.n_seqs() as i64));
    let n = s.add_int_var(Domain::from_range(t0 as i64, dneg.n_seqs() as i64));
    spm::post_ppic_sup(&mut s, &ps, p, &dpos);
    spm::post_ppic_sup(&mut s, &ps, n, &dneg);
    let mut order = ps.clone();
    order.extend([p, n]);
    s.set_branching(StaticOrder::new(order, ValueOrder::Min));
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        out.insert((
            spm::decode(st, &ps),
            st.get_int_var(p).min(),
            st.get_int_var(n).min(),
        ));
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

fn labelled() -> impl Strategy<Value = (SequenceDb, Vec<u8>)> {
    (1usize..=8).prop_flat_map(|n| {
        (
            prop::collection::vec(prop::collection::vec(1u32..=4, 1..=6), n),
            prop::collection::vec(0u8..2, n),
        )
            .prop_map(|(rows, labels)| (SequenceDb::new(rows, None).unwrap(), labels))
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn class_supports_match((db, labels) in labelled(), theta in 1usize..3, t1 in 0usize..3, t0 in 0usize..3) {
        let want = brute(&db, &labels, theta, t1, t0);
        let (a, na) = pv(&db, &labels, theta, t1, t0);
        let (b, nb) = nv(&db, &labels, theta, t1, t0);
        prop_assert_eq!(&a, &want);
        prop_assert_eq!(&b, &want);
        prop_assert_eq!(na, nb, "PV vs NV nodes");
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The sequence-of-itemsets pattern variable with `MinSupport`
//! enumerates exactly the frequent patterns of a brute-force miner, each
//! once, with their supports.

use proptest::prelude::*;
use std::collections::BTreeMap;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::pattern::{
    post_min_support, ItemsetSeqDb, ItemsetSequencePatternVar, PatternBranching, PatternVar,
    Selector,
};

type S = TrailingStateManager;
type P = ItemsetSequencePatternVar<S>;

/// All frequent non-empty patterns (level-wise: every frequent pattern has
/// a frequent parent by removing its last refinement).
fn brute(db: &ItemsetSeqDb, minsup: usize) -> BTreeMap<Vec<Vec<u32>>, usize> {
    let n = db.n_items() as u32;
    let mut out = BTreeMap::new();
    let mut level: Vec<Vec<Vec<u32>>> = vec![vec![]];
    while !level.is_empty() {
        let mut next = Vec::new();
        for p in &level {
            let mut cands = Vec::new();
            for a in 1..n {
                let mut q = p.clone();
                q.push(vec![a]);
                cands.push(q);
                if let Some(last) = p.last() {
                    if a > *last.last().unwrap() {
                        let mut q = p.clone();
                        q.last_mut().unwrap().push(a);
                        cands.push(q);
                    }
                }
            }
            for q in cands {
                let s = db.support(&q);
                if s >= minsup {
                    out.insert(q.clone(), s);
                    next.push(q);
                }
            }
        }
        level = next;
    }
    out
}

fn pv(db: &ItemsetSeqDb, minsup: usize) -> (BTreeMap<Vec<Vec<u32>>, usize>, usize) {
    let mut s = Solver::<S>::new();
    let v = ItemsetSequencePatternVar::new(db, s.state_manager_mut());
    let x = s.store_mut().add_struct_var(Box::new(v));
    post_min_support::<S, P>(&mut s, x, minsup);
    s.set_branching(PatternBranching::<P>::new(x, Selector::Smallest));
    let mut out = BTreeMap::new();
    let mut dups = 0;
    s.solve_all_with(|st| {
        let v = st.struct_var::<P>(x).unwrap();
        let p = v.itemsets();
        if !p.is_empty() && out.insert(p, v.support()).is_some() {
            dups += 1;
        }
        SearchControl::Continue
    });
    (out, dups)
}

fn sdb() -> impl Strategy<Value = ItemsetSeqDb> {
    (2u32..=5, 1usize..=12).prop_flat_map(|(n_items, n_seqs)| {
        proptest::collection::vec(
            proptest::collection::vec(proptest::collection::vec(1..=n_items, 1..=3), 0..=5),
            n_seqs,
        )
        .prop_map(ItemsetSeqDb::new)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    #[test]
    fn enumerates_the_frequent_itemset_sequences(db in sdb(), f in 0.05f64..0.7) {
        let minsup = ((db.n_seqs() as f64 * f).ceil() as usize).max(1);
        let (got, dups) = pv(&db, minsup);
        prop_assert_eq!(dups, 0);
        prop_assert_eq!(got, brute(&db, minsup));
    }
}

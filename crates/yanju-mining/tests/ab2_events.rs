// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The event-driven fix-point (`yanju_core::events::EventFixPoint`, each
//! pattern propagator subscribed to the events it depends on) reaches the
//! same fix-points as the default loop: same solutions and same node counts
//! on every pattern-variable model, with and without the coarse-events
//! ablation, and with interacting integer views.

use proptest::prelude::*;
use std::collections::BTreeSet;
use yanju_core::events::EventFixPoint;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::{SequenceDb, TransactionDb};
use yanju_mining::fim;
use yanju_mining::pattern::{
    add_class_support_vars, add_itemset_var, add_rule_vars, add_sequence_var, add_size_var,
    add_support_var, add_timed_sequence_var, add_weight_var, class_mask, itemset_of,
    post_association_rule, post_closed_itemset, post_closed_itemset_with, post_min_span_bound,
    post_min_support, post_prefix_automaton, post_sequence_length, post_symbol_count,
    post_unit_append, sequence_of, BranchingChain, ClosedOptions, Dfa, ItemsetPatternVar,
    PatternBranching, Selector, SequencePatternVar,
};
use yanju_mining::spm::TimeOptions;
use yanju_search::{StaticOrder, ValueOrder};
mod common;
use common::gen::tdb_dense_labelled;

type S = TrailingStateManager;
type Ip = ItemsetPatternVar<S>;
type Sp = SequencePatternVar<S>;

fn run(
    mut s: Solver<S>,
    events: bool,
    decode: impl Fn(&yanju_core::variables::VariableStore<S>) -> Vec<u32>,
) -> (BTreeSet<Vec<u32>>, u64) {
    if events {
        s.add_property(EventFixPoint::<S>::new());
    }
    let mut out = BTreeSet::new();
    let r = s.solve_all_with(|st| {
        out.insert(decode(st));
        SearchControl::Continue
    });
    (out, r.stats.nodes)
}

/// Itemset models: 0 frequent, 1 closed, 2 closed + DC, 3 support view +
/// size + weight, 4 class supports (labels), 5 association rules.
fn itemset_model(
    db: &TransactionDb,
    model: u8,
    minsup: usize,
    events: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let order = fim::support_order(db);
    if model == 5 {
        let (x, y) = add_rule_vars(&mut s, db);
        post_association_rule(&mut s, x, y, minsup, 6, 10).unwrap();
        s.set_branching(
            BranchingChain::new()
                .then(
                    PatternBranching::<Ip>::new(x, Selector::Static(order.clone())).refute_first(),
                )
                .finally(PatternBranching::<Ip>::new(y, Selector::Static(order)).refute_first()),
        );
        return run(s, events, move |st| {
            let mut p = itemset_of(st, x);
            p.push(u32::MAX);
            p.extend(itemset_of(st, y));
            p
        });
    }
    let x = add_itemset_var(&mut s, db);
    let mut tail = Vec::new();
    match model {
        0 => post_min_support::<S, Ip>(&mut s, x, minsup),
        1 => {
            post_min_support::<S, Ip>(&mut s, x, minsup);
            post_closed_itemset(&mut s, x);
        }
        2 => {
            post_min_support::<S, Ip>(&mut s, x, minsup);
            post_closed_itemset_with(
                &mut s,
                x,
                ClosedOptions {
                    unshared: false,
                    dc_minsup: Some(minsup),
                },
            );
        }
        3 => {
            let sup = add_support_var::<S, Ip>(&mut s, x);
            let size = add_size_var(&mut s, x);
            let w = add_weight_var(
                &mut s,
                x,
                (0..db.n_items() as u64).map(|i| i % 4 + 1).collect(),
            );
            let (sm, st) = s.parts_mut();
            let _ = st.get_int_var_mut(sup).update_min(minsup as i64, sm);
            let _ = st.get_int_var_mut(size).update_max(3, sm);
            let _ = st.get_int_var_mut(w).update_max(7, sm);
            tail = vec![sup, size, w];
        }
        _ => {
            post_min_support::<S, Ip>(&mut s, x, minsup);
            let pm = class_mask(db, 1).unwrap();
            let nm = class_mask(db, 0).unwrap();
            let v = add_class_support_vars(&mut s, x, vec![pm, nm]).unwrap();
            let (sm, st) = s.parts_mut();
            let _ = st.get_int_var_mut(v[0]).update_min(1, sm);
            let _ = st
                .get_int_var_mut(v[1])
                .update_max((db.n_trans() / 3) as i64, sm);
            tail = v;
        }
    }
    let b = PatternBranching::<Ip>::new(x, Selector::Static(order)).refute_first();
    if tail.is_empty() {
        s.set_branching(b);
    } else {
        s.set_branching(
            BranchingChain::new()
                .then(b)
                .finally(StaticOrder::new(tail, ValueOrder::Min)),
        );
    }
    run(s, events, move |st| itemset_of(st, x))
}

/// Sequence models: 0 plain, 1 automaton + length, 2 symbol count + unit
/// append, 3 timed with the span bound.
fn sequence_model(
    db: &SequenceDb,
    model: u8,
    minsup: usize,
    events: bool,
) -> (BTreeSet<Vec<u32>>, u64) {
    let mut s = Solver::<S>::new();
    let x = if model == 3 {
        let o = TimeOptions {
            min_span: 2,
            max_span: u64::MAX,
            min_gap: 0,
            max_gap: u64::MAX,
        };
        add_timed_sequence_var(&mut s, db, o).unwrap()
    } else {
        add_sequence_var(&mut s, db)
    };
    post_min_support::<S, Sp>(&mut s, x, minsup);
    match model {
        1 => {
            post_prefix_automaton(
                &mut s,
                x,
                Dfa::contains_subsequence(db.n_items(), &[1, 2]).unwrap(),
            );
            post_sequence_length(&mut s, x, 1, 4);
        }
        2 => {
            post_symbol_count(&mut s, x, 2, 1, 2);
            post_unit_append(&mut s, x);
        }
        3 => post_min_span_bound(&mut s, x, minsup).unwrap(),
        _ => {}
    }
    s.set_branching(PatternBranching::<Sp>::new(
        x,
        Selector::MaxExtensionSupport,
    ));
    run(s, events, move |st| sequence_of(st, x))
}

fn tdb() -> impl Strategy<Value = TransactionDb> {
    tdb_dense_labelled(2..=7, 1..=100, 25..85)
}

fn sdb() -> impl Strategy<Value = SequenceDb> {
    (1usize..=7).prop_flat_map(|n| {
        prop::collection::vec(prop::collection::vec(1u32..=4, 0..=8), n)
            .prop_map(|rows| SequenceDb::new(rows, None).unwrap())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn itemset_models_same_tree(db in tdb(), frac in 0.0f64..0.6, model in 0u8..6) {
        let minsup = ((db.n_trans() as f64 * frac).ceil() as usize).max(1);
        let a = itemset_model(&db, model, minsup, false);
        let b = itemset_model(&db, model, minsup, true);
        prop_assert_eq!(a, b);
    }

    #[test]
    fn sequence_models_same_tree(db in sdb(), minsup in 1usize..4, model in 0u8..4) {
        let a = sequence_model(&db, model, minsup, false);
        let b = sequence_model(&db, model, minsup, true);
        prop_assert_eq!(a, b);
    }
}

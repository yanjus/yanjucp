// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Decision-tree model builder, value orderings, OscaR's string format and
//! `Validation`, and the timeout path.

use std::time::Duration;
use yanju_core::{PropagResult, Solver, TrailingStateManager};
use yanju_mining::data::LabeledBinaryDb;
use yanju_mining::tree::{
    learn_optimal_tree, DTree, DecisionTree, MinLeaf, TreeConfig, ValueOrdering, TIE,
};
use yanju_propagators::prop_fifo::PropFifo;
use yanju_search::AndOrConfig;

fn leaf(class: u8, error: usize) -> DecisionTree {
    DecisionTree::Leaf { class, error }
}

fn node(feature: u32, present: DecisionTree, absent: DecisionTree) -> DecisionTree {
    DecisionTree::Node {
        feature,
        present: Box::new(present),
        absent: Box::new(absent),
    }
}

// ---- OscaR string format / Validation -------------------------------------

#[test]
fn display_uses_oscar_zero_based_features() {
    let t = node(3, leaf(1, 0), node(1, leaf(0, 2), leaf(TIE, 1)));
    assert_eq!(t.to_string(), "2(1:0,0(0:2,2:1))");
    assert_eq!("2(1:0,0(0:2,2:1))".parse::<DecisionTree>().unwrap(), t);
    assert_eq!(t.depth(), 2);
    assert_eq!(t.n_leaves(), 3);
    assert_eq!(t.error(), 3);
    assert_eq!(" 1:7 ".parse::<DecisionTree>().unwrap(), leaf(1, 7));
}

#[test]
fn parse_rejects_malformed_trees() {
    for bad in [
        "",
        "3",
        "3:",
        "3:1",
        "1(0:0)",
        "1(0:0,1:0",
        "1(0:0;1:0)",
        "x",
        "0:0,",
        "1(0:0,1:0))",
        "99999999999(0:0,1:0)",
    ] {
        assert!(bad.parse::<DecisionTree>().is_err(), "{bad:?} accepted");
    }
    // Deeply nested input does not overflow the stack.
    let deep = "0(".repeat(100_000);
    assert!(deep.parse::<DecisionTree>().is_err());
}

#[test]
fn validation_counts_ties_as_correct_like_oscar() {
    // Feature 1 present -> class 1; absent -> tie.
    let t: DecisionTree = "0(1:0,2:1)".parse().unwrap();
    let db = LabeledBinaryDb::new(
        vec![vec![1], vec![1], vec![], vec![], vec![2]],
        vec![1, 0, 1, 0, 0],
        None,
    )
    .unwrap();
    assert_eq!(t.classify(&[1]), 1);
    assert_eq!(t.classify(&[2]), TIE);
    assert_eq!(t.predict(&[2]), 0);
    let v = t.validate(&db);
    // Only row 2 (feature 1, class 0) is wrong for OscaR.
    assert_eq!(v.test_error, 1);
    assert_eq!(v.test_size, 5);
    assert!((v.test_accuracy - 0.8).abs() < 1e-12);
    // error_on: the tie leaf predicts 0, so row 3 (class 1, absent) is wrong too.
    assert_eq!(t.error_on(&db), 2);
}

// ---- Model builder ---------------------------------------------------------

/// Rows: feature 1 separates the classes except one row; feature 2 is noise;
/// feature 3 is present everywhere (useless).
fn sample_db() -> LabeledBinaryDb {
    LabeledBinaryDb::new(
        vec![
            vec![1, 3],
            vec![1, 2, 3],
            vec![1, 3],
            vec![2, 3],
            vec![3],
            vec![2, 3],
            vec![1, 3],
        ],
        vec![1, 1, 1, 0, 0, 0, 0],
        None,
    )
    .unwrap()
}

#[test]
fn value_orderings_follow_oscar() {
    let db = sample_db();
    let mut s = Solver::<TrailingStateManager>::new();
    let tree = DTree::new(&mut s, &db, 2).unwrap();
    assert_eq!(tree.n_nodes(), 7);
    assert_eq!(tree.n_decisions(), 3);
    assert_eq!(tree.value_ordering(), &[1, 2, 3]);
    assert_eq!(
        tree.compute_value_ordering(ValueOrdering::Lexico),
        vec![1, 2, 3]
    );
    // Feature 1: take (3+, 1-), drop (0+, 3-): error 1, imbalance 1.
    // Feature 2: take (1+, 2-), drop (2+, 2-): error 3, imbalance 1.
    // Feature 3: take (3+, 4-), drop (0, 0): error 3, imbalance 7.
    assert_eq!(
        tree.compute_value_ordering(ValueOrdering::MinError),
        vec![1, 2, 3]
    );
    // Feature 3 has gain 0, feature 2 a small positive gain.
    assert_eq!(
        tree.compute_value_ordering(ValueOrdering::Entropy),
        vec![1, 2, 3]
    );
    // Paths: node 4 is present-then-absent.
    assert_eq!(tree.take_path(4), &[tree.decision(0)]);
    assert_eq!(tree.reject_path(4), &[tree.decision(1)]);
    assert!(tree.take_path(0).is_empty() && tree.reject_path(0).is_empty());
}

#[test]
fn depth_out_of_range_is_rejected() {
    let db = sample_db();
    let mut s = Solver::<TrailingStateManager>::new();
    assert!(DTree::new(&mut s, &db, 0).is_err());
    assert!(DTree::new(&mut s, &db, 17).is_err());
}

#[test]
fn manual_model_and_search_match_learner() {
    let db = sample_db();
    for heuristic in [
        ValueOrdering::Lexico,
        ValueOrdering::Entropy,
        ValueOrdering::MinError,
    ] {
        let mut s = Solver::<TrailingStateManager>::new();
        s.add_property(PropFifo::new());
        let mut tree = DTree::new(&mut s, &db, 2).unwrap();
        let r = tree.post_default(&mut s, 1, false, heuristic).unwrap();
        assert_ne!(r, PropagResult::Failure);
        // cstRemoveUseless dropped feature 3 (no row lacks it).
        assert!(!s.store().get_int_var(tree.decision(0)).contains(3));
        let res = tree.search(&mut s, &AndOrConfig::default());
        assert_eq!(s.depth(), 0);
        assert_eq!(res.cost, Some(1));
        let t = res.solution.unwrap();
        assert_eq!(t.error_on(&db), 1);
        let learned = learn_optimal_tree(
            &db,
            TreeConfig {
                depth: 2,
                heuristic,
                ..TreeConfig::default()
            },
        );
        assert_eq!(learned.error, Some(1));
        assert!(learned.stats.search.nodes > 0);
        assert!(learned.stats.n_vars > 0 && learned.stats.n_constraints > 0);
    }
}

#[test]
fn optional_constraints_keep_the_optimum() {
    // Redundant sums and the all-different path constraint (complete trees)
    // do not change the result.
    let db = sample_db();
    let mut s = Solver::<TrailingStateManager>::new();
    let mut tree = DTree::new(&mut s, &db, 1).unwrap();
    assert_ne!(
        tree.post_default(&mut s, 0, true, ValueOrdering::Lexico)
            .unwrap(),
        PropagResult::Failure
    );
    tree.cst_redundant_sums(&mut s);
    tree.cst_all_diff_path(&mut s);
    let res = tree.search(&mut s, &AndOrConfig::default());
    assert_eq!(res.cost, Some(1));
    assert_eq!(res.solution.unwrap().to_string(), "0(1:1,0:0)");
    // No empty leaves + value 0 allowed: still the same depth-1 optimum.
    let mut s = Solver::<TrailingStateManager>::new();
    let tree = DTree::new(&mut s, &db, 1).unwrap();
    assert_ne!(tree.assign_root_counts(&mut s), PropagResult::Failure);
    tree.cst_count_sum(&mut s);
    tree.cst_sum_mini(&mut s);
    tree.cst_dummy(&mut s);
    tree.cst_cover_size(&mut s).unwrap();
    tree.cst_split_useful(&mut s);
    assert_ne!(tree.cst_no_empty_leaves(&mut s), PropagResult::Failure);
    let res = tree.search(
        &mut s,
        &AndOrConfig {
            cache: false,
            bound: false,
            time_limit: None,
        },
    );
    assert_eq!(res.cost, Some(1));
}

// ---- Timeout ---------------------------------------------------------------

fn synthetic(n_rows: usize, n_feat: u32, seed: u64) -> LabeledBinaryDb {
    let mut x = seed.max(1);
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..n_rows {
        let r: Vec<u32> = (1..=n_feat).filter(|_| next() < 0.5).collect();
        let l = ((r.contains(&1) && r.contains(&2)) || r.contains(&5)) ^ (next() < 0.15);
        rows.push(r);
        labels.push(l as u8);
    }
    LabeledBinaryDb::new(rows, labels, Some(n_feat as usize + 1)).unwrap()
}

#[test]
fn timeout_returns_a_valid_tree_or_none() {
    let db = synthetic(300, 20, 7);
    for ms in [0u64, 1, 5, 20] {
        let r = learn_optimal_tree(
            &db,
            TreeConfig {
                depth: 4,
                min_leaf: MinLeaf::Absolute(2),
                time_limit: Some(Duration::from_millis(ms)),
                ..TreeConfig::default()
            },
        );
        if ms == 0 {
            assert!(r.timed_out);
        }
        match (&r.tree, r.error) {
            (Some(t), Some(e)) => {
                assert_eq!(t.error_on(&db), e, "{ms} ms");
                assert_eq!(t.error(), e);
                assert!(t.depth() <= 4);
                assert!(e <= db.error_ub());
            }
            (None, None) => assert!(r.timed_out),
            _ => panic!("tree and error disagree"),
        }
    }
}

#[test]
fn percent_min_leaf() {
    assert_eq!(MinLeaf::Percent(10).threshold(57), 5);
    assert_eq!(MinLeaf::Absolute(3).threshold(57), 3);
    let db = synthetic(60, 6, 3);
    let r = learn_optimal_tree(
        &db,
        TreeConfig {
            depth: 2,
            min_leaf: MinLeaf::Percent(20),
            ..TreeConfig::default()
        },
    );
    let t = r.tree.unwrap();
    // Every leaf holds >= 12 rows.
    fn check(t: &DecisionTree, db: &LabeledBinaryDb, idx: Vec<usize>) {
        match t {
            DecisionTree::Leaf { .. } => assert!(idx.len() >= 12),
            DecisionTree::Node {
                feature,
                present,
                absent,
            } => {
                let (y, n): (Vec<usize>, Vec<usize>) = idx
                    .into_iter()
                    .partition(|&i| db.rows()[i].contains(feature));
                check(present, db, y);
                check(absent, db, n);
            }
        }
    }
    check(&t, &db, (0..db.n_trans()).collect());
}

/// `Duration::MAX` as "no limit" must not overflow the deadline.
#[test]
fn huge_time_limit_means_no_limit() {
    let db = synthetic(40, 5, 11);
    let r = learn_optimal_tree(
        &db,
        TreeConfig {
            depth: 2,
            time_limit: Some(Duration::MAX),
            ..TreeConfig::default()
        },
    );
    assert!(!r.timed_out);
    assert!(r.tree.is_some());
}

/// Untrusted tree strings: out-of-range features are errors, not panics;
/// an invalid feature 0 prints as `-1` (rejected back), not wrapped.
#[test]
fn tree_parser_rejects_overflowing_features() {
    assert!("18446744073709551615(0:0,0:0)"
        .parse::<DecisionTree>()
        .is_err());
    assert!("4294967295(0:0,0:0)".parse::<DecisionTree>().is_err());
    let bad = DecisionTree::Node {
        feature: 0,
        present: Box::new(DecisionTree::Leaf { class: 0, error: 0 }),
        absent: Box::new(DecisionTree::Leaf { class: 1, error: 0 }),
    };
    let s = bad.to_string();
    assert_eq!(s, "-1(0:0,1:0)");
    assert!(s.parse::<DecisionTree>().is_err());
}

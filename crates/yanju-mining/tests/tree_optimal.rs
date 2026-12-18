// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Brute-force optimality of the decision-tree learner: on small random
//! labelled databases, the learned error equals the minimum over every
//! tree of the allowed shape, for every cache / bound combination, every
//! value ordering and both state managers.

use yanju_core::{CopyingStateManager, TrailingStateManager};
use yanju_mining::data::LabeledBinaryDb;
use yanju_mining::tree::{
    learn_optimal_tree, learn_optimal_tree_with, DecisionTree, MinLeaf, TreeConfig, ValueOrdering,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn random_db(rng: &mut Rng) -> LabeledBinaryDb {
    let n_feat = 1 + rng.below(6) as u32;
    let n_rows = 1 + rng.below(40) as usize;
    let density = 0.2 + 0.6 * rng.unit();
    let pos_rate = rng.unit();
    // Labels partly explained by feature 1 and 2 so trees matter.
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..n_rows {
        let row: Vec<u32> = (1..=n_feat).filter(|_| rng.unit() < density).collect();
        let signal = row.contains(&1) ^ row.contains(&2.min(n_feat));
        let l = if rng.unit() < 0.3 {
            (rng.unit() < pos_rate) as u8
        } else {
            signal as u8
        };
        rows.push(row);
        labels.push(l);
    }
    LabeledBinaryDb::new(rows, labels, Some(n_feat as usize + 1)).unwrap()
}

/// Minimum error over trees of depth `<= d` (exactly `d` and every split
/// strictly useful if `complete`) with leaves of `>= max(t, 1)` rows and
/// no feature repeated on a path; `None` if there is none.
fn brute(
    db: &LabeledBinaryDb,
    idx: &[usize],
    used: &mut Vec<u32>,
    d: usize,
    t: usize,
    complete: bool,
) -> Option<usize> {
    let p = idx.iter().filter(|&&i| db.labels()[i] == 1).count();
    let m = idx.len() - p;
    let leaf_err = p.min(m);
    let min_size = t.max(1);
    let mut best = None;
    if (!complete || d == 0) && idx.len() >= min_size {
        best = Some(leaf_err);
    }
    if d == 0 {
        return best;
    }
    for f in 1..db.n_items() as u32 {
        if used.contains(&f) {
            continue;
        }
        let (yes, no): (Vec<usize>, Vec<usize>) =
            idx.iter().partition(|&&i| db.rows()[i].contains(&f));
        if yes.len() < min_size || no.len() < min_size {
            continue;
        }
        used.push(f);
        let a = brute(db, &yes, used, d - 1, t, complete);
        let b = a.and_then(|a| brute(db, &no, used, d - 1, t, complete).map(|b| a + b));
        used.pop();
        if let Some(e) = b {
            if complete && e >= leaf_err {
                continue;
            }
            if best.is_none_or(|x| e < x) {
                best = Some(e);
            }
        }
    }
    best
}

/// Structural checks of a learned tree against the constraints.
fn check_tree(
    db: &LabeledBinaryDb,
    tree: &DecisionTree,
    idx: &[usize],
    used: &mut Vec<u32>,
    d_left: usize,
    t: usize,
    complete: bool,
) {
    match tree {
        DecisionTree::Leaf { error, .. } => {
            assert!(
                idx.len() >= t.max(1),
                "leaf of {} rows (t = {t})",
                idx.len()
            );
            assert!(
                !complete || d_left == 0,
                "complete tree with a shallow leaf"
            );
            let p = idx.iter().filter(|&&i| db.labels()[i] == 1).count();
            assert_eq!(*error, p.min(idx.len() - p));
        }
        DecisionTree::Node {
            feature,
            present,
            absent,
        } => {
            assert!(d_left > 0, "tree too deep");
            assert!(!used.contains(feature), "feature repeated on a path");
            let (yes, no): (Vec<usize>, Vec<usize>) =
                idx.iter().partition(|&&i| db.rows()[i].contains(feature));
            used.push(*feature);
            check_tree(db, present, &yes, used, d_left - 1, t, complete);
            check_tree(db, absent, &no, used, d_left - 1, t, complete);
            used.pop();
        }
    }
}

const HEURISTICS: [ValueOrdering; 3] = [
    ValueOrdering::Lexico,
    ValueOrdering::Entropy,
    ValueOrdering::MinError,
];

fn run_case(db: &LabeledBinaryDb, cfg: TreeConfig, sm: usize) {
    let r = if sm == 0 {
        learn_optimal_tree_with::<TrailingStateManager>(db, cfg)
    } else {
        learn_optimal_tree_with::<CopyingStateManager>(db, cfg)
    };
    let t = cfg.min_leaf.threshold(db.n_trans());
    let all: Vec<usize> = (0..db.n_trans()).collect();
    let expected = brute(db, &all, &mut Vec::new(), cfg.depth, t, cfg.complete);
    assert!(!r.timed_out);
    assert_eq!(
        r.error,
        expected,
        "cfg {cfg:?} sm {sm} db rows {:?} labels {:?}; got tree {:?}",
        db.rows(),
        db.labels(),
        r.tree.as_ref().map(|t| t.to_string())
    );
    if let Some(tree) = &r.tree {
        assert_eq!(tree.error_on(db), r.error.unwrap(), "error_on != error");
        assert_eq!(tree.error(), r.error.unwrap());
        check_tree(db, tree, &all, &mut Vec::new(), cfg.depth, t, cfg.complete);
        // Round trip through OscaR's string format.
        assert_eq!(&tree.to_string().parse::<DecisionTree>().unwrap(), tree);
    } else {
        assert!(r.error.is_none());
    }
}

#[test]
fn learned_error_matches_brute_force() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut cases = 0;
    for db_i in 0..60 {
        let db = random_db(&mut rng);
        let min_leaf = match rng.below(5) {
            0 => MinLeaf::Absolute(0),
            1 => MinLeaf::Absolute(1),
            2 => MinLeaf::Absolute(2),
            3 => MinLeaf::Absolute(4),
            _ => MinLeaf::Percent(10),
        };
        for depth in 1..=3 {
            for complete in [false, true] {
                for (cache, bound) in [(true, true), (true, false), (false, true), (false, false)] {
                    let cfg = TreeConfig {
                        depth,
                        complete,
                        min_leaf,
                        heuristic: HEURISTICS[(db_i + depth) % 3],
                        cache,
                        bound,
                        time_limit: None,
                    };
                    run_case(&db, cfg, (db_i + depth + cache as usize) % 2);
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 60 * 3 * 2 * 4);
}

#[test]
fn both_state_managers_and_all_orderings_agree() {
    let mut rng = Rng(12345);
    for _ in 0..15 {
        let db = random_db(&mut rng);
        for heuristic in HEURISTICS {
            for sm in 0..2 {
                let cfg = TreeConfig {
                    depth: 2,
                    min_leaf: MinLeaf::Absolute(2),
                    heuristic,
                    ..TreeConfig::default()
                };
                run_case(&db, cfg, sm);
            }
        }
    }
}

#[test]
fn depth_zero_and_degenerate_databases() {
    // Depth 0: the root leaf.
    let db = LabeledBinaryDb::new(vec![vec![1], vec![], vec![1]], vec![1, 0, 0], None).unwrap();
    let r = learn_optimal_tree(
        &db,
        TreeConfig {
            depth: 0,
            ..TreeConfig::default()
        },
    );
    assert_eq!(r.error, Some(1));
    assert_eq!(r.tree.unwrap().to_string(), "0:1");
    // Depth 1 separates it perfectly: feature 1 is zero-based 0 in OscaR's format.
    let db = LabeledBinaryDb::new(vec![vec![1], vec![], vec![1]], vec![1, 0, 1], None).unwrap();
    let r = learn_optimal_tree(&db, TreeConfig::default());
    assert_eq!(r.error, Some(0));
    assert_eq!(r.tree.unwrap().to_string(), "0(1:0,0:0)");
    // Empty database: no tree (the right-most leaf must be non-empty).
    let empty = LabeledBinaryDb::new(vec![], vec![], Some(3)).unwrap();
    assert!(learn_optimal_tree(&empty, TreeConfig::default())
        .tree
        .is_none());
    // Leaves larger than the database.
    let r = learn_optimal_tree(
        &db,
        TreeConfig {
            min_leaf: MinLeaf::Absolute(4),
            ..TreeConfig::default()
        },
    );
    assert!(r.tree.is_none());
    // Single-class database: a pure root leaf even when splits are possible.
    let pure =
        LabeledBinaryDb::new(vec![vec![1], vec![2], vec![1, 2]], vec![1, 1, 1], None).unwrap();
    let r = learn_optimal_tree(&pure, TreeConfig::default());
    assert_eq!(r.tree.unwrap().to_string(), "1:0");
    // ...and no complete tree (every split must reduce the error).
    let r = learn_optimal_tree(
        &pure,
        TreeConfig {
            depth: 1,
            complete: true,
            ..TreeConfig::default()
        },
    );
    assert!(r.tree.is_none());
    // No features at all.
    let nofeat = LabeledBinaryDb::new(vec![vec![], vec![]], vec![1, 0], None).unwrap();
    let r = learn_optimal_tree(&nofeat, TreeConfig::default());
    assert_eq!(r.tree.unwrap().to_string(), "2:1");
}

#[test]
fn xor_needs_depth_two() {
    // label = f1 xor f2, with a distractor feature 3.
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for k in 0..16u32 {
        let (a, b, c) = (k & 1 == 1, k & 2 == 2, k & 4 == 4);
        let mut r = Vec::new();
        if a {
            r.push(1);
        }
        if b {
            r.push(2);
        }
        if c {
            r.push(3);
        }
        rows.push(r);
        labels.push((a ^ b) as u8);
    }
    let db = LabeledBinaryDb::new(rows, labels, None).unwrap();
    let r1 = learn_optimal_tree(
        &db,
        TreeConfig {
            depth: 1,
            ..TreeConfig::default()
        },
    );
    assert_eq!(r1.error, Some(8));
    let r2 = learn_optimal_tree(
        &db,
        TreeConfig {
            depth: 2,
            ..TreeConfig::default()
        },
    );
    assert_eq!(r2.error, Some(0));
    let tree = r2.tree.unwrap();
    assert_eq!(tree.depth(), 2);
    assert_eq!(tree.n_leaves(), 4);
    assert_eq!(tree.validate(&db).test_error, 0);
}

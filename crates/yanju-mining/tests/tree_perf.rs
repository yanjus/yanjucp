// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Perf smoke test of the decision-tree learner (ignored by default):
//!
//! ```text
//! cargo test -p yanju-mining --release --test tree_perf -- --ignored --nocapture
//! ```

use yanju_mining::data::LabeledBinaryDb;
use yanju_mining::tree::{learn_optimal_tree, MinLeaf, TreeConfig, ValueOrdering};

/// `n_rows` rows over features `1..=n_feat` (density 0.5, xorshift); the
/// label is a depth-3 concept over features 1..5 with 10% noise.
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
        let has = |f| r.contains(&f);
        let concept = if has(1) {
            has(2) || has(3)
        } else {
            has(4) && !has(5)
        };
        labels.push((concept ^ (next() < 0.1)) as u8);
        rows.push(r);
    }
    LabeledBinaryDb::new(rows, labels, Some(n_feat as usize + 1)).unwrap()
}

#[test]
#[ignore]
fn synthetic_30_features_1000_rows_depth_3() {
    let db = synthetic(1000, 30, 42);
    for heuristic in [
        ValueOrdering::Entropy,
        ValueOrdering::MinError,
        ValueOrdering::Lexico,
    ] {
        for (cache, bound) in [(true, true), (true, false), (false, true)] {
            let cfg = TreeConfig {
                depth: 3,
                min_leaf: MinLeaf::Absolute(5),
                heuristic,
                cache,
                bound,
                ..TreeConfig::default()
            };
            let r = learn_optimal_tree(&db, cfg);
            let tree = r.tree.expect("a tree");
            assert_eq!(tree.error_on(&db), r.error.unwrap());
            println!(
                "{heuristic:?} cache={cache} bound={bound}: error {} in {:?} \
                 ({} OR nodes, {} cache hits, {} entries) tree {tree}",
                r.error.unwrap(),
                r.stats.elapsed,
                r.stats.search.nodes,
                r.stats.search.cache_hits,
                r.stats.search.cache_entries,
            );
        }
    }
}

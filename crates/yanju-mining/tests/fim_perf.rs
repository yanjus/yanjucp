// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Perf smoke tests (ignored by default):
//!
//! ```text
//! cargo test -p yanju-mining --release --test fim_perf -- --ignored --nocapture
//! ```
//!
//! `synthetic_*` mine a seeded random database; `mushroom_*` mine OscaR's
//! mushroom dataset (OscaR's CoverSize / CoverClosure tests at minsup 0.4)
//! when `OSCAR_ML_FIM_DIR` points at OscaR's `pm/data/fim` directory.

mod fim_common;

use fim_common::StaticOrder;
use std::time::Instant;
use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::{absolute_minsup, Format, TransactionDb};
use yanju_mining::fim;

/// `n_trans` transactions over items `1..=n_items`, each item present with
/// probability `density` (xorshift, fixed seed).
fn synthetic(n_trans: usize, n_items: u32, density: f64, seed: u64) -> TransactionDb {
    let mut x = seed.max(1);
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let raw = (0..n_trans)
        .map(|_| (1..=n_items).filter(|_| next() < density).collect())
        .collect();
    TransactionDb::new(raw).unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Fim,
    Closed,
    CoverSize,
    CoverClosure,
}

/// Mine with the support-order branching; returns `(#patterns, seconds)`.
fn mine(db: &TransactionDb, minsup: usize, kind: Kind) -> (u64, f64) {
    let mut s = Solver::<TrailingStateManager>::new();
    let items = fim::add_item_vars(&mut s, db);
    match kind {
        Kind::Fim => {
            fim::post_fim(&mut s, &items, minsup, db).unwrap();
        }
        Kind::Closed => {
            fim::post_closed_fim(&mut s, &items, minsup, db).unwrap();
        }
        Kind::CoverSize | Kind::CoverClosure => {
            let sup = s.add_int_var(Domain::from_range(minsup as i64, db.n_trans() as i64));
            if matches!(kind, Kind::CoverSize) {
                fim::post_cover_size(&mut s, &items, sup, db).unwrap();
            } else {
                fim::post_cover_closure(&mut s, &items, sup, db).unwrap();
            }
        }
    }
    s.set_branching(StaticOrder {
        order: fim::support_order_vars(&items, db),
    });
    let t = Instant::now();
    let mut n = 0u64;
    let r = s.solve_all_with(|_| {
        n += 1;
        SearchControl::Continue
    });
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{kind:?}: {n} patterns, {:.3} s, {} nodes",
        secs, r.stats.nodes
    );
    (n, secs)
}

fn report(name: &str, db: &TransactionDb, minsup: usize) {
    println!(
        "{name}: {} transactions, {} items, density {:.3}, minsup {minsup}",
        db.n_trans(),
        db.n_items() - 1,
        db.density()
    );
    let (f, _) = mine(db, minsup, Kind::Fim);
    let (cs, _) = mine(db, minsup, Kind::CoverSize);
    assert_eq!(f, cs, "Fim and CoverSize disagree");
    let (c, _) = mine(db, minsup, Kind::Closed);
    let (cc, _) = mine(db, minsup, Kind::CoverClosure);
    assert_eq!(c, cc, "ClosedFim and CoverClosure disagree");
    assert!(c <= f);
}

#[test]
#[ignore]
fn synthetic_perf_smoke() {
    let db = synthetic(10_000, 50, 0.3, 42);
    report("synthetic", &db, absolute_minsup(0.02, db.n_trans()));
}

#[test]
#[ignore]
fn mushroom_oscar_minsup_04() {
    let Some(dir) = std::env::var_os("OSCAR_ML_FIM_DIR") else {
        eprintln!("OSCAR_ML_FIM_DIR not set: skipped");
        return;
    };
    let path = std::path::Path::new(&dir).join("mushroom.txt");
    let db = Format::Tdb
        .read_path(&path)
        .unwrap()
        .into_transactions()
        .unwrap();
    report("mushroom", &db, absolute_minsup(0.40, db.n_trans()));
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Perf smoke test of the `spm` globals on a synthetic database (ignored by
//! default). Run with
//! `cargo test -p yanju-mining --release --test spm_perf -- --ignored --nocapture`.

use std::time::Instant;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::SequenceDb;
use yanju_mining::spm::{self, TimeOptions};
use yanju_propagators::VarFifoStamped;

/// Deterministic skewed database: `n` sequences of length 10..40 over 100
/// items (low ids more frequent), timestamps with gaps 1..4.
fn synthetic(n: usize) -> SequenceDb {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let (mut seqs, mut times) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let len = 10 + (next() % 31) as usize;
        let mut s = Vec::with_capacity(len);
        let mut t = Vec::with_capacity(len);
        let mut now = 0u64;
        for _ in 0..len {
            let r = (next() % 10_000) as f64 / 10_000.0;
            s.push(1 + (r * r * 100.0) as u32);
            now += 1 + next() % 4;
            t.push(now);
        }
        seqs.push(s);
        times.push(t);
    }
    SequenceDb::new(seqs, Some(times)).unwrap()
}

#[test]
#[ignore]
fn perf_synthetic_sdb() {
    let db = synthetic(5_000);
    let minsup = db.n_seqs() / 10;
    let max_len = 10;
    eprintln!(
        "synthetic SDB: {} sequences, {} items, minsup {minsup}, L {max_len}",
        db.n_seqs(),
        db.n_items() - 1
    );
    let opts = TimeOptions::new(0, 40, 1, 10);
    for name in ["Ppic", "Ppdc", "PpMixed", "PpicT", "PpicT(min_span 5)"] {
        for ac2001 in [false, true] {
            let mut s = Solver::<TrailingStateManager>::new();
            if ac2001 {
                s.add_property(VarFifoStamped::new());
            }
            let t = Instant::now();
            let vars = match name {
                "Ppic" => spm::post_ppic(&mut s, max_len, minsup, &db),
                "Ppdc" => spm::post_ppdc(&mut s, max_len, minsup, &db),
                "PpMixed" => spm::post_ppmixed(&mut s, max_len, minsup, &db),
                "PpicT" => spm::post_ppict(&mut s, max_len, minsup, &db, opts).unwrap(),
                _ => spm::post_ppict(
                    &mut s,
                    max_len,
                    minsup,
                    &db,
                    TimeOptions {
                        min_span: 5,
                        ..opts
                    },
                )
                .unwrap(),
            };
            let built = t.elapsed();
            let mut longest = 0;
            let r = s.solve_all_with(|st| {
                longest = longest.max(spm::decode(st, &vars).len());
                SearchControl::Continue
            });
            eprintln!(
                "{name:<18} ac2001={ac2001:<5}: {:>6} patterns (longest {longest}), {} nodes, \
                 build {built:?}, total {:?}",
                r.stats.solutions_found,
                r.stats.nodes,
                t.elapsed()
            );
        }
    }
}

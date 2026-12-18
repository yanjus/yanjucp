// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Perf smoke test of the `fem` globals on a synthetic long sequence
//! (ignored by default). Run with
//! `cargo test -p yanju-mining --release --test fem_perf -- --ignored --nocapture`.

use std::time::Instant;
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::EventSequence;
use yanju_mining::fem::{self, TimeOptions};

#[test]
#[ignore]
fn perf_synthetic_long_sequence() {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let n = 50_000;
    let mut items = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    let mut now = 0u64;
    for _ in 0..n {
        let r = (next() % 10_000) as f64 / 10_000.0;
        items.push(1 + (r * r * 30.0) as u32);
        now += next() % 3;
        times.push(now);
    }
    let seq = EventSequence::new(items, Some(times)).unwrap();
    let minsup = n / 50;
    let max_len = 5;
    eprintln!(
        "synthetic sequence: {n} events, {} items, minsup {minsup}, L {max_len}",
        seq.n_items() - 1
    );
    // Without time constraints almost every episode is frequent (support
    // counts starts): 16.9M episodes of length <= 5 here, so L = 3.
    let cases = [
        ("EpisodeSupport", None, 3),
        (
            "EpisodeSupportT(0,20,1,6)",
            Some(TimeOptions::new(0, 20, 1, 6)),
            max_len,
        ),
        (
            "EpisodeSupportT(3,20,1,6)",
            Some(TimeOptions::new(3, 20, 1, 6)),
            max_len,
        ),
    ];
    for (name, opts, max_len) in cases {
        let mut s = Solver::<TrailingStateManager>::new();
        let t = Instant::now();
        let vars = match opts {
            None => fem::post_episode_support(&mut s, max_len, minsup, &seq),
            Some(o) => fem::post_episode_support_t(&mut s, max_len, minsup, &seq, o),
        };
        let mut longest = 0;
        let r = s.solve_all_with(|st| {
            longest = longest.max(fem::decode(st, &vars).len());
            SearchControl::Continue
        });
        eprintln!(
            "{name:<26}: {:>6} episodes (longest {longest}), {} nodes, {:?}",
            r.stats.solutions_found,
            r.stats.nodes,
            t.elapsed()
        );
    }
}

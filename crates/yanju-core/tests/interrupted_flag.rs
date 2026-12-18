// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `SolveStats::interrupted`: a limit that stops an enumeration after some
//! solutions leaves `status == Sat`; only the flag tells the enumeration is
//! partial.

use yanju_core::{Domain, SearchControl, SolveConfig, SolveStatus, Solver, TrailingStateManager};

fn solver(node_limit: Option<u64>) -> Solver<TrailingStateManager> {
    let mut s = Solver::<TrailingStateManager>::new();
    for _ in 0..6 {
        s.add_int_var(Domain::from_range(0, 3));
    }
    s.set_config(SolveConfig {
        node_limit,
        ..SolveConfig::default()
    });
    s
}

#[test]
fn complete_enumeration_is_not_interrupted() {
    let mut n = 0;
    let r = solver(None).solve_all_with(|_| {
        n += 1;
        SearchControl::Continue
    });
    assert_eq!(n, 4096);
    assert_eq!(r.status, SolveStatus::Sat);
    assert!(!r.stats.interrupted);
}

#[test]
fn limited_enumeration_is_interrupted() {
    let mut n = 0;
    let r = solver(Some(50)).solve_all_with(|_| {
        n += 1;
        SearchControl::Continue
    });
    assert!(n > 0 && n < 4096, "{n}");
    assert_eq!(r.status, SolveStatus::Sat);
    assert!(r.stats.interrupted);
}

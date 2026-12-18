// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Brute-force oracles on transaction databases.

use std::collections::BTreeSet;
use yanju_mining::data::TransactionDb;

/// The transactions (ids, ascending) containing every item of `x`.
pub fn cover(db: &TransactionDb, x: &[u32]) -> Vec<usize> {
    (0..db.n_trans())
        .filter(|&t| x.iter().all(|i| db.transaction(t).unwrap().contains(i)))
        .collect()
}

/// [`cover`] as a set.
pub fn cover_set(db: &TransactionDb, x: &[u32]) -> BTreeSet<usize> {
    cover(db, x).into_iter().collect()
}

/// Number of transactions containing every item of `x`.
pub fn sup(db: &TransactionDb, x: &[u32]) -> usize {
    db.transactions()
        .iter()
        .filter(|t| x.iter().all(|i| t.contains(i)))
        .count()
}

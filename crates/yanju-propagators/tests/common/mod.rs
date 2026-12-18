// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Helpers shared by the brute-force integration tests (`mod common;`):
//! a seedable PRNG for random instances and store construction.

// Each test binary uses its own subset of the helpers.
#![allow(dead_code)]

use yanju_core::{
    domain::Domain,
    state::TrailingStateManager,
    variables::{VarId, VariableStore},
};

/// xorshift64 PRNG (deterministic, seedable: `Rng(seed)`).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as usize) as i64
    }
    pub fn chance(&mut self, pct: u64) -> bool {
        self.next() % 100 < pct
    }
    /// A non-empty random subset of `lo..=hi`.
    pub fn dom(&mut self, lo: i64, hi: i64, pct: u64) -> Vec<i64> {
        let mut d: Vec<i64> = (lo..=hi).filter(|_| self.chance(pct)).collect();
        if d.is_empty() {
            d.push(self.range(lo, hi));
        }
        d
    }
    /// A variable index, `prev` with probability 15 % (a repeat).
    pub fn var(&mut self, n: usize, prev: &[usize]) -> usize {
        if !prev.is_empty() && self.chance(15) {
            prev[self.below(prev.len())]
        } else {
            self.below(n)
        }
    }
    /// `k` variable indices over `0..n`, 15 % of them repeating an earlier one.
    pub fn vars(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for _ in 0..k {
            let x = self.var(n, &out);
            out.push(x);
        }
        out
    }
}

/// A fresh state manager and a store with one integer variable per domain
/// of `doms`, and their ids.
pub fn store_of(
    doms: &[Vec<i64>],
) -> (
    TrailingStateManager,
    VariableStore<TrailingStateManager>,
    Vec<VarId>,
) {
    let mut st = VariableStore::<TrailingStateManager>::new();
    let ids = doms
        .iter()
        .map(|d| st.add_int_var(Domain::from_values(d)))
        .collect();
    (TrailingStateManager::new(), st, ids)
}

/// The domains of `ids` in `st`.
pub fn doms_of(st: &VariableStore<TrailingStateManager>, ids: &[VarId]) -> Vec<Vec<i64>> {
    ids.iter()
        .map(|&x| st.get_int_var(x).domain().iter().collect())
        .collect()
}

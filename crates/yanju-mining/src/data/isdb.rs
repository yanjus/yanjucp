// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Databases of sequences of itemsets (the language of
//! [`ItemsetSequencePatternVar`](crate::pattern::ItemsetSequencePatternVar)).

use crate::MiningError;

/// A database of sequences of itemsets (items `>= 1`; every itemset sorted,
/// without repeats, non-empty).
#[derive(Clone, Debug)]
pub struct ItemsetSeqDb {
    seqs: Vec<Vec<Vec<u32>>>,
    n_items: usize,
}

impl ItemsetSeqDb {
    /// Sorts and deduplicates every itemset, drops empty itemsets and
    /// empty sequences are kept (they support only the empty pattern).
    ///
    /// # Panics
    /// If [`try_new`](Self::try_new) rejects `seqs`.
    pub fn new(seqs: Vec<Vec<Vec<u32>>>) -> Self {
        match Self::try_new(seqs) {
            Ok(db) => db,
            Err(e) => panic!("ItemsetSeqDb::new: {e}"),
        }
    }

    /// [`new`](Self::new) that rejects an item outside `1..u32::MAX / 2`
    /// (the refinement codes `2a + 1` must fit a `u32`, as in
    /// [`read_spmf`](Self::read_spmf)) and more than `u32::MAX` sequences
    /// or itemsets in a sequence.
    pub fn try_new(mut seqs: Vec<Vec<Vec<u32>>>) -> Result<Self, MiningError> {
        if u32::try_from(seqs.len()).is_err() {
            return Err(MiningError::InvalidParameter(format!(
                "{} sequences (at most u32::MAX)",
                seqs.len()
            )));
        }
        let mut n_items = 1;
        for s in &mut seqs {
            for t in s.iter_mut() {
                t.sort_unstable();
                t.dedup();
                if let Some(&m) = t.last() {
                    n_items = n_items.max(m as usize + 1);
                }
                if let Some(&a) = t.iter().find(|&&a| a == 0 || a >= u32::MAX / 2) {
                    return Err(MiningError::InvalidParameter(format!(
                        "item {a} out of range (items are in 1..u32::MAX / 2)"
                    )));
                }
            }
            s.retain(|t| !t.is_empty());
            if u32::try_from(s.len()).is_err() {
                return Err(MiningError::InvalidParameter(format!(
                    "a sequence of {} itemsets (at most u32::MAX)",
                    s.len()
                )));
            }
        }
        Ok(ItemsetSeqDb { seqs, n_items })
    }

    /// SPMF sequence format: items separated by spaces, `-1` ends an
    /// itemset, `-2` the sequence; lines starting with `@`, `#` or `%` are
    /// skipped. Item 0 is not allowed (epsilon).
    pub fn read_spmf(path: &str) -> Result<Self, MiningError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| MiningError::InvalidParameter(format!("{path}: {e}")))?;
        let mut seqs = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with(['@', '#', '%']) {
                continue;
            }
            let mut s = Vec::new();
            let mut cur = Vec::new();
            for tok in line.split_whitespace() {
                let v: i64 = tok.parse().map_err(|_| {
                    MiningError::InvalidParameter(format!("{path}: bad token {tok}"))
                })?;
                match v {
                    -1 => s.push(std::mem::take(&mut cur)),
                    -2 => break,
                    v if v >= 1 && v < u32::MAX as i64 / 2 => cur.push(v as u32),
                    _ => {
                        return Err(MiningError::InvalidParameter(format!(
                            "{path}: item {v} out of range (items are >= 1)"
                        )))
                    }
                }
            }
            if !cur.is_empty() {
                s.push(cur);
            }
            seqs.push(s);
        }
        Self::try_new(seqs)
    }

    pub fn n_seqs(&self) -> usize {
        self.seqs.len()
    }

    /// One more than the largest item id.
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    pub fn seqs(&self) -> &[Vec<Vec<u32>>] {
        &self.seqs
    }

    /// Support of `pattern` (brute force, greedy earliest embedding).
    pub fn support(&self, pattern: &[Vec<u32>]) -> usize {
        self.seqs
            .iter()
            .filter(|s| {
                let mut j = 0;
                for it in pattern {
                    while j < s.len() && !it.iter().all(|x| s[j].binary_search(x).is_ok()) {
                        j += 1;
                    }
                    if j == s.len() {
                        return false;
                    }
                    j += 1;
                }
                true
            })
            .count()
    }
}

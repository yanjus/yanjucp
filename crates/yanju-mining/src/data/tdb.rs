// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{check_item, resolve_n_items, Vocabulary};
use crate::MiningError;
use std::collections::HashMap;
use std::io::BufRead;

/// Item ordering used by [`TransactionDb::reorder_items`] (ties broken by old id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemOrder {
    SupportAscending,
    SupportDescending,
}

/// Bijection between the item ids of a database and those of a derived
/// (filtered / reordered / compacted) one, so mined patterns can be
/// translated back. Id 0 (epsilon) always maps to itself. Memory is
/// proportional to the kept items, not to the largest old id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reindex {
    n_old: usize,
    old_to_new: HashMap<u32, u32>,
    new_to_old: Vec<u32>,
}

impl Reindex {
    /// `kept_old` lists the surviving old ids (excluding 0) in new-id order.
    pub(crate) fn from_kept(n_old: usize, kept_old: &[u32]) -> Self {
        let mut old_to_new = HashMap::with_capacity(kept_old.len() + 1);
        old_to_new.insert(0, 0);
        let mut new_to_old = Vec::with_capacity(kept_old.len() + 1);
        new_to_old.push(0);
        for &o in kept_old {
            old_to_new.insert(o, new_to_old.len() as u32);
            new_to_old.push(o);
        }
        Self {
            n_old: n_old.max(1),
            old_to_new,
            new_to_old,
        }
    }
    /// The ids occurring in `items` (excluding 0), ascending and deduplicated.
    pub(crate) fn used_ids<'a>(items: impl Iterator<Item = &'a u32>) -> Vec<u32> {
        let mut v: Vec<u32> = items.copied().filter(|&i| i != 0).collect();
        v.sort_unstable();
        v.dedup();
        v
    }
    /// New id of `old`, `None` if the item was dropped.
    pub fn to_new(&self, old: u32) -> Option<u32> {
        self.old_to_new.get(&old).copied()
    }
    /// Old id of `new`, `None` if out of range.
    pub fn to_old(&self, new: u32) -> Option<u32> {
        self.new_to_old.get(new as usize).copied()
    }
    /// Number of items (including epsilon) of the original database.
    pub fn n_old(&self) -> usize {
        self.n_old
    }
    /// Number of items (including epsilon) of the derived database.
    pub fn n_new(&self) -> usize {
        self.new_to_old.len()
    }
    pub(crate) fn new_to_old(&self) -> &[u32] {
        &self.new_to_old
    }
    /// Translate a pattern over new ids back to old ids (`None` if any id is invalid).
    pub fn translate_back(&self, pattern: &[u32]) -> Option<Vec<u32>> {
        pattern.iter().map(|&i| self.to_old(i)).collect()
    }
    /// Translate a pattern over old ids to new ids (`None` if any item was dropped).
    pub fn translate_forward(&self, pattern: &[u32]) -> Option<Vec<u32>> {
        pattern.iter().map(|&i| self.to_new(i)).collect()
    }
}

/// Horizontal transaction database: each transaction is a sorted, deduplicated
/// item list over `1..n_items`, with an optional class label per transaction.
#[derive(Clone, Debug, PartialEq)]
pub struct TransactionDb {
    trans: Vec<Box<[u32]>>,
    labels: Option<Vec<i32>>,
    n_items: usize,
    supports: Vec<usize>,
    vocab: Vocabulary,
}

impl TransactionDb {
    /// Build from raw transactions (items are sorted and deduplicated; item 0 is rejected).
    pub fn new(raw: Vec<Vec<u32>>) -> Result<Self, MiningError> {
        Self::with_n_items(raw, None)
    }

    /// Like [`new`](Self::new) with an explicit `n_items` (must exceed every item).
    pub fn with_n_items(raw: Vec<Vec<u32>>, n_items: Option<usize>) -> Result<Self, MiningError> {
        let mut trans = Vec::with_capacity(raw.len());
        for mut t in raw {
            for &i in &t {
                check_item(i)?;
            }
            t.sort_unstable();
            t.dedup();
            trans.push(t.into_boxed_slice());
        }
        let n_items = resolve_n_items(trans.iter().flat_map(|t| t.iter()), n_items)?;
        Ok(Self::build(trans, None, n_items, Vocabulary::identity()))
    }

    /// Attach one class label per transaction.
    pub fn with_labels(mut self, labels: Vec<i32>) -> Result<Self, MiningError> {
        if labels.len() != self.trans.len() {
            return Err(MiningError::InvalidParameter(format!(
                "{} labels for {} transactions",
                labels.len(),
                self.trans.len()
            )));
        }
        self.labels = Some(labels);
        Ok(self)
    }

    pub fn with_vocabulary(mut self, vocab: Vocabulary) -> Self {
        self.vocab = vocab;
        self
    }

    /// Token mode: whitespace-separated arbitrary tokens, ids assigned from 1
    /// in order of first appearance. Blank lines are skipped.
    pub fn read_tokens(r: impl BufRead) -> Result<(Self, Vocabulary), MiningError> {
        let mut vocab = Vocabulary::with_epsilon();
        let mut raw = Vec::new();
        for line in r.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            raw.push(line.split_whitespace().map(|t| vocab.intern(t)).collect());
        }
        let db = Self::new(raw)?.with_vocabulary(vocab.clone());
        Ok((db, vocab))
    }

    fn build(
        trans: Vec<Box<[u32]>>,
        labels: Option<Vec<i32>>,
        n_items: usize,
        vocab: Vocabulary,
    ) -> Self {
        let mut supports = vec![0; n_items];
        for t in &trans {
            for &i in t.iter() {
                supports[i as usize] += 1;
            }
        }
        Self {
            trans,
            labels,
            n_items,
            supports,
            vocab,
        }
    }

    pub fn n_items(&self) -> usize {
        self.n_items
    }
    pub fn n_trans(&self) -> usize {
        self.trans.len()
    }
    pub fn transactions(&self) -> &[Box<[u32]>] {
        &self.trans
    }
    pub fn transaction(&self, tid: usize) -> Option<&[u32]> {
        self.trans.get(tid).map(|t| &**t)
    }
    pub fn labels(&self) -> Option<&[i32]> {
        self.labels.as_deref()
    }
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }
    /// Number of transactions containing `item` (0 if out of range).
    pub fn item_support(&self, item: u32) -> usize {
        self.supports.get(item as usize).copied().unwrap_or(0)
    }
    /// Support of every item, indexed by id (`len == n_items`, `[0] == 0`).
    pub fn item_supports(&self) -> &[usize] {
        &self.supports
    }
    /// Items (ascending) with support >= `minsup`.
    pub fn frequent_items(&self, minsup: usize) -> Vec<u32> {
        super::frequent_ids(&self.supports, minsup)
    }
    /// Total number of item occurrences over `n_trans * (n_items - 1)` (OscaR's density).
    pub fn density(&self) -> f64 {
        let cells = self.trans.len() * (self.n_items - 1);
        if cells == 0 {
            return 0.0;
        }
        self.trans.iter().map(|t| t.len()).sum::<usize>() as f64 / cells as f64
    }

    /// Vertical representation: for each item id, the sorted tids containing it.
    pub fn vertical(&self) -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = self
            .supports
            .iter()
            .map(|&s| Vec::with_capacity(s))
            .collect();
        for (tid, t) in self.trans.iter().enumerate() {
            for &i in t.iter() {
                v[i as usize].push(tid as u32);
            }
        }
        v
    }

    /// Vertical representation as bitset covers (`ceil(n_trans / 64)` words per item).
    pub fn vertical_bitsets(&self) -> Vec<Vec<u64>> {
        let words = self.trans.len().div_ceil(64);
        let mut v = vec![vec![0u64; words]; self.n_items];
        for (tid, t) in self.trans.iter().enumerate() {
            for &i in t.iter() {
                v[i as usize][tid / 64] |= 1 << (tid % 64);
            }
        }
        v
    }

    /// Sub-database of the transactions with the given label (OscaR `getDataset`);
    /// `n_items` and vocabulary are kept.
    pub fn select_label(&self, label: i32) -> Result<Self, MiningError> {
        let labels = self.labels.as_ref().ok_or_else(|| {
            MiningError::InvalidParameter("transaction database has no labels".into())
        })?;
        let keep: Vec<usize> = (0..self.trans.len())
            .filter(|&t| labels[t] == label)
            .collect();
        Ok(Self::build(
            keep.iter().map(|&t| self.trans[t].clone()).collect(),
            Some(vec![label; keep.len()]),
            self.n_items,
            self.vocab.clone(),
        ))
    }

    /// `(positive, negative)` databases: labels 1 and 0 (OscaR's dbP / dbN).
    pub fn split_by_label(&self) -> Result<(Self, Self), MiningError> {
        Ok((self.select_label(1)?, self.select_label(0)?))
    }

    fn remapped(&self, kept_old: &[u32]) -> (Self, Reindex) {
        let re = Reindex::from_kept(self.n_items, kept_old);
        let trans = self
            .trans
            .iter()
            .map(|t| {
                let mut m: Vec<u32> = t.iter().filter_map(|&i| re.to_new(i)).collect();
                m.sort_unstable();
                m.into_boxed_slice()
            })
            .collect();
        let vocab = self.vocab.remap(re.new_to_old());
        let db = Self::build(trans, self.labels.clone(), re.n_new(), vocab);
        (db, re)
    }

    /// Drop items with support < `minsup`; remaining items are renumbered densely
    /// (order preserved). Transactions are kept (possibly emptied) so tids are stable.
    pub fn filter_infrequent(&self, minsup: usize) -> (Self, Reindex) {
        self.remapped(&self.frequent_items(minsup))
    }

    /// Renumber densely the items that occur (order preserved): the CP
    /// model and its tables then scale with the items used, not with the
    /// largest id. With `keep_absent`, one item that never occurs (if any)
    /// is kept too, as the last id, so itemsets of support 0 stay possible.
    pub fn compact(&self, keep_absent: bool) -> (Self, Reindex) {
        let mut kept = Reindex::used_ids(self.trans.iter().flat_map(|t| t.iter()));
        if keep_absent && kept.len() + 1 < self.n_items {
            // `kept` is sorted: the first gap in 1.. is an absent id.
            let absent = (1u32..)
                .zip(&kept)
                .find(|(i, &k)| *i != k)
                .map_or(kept.len() as u32 + 1, |(i, _)| i);
            kept.push(absent);
        }
        self.remapped(&kept)
    }

    /// Old ids `1..n_items` sorted by support (ties by old id).
    pub fn item_order(&self, order: ItemOrder) -> Vec<u32> {
        let mut ids: Vec<u32> = (1..self.n_items as u32).collect();
        match order {
            ItemOrder::SupportAscending => ids.sort_by_key(|&i| (self.supports[i as usize], i)),
            ItemOrder::SupportDescending => {
                ids.sort_by_key(|&i| (std::cmp::Reverse(self.supports[i as usize]), i))
            }
        }
        ids
    }

    /// Renumber all items so that new id 1 is the first of `item_order(order)`.
    pub fn reorder_items(&self, order: ItemOrder) -> (Self, Reindex) {
        self.remapped(&self.item_order(order))
    }
}

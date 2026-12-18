// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{check_item, resolve_n_items, Reindex, Vocabulary};
use crate::MiningError;

/// A single long sequence of events (episode mining), optional non-decreasing timestamps.
#[derive(Clone, Debug, PartialEq)]
pub struct EventSequence {
    items: Box<[u32]>,
    times: Option<Box<[u64]>>,
    n_items: usize,
    vocab: Vocabulary,
}

impl EventSequence {
    pub fn new(items: Vec<u32>, times: Option<Vec<u64>>) -> Result<Self, MiningError> {
        Self::with_n_items(items, times, None)
    }

    pub fn with_n_items(
        items: Vec<u32>,
        times: Option<Vec<u64>>,
        n_items: Option<usize>,
    ) -> Result<Self, MiningError> {
        for &i in &items {
            check_item(i)?;
        }
        if let Some(t) = &times {
            if t.len() != items.len() {
                return Err(MiningError::InvalidParameter(
                    "times and items have different lengths".into(),
                ));
            }
            if t.windows(2).any(|w| w[0] > w[1]) {
                return Err(MiningError::InvalidParameter(
                    "timestamps must be non-decreasing".into(),
                ));
            }
        }
        let n_items = resolve_n_items(items.iter(), n_items)?;
        Ok(Self {
            items: items.into_boxed_slice(),
            times: times.map(Vec::into_boxed_slice),
            n_items,
            vocab: Vocabulary::identity(),
        })
    }

    /// Renumber densely the items that occur (order preserved; times and
    /// vocabulary kept).
    pub fn compact(&self) -> (Self, Reindex) {
        let kept = Reindex::used_ids(self.items.iter());
        let re = Reindex::from_kept(self.n_items, &kept);
        let seq = Self {
            items: self
                .items
                .iter()
                .map(|&i| re.to_new(i).expect("used item"))
                .collect(),
            times: self.times.clone(),
            n_items: re.n_new(),
            vocab: self.vocab.remap(re.new_to_old()),
        };
        (seq, re)
    }

    pub fn with_vocabulary(mut self, vocab: Vocabulary) -> Self {
        self.vocab = vocab;
        self
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn n_items(&self) -> usize {
        self.n_items
    }
    pub fn items(&self) -> &[u32] {
        &self.items
    }
    pub fn times(&self) -> Option<&[u64]> {
        self.times.as_deref()
    }
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }
    /// Timestamps, or positions `1..=len` when untimed (OscaR `getTime`).
    pub fn times_or_positions(&self) -> Vec<u64> {
        match &self.times {
            Some(t) => t.to_vec(),
            None => (1..=self.items.len() as u64).collect(),
        }
    }

    /// `getLSSupport`: occurrences of each item, indexed by id (`len == n_items`).
    pub fn item_supports(&self) -> Vec<usize> {
        let mut s = vec![0; self.n_items];
        for &i in self.items.iter() {
            s[i as usize] += 1;
        }
        s
    }
    /// `getLSFrequentItems`: ascending ids with at least `minsup` occurrences.
    pub fn frequent_items(&self, minsup: usize) -> Vec<u32> {
        super::frequent_ids(&self.item_supports(), minsup)
    }

    /// `getLSNextPosGap`: `[pos][item]` = 0-based index of the last occurrence of
    /// `item` within `[pos, ...]` among events whose time is `<= time[pos] + max_span`,
    /// or -1 if none. Errors if the sequence has no timestamps.
    pub fn next_pos_gap(&self, max_span: u64) -> Result<Vec<Vec<i64>>, MiningError> {
        let t = self
            .times
            .as_ref()
            .ok_or_else(|| MiningError::InvalidParameter("time dataset is not provided".into()))?;
        Ok((0..self.items.len())
            .map(|p| {
                let bound = t[p].saturating_add(max_span);
                let end = t.partition_point(|&x| x <= bound);
                let mut row = vec![-1; self.n_items];
                for j in p..end {
                    row[self.items[j] as usize] = j as i64;
                }
                row
            })
            .collect())
    }
}

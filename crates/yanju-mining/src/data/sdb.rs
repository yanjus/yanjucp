// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{check_item, resolve_n_items, Reindex, Vocabulary};
use crate::MiningError;

/// Sequence database: each sequence is a list of items (repetitions allowed)
/// with optional per-element timestamps (one time vector per sequence).
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceDb {
    seqs: Vec<Box<[u32]>>,
    times: Option<Vec<Box<[u64]>>>,
    n_items: usize,
    vocab: Vocabulary,
}

/// Precomputed tables of OscaR's `precomputedDatastructures`, all 1-based positions
/// (0 = absent) and indexed by item id. Dense (`n_seqs × n_items` entries):
/// kept for compatibility with OscaR; the `spm` globals and the sequence
/// pattern variables build their own sparse tables instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpmTables {
    /// `support[item]` = number of sequences containing the item (`len == n_items`).
    pub support: Vec<usize>,
    /// `first_pos[sid][item]` = 1-based first position, 0 if absent.
    pub first_pos: Vec<Vec<usize>>,
    /// `last_pos[sid][item]` = 1-based last position, 0 if absent.
    pub last_pos: Vec<Vec<usize>>,
    /// `last_pos_list[sid]` = last positions of the distinct items of sequence
    /// `sid`, in decreasing position order.
    pub last_pos_list: Vec<Vec<usize>>,
}

impl SequenceDb {
    /// Items must be `>= 1`; if `times` is given it must match `seqs` shape exactly.
    pub fn new(seqs: Vec<Vec<u32>>, times: Option<Vec<Vec<u64>>>) -> Result<Self, MiningError> {
        Self::with_n_items(seqs, times, None)
    }

    pub fn with_n_items(
        seqs: Vec<Vec<u32>>,
        times: Option<Vec<Vec<u64>>>,
        n_items: Option<usize>,
    ) -> Result<Self, MiningError> {
        for &i in seqs.iter().flatten() {
            check_item(i)?;
        }
        if let Some(t) = &times {
            if t.len() != seqs.len() || t.iter().zip(&seqs).any(|(a, b)| a.len() != b.len()) {
                return Err(MiningError::InvalidParameter(
                    "times do not match the sequences' shape".into(),
                ));
            }
        }
        let n_items = resolve_n_items(seqs.iter().flatten(), n_items)?;
        Ok(Self {
            seqs: seqs.into_iter().map(Vec::into_boxed_slice).collect(),
            times: times.map(|t| t.into_iter().map(Vec::into_boxed_slice).collect()),
            n_items,
            vocab: Vocabulary::identity(),
        })
    }

    pub fn with_vocabulary(mut self, vocab: Vocabulary) -> Self {
        self.vocab = vocab;
        self
    }

    pub fn n_seqs(&self) -> usize {
        self.seqs.len()
    }
    pub fn n_items(&self) -> usize {
        self.n_items
    }
    pub fn sequences(&self) -> &[Box<[u32]>] {
        &self.seqs
    }
    pub fn sequence(&self, sid: usize) -> Option<&[u32]> {
        self.seqs.get(sid).map(|s| &**s)
    }
    pub fn has_times(&self) -> bool {
        self.times.is_some()
    }
    /// Timestamps of sequence `sid` (`None` if the database is untimed).
    pub fn time(&self, sid: usize) -> Option<&[u64]> {
        self.times.as_ref()?.get(sid).map(|t| &**t)
    }
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    /// OscaR `getTime`: the timestamps, or positions `1..=len` when untimed.
    pub fn times_or_positions(&self) -> Vec<Vec<u64>> {
        match &self.times {
            Some(t) => t.iter().map(|x| x.to_vec()).collect(),
            None => self
                .seqs
                .iter()
                .map(|s| (1..=s.len() as u64).collect())
                .collect(),
        }
    }
    /// Largest timestamp (or sequence length when untimed); 0 for an empty database.
    pub fn max_time(&self) -> u64 {
        self.times_or_positions()
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0)
    }
    /// `getLenSeqMax`.
    pub fn len_seq_max(&self) -> usize {
        self.seqs.iter().map(|s| s.len()).max().unwrap_or(0)
    }
    /// `getNItemMaxPerSeq`: max number of distinct items in one sequence.
    pub fn n_item_max_per_seq(&self) -> usize {
        let mut stamp = vec![usize::MAX; self.n_items];
        let mut best = 0;
        for (sid, s) in self.seqs.iter().enumerate() {
            let mut d = 0;
            for &i in s.iter() {
                if stamp[i as usize] != sid {
                    stamp[i as usize] = sid;
                    d += 1;
                }
            }
            best = best.max(d);
        }
        best
    }

    /// `getSDBSupport`, indexed by item id (`len == n_items`, `[0] == 0`; OscaR's
    /// array is shifted by one).
    pub fn item_supports(&self) -> Vec<usize> {
        let mut sup = vec![0; self.n_items];
        let mut stamp = vec![usize::MAX; self.n_items];
        for (sid, s) in self.seqs.iter().enumerate() {
            for &i in s.iter() {
                if stamp[i as usize] != sid {
                    stamp[i as usize] = sid;
                    sup[i as usize] += 1;
                }
            }
        }
        sup
    }
    /// Number of sequences containing `item` (0 if out of range).
    pub fn item_support(&self, item: u32) -> usize {
        self.seqs.iter().filter(|s| s.contains(&item)).count()
    }
    /// `getFrequentItems`: ascending ids with support >= `minsup`.
    pub fn frequent_items(&self, minsup: usize) -> Vec<u32> {
        super::frequent_ids(&self.item_supports(), minsup)
    }

    fn pos_table(&self, first: bool) -> Vec<Vec<usize>> {
        self.seqs
            .iter()
            .map(|s| {
                let mut row = vec![0; self.n_items];
                for (j, &i) in s.iter().enumerate() {
                    if !first || row[i as usize] == 0 {
                        row[i as usize] = j + 1;
                    }
                }
                row
            })
            .collect()
    }
    /// `getItemFirstPosBySequence`: `[sid][item]` 1-based, 0 if absent.
    pub fn item_first_pos(&self) -> Vec<Vec<usize>> {
        self.pos_table(true)
    }
    /// `getItemLastPosBySequence`: `[sid][item]` 1-based, 0 if absent.
    pub fn item_last_pos(&self) -> Vec<Vec<usize>> {
        self.pos_table(false)
    }
    /// `getSDBLastPos`: per sequence, last positions of its distinct items in
    /// decreasing position order (items ordered by reverse first occurrence).
    pub fn last_pos_lists(&self, last_pos: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let mut stamp = vec![usize::MAX; self.n_items];
        let mut out = Vec::with_capacity(self.seqs.len());
        for (sid, s) in self.seqs.iter().enumerate() {
            let mut l = Vec::new();
            for &i in s.iter().rev() {
                if stamp[i as usize] != sid {
                    stamp[i as usize] = sid;
                    l.push(last_pos[sid][i as usize]);
                }
            }
            out.push(l);
        }
        out
    }
    /// `precomputedDatastructures`.
    pub fn spm_tables(&self) -> SpmTables {
        let last_pos = self.item_last_pos();
        SpmTables {
            support: self.item_supports(),
            first_pos: self.item_first_pos(),
            last_pos_list: self.last_pos_lists(&last_pos),
            last_pos,
        }
    }

    /// `getSDBNextPosGap` (PPICt): for each position `j` of each sequence, the
    /// 0-based index of the first `k >= j` with `time[k] >= time[j] + min_gap`,
    /// or `len + 1` when there is none (OscaR's convention, ported exactly).
    /// Errors if the database has no timestamps.
    pub fn next_pos_gap(&self, min_gap: u64) -> Result<Vec<Vec<usize>>, MiningError> {
        let times = self
            .times
            .as_ref()
            .ok_or_else(|| MiningError::InvalidParameter("time dataset is not provided".into()))?;
        Ok(times
            .iter()
            .map(|t| {
                (0..t.len())
                    .map(|j| {
                        let target = t[j].saturating_add(min_gap);
                        (j..t.len())
                            .find(|&k| t[k] >= target)
                            .unwrap_or(t.len() + 1)
                    })
                    .collect()
            })
            .collect())
    }

    /// Renumber densely the items that occur (order preserved; sequences,
    /// times and vocabulary kept): the SPM tables then scale with the items
    /// used, not with the largest id.
    pub fn compact(&self) -> (Self, Reindex) {
        let kept = Reindex::used_ids(self.seqs.iter().flat_map(|s| s.iter()));
        let re = Reindex::from_kept(self.n_items, &kept);
        let seqs = self
            .seqs
            .iter()
            .map(|s| {
                s.iter()
                    .map(|&i| re.to_new(i).expect("used item"))
                    .collect()
            })
            .collect();
        let db = Self {
            seqs,
            times: self.times.clone(),
            n_items: re.n_new(),
            vocab: self.vocab.remap(re.new_to_old()),
        };
        (db, re)
    }

    /// `cleanDataset`: remove items with support < `minsup` (ids unchanged, times
    /// filtered alongside) and drop sequences shorter than `lmin`. `n_items`
    /// becomes `max remaining item + 1`.
    pub fn clean(&self, minsup: usize, lmin: usize) -> Self {
        let sup = self.item_supports();
        let mut seqs = Vec::new();
        let mut times: Option<Vec<Vec<u64>>> = self.times.as_ref().map(|_| Vec::new());
        for (sid, s) in self.seqs.iter().enumerate() {
            let keep: Vec<usize> = (0..s.len())
                .filter(|&j| sup[s[j] as usize] >= minsup)
                .collect();
            if keep.len() < lmin {
                continue;
            }
            seqs.push(keep.iter().map(|&j| s[j]).collect::<Vec<_>>());
            if let (Some(out), Some(t)) = (times.as_mut(), self.times.as_ref()) {
                out.push(keep.iter().map(|&j| t[sid][j]).collect());
            }
        }
        // Items come from `self`, so validation cannot fail.
        let n_items = seqs.iter().flatten().max().map_or(1, |&m| m as usize + 1);
        Self {
            seqs: seqs.into_iter().map(Vec::into_boxed_slice).collect(),
            times: times.map(|t| t.into_iter().map(Vec::into_boxed_slice).collect()),
            n_items,
            vocab: self.vocab.clone(),
        }
    }
}

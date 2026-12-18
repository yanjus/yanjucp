// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Flat, sparse precomputed tables of a [`SequenceDb`] shared by the
//! `spm` globals (OscaR's `precomputedDatastructures`).
//!
//! OscaR keeps dense `[sid][item]` first/last-position tables; with thousands
//! of sequences and items that is hundreds of MB (Leviathan: 5 317 x 9 065),
//! so the per-sequence tables here are sparse: the distinct items of each
//! sequence, sorted by id, looked up by binary search. All positions are
//! **0-based** local positions inside the sequence.

use crate::data::SequenceDb;
use std::ops::Range;

pub(crate) struct SeqTables {
    /// `n_items` of the database (item ids are `< n_items`).
    pub n_items: usize,
    /// `seq_off[sid]..seq_off[sid + 1]` = sequence `sid` in `items`.
    pub seq_off: Vec<usize>,
    /// All sequences, concatenated.
    pub items: Vec<u32>,
    /// `is_last[g]`: global position `g` is the last occurrence of its item
    /// in its sequence.
    pub is_last: Vec<bool>,
    /// `dist_off[sid]..dist_off[sid + 1]` = distinct items of `sid` in
    /// `dist_item` / `dist_first` / `dist_last` / `lpl`.
    pub dist_off: Vec<usize>,
    /// Distinct items of each sequence, ascending ids.
    pub dist_item: Vec<u32>,
    /// First (0-based) position of `dist_item[k]`.
    pub dist_first: Vec<u32>,
    /// Last (0-based) position of `dist_item[k]`.
    pub dist_last: Vec<u32>,
    /// Per sequence: the last positions of its distinct items, decreasing
    /// (OscaR `getSDBLastPos`, 0-based).
    pub lpl: Vec<u32>,
    /// `support[item]` = number of sequences containing `item` (`[0] == 0`).
    pub support: Vec<u32>,
}

impl SeqTables {
    pub fn new(db: &SequenceDb) -> Self {
        let n_items = db.n_items();
        let n_seqs = db.n_seqs();
        let total: usize = db.sequences().iter().map(|s| s.len()).sum();
        let mut t = SeqTables {
            n_items,
            seq_off: Vec::with_capacity(n_seqs + 1),
            items: Vec::with_capacity(total),
            is_last: vec![false; total],
            dist_off: Vec::with_capacity(n_seqs + 1),
            dist_item: Vec::new(),
            dist_first: Vec::new(),
            dist_last: Vec::new(),
            lpl: Vec::new(),
            support: vec![0; n_items],
        };
        // Scratch indexed by item: last sequence that saw it, and its slot.
        let mut seen = vec![usize::MAX; n_items];
        let mut slot = vec![0usize; n_items];
        let mut tmp: Vec<(u32, u32, u32)> = Vec::new();
        t.seq_off.push(0);
        t.dist_off.push(0);
        for (sid, s) in db.sequences().iter().enumerate() {
            assert!(
                s.len() < u32::MAX as usize,
                "sequence {sid} is too long for the spm globals"
            );
            let base = t.items.len();
            t.items.extend_from_slice(s);
            tmp.clear();
            for (j, &i) in s.iter().enumerate() {
                let i = i as usize;
                if seen[i] != sid {
                    seen[i] = sid;
                    slot[i] = tmp.len();
                    tmp.push((i as u32, j as u32, j as u32));
                    t.support[i] += 1;
                } else {
                    tmp[slot[i]].2 = j as u32;
                }
            }
            for &(_, _, last) in &tmp {
                t.is_last[base + last as usize] = true;
            }
            let mut lasts: Vec<u32> = tmp.iter().map(|e| e.2).collect();
            lasts.sort_unstable_by(|a, b| b.cmp(a));
            t.lpl.extend_from_slice(&lasts);
            tmp.sort_unstable_by_key(|e| e.0);
            for &(i, f, l) in &tmp {
                t.dist_item.push(i);
                t.dist_first.push(f);
                t.dist_last.push(l);
            }
            t.seq_off.push(t.items.len());
            t.dist_off.push(t.dist_item.len());
        }
        t
    }

    #[inline]
    pub fn n_seqs(&self) -> usize {
        self.seq_off.len() - 1
    }

    /// Sequence `sid`.
    #[inline]
    pub fn seq(&self, sid: usize) -> &[u32] {
        &self.items[self.seq_off[sid]..self.seq_off[sid + 1]]
    }

    /// `(first, last)` 0-based positions of `item` in `sid`, if present.
    #[inline]
    pub fn lookup(&self, sid: usize, item: u32) -> Option<(u32, u32)> {
        let (a, b) = (self.dist_off[sid], self.dist_off[sid + 1]);
        let k = self.dist_item[a..b].binary_search(&item).ok()? + a;
        Some((self.dist_first[k], self.dist_last[k]))
    }

    /// Last positions of the distinct items of `sid`, decreasing.
    #[inline]
    pub fn last_positions(&self, sid: usize) -> &[u32] {
        &self.lpl[self.dist_off[sid]..self.dist_off[sid + 1]]
    }

    /// Global support of `item` (0 for ids outside the database).
    #[inline]
    pub fn support_of(&self, item: u32) -> usize {
        self.support.get(item as usize).map_or(0, |&s| s as usize)
    }

    /// First 0-based position `>= pos` of `item` in `sid`, if any.
    #[inline]
    pub fn first_at_or_after(&self, sid: usize, item: u32, pos: u32) -> Option<u32> {
        let (first, last) = self.lookup(sid, item)?;
        if last < pos {
            return None;
        }
        if first >= pos {
            return Some(first);
        }
        let seq = self.seq(sid);
        let mut p = pos;
        while seq[p as usize] != item {
            p += 1;
        }
        Some(p)
    }

    /// Call `f` on every distinct item of `sid` occurring at a position
    /// `>= pos` (each once: the last positions are walked while `>= pos`).
    #[inline(always)]
    pub fn for_each_item_from(&self, sid: usize, pos: u32, mut f: impl FnMut(u32)) {
        let seq = self.seq(sid);
        for &lp in self.last_positions(sid) {
            if lp < pos {
                break;
            }
            f(seq[lp as usize]);
        }
    }

    /// PPIC projection of the pseudo-projected database `ps[src]` (entries
    /// `(ps_sid, ps_pos)`) on `item` (J. O. R. Aoga, T. Guns, P. Schaus, "An
    /// efficient algorithm for mining frequent sequence with constraint
    /// programming", ECML PKDD 2016,
    /// <https://doi.org/10.1007/978-3-319-46227-1_20>): the entries whose
    /// suffix contains `item` are written from `src.end` on, with the
    /// position after the first occurrence of `item`; the scan stops once
    /// `target` entries are written (the number of sequences that can
    /// contain `item`). `on_kept(sid, next)` is called for every written
    /// entry. The buffers grow once to the size the projection needs when
    /// they are shorter. Returns the number of written entries.
    #[inline(always)]
    pub fn ppic_project(
        &self,
        ps_sid: &mut Vec<u32>,
        ps_pos: &mut Vec<u32>,
        src: Range<usize>,
        item: u32,
        target: usize,
        mut on_kept: impl FnMut(usize, u32),
    ) -> usize {
        let (st, end) = (src.start, src.end);
        let need = end + (end - st).min(target);
        if ps_sid.len() < need {
            ps_sid.resize(need, 0);
            ps_pos.resize(need, 0);
        }
        let (ps_sid, ps_pos) = (&mut ps_sid[..], &mut ps_pos[..]);
        let mut j = end;
        let mut i = st;
        while i < end && j - end < target {
            let sid = ps_sid[i] as usize;
            if let Some(m) = self.first_at_or_after(sid, item, ps_pos[i]) {
                ps_sid[j] = sid as u32;
                ps_pos[j] = m + 1;
                j += 1;
                on_kept(sid, m + 1);
            }
            i += 1;
        }
        j - end
    }
}

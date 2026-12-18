// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Time-window machinery shared by the time-constrained engines
//! ([`PpicT`](super::PpicT), [`EpisodeSupportT`](crate::fem::EpisodeSupportT)):
//! the next position satisfying the minimum gap, the time bound of the next
//! element of an occurrence, and a sparse per-symbol counter that counts
//! each symbol at most once per occurrence group.

use super::TimeOptions;

/// For every position `j` of the non-decreasing times `ts`, the first
/// `k > j` with `ts[k] >= ts[j] + min_gap`, or `ts.len()`; appended to `out`.
pub(crate) fn extend_next_pos_gap(out: &mut Vec<u32>, ts: &[u64], min_gap: u64) {
    out.extend((0..ts.len()).map(|j| {
        let target = ts[j].saturating_add(min_gap);
        (j + 1 + ts[j + 1..].partition_point(|&x| x < target)) as u32
    }));
}

impl TimeOptions {
    /// Time bound of the next element of an occurrence whose first element
    /// is at time `t_first` and whose current last element is at `t_end`:
    /// within the maximum gap of the end and the maximum span of the start.
    #[inline]
    pub(crate) fn next_bound(&self, t_first: u64, t_end: u64) -> u64 {
        t_end
            .saturating_add(self.max_gap)
            .min(t_first.saturating_add(self.max_span))
    }
}

/// Per-symbol counts with the list of the symbols counted at least once
/// (reset sparsely), and a stamp per symbol so that a symbol is counted at
/// most once per group ([`next_stamp`](Self::next_stamp), one group per
/// sequence or per start).
pub(crate) struct SparseCounter {
    counts: Vec<u32>,
    touched: Vec<u32>,
    seen: Vec<u32>,
    stamp: u32,
}

impl SparseCounter {
    /// Counters for the symbols `0..n`.
    pub(crate) fn new(n: usize) -> Self {
        SparseCounter {
            counts: vec![0; n],
            touched: Vec::new(),
            seen: vec![0; n],
            stamp: 0,
        }
    }

    /// Number of symbols.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.counts.len()
    }

    /// Zero every count.
    #[inline]
    pub(crate) fn reset(&mut self) {
        for &x in &self.touched {
            self.counts[x as usize] = 0;
        }
        self.touched.clear();
    }

    /// Start a new group; on wrap-around every stamp is reset so that no
    /// stale stamp equals the new one.
    #[inline]
    pub(crate) fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    /// Count `x` once in the group `stamp`; true if it was counted now
    /// (false if already counted in this group).
    #[inline(always)]
    pub(crate) fn hit(&mut self, x: usize, stamp: u32) -> bool {
        if self.seen[x] == stamp {
            return false;
        }
        self.seen[x] = stamp;
        if self.counts[x] == 0 {
            self.touched.push(x as u32);
        }
        self.counts[x] += 1;
        true
    }

    /// Count of `x` (`x < len()`).
    #[inline]
    pub(crate) fn count(&self, x: u32) -> u32 {
        self.counts[x as usize]
    }

    /// Count of `x`, 0 for ids outside the counters.
    #[inline]
    pub(crate) fn get(&self, x: u32) -> usize {
        self.counts.get(x as usize).map_or(0, |&c| c as usize)
    }

    /// The symbols with a non-zero count.
    #[inline]
    pub(crate) fn touched(&self) -> &[u32] {
        &self.touched
    }
}

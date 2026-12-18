// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `EpisodeSupportT`: frequent episodes in one long sequence, with time.

use crate::data::EventSequence;
use crate::spm::driver::{self, PrefixEngine};
use crate::spm::window::{extend_next_pos_gap, SparseCounter};
use crate::spm::TimeOptions;
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, ReversiblePrimitive, StateManager,
};

/// EpisodeSupportT: `P` is a frequent time-constrained episode of `seq`.
/// With times `t` (the sequence's timestamps, or positions `1..=len` when it
/// is untimed), the support of `e_1 .. e_k` is the number of start positions
/// `i_1` with `seq[i_1] = e_1` for which there are `i_1 < i_2 < .. < i_k` with
/// `seq[i_j] = e_j` and
///
/// * `min_gap <= t[i_{j+1}] - t[i_j] <= max_gap` for every `j`,
/// * `t[i_k] - t[i_1] <= max_span`, and
/// * `t[i_k] - t[i_1] >= min_span` when `k >= 2` (one-event episodes are
///   exempt, as in OscaR's reference outputs).
///
/// See [`super::support_with_time`]. With `TimeOptions::default()` this is
/// exactly [`super::EpisodeSupport`].
///
/// The projected database keeps, per surviving start, the sorted distinct
/// end positions of its embeddings satisfying the gap and maximum-span
/// constraints (only the earliest when there is neither a maximum gap nor a
/// minimum span). Extension windows of the ends of one start have
/// non-decreasing bounds, so they are merged in one forward scan. The
/// minimum span is only checked when the episode ends (epsilon is removed
/// from the next position while the prefix is not a solution).
///
/// Flat buffers with reversible tops, reserved for `len * L` entries and
/// ends at construction; they only grow (amortised) when one level holds
/// more than `len` end positions (wide windows with several ends per start).
///
/// From the author's paper: Q. Cappart, J. O. R. Aoga, P. Schaus,
/// "EpisodeSupport: a global constraint for mining frequent patterns in a
/// long sequence of events", CPAIOR 2018,
/// <https://doi.org/10.1007/978-3-319-93031-2_7>. Ported from OscaR-ML
/// `EpisodeSupportT` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga,
/// Q. Cappart and P. Schaus), with the differences listed in [`super`].
pub struct EpisodeSupportT<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: EpisodeTEngine<S>,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    start: u32,
    off: u32,
    len: u32,
}

pub(crate) struct EpisodeTEngine<S: StateManager> {
    minsup: usize,
    items: Vec<u32>,
    times: Vec<u64>,
    /// `npg[j]` = first `k > j` with `t[k] >= t[j] + min_gap`, or `len`.
    npg: Vec<u32>,
    occ: Vec<usize>,
    opts: TimeOptions,
    keep_all_ends: bool,
    entries: Vec<Entry>,
    ends: Vec<u32>,
    ent_start: S::ReversibleUsize,
    ent_size: S::ReversibleUsize,
    ends_top: S::ReversibleUsize,
    /// Extension supports of the last projection, one group per start
    /// (reset sparsely).
    counts: SparseCounter,
    accept_sup: usize,
}

impl<S: StateManager> EpisodeSupportT<S> {
    /// `vars` is the episode `P[0..L)` (non-empty). Reversible state is
    /// created through `sm` (`Solver::state_manager_mut`).
    pub fn new(
        id: PropId,
        vars: Vec<VarId>,
        minsup: usize,
        seq: &EventSequence,
        opts: TimeOptions,
        sm: &mut S,
    ) -> Self {
        assert!(
            !vars.is_empty(),
            "EpisodeSupportT: the episode needs at least one variable"
        );
        let engine = EpisodeTEngine::new(seq, opts, vars.len(), minsup, sm);
        EpisodeSupportT {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine,
        }
    }
}

impl<S: StateManager> EpisodeTEngine<S> {
    /// The engine at the empty prefix; buffers reserved for `len * len_hint`
    /// entries and ends.
    pub(crate) fn new(
        seq: &EventSequence,
        opts: TimeOptions,
        len_hint: usize,
        minsup: usize,
        sm: &mut S,
    ) -> Self {
        // EventSequence guarantees non-decreasing timestamps.
        let times = seq.times_or_positions();
        let items = seq.items().to_vec();
        let range = match (times.first(), times.last()) {
            (Some(f), Some(l)) => l - f,
            _ => 0,
        };
        let mut npg = Vec::with_capacity(times.len());
        extend_next_pos_gap(&mut npg, &times, opts.min_gap);
        let n_items = seq.n_items();
        let cap = items.len() * len_hint.max(1);
        EpisodeTEngine {
            minsup,
            entries: Vec::with_capacity(cap),
            ends: Vec::with_capacity(cap),
            keep_all_ends: !(opts.min_span == 0 && opts.max_gap >= range),
            occ: seq.item_supports(),
            items,
            times,
            npg,
            opts,
            ent_start: sm.make_reversible_usize(0),
            ent_size: sm.make_reversible_usize(0),
            ends_top: sm.make_reversible_usize(0),
            counts: SparseCounter::new(n_items),
            accept_sup: 0,
        }
    }

    /// Support of `prefix + x` counted by the last projection.
    #[inline]
    pub(crate) fn count(&self, x: u32) -> u32 {
        self.counts.count(x)
    }

    /// The items with a positive count after the last projection.
    #[inline]
    pub(crate) fn touched(&self) -> &[u32] {
        self.counts.touched()
    }

    /// Starts of the last projection whose occurrence also satisfies the
    /// minimum span (for one-event episodes: every start).
    #[inline]
    pub(crate) fn accept_support(&self) -> usize {
        self.accept_sup
    }

    /// Time bound of the element after end `e` of an occurrence starting
    /// at `p`.
    #[inline]
    fn bound(&self, p: usize, e: usize) -> u64 {
        self.opts.next_bound(self.times[p], self.times[e])
    }

    /// End (exclusive) of the window `[a, ..)` of times `<= bound`.
    #[inline]
    fn window_end(&self, a: usize, bound: u64) -> usize {
        a + self.times[a..].partition_point(|&x| x <= bound)
    }

    /// Count, for the entry starting at `p` with ends `ends[from..]`, the
    /// items that can extend it.
    fn count_extensions(&mut self, p: usize, from: usize) {
        let stamp = self.counts.next_stamp();
        let len = self.items.len();
        let mut covered = 0usize;
        for k in from..self.ends.len() {
            let e = self.ends[k] as usize;
            let a = (self.npg[e] as usize).max(covered);
            if a >= len {
                break;
            }
            let b = self.window_end(a, self.bound(p, e));
            for &x in &self.items[a..b] {
                self.counts.hit(x as usize, stamp);
            }
            covered = covered.max(b);
        }
    }
}

impl<S: StateManager> PrefixEngine<S> for EpisodeTEngine<S> {
    fn minsup(&self) -> usize {
        self.minsup
    }

    fn project(&mut self, sm: &mut S, depth: usize, item: u32) -> usize {
        let st = self.ent_start.get();
        let sz = self.ent_size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        let et = self.ends_top.get();
        let new_st = st + sz;
        self.entries.truncate(new_st);
        self.ends.truncate(et);
        self.counts.reset();
        self.accept_sup = 0;
        let mut sup = 0;
        if depth == 0 {
            for p in 0..self.items.len() {
                if self.items[p] != item {
                    continue;
                }
                let from = self.ends.len();
                self.ends.push(p as u32);
                self.entries.push(Entry {
                    start: p as u32,
                    off: from as u32,
                    len: 1,
                });
                sup += 1;
                self.accept_sup += 1; // one-event episodes: no minimum span
                self.count_extensions(p, from);
            }
        } else {
            for c in st..new_st {
                let src = self.entries[c];
                let p = src.start as usize;
                let from = self.ends.len();
                let mut emitted = 0usize; // first position not yet scanned
                'ends: for k in src.off as usize..(src.off + src.len) as usize {
                    let e = self.ends[k] as usize;
                    let a = (self.npg[e] as usize).max(emitted);
                    if a >= self.items.len() {
                        break;
                    }
                    let b = self.window_end(a, self.bound(p, e));
                    for u in a..b {
                        if self.items[u] == item {
                            self.ends.push(u as u32);
                            if !self.keep_all_ends {
                                break 'ends;
                            }
                        }
                    }
                    emitted = emitted.max(b);
                }
                let n_new = self.ends.len() - from;
                if n_new == 0 {
                    continue;
                }
                sup += 1;
                self.entries.push(Entry {
                    start: src.start,
                    off: from as u32,
                    len: n_new as u32,
                });
                let last_end = self.ends[self.ends.len() - 1] as usize;
                if self.times[last_end] - self.times[p] >= self.opts.min_span {
                    self.accept_sup += 1;
                }
                self.count_extensions(p, from);
            }
        }
        self.ent_start.set(new_st, sm);
        self.ent_size.set(sup, sm);
        self.ends_top.set(self.ends.len(), sm);
        sup
    }

    fn ext_support(&self, depth: usize, item: u32) -> usize {
        if depth == 0 {
            self.occ.get(item as usize).copied().unwrap_or(0)
        } else {
            self.counts.get(item)
        }
    }

    fn accepts_end(&self, depth: usize) -> bool {
        depth <= 1 || self.accept_sup >= self.minsup
    }
}

impl<S: StateManager> Propagator<S> for EpisodeSupportT<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("EpisodeSupportT", scope: vars, idempotent: true);
}

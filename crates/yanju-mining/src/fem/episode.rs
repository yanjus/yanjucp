// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `EpisodeSupport`: frequent episodes in one long sequence.

use crate::data::EventSequence;
use crate::spm::driver::{self, PrefixEngine};
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, ReversiblePrimitive, StateManager,
};

/// EpisodeSupport: `P` is a frequent episode of the
/// long sequence `seq`. The support of episode `e_1 .. e_k` is the number of
/// positions `i` with `seq[i] = e_1` such that `e_2 .. e_k` is a subsequence
/// of `seq[i+1..]` (occurrences counted by their *start*; several starts may
/// share the rest of their occurrence). See [`super::support`].
///
/// Pattern conventions as for the `spm` globals (`P[0] != 0`, epsilon tail).
///
/// The projected database is the sorted list of the next search positions
/// of the surviving starts (flat inner trail, reversible start/size,
/// reserved for `len * L` entries, grows past that). Extending it by an item moves every entry just past
/// the next occurrence of the item (one forward scan, OscaR's matched
/// position cache) and drops the suffix of entries past its last occurrence
/// (dominance: entries are sorted). The support of `prefix + y` is the number
/// of entries at or before the last occurrence of `y` (binary search), so the
/// next position is pruned exactly.
///
/// From the author's paper: Q. Cappart, J. O. R. Aoga, P. Schaus,
/// "EpisodeSupport: a global constraint for mining frequent patterns in a
/// long sequence of events", CPAIOR 2018,
/// <https://doi.org/10.1007/978-3-319-93031-2_7>. Ported from OscaR-ML
/// `EpisodeSupport` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga,
/// Q. Cappart and P. Schaus).
pub struct EpisodeSupport<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: EpisodeEngine<S>,
}

pub(crate) struct EpisodeEngine<S: StateManager> {
    minsup: usize,
    items: Vec<u32>,
    /// `last1[item]` = last position + 1 (0 if absent).
    last1: Vec<usize>,
    /// Occurrences of each item.
    occ: Vec<usize>,
    /// The items of the sequence, by increasing last occurrence.
    by_last: Vec<u32>,
    /// Grow-only inner trail of the projected levels.
    stack: Vec<u32>,
    start: S::ReversibleUsize,
    size: S::ReversibleUsize,
}

impl<S: StateManager> EpisodeSupport<S> {
    /// `vars` is the episode `P[0..L)` (non-empty). Reversible state is
    /// created through `sm` (`Solver::state_manager_mut`).
    pub fn new(
        id: PropId,
        vars: Vec<VarId>,
        minsup: usize,
        seq: &EventSequence,
        sm: &mut S,
    ) -> Self {
        assert!(
            !vars.is_empty(),
            "EpisodeSupport: the episode needs at least one variable"
        );
        let engine = EpisodeEngine::new(seq, vars.len(), minsup, sm);
        EpisodeSupport {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine,
        }
    }
}

impl<S: StateManager> EpisodeEngine<S> {
    /// The engine at the empty prefix; the stack is reserved for
    /// `len * len_hint` entries (it grows past that).
    pub(crate) fn new(seq: &EventSequence, len_hint: usize, minsup: usize, sm: &mut S) -> Self {
        let items = seq.items().to_vec();
        let mut last1 = vec![0; seq.n_items()];
        for (p, &i) in items.iter().enumerate() {
            last1[i as usize] = p + 1;
        }
        let mut by_last: Vec<u32> = (0..seq.n_items() as u32)
            .filter(|&i| last1[i as usize] > 0)
            .collect();
        by_last.sort_unstable_by_key(|&i| last1[i as usize]);
        EpisodeEngine {
            minsup,
            occ: seq.item_supports(),
            last1,
            by_last,
            stack: vec![0; items.len() * len_hint.max(1)],
            items,
            start: sm.make_reversible_usize(0),
            size: sm.make_reversible_usize(0),
        }
    }

    /// Call `f(item, support)` for every item with a positive support after
    /// the current (non-empty) prefix: one merge of the projected entries
    /// with the items sorted by last occurrence.
    pub(crate) fn for_each_extension(&self, mut f: impl FnMut(u32, usize)) {
        let st = self.start.get();
        let level = &self.stack[st..st + self.size.get()];
        let mut k = 0;
        for &i in &self.by_last {
            let last1 = self.last1[i as usize];
            while k < level.len() && (level[k] as usize) < last1 {
                k += 1;
            }
            if k > 0 {
                f(i, k);
            }
        }
    }

    #[inline]
    fn put(&mut self, j: usize, v: u32) {
        if j < self.stack.len() {
            self.stack[j] = v;
        } else {
            self.stack.push(v);
        }
    }
}

impl<S: StateManager> PrefixEngine<S> for EpisodeEngine<S> {
    fn minsup(&self) -> usize {
        self.minsup
    }

    fn project(&mut self, sm: &mut S, depth: usize, item: u32) -> usize {
        let st = self.start.get();
        let sz = self.size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        let end = st + sz;
        let mut j = end;
        let last1 = self.last1.get(item as usize).copied().unwrap_or(0);
        if last1 > 0 {
            if depth == 0 {
                for p in 0..self.items.len() {
                    if self.items[p] == item {
                        self.put(j, (p + 1) as u32);
                        j += 1;
                    }
                }
            } else {
                // `found` = last matched position (+1), entries ascending.
                let mut found = 0usize;
                for i in st..end {
                    let s = self.stack[i] as usize;
                    if s >= last1 {
                        break; // no occurrence at or after s (nor later ones)
                    }
                    if found <= s {
                        let mut p = s;
                        while self.items[p] != item {
                            p += 1;
                        }
                        found = p + 1;
                    }
                    self.put(j, found as u32);
                    j += 1;
                }
            }
        }
        self.start.set(end, sm);
        self.size.set(j - end, sm);
        j - end
    }

    fn ext_support(&self, depth: usize, item: u32) -> usize {
        if depth == 0 {
            return self.occ.get(item as usize).copied().unwrap_or(0);
        }
        let last1 = self.last1.get(item as usize).copied().unwrap_or(0);
        if last1 == 0 {
            return 0;
        }
        let st = self.start.get();
        let level = &self.stack[st..st + self.size.get()];
        // Entries s whose suffix s.. contains the item: s <= last position.
        level.partition_point(|&s| (s as usize) < last1)
    }
}

impl<S: StateManager> Propagator<S> for EpisodeSupport<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("EpisodeSupport", scope: vars, idempotent: true);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `PpicT`: prefix projection with time constraints.

use super::driver::{self, PrefixEngine};
use super::tables::SeqTables;
use super::window::{extend_next_pos_gap, SparseCounter};
use super::TimeOptions;
use crate::data::SequenceDb;
use crate::MiningError;
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, ReversiblePrimitive, StateManager,
};

/// PPICt: `P` is a frequent time-constrained sequential pattern of `db`. With times `t` (the
/// database's timestamps, or positions `1..=len` when it is untimed),
/// pattern `p_1 .. p_k` *occurs* in a sequence `s` iff there are positions
/// `i_1 < .. < i_k` with `s[i_j] = p_j` and
///
/// * `min_gap <= t[i_{j+1}] - t[i_j] <= max_gap` for every `j`,
/// * `t[i_k] - t[i_1] <= max_span`, and
/// * `t[i_k] - t[i_1] >= min_span` when `k >= 2` (a one-item pattern is
///   exempt from the minimum span, as in OscaR's reference outputs).
///
/// Its support is the number of sequences in which it occurs (see
/// [`super::support_with_time`]). Requires non-decreasing times inside every
/// sequence.
///
/// The projected database keeps, per sequence, the *embeddings* `(first,
/// end)` positions of the bound prefix that satisfy the gap and maximum-span
/// constraints (anti-monotone), reduced by dominance: with `min_span == 0`
/// only the latest `first` per `end` is kept, with an unbounded `max_span`
/// only the earliest, and with neither span nor maximum gap constraint only
/// the earliest end. The minimum span (not anti-monotone) is only checked
/// when the pattern ends: epsilon is removed from the next position while
/// the prefix itself is not a solution.
///
/// Flat buffers with reversible tops; sized `n_seqs * (L + 1)` entries and
/// `total_len * (L + 1)` embeddings at construction (they can only grow,
/// amortised, in the general `min_span > 0` + bounded `max_span` case).
///
/// From the author's paper: J. O. R. Aoga, T. Guns, P. Schaus, "Mining
/// time-constrained sequential patterns with constraint programming",
/// Constraints 22(4), 2017, <https://doi.org/10.1007/s10601-017-9272-3>.
/// Ported from OscaR-ML `PPICt` (<https://bitbucket.org/oscarlib/oscar>;
/// J. Aoga and P. Schaus), with the differences listed in [`super`]. The
/// dominance reductions of the embeddings above are by J. O. R. Aoga
/// (YAnJu), on top of the paper's projected database.
pub struct PpicT<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: PpicTEngine<S>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// No span constraint and no max gap: the earliest end dominates.
    Earliest,
    /// `min_span == 0`: per end, the latest first dominates.
    MaxFirst,
    /// `min_span > 0`, unbounded `max_span`: per end, the earliest first.
    MinFirst,
    /// Keep every distinct `(first, end)`.
    All,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    sid: u32,
    off: u32,
    len: u32,
}

pub(crate) struct PpicTEngine<S: StateManager> {
    minsup: usize,
    t: SeqTables,
    times: Vec<u64>,
    /// `npg[g]` (local) = first `k > j` with `t[k] >= t[j] + min_gap`, or
    /// the sequence length (`g` = global position of `j`).
    npg: Vec<u32>,
    opts: TimeOptions,
    mode: Mode,
    entries: Vec<Entry>,
    embs: Vec<(u32, u32)>,
    ent_start: S::ReversibleUsize,
    ent_size: S::ReversibleUsize,
    emb_top: S::ReversibleUsize,
    /// Extension supports of the last projection, one group per sequence
    /// (reset lazily by `project`).
    counts: SparseCounter,
    accept_sup: usize,
    /// Minimum-span bound: when on, `span_counts[x]` counts the sequences of the
    /// last projection that support the extension by `x` **and** have an
    /// embedding of the prefix whose first time is at least `min_span`
    /// before the sequence's last time (an upper bound of the
    /// minimum-span support of every completion of length >= 2).
    span_on: bool,
    span_counts: Vec<u32>,
}

impl<S: StateManager> PpicT<S> {
    /// `vars` is the pattern `P[0..L)` (non-empty). Errors if a sequence has
    /// decreasing timestamps. Reversible state is created through `sm`.
    pub fn new(
        id: PropId,
        vars: Vec<VarId>,
        minsup: usize,
        db: &SequenceDb,
        opts: TimeOptions,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        assert!(
            !vars.is_empty(),
            "PpicT: the pattern needs at least one variable"
        );
        let engine = PpicTEngine::new(db, opts, vars.len(), minsup, sm)?;
        Ok(PpicT {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine,
        })
    }
}

impl<S: StateManager> PpicTEngine<S> {
    /// The engine of a pattern of at most `len_hint` items (capacity hint
    /// only). Errors if a sequence has decreasing timestamps.
    pub(crate) fn new(
        db: &SequenceDb,
        opts: TimeOptions,
        len_hint: usize,
        minsup: usize,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        let t = SeqTables::new(db);
        let times: Vec<u64> = db.times_or_positions().into_iter().flatten().collect();
        let mut range = 0u64;
        let mut npg = Vec::with_capacity(times.len());
        for sid in 0..t.n_seqs() {
            let (a, b) = (t.seq_off[sid], t.seq_off[sid + 1]);
            let ts = &times[a..b];
            if ts.windows(2).any(|w| w[0] > w[1]) {
                return Err(MiningError::InvalidParameter(format!(
                    "PpicT: timestamps of sequence {sid} are not non-decreasing"
                )));
            }
            if let (Some(f), Some(l)) = (ts.first(), ts.last()) {
                range = range.max(l - f);
            }
            extend_next_pos_gap(&mut npg, ts, opts.min_gap);
        }
        let mode = if opts.min_span == 0 && opts.max_gap >= range && opts.max_span >= range {
            Mode::Earliest
        } else if opts.min_span == 0 {
            Mode::MaxFirst
        } else if opts.max_span >= range {
            Mode::MinFirst
        } else {
            Mode::All
        };
        let l1 = len_hint + 1;
        Ok(PpicTEngine {
            minsup,
            entries: Vec::with_capacity(t.n_seqs() * l1),
            embs: Vec::with_capacity(times.len() * l1),
            counts: SparseCounter::new(t.n_items),
            t,
            times,
            npg,
            opts,
            mode,
            ent_start: sm.make_reversible_usize(0),
            ent_size: sm.make_reversible_usize(0),
            emb_top: sm.make_reversible_usize(0),
            accept_sup: 0,
            span_on: false,
            span_counts: Vec::new(),
        })
    }

    /// The minimum span of the time options.
    pub(crate) fn min_span(&self) -> u64 {
        self.opts.min_span
    }

    /// Count the span-feasible extension supports too ([`span_count`](Self::span_count)).
    pub(crate) fn enable_span_counts(&mut self) {
        self.span_on = true;
        self.span_counts = vec![0; self.counts.len()];
    }

    /// The span-feasible support of the extension by `x` (the plain count
    /// when span counting is off).
    #[inline]
    pub(crate) fn span_count(&self, x: u32) -> u32 {
        if self.span_on {
            self.span_counts[x as usize]
        } else {
            self.counts.count(x)
        }
    }

    /// Support of the extension by `x` counted by the last projection.
    #[inline]
    pub(crate) fn count(&self, x: u32) -> u32 {
        self.counts.count(x)
    }

    /// The symbols with a non-zero count after the last projection.
    #[inline]
    pub(crate) fn touched(&self) -> &[u32] {
        self.counts.touched()
    }

    /// Sequences of the last projection with an occurrence satisfying the
    /// minimum span too (meaningful for a prefix of at least two items).
    #[inline]
    pub(crate) fn accept_support(&self) -> usize {
        self.accept_sup
    }

    /// Time bound of the next element after embedding `(f, e)` (global
    /// positions).
    #[inline]
    fn bound(&self, f: usize, e: usize) -> u64 {
        self.opts.next_bound(self.times[f], self.times[e])
    }

    /// Sort `embs[from..]` by `(end, first)` and keep the non-dominated ones.
    fn compact(&mut self, from: usize) {
        let region = &mut self.embs[from..];
        if region.len() <= 1 {
            return;
        }
        region.sort_unstable_by_key(|&(f, u)| (u, f));
        let mut w = 0;
        for r in 0..region.len() {
            let (f, u) = region[r];
            if w > 0 {
                let (pf, pu) = region[w - 1];
                if pu == u {
                    match self.mode {
                        Mode::MaxFirst => {
                            region[w - 1] = (f, u);
                            continue;
                        }
                        Mode::MinFirst | Mode::Earliest => continue,
                        Mode::All if pf == f => continue,
                        Mode::All => {}
                    }
                }
            }
            region[w] = (f, u);
            w += 1;
        }
        if self.mode == Mode::Earliest {
            w = 1;
        }
        self.embs.truncate(from + w);
    }
}

impl<S: StateManager> PrefixEngine<S> for PpicTEngine<S> {
    fn minsup(&self) -> usize {
        self.minsup
    }

    fn project(&mut self, sm: &mut S, depth: usize, item: u32) -> usize {
        let st = self.ent_start.get();
        let sz = self.ent_size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        let et = self.emb_top.get();
        let new_st = st + sz;
        self.entries.truncate(new_st);
        self.embs.truncate(et);
        if self.span_on {
            for &x in self.counts.touched() {
                self.span_counts[x as usize] = 0;
            }
        }
        self.counts.reset();
        self.accept_sup = 0;
        let n_src = if depth == 0 { self.t.n_seqs() } else { sz };
        let mut sup = 0;
        for c in 0..n_src {
            let src = if depth == 0 {
                Entry {
                    sid: c as u32,
                    off: 0,
                    len: 0,
                }
            } else {
                self.entries[st + c]
            };
            let sid = src.sid as usize;
            let Some((first, last)) = self.t.lookup(sid, item) else {
                continue;
            };
            let base = self.t.seq_off[sid];
            let from = self.embs.len();
            if depth == 0 {
                for u in first..=last {
                    if self.t.items[base + u as usize] == item {
                        self.embs.push((u, u));
                        if self.mode == Mode::Earliest {
                            break;
                        }
                    }
                }
            } else {
                let (o, n) = (src.off as usize, src.len as usize);
                for k in o..o + n {
                    let (f, e) = self.embs[k];
                    if e >= last {
                        break;
                    }
                    let bound = self.bound(base + f as usize, base + e as usize);
                    let mut u = self.npg[base + e as usize];
                    while u <= last && self.times[base + u as usize] <= bound {
                        if self.t.items[base + u as usize] == item {
                            self.embs.push((f, u));
                            if self.mode == Mode::Earliest {
                                break;
                            }
                        }
                        u += 1;
                    }
                }
            }
            self.compact(from);
            let n_new = self.embs.len() - from;
            if n_new == 0 {
                continue;
            }
            sup += 1;
            self.entries.push(Entry {
                sid: src.sid,
                off: from as u32,
                len: n_new as u32,
            });
            // Final support (minimum span; one-item patterns are exempt).
            let ok = depth == 0
                || self.embs[from..].iter().any(|&(f, u)| {
                    self.times[base + u as usize] - self.times[base + f as usize]
                        >= self.opts.min_span
                });
            if ok {
                self.accept_sup += 1;
            }
            // Supports of the one-item extensions: union of the windows.
            let stamp = self.counts.next_stamp();
            let len = self.t.seq_off[sid + 1] - base;
            // Minimum-span bound: some embedding starts early enough for the minimum span
            // to fit before the end of the sequence.
            let span_ok = self.span_on && {
                let t_last = self.times[base + len - 1];
                self.embs[from..]
                    .iter()
                    .any(|&(f, _)| t_last - self.times[base + f as usize] >= self.opts.min_span)
            };
            let mut covered = 0usize;
            for k in from..self.embs.len() {
                let (f, e) = self.embs[k];
                let a = (self.npg[base + e as usize] as usize).max(covered);
                if a >= len {
                    continue;
                }
                let bound = self.bound(base + f as usize, base + e as usize);
                let b = a + self.times[base + a..base + len].partition_point(|&x| x <= bound);
                for g in base + a..base + b {
                    let x = self.t.items[g] as usize;
                    if self.counts.hit(x, stamp) && span_ok {
                        self.span_counts[x] += 1;
                    }
                }
                covered = covered.max(b);
            }
        }
        self.ent_start.set(new_st, sm);
        self.ent_size.set(sup, sm);
        self.emb_top.set(self.embs.len(), sm);
        sup
    }

    fn ext_support(&self, depth: usize, item: u32) -> usize {
        if depth == 0 {
            self.t.support_of(item)
        } else {
            self.counts.get(item)
        }
    }

    fn accepts_end(&self, depth: usize) -> bool {
        depth <= 1 || self.accept_sup >= self.minsup
    }

    /// With the span bound on, the span-feasible count (`depth >= 1`, so the
    /// extension has at least two items and the minimum span applies).
    fn ext_bound(&self, depth: usize, item: u32) -> usize {
        if self.span_on && depth >= 1 {
            self.span_counts
                .get(item as usize)
                .map_or(0, |&c| c as usize)
        } else {
            self.ext_support(depth, item)
        }
    }
}

impl<S: StateManager> PpicT<S> {
    /// Prune position `j >= 1` with the span-feasible extension support
    /// (the bound that `MinSpanBound` applies on the pattern variable: bounded
    /// extension consistency, Def. 7.2 of J. O. R. Aoga, "Pattern Variables: A Constraint Programming
    /// Computational Domain for Constrained Pattern Mining", research report,
    /// 2026) instead of the plain one. A no-op when `min_span == 0`. Call before the first propagation.
    pub fn enable_span_bound(&mut self) {
        if self.engine.opts.min_span > 0 {
            self.engine.enable_span_counts();
        }
    }
}

impl<S: StateManager> Propagator<S> for PpicT<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("PpicT", scope: vars, idempotent: true);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `SequencePatternVar`: a sequential pattern as one structured variable
//! (report §6.2; the Java prototype's `CPSeqPatternVarImpl`), over a
//! database of sequences (PPIC and PPICt kernels) or over one long event
//! sequence (serial episodes).

use super::frontier::PrefixFrontier;
use super::{PatternVar, OP_COMMIT, OP_TERMINATE};
use crate::data::{EventSequence, SequenceDb};
use crate::fem::episode::EpisodeEngine;
use crate::fem::episode_t::EpisodeTEngine;
use crate::spm::driver::PrefixEngine;
use crate::spm::ppict::PpicTEngine;
use crate::spm::tables::SeqTables;
use crate::spm::TimeOptions;
use crate::MiningError;
use std::any::Any;
use std::sync::Arc;
use yanju_core::counters::{bump, Counter};
use yanju_core::state::{RevSparseSet, ReversiblePrimitive};
use yanju_core::{PropagResult, StateManager, StructVar};

/// Termination status of a [`SequencePatternVar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The pattern may end at the current prefix or be extended.
    Possible,
    /// The pattern is exactly the current prefix (the variable is fixed).
    Terminated,
    /// The pattern must strictly extend the current prefix. Reset by the next
    /// append (it is about the current prefix only).
    Forbidden,
}

impl Status {
    /// The status as a reversible integer.
    pub(crate) fn code(self) -> usize {
        self as usize
    }
    /// Inverse of [`code`](Self::code).
    pub(crate) fn of(code: usize) -> Status {
        match code {
            0 => Status::Possible,
            1 => Status::Terminated,
            _ => Status::Forbidden,
        }
    }
}

/// A sequential pattern variable over the sequences of a [`SequenceDb`]
/// (a pattern occurs in a sequence when it is a subsequence of it).
///
/// Domain: a committed **prefix** (the symbols appended so far), a
/// **frontier** of admissible next symbols (those with a positive support
/// after the prefix, minus the refuted ones) and a [`Status`]. The domain is
/// every pattern `prefix · s` where `s` is empty (if the status allows it)
/// or starts with a frontier symbol. The variable is fixed when terminated;
/// it terminates by itself when its frontier becomes empty (and fails if
/// termination is forbidden), so append / refute branching enumerates every
/// pattern exactly once, at the node where its frontier empties.
///
/// Occurrence kernel (PPIC, from the author's paper: J. O. R. Aoga,
/// T. Guns, P. Schaus, "An efficient algorithm for mining frequent sequence
/// with constraint programming", ECML PKDD 2016,
/// <https://doi.org/10.1007/978-3-319-46227-1_20>): the
/// pseudo-projected database `{(sid, next position)}` of the prefix in a
/// grow-only inner trail delimited by two reversible integers, and the
/// support of every one-symbol extension, computed by the projection that
/// enters a depth.
///
/// Per-depth frontiers: appending a symbol *rewrites* the frontier (and the
/// extension supports) of the next depth with the supported symbols; refuting
/// swaps a symbol past a reversible size. Rewriting needs no trail because
/// the solver restores states in LIFO order: when an append reaches a depth,
/// every deeper state is dead. The arrays of a depth are allocated the first
/// time a prefix reaches it; afterwards the variable does not allocate
/// (except to grow the inner trail).
pub struct SequencePatternVar<S: StateManager> {
    n_items: usize,
    max_len: usize,
    kernel: Kernel<S>,
    /// Prefix, per-depth frontiers with their extension supports, the
    /// (anti-monotone) support per depth and the status.
    pf: PrefixFrontier<S>,
    /// Symbols that may still occur in the pattern
    /// ([`forbid_everywhere`](PatternVar::forbid_everywhere) removes them):
    /// the others never enter a frontier.
    alphabet: RevSparseSet<S>,
    /// Per depth: the complete support of the prefix of that length
    /// (written with the frontier).
    complete: Vec<usize>,
    /// Scratch of the plain kernel: count per symbol during a projection,
    /// zero between calls; the symbols with a non-zero count.
    counts: Vec<u32>,
    collected: Vec<u32>,
    /// Timed kernel only: per depth >= 1, the span-feasible extension
    /// supports (same positions as `ext`), filled when
    /// [`enable_span_counts`](Self::enable_span_counts) was called;
    /// `span_scratch` is the projection's per-symbol buffer.
    span_on: bool,
    span_ext: Vec<Vec<u32>>,
    span_scratch: Vec<u32>,
    /// Class counts (plain kernel with labels): per depth, the class-1
    /// support of the prefix and the class-1 extension supports (same
    /// positions as `ext`);
    /// `pos_scratch` is the projection's per-symbol buffer (zero between
    /// projections).
    class_on: bool,
    pos_sup: Vec<usize>,
    ext_pos: Vec<Vec<u32>>,
    pos_scratch: Vec<u32>,
}

/// The occurrence kernel: subsequences (PPIC) or time-constrained
/// occurrences (PPICt) in a database of sequences; occurrences counted by
/// start in one long event sequence (episodes), plain or time-constrained.
///
/// PPICt is from the author's paper: J. O. R. Aoga, T. Guns, P. Schaus,
/// "Mining time-constrained sequential patterns with constraint
/// programming", Constraints 22(4), 2017,
/// <https://doi.org/10.1007/s10601-017-9272-3>. The episode kernels are
/// those of the author's paper: Q. Cappart, J. O. R. Aoga, P. Schaus,
/// "EpisodeSupport: a global constraint for mining frequent patterns in a
/// long sequence of events", CPAIOR 2018,
/// <https://doi.org/10.1007/978-3-319-93031-2_7>.
enum Kernel<S: StateManager> {
    Plain(PlainKernel<S>),
    Timed(Box<PpicTEngine<S>>),
    Episode(Box<EpisodeEngine<S>>),
    TimedEpisode(Box<EpisodeTEngine<S>>),
}

/// PPIC pseudo-projection: `(sid, next position)` pairs in a grow-only
/// inner trail with reversible start / size.
struct PlainKernel<S: StateManager> {
    t: Arc<SeqTables>,
    ps_sid: Vec<u32>,
    ps_pos: Vec<u32>,
    ps_start: S::ReversibleUsize,
    ps_size: S::ReversibleUsize,
    /// `labels[sid] == 1` for the class-1 sequences (empty: class
    /// counts off). With labels, each projection also counts the class-1
    /// sequences of the extensions (`pos_counts`) and of the prefix
    /// (`pos_size`, the last value returned by `project`).
    labels: Arc<[u8]>,
}

impl<S: StateManager> PlainKernel<S> {
    /// Project the current pseudo-projected database on `a`; collect the
    /// supported next symbols (`collected`) and their supports (`counts`).
    fn project(
        &mut self,
        a: u32,
        counts: &mut [u32],
        pos_counts: &mut [u32],
        collected: &mut Vec<u32>,
        sm: &mut S,
    ) -> usize {
        let classes = !self.labels.is_empty();
        let mut n_pos = 0usize;
        let st = self.ps_start.get();
        let end = st + self.ps_size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, (end - st) as u64);
        let target = self.t.support_of(a);
        collected.clear();
        let (t, labels) = (&*self.t, &self.labels);
        let n = t.ppic_project(
            &mut self.ps_sid,
            &mut self.ps_pos,
            st..end,
            a,
            target,
            |sid, next| {
                let is_pos = classes && labels[sid] == 1;
                n_pos += usize::from(is_pos);
                t.for_each_item_from(sid, next, |s| {
                    let c = &mut counts[s as usize];
                    if *c == 0 {
                        collected.push(s);
                    }
                    *c += 1;
                    if is_pos {
                        pos_counts[s as usize] += 1;
                    }
                });
            },
        );
        self.ps_start.set(end, sm);
        self.ps_size.set(n, sm);
        n_pos
    }
}

impl<S: StateManager> SequencePatternVar<S> {
    /// A variable with the empty prefix over `db` (subsequence
    /// occurrences). Create it at depth 0.
    pub fn new(db: &SequenceDb, sm: &mut S) -> Self {
        let t = Arc::new(SeqTables::new(db));
        let n_seqs = t.n_seqs();
        let kernel = Kernel::Plain(PlainKernel {
            ps_sid: (0..n_seqs as u32).collect(),
            ps_pos: vec![0; n_seqs],
            ps_start: sm.make_reversible_usize(0),
            ps_size: sm.make_reversible_usize(n_seqs),
            t: t.clone(),
            labels: Arc::from(Vec::new()),
        });
        Self::for_db(db, kernel, sm)
    }

    /// A variable with the empty prefix over `db` whose occurrences satisfy
    /// the time constraints `opts` (PPICt; same occurrence definition as
    /// [`spm::PpicT`](crate::spm::PpicT) and
    /// [`support_with_time`](crate::spm::support_with_time)): the gaps and
    /// the maximum span restrict the (anti-monotone) supports and the
    /// frontiers, the minimum span only the
    /// [`complete_support`](PatternVar::complete_support) of patterns of at
    /// least two symbols. Errors if a sequence has decreasing timestamps.
    /// Create it at depth 0.
    pub fn timed(db: &SequenceDb, opts: TimeOptions, sm: &mut S) -> Result<Self, MiningError> {
        let engine = PpicTEngine::new(db, opts, 4, 0, sm)?;
        Ok(Self::for_db(db, Kernel::Timed(Box::new(engine)), sm))
    }

    /// An **episode** variable with the empty prefix over the long event
    /// sequence `seq`: the pattern is a serial episode, and its support is
    /// the number of its occurrences counted by start, as for
    /// [`fem::EpisodeSupport`](crate::fem::EpisodeSupport) and
    /// [`fem::support`](crate::fem::support). The empty episode has support
    /// `seq.len()` (every position may start an occurrence) and is a value,
    /// as the empty sequential pattern is. Create it at depth 0.
    pub fn episode(seq: &EventSequence, sm: &mut S) -> Self {
        let engine = EpisodeEngine::new(seq, 4, 0, sm);
        Self::for_events(seq, Kernel::Episode(Box::new(engine)), sm)
    }

    /// A time-constrained episode variable over `seq` (same occurrences as
    /// [`fem::EpisodeSupportT`](crate::fem::EpisodeSupportT) and
    /// [`fem::support_with_time`](crate::fem::support_with_time)): the gaps
    /// and the maximum span restrict the supports and the frontiers, the
    /// minimum span only the complete support of episodes of at least two
    /// events. Create it at depth 0.
    pub fn timed_episode(seq: &EventSequence, opts: TimeOptions, sm: &mut S) -> Self {
        let engine = EpisodeTEngine::new(seq, opts, 4, 0, sm);
        Self::for_events(seq, Kernel::TimedEpisode(Box::new(engine)), sm)
    }

    fn for_db(db: &SequenceDb, kernel: Kernel<S>, sm: &mut S) -> Self {
        let n_seqs = db.n_seqs();
        let supports = db.item_supports();
        Self::with_kernel(
            kernel,
            db.n_items(),
            db.len_seq_max(),
            &supports,
            n_seqs,
            sm,
        )
    }

    fn for_events(seq: &EventSequence, kernel: Kernel<S>, sm: &mut S) -> Self {
        let supports = seq.item_supports();
        Self::with_kernel(kernel, seq.n_items(), seq.len(), &supports, seq.len(), sm)
    }

    /// The variable at the empty prefix, whose support is `root`; the
    /// support of each one-symbol pattern is `supports[a]`.
    fn with_kernel(
        kernel: Kernel<S>,
        n_items: usize,
        max_len: usize,
        supports: &[usize],
        root: usize,
        sm: &mut S,
    ) -> Self {
        let mut v = SequencePatternVar {
            n_items,
            max_len,
            kernel,
            pf: PrefixFrontier::new(n_items, max_len, sm),
            alphabet: RevSparseSet::new(n_items, sm),
            complete: Vec::new(),
            counts: vec![0; n_items],
            collected: Vec::new(),
            span_on: false,
            span_ext: Vec::new(),
            span_scratch: Vec::new(),
            class_on: false,
            pos_sup: Vec::new(),
            ext_pos: Vec::new(),
            pos_scratch: vec![0; n_items],
        };
        // Depth 0: every symbol of the database, with its support (a single
        // event satisfies every time constraint).
        for a in 1..n_items as u32 {
            let s = supports.get(a as usize).copied().unwrap_or(0);
            if s > 0 {
                v.collected.push(a);
                v.counts[a as usize] = s as u32;
            }
        }
        v.refill(0, root, root, sm);
        if v.pf.n_frontier(0) == 0 {
            v.pf.terminate_at_root(sm); // only the empty pattern
        }
        v
    }

    /// True if the occurrences are time-constrained ([`timed`](Self::timed),
    /// [`timed_episode`](Self::timed_episode)).
    pub fn is_timed(&self) -> bool {
        matches!(self.kernel, Kernel::Timed(_) | Kernel::TimedEpisode(_))
    }

    /// True for an episode variable ([`episode`](Self::episode),
    /// [`timed_episode`](Self::timed_episode)).
    pub fn is_episode(&self) -> bool {
        matches!(self.kernel, Kernel::Episode(_) | Kernel::TimedEpisode(_))
    }

    /// Number of symbol ids (`db.n_items()`, epsilon included).
    pub fn n_symbols(&self) -> usize {
        self.n_items
    }

    /// Support of the empty pattern: the number of sequences, or the length
    /// of the event sequence for an episode variable.
    pub fn n_seqs(&self) -> usize {
        self.pf.sup(0)
    }

    /// Length of the longest sequence (of the event sequence for an episode
    /// variable): no pattern is longer.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// The committed prefix.
    pub fn prefix(&self) -> &[u32] {
        self.pf.prefix()
    }

    /// The termination status.
    pub fn status(&self) -> Status {
        self.pf.status()
    }

    /// True if terminated (the variable is fixed to its prefix).
    pub fn is_terminated(&self) -> bool {
        self.status() == Status::Terminated
    }

    /// The admissible next symbols.
    pub fn frontier(&self) -> &[u32] {
        self.pf.frontier()
    }

    /// Count the supports of the class-1 sequences (`labels[sid] == 1`)
    /// too ([`class_supports`](Self::class_supports),
    /// [`ext_class_support`](Self::ext_class_support)). Only for a plain
    /// variable over a database of sequences (`labels.len() == n_seqs`);
    /// returns `false` (and does nothing) otherwise. Call before the first
    /// append (at depth 0).
    pub fn enable_class_counts(&mut self, labels: &[u8]) -> bool {
        let Kernel::Plain(k) = &mut self.kernel else {
            return false;
        };
        if labels.len() != k.t.n_seqs() || self.pf.depth() != 0 {
            return false;
        }
        k.labels = Arc::from(labels.to_vec());
        // Depth 0: the class-1 sequences, and per symbol the class-1
        // sequences containing it.
        let mut per = vec![0u32; self.n_items];
        for (sid, &label) in labels.iter().enumerate() {
            if label == 1 {
                for &lp in k.t.last_positions(sid) {
                    per[k.t.seq(sid)[lp as usize] as usize] += 1;
                }
            }
        }
        self.pos_sup = vec![labels.iter().filter(|&&l| l == 1).count()];
        let ep = &mut self.ext_pos[0];
        ep.clear();
        ep.extend(self.pf.written(0).iter().map(|&a| per[a as usize]));
        self.class_on = true;
        true
    }

    /// `(class-1 support, support)` of the prefix.
    pub fn class_supports(&self) -> (usize, usize) {
        let d = self.pf.depth();
        (self.pos_sup.get(d).copied().unwrap_or(0), self.pf.sup(d))
    }

    /// `(class-1 support, support)` of the prefix extended by `a`
    /// (`(0, 0)` if `a` is not in the frontier arrays of this depth).
    pub fn ext_class_support(&self, a: u32) -> (usize, usize) {
        let d = self.pf.depth();
        match self.pf.slot(d, a) {
            Some(p) if self.class_on => {
                (self.ext_pos[d][p] as usize, self.pf.ext_at(d, p) as usize)
            }
            _ => (0, self.ext_support(a)),
        }
    }

    /// Maintain the span-feasible extension supports
    /// ([`span_ext_support`](Self::span_ext_support)). Only for a timed
    /// variable over a database of sequences; returns `false` (and does
    /// nothing) otherwise. Call before the first append (at depth 0).
    pub fn enable_span_counts(&mut self) -> bool {
        match &mut self.kernel {
            Kernel::Timed(k) => {
                k.enable_span_counts();
                self.span_on = true;
                self.span_scratch = vec![0; self.n_items];
                true
            }
            _ => false,
        }
    }

    /// The minimum span of the time constraints (0 when untimed).
    pub fn min_span(&self) -> u64 {
        match &self.kernel {
            Kernel::Timed(k) => k.min_span(),
            Kernel::TimedEpisode(_) | Kernel::Plain(_) | Kernel::Episode(_) => 0,
        }
    }

    /// The number of sequences supporting the prefix extended by `a`
    /// in which some embedding of the prefix starts at least the minimum
    /// span before the sequence's last time: an upper bound of the
    /// minimum-span support of every pattern of at least two symbols
    /// starting with `prefix · a`. The extension support at depth 0 (a
    /// one-symbol pattern is exempt) or when span counting is off.
    pub fn span_ext_support(&self, a: u32) -> usize {
        let d = self.pf.depth();
        if d == 0 || !self.span_on {
            return self.ext_support(a);
        }
        match self.pf.slot(d, a) {
            Some(p) => self.span_ext[d][p] as usize,
            None => 0,
        }
    }

    /// Support of the prefix extended by `a` (0 if `a` was never supported
    /// after the prefix or is forbidden everywhere; refuted symbols keep
    /// their support).
    pub fn ext_support(&self, a: u32) -> usize {
        self.pf.ext_support(a)
    }

    /// Rewrite the arrays of depth `d` with `collected` (supports in
    /// `counts`, which is reset to zero) and its complete support.
    fn refill(&mut self, d: usize, sup: usize, complete: usize, sm: &mut S) {
        while self.complete.len() <= d {
            self.complete.push(0);
            self.span_ext.push(Vec::new());
            self.ext_pos.push(Vec::new());
        }
        self.complete[d] = complete;
        let mut slots = self.pf.open_depth(d, sup);
        let se = &mut self.span_ext[d];
        let ep = &mut self.ext_pos[d];
        se.clear();
        ep.clear();
        let span = self.span_on && d > 0;
        for &a in &self.collected {
            let c = std::mem::take(&mut self.counts[a as usize]);
            let c_span = if span {
                std::mem::take(&mut self.span_scratch[a as usize])
            } else {
                0
            };
            let c_pos = std::mem::take(&mut self.pos_scratch[a as usize]);
            if self.alphabet.contains(a) {
                slots.push(a, c);
                if span {
                    se.push(c_span);
                }
                ep.push(c_pos);
            }
        }
        self.pf.close_depth(d, sm);
    }

    /// Project the kernel on `a` (the prefix had length `d`) and rewrite
    /// the arrays of depth `d + 1`.
    fn project(&mut self, a: u32, d: usize, sm: &mut S) {
        let (sup, complete) = match &mut self.kernel {
            Kernel::Plain(k) => {
                let n_pos = k.project(
                    a,
                    &mut self.counts,
                    &mut self.pos_scratch,
                    &mut self.collected,
                    sm,
                );
                while self.pos_sup.len() <= d + 1 {
                    self.pos_sup.push(0);
                }
                self.pos_sup[d + 1] = n_pos;
                let s = k.ps_size.get();
                (s, s)
            }
            Kernel::Timed(k) => {
                let sup = k.project(sm, d, a);
                self.collected.clear();
                for &x in k.touched() {
                    self.collected.push(x);
                    self.counts[x as usize] = k.count(x);
                }
                if self.span_on {
                    for &x in k.touched() {
                        self.span_scratch[x as usize] = k.span_count(x);
                    }
                }
                // The minimum span does not apply to one-symbol patterns.
                (sup, if d == 0 { sup } else { k.accept_support() })
            }
            Kernel::Episode(k) => {
                let sup = k.project(sm, d, a);
                self.collected.clear();
                let (counts, collected) = (&mut self.counts, &mut self.collected);
                k.for_each_extension(|x, c| {
                    collected.push(x);
                    counts[x as usize] = c as u32;
                });
                (sup, sup)
            }
            Kernel::TimedEpisode(k) => {
                let sup = k.project(sm, d, a);
                self.collected.clear();
                for &x in k.touched() {
                    self.collected.push(x);
                    self.counts[x as usize] = k.count(x);
                }
                (sup, k.accept_support())
            }
        };
        self.refill(d + 1, sup, complete, sm);
    }

    /// Append candidate `a` to the prefix: `Failure` if it is not a
    /// candidate. Terminates the variable if the new frontier is empty.
    pub fn append(&mut self, a: u32, sm: &mut S) -> PropagResult {
        if !self.is_candidate(a) {
            return PropagResult::Failure;
        }
        let d = self.pf.push_prefix(a, sm);
        self.project(a, d, sm);
        let may_end = self.may_end();
        self.pf.committed(d, may_end, sm)
    }

    /// Remove `a` from the frontier (`NoChange` if it is not a candidate).
    /// Terminates the variable when the frontier empties, or fails if
    /// termination is forbidden.
    pub fn exclude_next(&mut self, a: u32, sm: &mut S) -> PropagResult {
        let may_end = self.may_end();
        let (class_on, span_on) = (self.class_on, self.span_on);
        let (ext_pos, span_ext) = (&mut self.ext_pos, &mut self.span_ext);
        self.pf.exclude(a, may_end, sm, |d, p, last| {
            if class_on {
                ext_pos[d].swap(p, last);
            }
            if span_on && d > 0 {
                span_ext[d].swap(p, last);
            }
        })
    }

    /// True if the pattern may still be exactly the current prefix
    /// (not terminated, termination allowed, and the prefix occurs under
    /// the complete policy); also true once terminated.
    pub fn may_terminate(&self) -> bool {
        self.pf.may_terminate(self.may_end())
    }

    /// A non-empty pattern must occur at least once under the complete
    /// policy (the empty pattern is always a value).
    #[inline]
    fn may_end(&self) -> bool {
        let d = self.pf.depth();
        d == 0 || self.complete[d] > 0
    }

    /// The pattern is exactly the current prefix (empties the frontier):
    /// `Failure` if termination is forbidden or the (non-empty) prefix has
    /// no occurrence under the complete policy.
    pub fn terminate(&mut self, sm: &mut S) -> PropagResult {
        let may_end = self.may_end();
        self.pf.terminate(may_end, sm)
    }

    /// The pattern must strictly extend the current prefix: `Failure` if it
    /// is terminated (or has no candidate).
    pub fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        self.pf.forbid_terminate(sm)
    }
}

impl<S: StateManager> StructVar<S> for SequencePatternVar<S> {
    fn kind(&self) -> &'static str {
        "sequence"
    }

    fn is_fixed(&self) -> bool {
        self.is_terminated()
    }

    fn changes(&self) -> u64 {
        self.pf.changes
    }

    #[inline]
    fn event_count(&self, mask: u32) -> u64 {
        self.pf.ev.sum(mask)
    }

    /// `OP_COMMIT`: append `arg` / refute it; `OP_TERMINATE`: terminate /
    /// forbid termination (`arg` ignored).
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult {
        match (op, positive) {
            (OP_COMMIT, _) => match u32::try_from(arg) {
                Ok(a) if positive => self.append(a, sm),
                Ok(a) => self.exclude_next(a, sm),
                Err(_) => PropagResult::Failure,
            },
            (OP_TERMINATE, true) => self.terminate(sm),
            (OP_TERMINATE, false) => self.forbid_terminate(sm),
            _ => PropagResult::Failure,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl<S: StateManager> PatternVar<S> for SequencePatternVar<S> {
    #[inline]
    fn candidates(&self) -> &[u32] {
        self.frontier()
    }

    #[inline]
    fn is_candidate(&self, e: u32) -> bool {
        self.pf.is_candidate(e)
    }

    #[inline]
    fn kernel_len(&self) -> usize {
        self.pf.depth()
    }

    #[inline]
    fn can_terminate(&self) -> bool {
        self.status() != Status::Forbidden
    }

    #[inline]
    fn termination_open(&self) -> bool {
        self.pf.termination_open(self.may_end())
    }

    #[inline]
    fn support(&self) -> usize {
        self.pf.sup(self.pf.depth())
    }

    #[inline]
    fn complete_support(&self) -> usize {
        self.complete[self.pf.depth()]
    }

    /// Exact once the pattern is terminated (its complete support), 0
    /// before: extensions only lose support.
    fn support_lower_bound(&self) -> usize {
        if self.is_terminated() {
            self.complete_support()
        } else {
            0
        }
    }

    fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        SequencePatternVar::forbid_terminate(self, sm)
    }

    /// Exact (the counts are maintained by the projection); `cap` unused.
    #[inline]
    fn support_after(&self, e: u32, _cap: usize) -> usize {
        self.ext_support(e)
    }

    fn commit(&mut self, e: u32, sm: &mut S) -> PropagResult {
        self.append(e, sm)
    }

    fn refute(&mut self, e: u32, sm: &mut S) -> PropagResult {
        self.exclude_next(e, sm)
    }

    /// False for episodes (support counted by start).
    #[inline]
    fn subpattern_anti_monotone(&self) -> bool {
        !self.is_episode()
    }

    fn forbid_everywhere(&mut self, e: u32, sm: &mut S) -> PropagResult {
        if self.prefix().contains(&e) {
            return PropagResult::Failure;
        }
        let removed = (e as usize) < self.n_items && self.alphabet.remove(e, sm);
        match self.exclude_next(e, sm) {
            PropagResult::NoChange if removed => {
                self.pf.removed();
                PropagResult::Changed
            }
            r => r,
        }
    }
}

impl<S: StateManager> std::fmt::Debug for SequencePatternVar<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequencePatternVar")
            .field("prefix", &self.prefix())
            .field("status", &self.status())
            .field("frontier", &self.frontier())
            .field("support", &self.support())
            .finish()
    }
}

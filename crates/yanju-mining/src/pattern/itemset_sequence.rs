// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Sequences of itemsets (the language of SPADE, M. J. Zaki, "SPADE: an
//! efficient algorithm for mining frequent sequences", Machine Learning
//! 42, 2001, and of CM-SPADE, P. Fournier-Viger et al., PAKDD 2014) as one
//! pattern variable.
//!
//! A pattern `<I_1 .. I_k>` (non-empty itemsets) occurs in a sequence
//! `<T_1 .. T_n>` when `I_1 ⊆ T_{j_1}, .., I_k ⊆ T_{j_k}` for some
//! `j_1 < .. < j_k`; its support is the number of sequences in which it
//! occurs. Refinements (report Def. 5.1, with two refinement kinds):
//!
//! * `s(a)` ([`s_ext`]): append the itemset `{a}`;
//! * `i(a)` ([`i_ext`]): add `a` to the last itemset, `a` larger than every
//!   item of it (items of an itemset are added in increasing order, so
//!   every pattern has exactly one refinement path).
//!
//! The codes are `2a` for `s(a)` and `2a + 1` for `i(a)`.
//!
//! Kernel (the vertical id-lists of SPADE, per sequence): for each sequence
//! in which the prefix occurs, the sorted list `L` of the positions where
//! its last itemset can end an occurrence. `s(a)` keeps the positions of
//! `a` after `min L` (the earliest end of the prefix); `i(a)` keeps the
//! positions of `L` whose itemset holds `a`. Both are anti-monotone and
//! exact. The lists live in a grow-only pool delimited by reversible
//! integers (LIFO restoration, as the PPIC pseudo-projection of the
//! author's ECML PKDD 2016 paper,
//! <https://doi.org/10.1007/978-3-319-46227-1_20>), and every
//! projection counts the supports of the next refinements: `s(b)` for the
//! items after `min L`, `i(b)` (`b > a`) for the items of the itemsets at
//! `L`.
//!
//! Domain, termination and branching follow [`SequencePatternVar`]
//! (prefix of refinements, per-depth frontier, [`Status`]), so
//! [`MinSupport`](super::MinSupport) and
//! [`PatternBranching`](super::PatternBranching) apply unchanged.
//!
//! [`SequencePatternVar`]: super::SequencePatternVar

use super::frontier::PrefixFrontier;
use super::{PatternVar, Status, OP_COMMIT, OP_TERMINATE};
use crate::data::ItemsetSeqDb;
use std::any::Any;
use std::sync::Arc;
use yanju_core::counters::{bump, Counter};
use yanju_core::state::{RevSparseSet, ReversiblePrimitive};
use yanju_core::{PropagResult, StateManager, StructVar};

/// Code of the refinement `s(a)` (append the itemset `{a}`).
#[inline]
pub fn s_ext(a: u32) -> u32 {
    2 * a
}

/// Code of the refinement `i(a)` (add `a` to the last itemset).
#[inline]
pub fn i_ext(a: u32) -> u32 {
    2 * a + 1
}

/// Static tables: the itemsets; per sequence the positions of every item
/// (sorted by item, then position) and its distinct items by decreasing
/// last position (the items occurring after a position `m` are a prefix of
/// that list, as in PPIC).
struct Tables {
    seqs: Vec<Vec<Vec<u32>>>,
    occ_start: Vec<usize>,
    occ_item: Vec<u32>,
    occ_pos: Vec<u32>,
    last_start: Vec<usize>,
    last_item: Vec<u32>,
    last_pos: Vec<u32>,
}

impl Tables {
    fn new(db: &ItemsetSeqDb) -> Self {
        let mut occ_start = vec![0];
        let mut occ_item = Vec::new();
        let mut occ_pos = Vec::new();
        let (mut last_start, mut last_item, mut last_pos) = (vec![0], Vec::new(), Vec::new());
        let mut pairs = Vec::new();
        for s in db.seqs() {
            pairs.clear();
            for (p, t) in s.iter().enumerate() {
                for &x in t {
                    pairs.push((x, p as u32));
                }
            }
            pairs.sort_unstable();
            for &(x, p) in &pairs {
                occ_item.push(x);
                occ_pos.push(p);
            }
            occ_start.push(occ_item.len());
            // last position of each distinct item, decreasing
            let mut last: Vec<(u32, u32)> = Vec::new();
            for w in pairs.windows(2) {
                if w[0].0 != w[1].0 {
                    last.push((w[0].1, w[0].0));
                }
            }
            if let Some(&(x, p)) = pairs.last() {
                last.push((p, x));
            }
            last.sort_unstable_by(|a, b| b.cmp(a));
            for (p, x) in last {
                last_item.push(x);
                last_pos.push(p);
            }
            last_start.push(last_item.len());
        }
        Tables {
            seqs: db.seqs().to_vec(),
            occ_start,
            occ_item,
            occ_pos,
            last_start,
            last_item,
            last_pos,
        }
    }

    /// Sorted positions of item `a` in sequence `sid`.
    #[inline]
    fn positions(&self, sid: usize, a: u32) -> &[u32] {
        let (lo, hi) = (self.occ_start[sid], self.occ_start[sid + 1]);
        let items = &self.occ_item[lo..hi];
        let b = items.partition_point(|&x| x < a);
        let e = b + items[b..].partition_point(|&x| x == a);
        &self.occ_pos[lo + b..lo + e]
    }
}

/// A sequence-of-itemsets pattern variable over an [`ItemsetSeqDb`].
pub struct ItemsetSequencePatternVar<S: StateManager> {
    t: Arc<Tables>,
    n_items: usize,
    n_seqs: usize,
    /// Kernel entries `(sid, offset, len)` of the lists in `pool`; the
    /// current ones are `ent_start .. ent_start + ent_size`.
    ent_sid: Vec<u32>,
    ent_off: Vec<usize>,
    ent_len: Vec<usize>,
    ent_start: S::ReversibleUsize,
    ent_size: S::ReversibleUsize,
    pool: Vec<u32>,
    pool_top: S::ReversibleUsize,
    /// Prefix of refinement codes, per-depth frontiers and status.
    pf: PrefixFrontier<S>,
    /// Items that may still occur in the pattern.
    alphabet: RevSparseSet<S>,
    /// Scratch, per code: count during a projection (zero between calls),
    /// and the sequence stamp of its last count.
    counts: Vec<u32>,
    stamp: Vec<u32>,
    tick: u32,
    collected: Vec<u32>,
}

impl<S: StateManager> ItemsetSequencePatternVar<S> {
    /// A variable with the empty prefix over `db`. Create it at depth 0.
    pub fn new(db: &ItemsetSeqDb, sm: &mut S) -> Self {
        let t = Arc::new(Tables::new(db));
        let n_items = db.n_items();
        let n_codes = 2 * n_items;
        let max_len = db
            .seqs()
            .iter()
            .map(|s| s.iter().map(|x| x.len()).sum::<usize>())
            .max()
            .unwrap_or(0);
        let n_seqs = db.n_seqs();
        let mut v = ItemsetSequencePatternVar {
            t,
            n_items,
            n_seqs,
            ent_sid: Vec::new(),
            ent_off: Vec::new(),
            ent_len: Vec::new(),
            ent_start: sm.make_reversible_usize(0),
            ent_size: sm.make_reversible_usize(0),
            pool: Vec::new(),
            pool_top: sm.make_reversible_usize(0),
            pf: PrefixFrontier::new(n_codes, max_len, sm),
            alphabet: RevSparseSet::new(n_items, sm),
            counts: vec![0; n_codes],
            stamp: vec![0; n_codes],
            tick: 0,
            collected: Vec::new(),
        };
        // Depth 0: s(a) for every item, with its support.
        let t0 = v.t.clone();
        for seq in t0.seqs.iter().take(n_seqs) {
            v.next_tick();
            for it in seq {
                for &x in it {
                    v.count(s_ext(x));
                }
            }
        }
        v.refill(0, n_seqs, sm);
        if v.pf.n_frontier(0) == 0 {
            v.pf.terminate_at_root(sm); // only the empty pattern
        }
        v
    }

    /// Advance the sequence stamp; on wrap-around every stamp is reset so
    /// that no stale stamp equals the new tick.
    #[inline]
    fn next_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if self.tick == 0 {
            self.stamp.fill(0);
            self.tick = 1;
        }
    }

    #[inline]
    fn count(&mut self, code: u32) {
        let c = code as usize;
        if self.stamp[c] != self.tick {
            self.stamp[c] = self.tick;
            if self.counts[c] == 0 {
                self.collected.push(code);
            }
            self.counts[c] += 1;
        }
    }

    pub fn n_seqs(&self) -> usize {
        self.n_seqs
    }

    /// The committed refinement codes.
    pub fn prefix(&self) -> &[u32] {
        self.pf.prefix()
    }

    /// The pattern of the committed prefix as itemsets.
    pub fn itemsets(&self) -> Vec<Vec<u32>> {
        let mut out: Vec<Vec<u32>> = Vec::new();
        for &c in self.prefix() {
            if c & 1 == 0 || out.is_empty() {
                out.push(vec![c >> 1]);
            } else {
                out.last_mut().unwrap().push(c >> 1);
            }
        }
        out
    }

    pub fn status(&self) -> Status {
        self.pf.status()
    }

    pub fn is_terminated(&self) -> bool {
        self.status() == Status::Terminated
    }

    /// The candidate refinement codes at the current prefix.
    pub fn frontier(&self) -> &[u32] {
        self.pf.frontier()
    }

    /// Support of the prefix refined by `code` (0 if not a candidate).
    pub fn ext_support(&self, code: u32) -> usize {
        self.pf.ext_support(code)
    }

    fn refill(&mut self, d: usize, sup: usize, sm: &mut S) {
        let mut slots = self.pf.open_depth(d, sup);
        for &c in &self.collected {
            let n = std::mem::take(&mut self.counts[c as usize]);
            if self.alphabet.contains(c >> 1) {
                slots.push(c, n);
            }
        }
        self.collected.clear();
        self.pf.close_depth(d, sm);
    }

    /// Write one kernel entry (its list is `pool[off..]` up to the top).
    #[inline]
    fn push_entry(&mut self, j: usize, sid: u32, off: usize, len: usize) {
        if j < self.ent_sid.len() {
            self.ent_sid[j] = sid;
            self.ent_off[j] = off;
            self.ent_len[j] = len;
        } else {
            self.ent_sid.push(sid);
            self.ent_off.push(off);
            self.ent_len.push(len);
        }
    }

    #[inline]
    fn pool_put(&mut self, at: usize, x: u32) {
        if at < self.pool.len() {
            self.pool[at] = x;
        } else {
            self.pool.push(x);
        }
    }

    /// Project the kernel on `code` (prefix of length `d`) and refill the
    /// frontier of depth `d + 1`.
    fn project(&mut self, code: u32, d: usize, sm: &mut S) {
        let a = code >> 1;
        let is_i = code & 1 == 1;
        let t = self.t.clone();
        let st = self.ent_start.get();
        let end = st + self.ent_size.get();
        let mut j = end;
        let mut top = self.pool_top.get();
        bump(Counter::Projections, 1);
        let n_in = if d == 0 { self.n_seqs } else { end - st };
        bump(Counter::ProjectedEntries, n_in as u64);
        for k in 0..n_in {
            let (sid, off, len) = if d == 0 {
                (k as u32, 0usize, 0usize)
            } else {
                let i = st + k;
                (self.ent_sid[i], self.ent_off[i], self.ent_len[i])
            };
            let ps = t.positions(sid as usize, a);
            if ps.is_empty() {
                continue;
            }
            let start = top;
            if d == 0 {
                for &p in ps {
                    self.pool_put(top, p);
                    top += 1;
                }
            } else if !is_i {
                let m = self.pool[off];
                for &p in &ps[ps.partition_point(|&p| p <= m)..] {
                    self.pool_put(top, p);
                    top += 1;
                }
            } else {
                // L ∩ positions(a), both sorted
                let (mut x, mut y) = (off, 0);
                while x < off + len && y < ps.len() {
                    let (u, w) = (self.pool[x], ps[y]);
                    if u == w {
                        self.pool_put(top, u);
                        top += 1;
                        x += 1;
                        y += 1;
                    } else if u < w {
                        x += 1;
                    } else {
                        y += 1;
                    }
                }
            }
            if top == start {
                continue;
            }
            self.push_entry(j, sid, start, top - start);
            j += 1;
            // Supports of the next refinements in this sequence.
            self.next_tick();
            let seq = &t.seqs[sid as usize];
            let first = self.pool[start];
            let (lo, hi) = (t.last_start[sid as usize], t.last_start[sid as usize + 1]);
            for q in lo..hi {
                if t.last_pos[q] <= first {
                    break;
                }
                self.count(s_ext(t.last_item[q]));
            }
            for q in start..top {
                let it = &seq[self.pool[q] as usize];
                for &x in &it[it.partition_point(|&x| x <= a)..] {
                    self.count(i_ext(x));
                }
            }
        }
        self.ent_start.set(end, sm);
        self.ent_size.set(j - end, sm);
        self.pool_top.set(top, sm);
        self.refill(d + 1, j - end, sm);
    }

    /// Commit candidate `code`. Terminates the variable when the new
    /// frontier is empty.
    pub fn append(&mut self, code: u32, sm: &mut S) -> PropagResult {
        if !self.is_candidate(code) {
            return PropagResult::Failure;
        }
        let d = self.pf.push_prefix(code, sm);
        self.project(code, d, sm);
        // Every prefix may end: the support of an appended code is positive.
        self.pf.committed(d, true, sm)
    }

    /// Remove `code` from the frontier (`NoChange` if not a candidate).
    pub fn exclude_next(&mut self, code: u32, sm: &mut S) -> PropagResult {
        self.pf.exclude(code, true, sm, |_, _, _| {})
    }

    pub fn terminate(&mut self, sm: &mut S) -> PropagResult {
        self.pf.terminate(true, sm)
    }

    pub fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        self.pf.forbid_terminate(sm)
    }
}

impl<S: StateManager> StructVar<S> for ItemsetSequencePatternVar<S> {
    fn kind(&self) -> &'static str {
        "itemset-sequence"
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

    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult {
        match (op, positive) {
            (OP_COMMIT, _) => match u32::try_from(arg) {
                Ok(c) if positive => self.append(c, sm),
                Ok(c) => self.exclude_next(c, sm),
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

impl<S: StateManager> PatternVar<S> for ItemsetSequencePatternVar<S> {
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
        self.pf.termination_open(true)
    }

    #[inline]
    fn support(&self) -> usize {
        self.pf.sup(self.pf.depth())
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
        ItemsetSequencePatternVar::forbid_terminate(self, sm)
    }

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

    /// The item of `e` leaves the current and every later frontier (`s`
    /// and `i` codes): sound when the one-item pattern `<{a}>` is rare.
    fn forbid_everywhere(&mut self, e: u32, sm: &mut S) -> PropagResult {
        let a = e >> 1;
        if self.prefix().iter().any(|&c| c >> 1 == a) {
            return PropagResult::Failure;
        }
        let removed = (a as usize) < self.n_items && self.alphabet.remove(a, sm);
        // Both refinements of `a` leave the current frontier too.
        let rs = self.exclude_next(s_ext(a), sm);
        if rs == PropagResult::Failure {
            return rs;
        }
        let r = rs.combine(self.exclude_next(i_ext(a), sm));
        match r {
            PropagResult::NoChange if removed => {
                self.pf.removed();
                PropagResult::Changed
            }
            r => r,
        }
    }
}

impl<S: StateManager> std::fmt::Debug for ItemsetSequencePatternVar<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ItemsetSequencePatternVar")
            .field("pattern", &self.itemsets())
            .field("status", &self.status())
            .field("support", &self.support())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{StateManager, TrailingStateManager};

    type S = TrailingStateManager;

    /// The frontier with its supports, sorted.
    fn exts(v: &ItemsetSequencePatternVar<S>) -> Vec<(u32, usize)> {
        let mut out: Vec<(u32, usize)> = v
            .frontier()
            .iter()
            .map(|&c| (c, v.ext_support(c)))
            .collect();
        out.sort_unstable();
        out
    }

    /// Depth-first walk of every refinement path, `a` and `b` in lockstep.
    fn walk(
        a: &mut ItemsetSequencePatternVar<S>,
        sa: &mut S,
        b: &mut ItemsetSequencePatternVar<S>,
        sb: &mut S,
        depth: usize,
    ) -> usize {
        assert_eq!(exts(a), exts(b), "prefix {:?}", a.prefix());
        assert_eq!(PatternVar::support(a), PatternVar::support(b));
        if depth == 0 {
            return 1;
        }
        let mut n = 1;
        for c in a.frontier().to_vec() {
            sa.push();
            sb.push();
            assert_ne!(PatternVar::commit(a, c, sa), PropagResult::Failure);
            assert_ne!(PatternVar::commit(b, c, sb), PropagResult::Failure);
            n += walk(a, sa, b, sb, depth - 1);
            sa.pop();
            sb.pop();
        }
        n
    }

    /// The per-sequence stamp wraps around `u32::MAX`: the supports counted
    /// across the wrap equal those of a counter far from it, whatever the
    /// projection at which the wrap happens.
    #[test]
    fn tick_wrap_keeps_supports_exact() {
        let db = ItemsetSeqDb::new(vec![
            vec![vec![1, 2], vec![3], vec![1, 3], vec![2, 4]],
            vec![vec![1], vec![2, 3], vec![3], vec![4]],
            vec![vec![2], vec![1, 3], vec![1, 2, 4]],
            vec![vec![1, 2, 3], vec![1, 2, 3]],
            vec![vec![4], vec![1, 4], vec![2, 3, 4]],
        ]);
        for back in 0..64u32 {
            let (mut sa, mut sb) = (S::default(), S::default());
            let mut a = ItemsetSequencePatternVar::new(&db, &mut sa);
            let mut b = ItemsetSequencePatternVar::new(&db, &mut sb);
            b.tick = u32::MAX - back;
            let n = walk(&mut a, &mut sa, &mut b, &mut sb, 3);
            assert!(n > 64, "the walk must cross the wrap ({n} nodes)");
            assert!(b.tick < u32::MAX - back, "tick did not wrap");
        }
    }

    /// Below the root, forbidding item 2 everywhere removes both of its
    /// refinements from the current frontier, `i(2)` included.
    #[test]
    fn forbid_everywhere_removes_both_codes() {
        let db = ItemsetSeqDb::new(vec![vec![vec![1, 2], vec![2]], vec![vec![1, 2, 3]]]);
        let mut sm = S::default();
        let mut v = ItemsetSequencePatternVar::new(&db, &mut sm);
        assert_ne!(
            PatternVar::commit(&mut v, s_ext(1), &mut sm),
            PropagResult::Failure
        );
        assert!(v.frontier().contains(&i_ext(2)) && v.frontier().contains(&s_ext(2)));
        assert_ne!(
            PatternVar::forbid_everywhere(&mut v, s_ext(2), &mut sm),
            PropagResult::Failure
        );
        assert!(!v.frontier().contains(&i_ext(2)) && !v.frontier().contains(&s_ext(2)));
        assert!(v.frontier().contains(&i_ext(3)));
    }

    #[test]
    fn try_new_bounds_items() {
        assert!(ItemsetSeqDb::try_new(vec![vec![vec![0]]]).is_err());
        assert!(ItemsetSeqDb::try_new(vec![vec![vec![u32::MAX / 2]]]).is_err());
        assert!(ItemsetSeqDb::try_new(vec![vec![vec![u32::MAX / 2 - 1]]]).is_ok());
    }
}

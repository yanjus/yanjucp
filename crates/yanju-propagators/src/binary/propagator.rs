// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! [`BinaryAc`]: the propagator, its reversible storage and the helpers
//! shared by the four algorithms (`algos.rs`).

use super::{algos, AcAlgo, AcCounters, BinaryAcError, BinaryRelation};
use yanju_core::{
    domain::{Domain, PropagResult},
    state::{RevWords, ReversiblePrimitive, StateManager},
    variables::{PropId, VarId, VariableStore},
    ArcRevise, Propagator,
};

/// A binary constraint `relation(x, y)` filtered to arc consistency by the
/// textbook algorithm `algo` (specs.md Feature 2). Scope `[x, y]`.
///
/// Domains are indexed over their hulls `[min, max]`, read at the first
/// `propagate` (a hull product above [`Self::MAX_PAIRS`] panics there; call
/// [`Self::try_new`] to refuse it at post time). What each algorithm keeps:
///
/// * `Ac3`: nothing. `revise(x)` then `revise(y)` by full scans, repeated
///   until a round removes nothing.
/// * `Ac2001`: a reversible pointer `Last[x, a]` per value (the smallest
///   support found so far), same for `y`; `revise` as for `Ac3`, but a value
///   whose `Last` is still in the other domain costs no check, and a lost
///   `Last` is searched for after its old position.
/// * `Ac4`: static support lists `S[x, a]` / `S[y, b]` (built at the first
///   call by checking every pair of the domains once) and reversible
///   counters of the supports left; removals decrement counters, no check
///   after the first call.
/// * `Ac6`: one reversible current support per value and reversible lists
///   of the values each value supports; a removed value hands its
///   dependents a new support, searched after it only.
///
/// `Ac4` and `Ac6` read the values removed since their last call from a
/// reversible copy of the domains they last saw (a bitset per variable). All
/// the reversible words of one constraint live in one [`RevWords`] array
/// (entries bit-packed at the width of the largest hull), restored by `pop`
/// together with the domains, so the structures always describe the
/// restored domains (MAC-4 / MAC-6 / MAC-2001). The first call (and a call
/// after a `pop` above the level of the first call) builds the structures;
/// later calls do not allocate.
///
/// Every scan goes through the current domain in ascending order and stops
/// at the first support; the first call handles the `x` side completely
/// (removals applied at once), then the `y` side. Idempotent, not stateless.
pub struct BinaryAc<S: StateManager, R: BinaryRelation> {
    id: PropId,
    scope: [VarId; 2],
    rel: R,
    algo: AcAlgo,
    counters: Option<AcCounters>,
    /// The structures are built for this branch (reset by `pop` above the
    /// level of the call that built them).
    ready: S::ReversibleBool,
    data: Data,
}

/// Storage of one constraint, sized at the first call.
pub(super) struct Data {
    /// Smallest value of the hull of `x` (`[0]`) and `y` (`[1]`).
    pub lo: [i64; 2],
    /// Hull widths.
    pub n: [usize; 2],
    /// Every reversible word: the last-seen bitsets (`Ac4`, `Ac6`) first,
    /// then the entries, `per_word` entries of `width` bits per word, from
    /// word `ent_base` on.
    pub rw: RevWords,
    /// Bits per entry: enough for `max(n[0], n[1])` (an index + 1, a
    /// counter or a domain size).
    pub width: u32,
    /// Entries per word, `64 / width`.
    pub per_word: usize,
    /// Word offset of the last-seen bitset of each side.
    pub seen: [usize; 2],
    /// First word of the entries.
    pub ent_base: usize,
    /// Entry offsets of up to three per-side arrays (see `algos.rs`).
    pub arr: [[usize; 2]; 3],
    /// `Ac4` support lists (CSR): the values of the other side compatible
    /// with value `i` of side `s` are `adj[s][off[s][i]..off[s][i + 1]]`.
    pub off: [Vec<u32>; 2],
    pub adj: [Vec<u32>; 2],
    /// Removed `(side, index)` pairs whose consequences are pending.
    pub stack: Vec<(u8, u32)>,
}

/// Entry offset of the size of the last-seen domain of each side.
pub(super) const SIZE: [usize; 2] = [0, 1];

/// Entry offset of the "side not set up yet" flag of each side (`Ac4`:
/// counters of 0 may still be in the domain; `Ac6`: no current supports
/// yet). Set when the structures are built by an arc revision of the other
/// side ([`ArcRevise`]); cleared by the next revision of the side.
pub(super) const PEND: [usize; 2] = [2, 3];

impl Data {
    fn empty() -> Self {
        Data {
            lo: [0; 2],
            n: [0; 2],
            rw: RevWords::new(0, 0),
            width: 32,
            per_word: 2,
            seen: [0; 2],
            ent_base: 0,
            arr: [[0; 2]; 3],
            off: [Vec::new(), Vec::new()],
            adj: [Vec::new(), Vec::new()],
            stack: Vec::new(),
        }
    }
}

/// `|hull(x)| · |hull(y)|` of two non-empty domains; `None` on overflow
/// (two full-range hulls, 2^128).
fn hull_pairs(dx: &Domain, dy: &Domain) -> Option<u128> {
    let w = |d: &Domain| u128::from(d.max().abs_diff(d.min())).checked_add(1);
    w(dx)?.checked_mul(w(dy)?)
}

impl<S: StateManager, R: BinaryRelation> BinaryAc<S, R> {
    /// Largest hull product `|hull(x)| · |hull(y)|` accepted: 2^24.
    pub const MAX_PAIRS: u64 = 1 << 24;

    /// The constraint `relation` filtered by `algo`. The hulls are read at
    /// the first `propagate`, which panics if their product exceeds
    /// [`Self::MAX_PAIRS`] (checked users call [`Self::try_new`]). Panics if
    /// the relation's two variables are the same.
    pub fn new(id: PropId, relation: R, algo: AcAlgo, sm: &mut S) -> Self {
        let scope = relation.vars();
        assert_ne!(
            scope[0], scope[1],
            "BinaryAc: a binary relation needs two distinct variables"
        );
        BinaryAc {
            id,
            scope,
            rel: relation,
            algo,
            counters: None,
            ready: sm.make_reversible_bool(false),
            data: Data::empty(),
        }
    }

    /// As [`Self::new`], but refuses now a hull product above
    /// [`Self::MAX_PAIRS`] ([`BinaryAcError::TooLarge`]), the same variable
    /// twice and an empty domain.
    pub fn try_new(
        id: PropId,
        relation: R,
        algo: AcAlgo,
        store: &VariableStore<S>,
        sm: &mut S,
    ) -> Result<Self, BinaryAcError> {
        let [x, y] = relation.vars();
        if x == y {
            return Err(BinaryAcError::SameVariable(x));
        }
        let (dx, dy) = (store.get_int_var(x).domain(), store.get_int_var(y).domain());
        for (v, d) in [(x, dx), (y, dy)] {
            if d.is_empty() {
                return Err(BinaryAcError::EmptyDomain(v));
            }
        }
        match hull_pairs(dx, dy) {
            Some(pairs) if pairs <= u128::from(Self::MAX_PAIRS) => {}
            pairs => {
                return Err(BinaryAcError::TooLarge {
                    pairs: pairs.unwrap_or(u128::MAX),
                    max: Self::MAX_PAIRS,
                })
            }
        }
        Ok(Self::new(id, relation, algo, sm))
    }

    /// Count the work of this constraint in `counters` (shared handle).
    pub fn with_counters(mut self, counters: AcCounters) -> Self {
        self.counters = Some(counters);
        self
    }

    /// The algorithm.
    pub fn algo(&self) -> AcAlgo {
        self.algo
    }

    /// The relation.
    pub fn relation(&self) -> &R {
        &self.rel
    }

    /// Size the storage for the current hulls (cold path: allocates).
    fn layout(&mut self, dx: &Domain, dy: &Domain) {
        let pairs = hull_pairs(dx, dy);
        assert!(
            pairs.is_some_and(|p| p <= u128::from(Self::MAX_PAIRS)),
            "BinaryAc: hull product {} exceeds MAX_PAIRS = {} (use try_new)",
            pairs.map_or("above 2^128".to_string(), |p| p.to_string()),
            Self::MAX_PAIRS
        );
        let width = |d: &Domain| {
            d.max()
                .abs_diff(d.min())
                .checked_add(1)
                .expect("BinaryAc: hull width checked against MAX_PAIRS") as usize
        };
        self.rel
            .on_hulls([dx.min(), dy.min()], [dx.max(), dy.max()]);
        let d = &mut self.data;
        d.lo = [dx.min(), dy.min()];
        d.n = [width(dx), width(dy)];
        let [n0, n1] = d.n;
        // (seen bitsets?, per-side array lengths in entries)
        let (with_seen, arrays): (bool, &[[usize; 2]]) = match self.algo {
            AcAlgo::Ac3 => (false, &[]),
            AcAlgo::Ac2001 => (false, &[[n0, n1]]),
            AcAlgo::Ac4 => (true, &[[n0, n1]]),
            AcAlgo::Ac6 => (true, &[[n0, n1], [n1, n0], [n0, n1]]),
        };
        let mut words = 0;
        if with_seen {
            for s in 0..2 {
                d.seen[s] = words;
                words += d.n[s].div_ceil(64);
            }
        }
        d.ent_base = words;
        let mut ents = if with_seen { 4 } else { 0 }; // SIZE and PEND entries
        for (k, lens) in arrays.iter().enumerate() {
            for s in 0..2 {
                d.arr[k][s] = ents;
                ents += lens[s];
            }
        }
        // Dense entries: fewer words to allocate, trail and copy.
        let max = n0.max(n1) as u64;
        d.width = 64 - max.leading_zeros();
        d.per_word = 64 / d.width as usize;
        d.rw = RevWords::new(words + ents.div_ceil(d.per_word), 0);
        let stack_cap = if with_seen { n0 + n1 } else { 0 };
        d.stack = Vec::with_capacity(stack_cap);
        if self.algo != AcAlgo::Ac4 {
            d.off = [Vec::new(), Vec::new()];
            d.adj = [Vec::new(), Vec::new()];
        }
    }
}

impl<S: StateManager, R: BinaryRelation> BinaryAc<S, R> {
    /// Start of a call: `None` on an empty domain, else whether the storage
    /// was (re)built for this call.
    fn prepare(&mut self, store: &VariableStore<S>) -> Option<bool> {
        let [x, y] = self.scope;
        let (dx, dy) = (store.get_int_var(x).domain(), store.get_int_var(y).domain());
        if dx.is_empty() || dy.is_empty() {
            return None;
        }
        // A value outside the hulls can only come back after a `pop`
        // above the level of the first call, which also resets `ready`;
        // the hull test is a safety net.
        let (lo, n) = (self.data.lo, self.data.n);
        let inside =
            |s: usize, dom: &Domain| dom.min() >= lo[s] && dom.max().abs_diff(lo[s]) < n[s] as u64;
        let fresh = !self.ready.get() || !inside(0, dx) || !inside(1, dy);
        if fresh {
            self.layout(dx, dy);
        }
        // A call that failed left its pending removals: they belong to the
        // state the `pop` undid.
        self.data.stack.clear();
        Some(fresh)
    }
}

/// Arc revisions for an arc-oriented engine (`ArcNetwork`): `revise(side)`
/// removes only values of `side`'s variable, with the data structures of
/// the constraint's `AcAlgo`. `Ac3` and `Ac2001` run one `revise` of their
/// rounds. `Ac4` and `Ac6` consume the removals of the other side since
/// their last look at it (counters / current supports of `side`'s values);
/// the values of `side` they remove are only taken off the domain, and the
/// revision of the other side reads them later as removals (reversible
/// last-seen copies, as for `propagate`). The two forms can be mixed.
impl<S: StateManager, R: BinaryRelation> ArcRevise<S> for BinaryAc<S, R> {
    fn arc_vars(&self) -> [VarId; 2] {
        self.scope
    }

    fn revise(&mut self, side: usize, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        debug_assert!(side < 2, "BinaryAc: side {side} out of range");
        let side = side & 1;
        let Some(fresh) = self.prepare(store) else {
            return PropagResult::Failure;
        };
        let mut c = Ctx {
            rel: &self.rel,
            vars: self.scope,
            d: &mut self.data,
            sm,
            store,
            checks: 0,
            list_ops: 0,
            removals: 0,
        };
        let r = match self.algo {
            AcAlgo::Ac3 => algos::revise3(&mut c, side),
            AcAlgo::Ac2001 => algos::revise2001(&mut c, side),
            AcAlgo::Ac4 => algos::ac4_arc(&mut c, side, fresh),
            AcAlgo::Ac6 => algos::ac6_arc(&mut c, side, fresh),
        };
        let (checks, list_ops, removals) = (c.checks, c.list_ops, c.removals);
        if let Some(cn) = &self.counters {
            cn.add(checks, list_ops, removals);
        }
        if fresh && r != PropagResult::Failure {
            self.ready.set(true, sm);
        }
        r
    }
}

impl<S: StateManager, R: BinaryRelation> Propagator<S> for BinaryAc<S, R> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let Some(fresh) = self.prepare(store) else {
            return PropagResult::Failure;
        };
        let mut c = Ctx {
            rel: &self.rel,
            vars: self.scope,
            d: &mut self.data,
            sm,
            store,
            checks: 0,
            list_ops: 0,
            removals: 0,
        };
        let r = match (self.algo, fresh) {
            (AcAlgo::Ac3, _) => algos::ac3(&mut c),
            (AcAlgo::Ac2001, _) => algos::ac2001(&mut c),
            (AcAlgo::Ac4, true) => algos::ac4_init(&mut c),
            (AcAlgo::Ac4, false) => algos::ac4_update(&mut c),
            (AcAlgo::Ac6, true) => algos::ac6_init(&mut c),
            (AcAlgo::Ac6, false) => algos::ac6_update(&mut c),
        };
        let (checks, list_ops, removals) = (c.checks, c.list_ops, c.removals);
        if let Some(cn) = &self.counters {
            cn.add(checks, list_ops, removals);
        }
        if fresh && r != PropagResult::Failure {
            self.ready.set(true, sm);
        }
        r
    }

    fn name(&self) -> &'static str {
        "BinaryAc"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn is_stateless(&self) -> bool {
        false
    }
    fn arcs(&mut self) -> Option<&mut dyn ArcRevise<S>> {
        Some(self)
    }
}

/// One call: the relation, the storage, the state manager and the store,
/// plus the local work counts (added to the shared counters once).
pub(super) struct Ctx<'a, S: StateManager, R> {
    pub rel: &'a R,
    pub vars: [VarId; 2],
    pub d: &'a mut Data,
    pub sm: &'a mut S,
    pub store: &'a mut VariableStore<S>,
    pub checks: u64,
    pub list_ops: u64,
    pub removals: u64,
}

impl<S: StateManager, R: BinaryRelation> Ctx<'_, S, R> {
    #[inline]
    pub fn dom(&self, s: usize) -> &Domain {
        self.store.get_int_var(self.vars[s]).domain()
    }

    /// Smallest value of side `s`.
    #[inline]
    pub fn first(&self, s: usize) -> Option<i64> {
        self.dom(s).next_value(i64::MIN)
    }

    /// Smallest value of side `s` above `v`.
    #[inline]
    pub fn after(&self, s: usize, v: i64) -> Option<i64> {
        v.checked_add(1).and_then(|w| self.dom(s).next_value(w))
    }

    /// Index of `v` in the hull of side `s` (`v` in the hull).
    #[inline]
    pub fn idx(&self, s: usize, v: i64) -> usize {
        debug_assert!(v >= self.d.lo[s]);
        v.abs_diff(self.d.lo[s]) as usize
    }

    /// Value at index `i` of the hull of side `s`.
    #[inline]
    pub fn val(&self, s: usize, i: usize) -> i64 {
        // In range: `i < n[s]`, so `lo + i <= max` of the hull.
        self.d.lo[s].wrapping_add(i as i64)
    }

    /// `relation(x, y)` with `own` the value of side `s`, `other` of the
    /// other side. Counted.
    #[inline]
    pub fn check(&mut self, s: usize, own: i64, other: i64) -> bool {
        self.checks += 1;
        if s == 0 {
            self.rel.check(own, other)
        } else {
            self.rel.check(other, own)
        }
    }

    /// First support of `v` (side `s`) in the other domain, ascending,
    /// strictly after `start` (from the minimum if `None`).
    pub fn scan(&mut self, s: usize, v: i64, start: Option<i64>) -> Option<i64> {
        let o = 1 - s;
        let mut cur = match start {
            None => self.first(o),
            Some(b) => self.after(o, b),
        };
        while let Some(b) = cur {
            if self.check(s, v, b) {
                return Some(b);
            }
            cur = self.after(o, b);
        }
        None
    }

    /// Remove `v` from side `s`. Counted when it changes the domain.
    #[inline]
    pub fn remove(&mut self, s: usize, v: i64) -> PropagResult {
        let r = self.store.get_int_var_mut(self.vars[s]).remove(v, self.sm);
        if r == PropagResult::Changed {
            self.removals += 1;
        }
        r
    }

    // ---- reversible storage ----------------------------------------------

    /// Word and shift of entry `e`, and the entry mask.
    #[inline]
    fn ent_at(&self, e: usize) -> (usize, u32, u64) {
        let (pw, width) = (self.d.per_word, self.d.width);
        let sh = (e % pw) as u32 * width;
        (self.d.ent_base + e / pw, sh, u64::MAX >> (64 - width))
    }

    /// Entry `e`.
    #[inline]
    pub fn ent(&self, e: usize) -> u32 {
        let (k, sh, mask) = self.ent_at(e);
        (self.d.rw.get(k) >> sh & mask) as u32
    }

    /// Set entry `e` to `v` (`v <= max(n[0], n[1])`; trailed).
    #[inline]
    pub fn set_ent(&mut self, e: usize, v: u32) {
        let (k, sh, mask) = self.ent_at(e);
        debug_assert!(u64::from(v) <= mask);
        let w = self.d.rw.get(k);
        let w = (w & !(mask << sh)) | (u64::from(v) << sh);
        self.d.rw.set(k, w, self.sm);
    }

    /// Is index `i` of side `s` in the last-seen domain?
    #[inline]
    pub fn seen(&self, s: usize, i: usize) -> bool {
        self.d.rw.get(self.d.seen[s] + i / 64) >> (i % 64) & 1 == 1
    }

    /// Set the last-seen bitset of side `s` to its current domain (first
    /// call).
    pub fn seen_reset(&mut self, s: usize) {
        let base = self.d.seen[s];
        let mut cur = self.first(s);
        let mut word = 0u64;
        let mut wi = 0usize;
        while let Some(v) = cur {
            let i = self.idx(s, v);
            if i / 64 != wi {
                self.d.rw.set(base + wi, word, self.sm);
                word = 0;
                wi = i / 64;
            }
            word |= 1 << (i % 64);
            cur = self.after(s, v);
        }
        self.d.rw.set(base + wi, word, self.sm);
        let size = self.dom(s).size() as u32;
        self.set_ent(SIZE[s], size);
    }

    /// Remove index `i` (value `v`) of side `s` from the domain and from the
    /// last-seen bitset, and push it on the pending stack. `false` on a
    /// wipe-out.
    pub fn kill(&mut self, s: usize, i: usize, v: i64) -> bool {
        if self.remove(s, v) == PropagResult::Failure {
            return false;
        }
        let k = self.d.seen[s] + i / 64;
        let w = self.d.rw.get(k) & !(1 << (i % 64));
        self.d.rw.set(k, w, self.sm);
        self.d.stack.push((s as u8, i as u32));
        true
    }

    /// Push on the pending stack every value of side `s` removed since the
    /// last call (in the last-seen bitset, not in the domain), and clear
    /// them from the bitset. O(1) when the size did not change, else
    /// O(hull / 64 + last-seen size).
    pub fn delta(&mut self, s: usize) {
        let size = self.dom(s).size();
        if size == self.ent(SIZE[s]) as usize {
            return;
        }
        let base = self.d.seen[s];
        for wi in 0..self.d.n[s].div_ceil(64) {
            let old = self.d.rw.get(base + wi);
            let mut bits = old;
            let mut keep = old;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let i = wi * 64 + b;
                if !self.dom(s).contains(self.val(s, i)) {
                    keep &= !(1 << b);
                    self.d.stack.push((s as u8, i as u32));
                }
            }
            if keep != old {
                self.d.rw.set(base + wi, keep, self.sm);
            }
        }
    }

    /// Record the current domain sizes as the last-seen sizes (end of a
    /// successful `Ac4` / `Ac6` call; the bitsets are kept equal to the
    /// domains by `kill` and `delta`).
    pub fn seen_sizes_commit(&mut self) {
        for s in 0..2 {
            self.seen_size_commit(s);
        }
    }

    /// Record the current size of side `s` as its last-seen size (its
    /// bitset was just made equal to the domain by `delta`).
    pub fn seen_size_commit(&mut self, s: usize) {
        let size = self.dom(s).size() as u32;
        self.set_ent(SIZE[s], size);
    }
}

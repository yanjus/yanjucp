// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Variable-driven scheduling support shared by the AC-x fix-points.
//!
//! Built from [`Propagator::scope`](yanju_core::Propagator::scope) at
//! `add_propagator` time (cold path): a copy of every scope, the
//! variable → watching-propagators index, and preallocated buffers. During a
//! fix-point nothing here allocates.
//!
//! Change detection: before a revision, the domain sizes of the reviser's
//! scope variables are snapshotted; after a `Changed` revision, every scope
//! variable whose size shrank is reported as changed. Within one fix-point
//! domains only shrink, so the size is an exact change signature.
//!
//! Scope contract and fallbacks (correctness never depends on scopes being
//! informative):
//! - an empty scope means "unknown": the propagator watches every variable
//!   (it is woken by any change) and any `Changed` it reports wakes everyone;
//! - a scope id that is not an integer variable of the store (e.g. a
//!   `SequenceVar` id, which lives in a separate id space) is never reported
//!   as changed: a `Changed` revision of a propagator whose scope holds such
//!   an id is treated as unknown and wakes everyone, as is a `Changed`
//!   revision that shows no size change on any scope integer variable.
//!   Known limitation: a set/sequence id that is *also* a valid integer id
//!   (the id spaces overlap) cannot be told apart here and is treated as
//!   that integer variable; its own changes are then only caught by the
//!   "no scope integer variable shrank" net.
//! - a propagator with a non-empty scope must only modify integer variables
//!   of its scope or variables that are not integer variables.
//! - structured variables ([`StructVar`](yanju_core::StructVar), ids tagged
//!   with [`VarId::STRUCT_TAG`]) are first-class here: their change signature
//!   is [`StructVar::changes`](yanju_core::StructVar::changes) instead of a
//!   domain size, a change wakes their own watchers (kept apart from the
//!   integer watch lists, so tagged ids never index an integer table), and a
//!   propagator whose scope holds one is never treated as stateless.
//!
//! # Fix-point entry (no initial full pass)
//!
//! Original technique of J. O. R. Aoga (YAnJu); no published reference:
//! the stamp-based entry described below.
//!
//! [`Watches::seed`] chooses what a fix-point revises first; everything else
//! is then reached through the normal variable-driven wake-ups. It returns:
//! - every propagator, if no fix-point has succeeded yet (`seen` invalid) or
//!   a stateless scope names an id that is not an integer variable of the
//!   store;
//! - otherwise: propagators added since the last successful fix-point, the
//!   non-skippable ones (`always`: not [`Propagator::is_stateless`] or empty
//!   scope), and the integer variables whose [`VarStamp`] differs from the
//!   one recorded by [`Watches::commit`] (callers wake their watchers).
//!
//! Soundness. Let τ be the end of the last successful fix-point; `commit`
//! records every watched variable's stamp at τ. At τ every propagator is at
//! its fix-point for the domains `D_τ` (that is what a successful fix-point
//! computes: re-running any propagator on `D_τ` prunes nothing). Take a
//! stateless propagator `P`, present at τ, none of whose scope variables is
//! seeded: each one's stamp equals its τ stamp, so by the [`VarStamp`]
//! guarantee its domain is exactly its `D_τ` domain — this covers every
//! path, including `pop()` restores, which bump stamps rather than roll
//! them back. `P`'s behaviour depends only on those domains, so revising it
//! now would prune nothing, exactly as at τ: skipping it is sound. It is
//! still woken if a seeded variable's propagation later touches its scope.
//! Note that no argument about the parent node being at a fix-point (or
//! restored domains being larger) is needed — and none would hold in
//! general (e.g. a fix-point run only inside a pushed level, then `pop()`,
//! leaves never-propagated root domains): restores are simply changes.
//! A failed fix-point does not `commit`: `seen` keeps describing τ, and
//! every domain touched since (by the failing propagation or by the
//! restore that follows) carries a new stamp. Stateful propagators,
//! empty-scope ("watch everything") propagators and propagators added after
//! τ were never covered by the argument and are always revised.

use yanju_core::{
    counters::{bump, Counter},
    domain::PropagResult,
    state::StateManager,
    variables::{VarId, VarStamp, VariableStore},
    Propagator,
};

/// Revise `p` once, counting the call (and an idle call) in
/// [`yanju_core::counters`] as the core fix-points do.
#[inline]
pub(crate) fn revise<S: StateManager>(
    p: &mut dyn Propagator<S>,
    sm: &mut S,
    store: &mut VariableStore<S>,
) -> PropagResult {
    bump(Counter::PropagatorCalls, 1);
    let r = p.propagate(sm, store);
    if r == PropagResult::NoChange {
        bump(Counter::PropagatorIdle, 1);
    }
    r
}

/// The `ConsistencyAlgorithm` methods shared by the AC-x fix-points, for a
/// type with fields `propagators`, `last_failure` and `interrupt`.
macro_rules! fixpoint_common {
    () => {
        fn take_propagators(&mut self) -> Option<Vec<Box<dyn yanju_core::Propagator<S>>>> {
            Some(std::mem::take(&mut self.propagators))
        }

        fn last_failure(&self) -> Option<yanju_core::variables::PropId> {
            self.last_failure
        }

        fn set_interrupt(&mut self, interrupt: yanju_core::Interrupt) {
            self.interrupt.set(interrupt);
        }

        fn interrupted(&self) -> Option<yanju_core::InterruptReason> {
            self.interrupt.fired()
        }
    };
}
pub(crate) use fixpoint_common;

/// Sentinel snapshot for scope ids that are not integer variables.
const NOT_INT: usize = usize::MAX;

/// Scopes, watch lists and change-detection buffers.
#[derive(Default)]
pub(crate) struct Watches {
    /// CSR offsets into `scope_vars`: scope of `p` is `scope_off[p]..scope_off[p+1]`.
    scope_off: Vec<u32>,
    /// Concatenated deduplicated scopes.
    scope_vars: Vec<u32>,
    /// `watchers[v]`: propagators whose scope contains integer variable `v`.
    watchers: Vec<Vec<u32>>,
    /// `struct_watchers[k]`: propagators whose scope contains structured
    /// variable `k` (id `VarId::structured(k)`).
    struct_watchers: Vec<Vec<u32>>,
    /// Propagators with an empty (unknown) scope: they watch everything.
    global: Vec<u32>,
    /// Size snapshot of the reviser's scope (capacity = max arity).
    snap: Vec<usize>,
    /// Variables found changed by the last [`Watches::diff`].
    pub(crate) changed: Vec<u32>,
    /// Number of values removed from `changed[k]`.
    pub(crate) removed: Vec<usize>,
    /// Propagators revised by every fix-point: not stateless, or empty scope.
    always: Vec<u32>,
    /// One past the largest variable id in a stateless propagator's scope:
    /// the variables whose stamps are tracked.
    tracked: usize,
    /// Stamps of variables `0..tracked` at the end of the last successful
    /// fix-point (valid iff `primed`).
    seen: Vec<VarStamp>,
    /// `seen` is valid.
    primed: bool,
    /// Propagators `0..covered` existed at the last successful fix-point.
    covered: usize,
    /// Output of [`Watches::seed`]: propagators to revise.
    pub(crate) seed_props: Vec<u32>,
    /// Output of [`Watches::seed`]: changed variables (wake their watchers).
    pub(crate) seed_vars: Vec<u32>,
}

impl Watches {
    /// Register propagator number `p` (must be `num_props()`) with `scope`;
    /// `stateless` is [`Propagator::is_stateless`](yanju_core::Propagator::is_stateless).
    pub(crate) fn add(&mut self, p: usize, scope: &[VarId], stateless: bool) {
        debug_assert_eq!(p, self.num_props());
        let p32 = u32::try_from(p).expect("more than u32::MAX propagators");
        if self.scope_off.is_empty() {
            self.scope_off.push(0);
        }
        let start = self.scope_vars.len();
        // A structured variable's changes are not covered by `VarStamp`s.
        let stateless = stateless && !scope.iter().any(|v| v.is_structured());
        for v in scope {
            let list = if v.is_structured() {
                let k = v.struct_index();
                if self.struct_watchers.len() <= k {
                    self.struct_watchers.resize_with(k + 1, Vec::new);
                }
                &mut self.struct_watchers[k]
            } else {
                let vi = v.0 as usize;
                if self.watchers.len() <= vi {
                    self.watchers.resize_with(vi + 1, Vec::new);
                }
                &mut self.watchers[vi]
            };
            // `p` is the newest propagator: a duplicate shows up as the last
            // watcher of `v`.
            if list.last() != Some(&p32) {
                list.push(p32);
                self.scope_vars.push(v.0);
            }
        }
        let arity = self.scope_vars.len() - start;
        self.scope_off
            .push(u32::try_from(self.scope_vars.len()).expect("scopes too large"));
        if arity == 0 {
            self.global.push(p32);
        }
        // Buffers sized for the largest arity: the fix-point never grows them.
        if self.snap.len() < arity {
            self.snap.resize(arity, 0);
        }
        if self.changed.capacity() < arity {
            self.changed.reserve_exact(arity - self.changed.len());
        }
        if self.removed.capacity() < arity {
            self.removed.reserve_exact(arity - self.removed.len());
        }
        if arity == 0 || !stateless {
            self.always.push(p32);
        } else {
            let hi = self.scope_vars[start..]
                .iter()
                .max()
                .map_or(0, |&v| v as usize + 1);
            self.tracked = self.tracked.max(hi);
            self.seen.resize(self.tracked, VarStamp::default());
        }
        // Seed outputs never exceed these: the fix-point never grows them.
        let np = self.num_props();
        if self.seed_props.capacity() < np {
            self.seed_props.reserve_exact(np - self.seed_props.len());
        }
        if self.seed_vars.capacity() < self.tracked {
            self.seed_vars
                .reserve_exact(self.tracked - self.seed_vars.len());
        }
    }

    /// Fill `seed_props` / `seed_vars` with what a fix-point starting now
    /// must revise (see the module docs for the soundness argument).
    /// O(#props added since + #always + #tracked vars), no allocation.
    pub(crate) fn seed<S: StateManager>(&mut self, store: &VariableStore<S>) {
        self.seed_props.clear();
        self.seed_vars.clear();
        let np = self.num_props();
        if !self.primed || self.tracked > store.num_int_vars() {
            self.seed_props.extend(0..np as u32);
            return;
        }
        let covered = self.covered;
        self.seed_props.extend(covered as u32..np as u32);
        self.seed_props.extend(
            self.always
                .iter()
                .copied()
                .filter(|&p| (p as usize) < covered),
        );
        for (v, seen) in self.seen.iter().enumerate() {
            if store.var_stamp(VarId(v as u32)) != *seen {
                self.seed_vars.push(v as u32);
            }
        }
    }

    /// [`Watches::seed`], then call `f(p)` for every seeded propagator and
    /// for every watcher of a seeded variable (a propagator may come more
    /// than once).
    #[inline]
    pub(crate) fn for_each_seeded<S: StateManager>(
        &mut self,
        store: &VariableStore<S>,
        mut f: impl FnMut(usize),
    ) {
        self.seed(store);
        for &p in &self.seed_props {
            f(p as usize);
        }
        for &v in &self.seed_vars {
            for &j in self.watchers(v) {
                f(j as usize);
            }
        }
    }

    /// Record that a fix-point just succeeded: every propagator is at its
    /// fix-point for the current domains. O(#tracked vars), no allocation.
    pub(crate) fn commit<S: StateManager>(&mut self, store: &VariableStore<S>) {
        if self.tracked > store.num_int_vars() {
            self.primed = false;
            return;
        }
        for (v, seen) in self.seen.iter_mut().enumerate() {
            *seen = store.var_stamp(VarId(v as u32));
        }
        self.primed = true;
        self.covered = self.num_props();
    }

    pub(crate) fn num_props(&self) -> usize {
        self.scope_off.len().saturating_sub(1)
    }

    /// One past the largest integer variable id appearing in any scope.
    pub(crate) fn num_vars(&self) -> usize {
        self.watchers.len()
    }

    /// One past the largest structured variable index appearing in any scope.
    pub(crate) fn num_struct_vars(&self) -> usize {
        self.struct_watchers.len()
    }

    /// Deduplicated scope of propagator `p` (raw variable ids).
    #[cfg(test)]
    pub(crate) fn scope(&self, p: usize) -> &[u32] {
        &self.scope_vars[self.scope_off[p] as usize..self.scope_off[p + 1] as usize]
    }

    /// True if `p` has an empty (unknown) scope.
    #[cfg(test)]
    pub(crate) fn is_global(&self, p: usize) -> bool {
        self.scope_off[p] == self.scope_off[p + 1]
    }

    /// Propagators watching variable `v` (a raw id, structured or not).
    #[inline]
    pub(crate) fn watchers(&self, v: u32) -> &[u32] {
        let id = VarId(v);
        if id.is_structured() {
            &self.struct_watchers[id.struct_index()]
        } else {
            &self.watchers[v as usize]
        }
    }

    /// Propagators with an empty scope.
    #[inline]
    pub(crate) fn globals(&self) -> &[u32] {
        &self.global
    }

    /// Snapshot the domain sizes of `p`'s scope before revising it.
    #[inline]
    pub(crate) fn snapshot<S: StateManager>(&mut self, p: usize, store: &VariableStore<S>) {
        let (lo, hi) = (self.scope_off[p] as usize, self.scope_off[p + 1] as usize);
        let n_int = store.num_int_vars();
        let n_struct = store.num_struct_vars();
        for (s, &v) in self.snap.iter_mut().zip(&self.scope_vars[lo..hi]) {
            let id = VarId(v);
            *s = if id.is_structured() {
                if id.struct_index() < n_struct {
                    // A change counter far below `NOT_INT` (2^64 changes).
                    store.struct_changes(id) as usize
                } else {
                    NOT_INT
                }
            } else if (v as usize) < n_int {
                store.get_int_var(id).domain().size()
            } else {
                NOT_INT
            };
        }
    }

    /// After a `Changed` revision of `p`: fill `changed`/`removed` with the
    /// scope variables whose domain shrank since [`Watches::snapshot`].
    /// Returns `false` when the change could not be located (empty scope, a
    /// scope id that is not an integer variable — its changes are invisible
    /// here —, or no scope integer variable shrank): the caller must wake
    /// everyone.
    #[inline]
    pub(crate) fn diff<S: StateManager>(&mut self, p: usize, store: &VariableStore<S>) -> bool {
        self.changed.clear();
        self.removed.clear();
        let (lo, hi) = (self.scope_off[p] as usize, self.scope_off[p + 1] as usize);
        for (&before, &v) in self.snap.iter().zip(&self.scope_vars[lo..hi]) {
            if before == NOT_INT {
                // A mixed scope: whatever happened to the non-integer
                // variable cannot be reported to its watchers.
                self.changed.clear();
                self.removed.clear();
                return false;
            }
            let id = VarId(v);
            if id.is_structured() {
                // Counters only grow: any difference is a change.
                if store.struct_changes(id) as usize != before {
                    self.changed.push(v);
                    self.removed.push(1);
                }
                continue;
            }
            let now = store.get_int_var(id).domain().size();
            if now < before {
                self.changed.push(v);
                self.removed.push(before - now);
            }
        }
        !self.changed.is_empty()
    }

    /// After a `Changed` revision of propagator `i`, call `wake(j, lost)`
    /// for every propagator `j` it affects: the watchers of each scope
    /// variable that shrank (`lost` = values it lost) and the empty-scope
    /// propagators (`lost` = values lost in total); everyone (`lost` = 1)
    /// when the change cannot be located (see [`Watches::diff`]). `i` itself
    /// is skipped unless `self_too` (a non-idempotent reviser).
    #[inline]
    pub(crate) fn for_each_woken<S: StateManager>(
        &mut self,
        i: usize,
        self_too: bool,
        store: &VariableStore<S>,
        mut wake: impl FnMut(usize, usize),
    ) {
        if self.diff(i, store) {
            let mut total = 0usize;
            for (&v, &lost) in self.changed.iter().zip(&self.removed) {
                total = total.saturating_add(lost);
                for &j in self.watchers(v) {
                    let j = j as usize;
                    if j != i || self_too {
                        wake(j, lost);
                    }
                }
            }
            for &j in self.globals() {
                let j = j as usize;
                if j != i || self_too {
                    wake(j, total);
                }
            }
        } else {
            for j in 0..self.num_props() {
                if j != i || self_too {
                    wake(j, 1);
                }
            }
        }
    }
}

/// Fixed-capacity bitset over propagator indices with cyclic next-set-bit
/// search (used by the AC-6 sweep).
#[derive(Default)]
pub(crate) struct PropBits {
    words: Vec<u64>,
    count: usize,
}

impl PropBits {
    /// Make room for `n` propagators (cold path).
    pub(crate) fn grow(&mut self, n: usize) {
        let w = n.div_ceil(64);
        if self.words.len() < w {
            self.words.resize(w, 0);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// Set bit `i`; no-op if already set.
    #[inline]
    pub(crate) fn insert(&mut self, i: usize) {
        let (w, b) = (i / 64, 1u64 << (i % 64));
        if self.words[w] & b == 0 {
            self.words[w] |= b;
            self.count += 1;
        }
    }

    /// Clear bit `i` (must be set).
    #[inline]
    pub(crate) fn remove(&mut self, i: usize) {
        let (w, b) = (i / 64, 1u64 << (i % 64));
        debug_assert!(self.words[w] & b != 0);
        self.words[w] &= !b;
        self.count -= 1;
    }

    pub(crate) fn clear(&mut self) {
        self.words.iter_mut().for_each(|w| *w = 0);
        self.count = 0;
    }

    /// Set every bit in `0..n`.
    #[cfg(test)]
    pub(crate) fn fill(&mut self, n: usize) {
        debug_assert!(n <= self.words.len() * 64);
        for (k, w) in self.words.iter_mut().enumerate() {
            let lo = k * 64;
            *w = if n >= lo + 64 {
                u64::MAX
            } else if n > lo {
                (1u64 << (n - lo)) - 1
            } else {
                0
            };
        }
        self.count = n;
    }

    /// Smallest set bit `>= from`, wrapping around to 0. `None` if empty.
    #[inline]
    pub(crate) fn next_cyclic(&self, from: usize) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let nw = self.words.len();
        let from = if from >= nw * 64 { 0 } else { from };
        let mut w = from / 64;
        let mut word = self.words[w] & (u64::MAX << (from % 64));
        // At most nw + 1 word visits: the starting word is revisited unmasked.
        for _ in 0..=nw {
            if word != 0 {
                return Some(w * 64 + word.trailing_zeros() as usize);
            }
            w += 1;
            if w == nw {
                w = 0;
            }
            word = self.words[w];
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prop_bits_next_cyclic_wraps() {
        let mut b = PropBits::default();
        b.grow(130);
        assert_eq!(b.next_cyclic(0), None);
        b.insert(3);
        b.insert(129);
        assert_eq!(b.next_cyclic(0), Some(3));
        assert_eq!(b.next_cyclic(4), Some(129));
        assert_eq!(b.next_cyclic(130), Some(3));
        b.remove(129);
        assert_eq!(b.next_cyclic(4), Some(3));
        assert_eq!(b.len(), 1);
        b.fill(130);
        assert_eq!(b.len(), 130);
        assert_eq!(b.next_cyclic(64), Some(64));
    }

    #[test]
    fn test_watches_dedup_and_globals() {
        let mut w = Watches::default();
        w.add(0, &[VarId(2), VarId(0), VarId(2)], false);
        w.add(1, &[], false);
        w.add(2, &[VarId(0)], false);
        assert_eq!(w.scope(0), &[2, 0]);
        assert!(w.is_global(1) && !w.is_global(0));
        assert_eq!(w.watchers(0), &[0, 2]);
        assert_eq!(w.watchers(1), &[] as &[u32]);
        assert_eq!(w.watchers(2), &[0]);
        assert_eq!(w.globals(), &[1]);
        assert_eq!(w.num_vars(), 3);
    }
}

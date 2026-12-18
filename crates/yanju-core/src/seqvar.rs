// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Insertion-based sequence variable, ported from MaxiCP's `CPSeqVarImpl`
//! (MIT, UCLouvain, <https://github.com/aia-uclouvain/maxicp>). The
//! computational domain is that of A. Delecluse, P. Schaus,
//! P. Van Hentenryck, "Sequence variables for routing problems", CP 2022,
//! <https://doi.org/10.4230/LIPIcs.CP.2022.19>, and of the same authors'
//! *Sequence variables: a constraint programming computational domain for
//! routing and sequencing*, 2025.
//!
//! Not to be confused with the positional [`SequenceVar`](crate::SequenceVar)
//! (a value per position). A [`SeqVar`] is a partial sequence of *member*
//! nodes from a fixed `start` to a fixed `end`; every other node is
//! *required* (it will be inserted), *possible* (it may be inserted) or
//! *excluded*. The domain also keeps a graph of possible edges: a node not
//! yet member can be inserted between consecutive members `p -> q` only if
//! the edges `p -> node` and `node -> q` are both present. Search grows the
//! sequence by insertions; filtering removes nodes and edges.
//!
//! The variable is a [`StructVar`]: it lives in the [`VariableStore`]
//! (ids from [`VariableStore::add_struct_var`]), propagators reach it with
//! [`VariableStore::struct_var_mut`], and its [`changes`](StructVar::changes)
//! counter drives scheduling. Decisions: [`OP_INSERT`] (insert / forbid one
//! insertion) and [`OP_REQUIRE`] (require / exclude a node); see
//! [`SeqVar::insert_arg`].
//!
//! [`VariableStore`]: crate::variables::VariableStore
//! [`VariableStore::add_struct_var`]: crate::variables::VariableStore::add_struct_var
//! [`VariableStore::struct_var_mut`]: crate::variables::VariableStore::struct_var_mut

use crate::state::{RevSparseSet, RevTriPartition, ReversiblePrimitive, StateManager};
use crate::variables::StructVar;
use crate::PropagResult;
use std::any::Any;

/// Decision op: `insert(pred, node)`; refuted by
/// `not_between(pred, node, member_after(pred))`. Argument:
/// [`SeqVar::insert_arg`].
pub const OP_INSERT: u32 = 0;
/// Decision op: `require(node)`; refuted by `exclude(node)`. Argument: the
/// node.
pub const OP_REQUIRE: u32 = 1;

/// Node status (MaxiCP `SeqStatus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeqStatus {
    /// Will be in the sequence (members included).
    Required,
    /// In the current partial sequence.
    Member,
    /// Members, in sequence order (for [`SeqVar::fill_node`]).
    MemberOrdered,
    /// Neither required nor excluded.
    Possible,
    /// Will not be in the sequence.
    Excluded,
    /// Required or possible.
    NotExcluded,
    /// Not member and not excluded.
    Insertable,
    /// Required and not yet member.
    InsertableRequired,
}

/// An insertion-based sequence variable over the nodes `0..n` (see the
/// module docs).
///
/// Memory: two reversible sparse sets per node (predecessor and successor
/// edges), so `O(n²)`, as in MaxiCP. No operation allocates.
pub struct SeqVar<S: StateManager> {
    n: usize,
    start: u32,
    end: u32,
    /// Successor / predecessor in the current partial sequence (a closed
    /// loop `start -> .. -> end -> start`); a non-member points to itself.
    succ: Vec<S::ReversibleUsize>,
    pred: Vec<S::ReversibleUsize>,
    n_member: S::ReversibleUsize,
    /// Required (included) / possible / excluded.
    domain: RevTriPartition<S>,
    /// Not member and not excluded.
    insertable: RevSparseSet<S>,
    /// Per node: possible predecessors / successors (edge sets).
    node_pred: Vec<RevSparseSet<S>>,
    node_succ: Vec<RevSparseSet<S>>,
    /// Per node: number of insertion points (0 for members).
    n_insert: Vec<S::ReversibleUsize>,
    /// Scratch for the operations (taken while in use).
    values: Vec<u32>,
    changes: u64,
}

impl<S: StateManager> SeqVar<S> {
    /// The sequence `start -> end` over `n` nodes, every other node possible
    /// and insertable between them. Panics if `n < 2`, `start == end` or an
    /// endpoint is out of range. Create it at depth 0.
    pub fn new(n: usize, start: u32, end: u32, sm: &mut S) -> Self {
        assert!(n >= 2, "SeqVar: at least two nodes (start and end)");
        assert!(
            (start as usize) < n && (end as usize) < n && start != end,
            "SeqVar: start {start} and end {end} must be distinct nodes of 0..{n}"
        );
        let mut succ: Vec<_> = (0..n).map(|i| sm.make_reversible_usize(i)).collect();
        let mut pred: Vec<_> = (0..n).map(|i| sm.make_reversible_usize(i)).collect();
        let (s, e) = (start as usize, end as usize);
        succ[s].set(e, sm);
        succ[e].set(s, sm);
        pred[s].set(e, sm);
        pred[e].set(s, sm);
        let mut insertable = RevSparseSet::new(n, sm);
        insertable.remove(start, sm);
        insertable.remove(end, sm);
        let mut domain = RevTriPartition::new(n, sm);
        domain.include(start, sm);
        domain.include(end, sm);
        let mut node_pred = Vec::with_capacity(n);
        let mut node_succ = Vec::with_capacity(n);
        for i in 0..n as u32 {
            let mut p = RevSparseSet::new(n, sm);
            p.remove(i, sm);
            p.remove(end, sm);
            let mut q = RevSparseSet::new(n, sm);
            q.remove(i, sm);
            q.remove(start, sm);
            node_pred.push(p);
            node_succ.push(q);
        }
        node_pred[s].clear(sm);
        node_succ[e].clear(sm);
        SeqVar {
            n,
            start,
            end,
            succ,
            pred,
            n_member: sm.make_reversible_usize(2),
            domain,
            insertable,
            node_pred,
            node_succ,
            n_insert: (0..n).map(|_| sm.make_reversible_usize(1)).collect(),
            values: Vec::with_capacity(n),
            changes: 0,
        }
    }

    /// Decision argument of an insertion `pred -> node` ([`OP_INSERT`]).
    #[inline]
    pub fn insert_arg(pred: u32, node: u32) -> i64 {
        (i64::from(pred) << 32) | i64::from(node)
    }

    /// `(pred, node)` of an [`OP_INSERT`] argument.
    #[inline]
    pub fn split_insert_arg(arg: i64) -> Option<(u32, u32)> {
        let pred = u32::try_from(arg >> 32).ok()?;
        Some((pred, (arg & 0xFFFF_FFFF) as u32))
    }

    /// Number of nodes.
    #[inline]
    pub fn n_node(&self) -> usize {
        self.n
    }

    /// First node of the sequence.
    #[inline]
    pub fn start(&self) -> u32 {
        self.start
    }

    /// Last node of the sequence.
    #[inline]
    pub fn end(&self) -> u32 {
        self.end
    }

    /// Member following the member `node` (`start` after `end`); a
    /// non-member returns itself.
    #[inline]
    pub fn member_after(&self, node: u32) -> u32 {
        self.succ[node as usize].get() as u32
    }

    /// Member preceding the member `node` (`end` before `start`).
    #[inline]
    pub fn member_before(&self, node: u32) -> u32 {
        self.pred[node as usize].get() as u32
    }

    #[inline]
    fn is_member(&self, node: u32) -> bool {
        self.succ[node as usize].get() != node as usize
    }

    /// True if `node` has `status`.
    pub fn is_node(&self, node: u32, status: SeqStatus) -> bool {
        match status {
            SeqStatus::Required => self.domain.is_included(node),
            SeqStatus::Member | SeqStatus::MemberOrdered => self.is_member(node),
            SeqStatus::Possible => self.domain.is_possible(node),
            SeqStatus::Excluded => self.domain.is_excluded(node),
            SeqStatus::NotExcluded => !self.domain.is_excluded(node),
            SeqStatus::Insertable => self.insertable.contains(node),
            SeqStatus::InsertableRequired => self.domain.is_included(node) && !self.is_member(node),
        }
    }

    /// Number of nodes with `status`.
    pub fn n_node_with(&self, status: SeqStatus) -> usize {
        match status {
            SeqStatus::Required => self.domain.n_included(),
            SeqStatus::Member | SeqStatus::MemberOrdered => self.n_member.get(),
            SeqStatus::Possible => self.domain.n_possible(),
            SeqStatus::Excluded => self.domain.n_excluded(),
            SeqStatus::NotExcluded => self.domain.n_included() + self.domain.n_possible(),
            SeqStatus::Insertable => self.insertable.size(),
            SeqStatus::InsertableRequired => self.domain.n_included() - self.n_member.get(),
        }
    }

    /// Write the nodes with `status` into `dest` (at least
    /// [`n_node_with`](Self::n_node_with) long) and return their number.
    /// Unspecified order except for [`SeqStatus::MemberOrdered`].
    pub fn fill_node(&self, dest: &mut [u32], status: SeqStatus) -> usize {
        match status {
            SeqStatus::Required => copy(self.domain.included(), dest),
            SeqStatus::Possible => copy(self.domain.possible(), dest),
            SeqStatus::Excluded => copy(self.domain.excluded(), dest),
            SeqStatus::NotExcluded => {
                let k = copy(self.domain.included(), dest);
                k + copy(self.domain.possible(), &mut dest[k..])
            }
            SeqStatus::Insertable => copy(self.insertable.as_slice(), dest),
            SeqStatus::MemberOrdered => self.fill_ordered(dest, |_| true),
            SeqStatus::Member | SeqStatus::InsertableRequired => {
                filter(self.domain.included().iter().copied(), dest, |i| {
                    self.is_node(i, status)
                })
            }
        }
    }

    /// The nodes with `status` (allocates; see [`fill_node`](Self::fill_node)).
    pub fn nodes(&self, status: SeqStatus) -> Vec<u32> {
        let mut v = vec![0; self.n];
        let k = self.fill_node(&mut v, status);
        v.truncate(k);
        v
    }

    /// The members in sequence order (allocates).
    pub fn members_ordered(&self) -> Vec<u32> {
        self.nodes(SeqStatus::MemberOrdered)
    }

    /// Members in order that satisfy `keep`.
    fn fill_ordered(&self, dest: &mut [u32], mut keep: impl FnMut(u32) -> bool) -> usize {
        let mut k = 0;
        let mut cur = self.start;
        loop {
            if keep(cur) {
                dest[k] = cur;
                k += 1;
            }
            if cur == self.end {
                return k;
            }
            cur = self.member_after(cur);
        }
    }

    /// Possible predecessors of `node` with `status` into `dest`.
    pub fn fill_pred(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        self.fill_edges(node, dest, status, true)
    }

    /// Possible successors of `node` with `status` into `dest`.
    pub fn fill_succ(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        self.fill_edges(node, dest, status, false)
    }

    fn fill_edges(&self, node: u32, dest: &mut [u32], status: SeqStatus, pred: bool) -> usize {
        let set = if pred {
            &self.node_pred[node as usize]
        } else {
            &self.node_succ[node as usize]
        };
        match status {
            SeqStatus::Excluded => 0,
            SeqStatus::NotExcluded => copy(set.as_slice(), dest),
            SeqStatus::MemberOrdered => self.fill_ordered(dest, |i| {
                if pred {
                    self.has_edge(i, node)
                } else {
                    self.has_edge(node, i)
                }
            }),
            _ => filter(set.iter(), dest, |i| self.is_node(i, status)),
        }
    }

    /// Number of possible predecessors of `node`.
    #[inline]
    pub fn n_pred(&self, node: u32) -> usize {
        self.node_pred[node as usize].size()
    }

    /// Number of possible successors of `node`.
    #[inline]
    pub fn n_succ(&self, node: u32) -> usize {
        self.node_succ[node as usize].size()
    }

    /// Members after which `node` can be inserted, into `dest`.
    pub fn fill_insert(&self, node: u32, dest: &mut [u32]) -> usize {
        if self.is_member(node) || self.domain.is_excluded(node) {
            return 0;
        }
        let preds = &self.node_pred[node as usize];
        if self.n_member.get() < preds.size() {
            self.fill_ordered(dest, |i| self.has_insert(i, node))
        } else {
            filter(preds.iter(), dest, |i| self.has_insert(i, node))
        }
    }

    /// Number of insertion points of `node` (0 for members and excluded
    /// nodes).
    #[inline]
    pub fn n_insert(&self, node: u32) -> usize {
        if self.is_member(node) {
            0
        } else {
            self.n_insert[node as usize].get()
        }
    }

    /// True if the edge `from -> to` is possible.
    #[inline]
    pub fn has_edge(&self, from: u32, to: u32) -> bool {
        self.node_pred[to as usize].contains(from)
    }

    /// True if `node` can be inserted right after the member `prev`.
    pub fn has_insert(&self, prev: u32, node: u32) -> bool {
        self.is_member(prev)
            && self.insertable.contains(node)
            && self.has_edge(prev, node)
            && self.has_edge(node, self.member_after(prev))
    }

    fn remove_edge(&mut self, from: u32, to: u32, sm: &mut S) {
        self.node_succ[from as usize].remove(to, sm);
        self.node_pred[to as usize].remove(from, sm);
    }

    /// Exclude `node`: `Failure` if it is required.
    pub fn exclude(&mut self, node: u32, sm: &mut S) -> PropagResult {
        if self.domain.is_included(node) {
            return PropagResult::Failure;
        }
        if !self.domain.exclude(node, sm) {
            return PropagResult::NoChange;
        }
        self.insertable.remove(node, sm);
        self.n_insert[node as usize].set(0, sm);
        let mut v = std::mem::take(&mut self.values);
        v.clear();
        v.extend_from_slice(self.node_pred[node as usize].as_slice());
        for &p in &v {
            self.remove_edge(p, node, sm);
        }
        v.clear();
        v.extend_from_slice(self.node_succ[node as usize].as_slice());
        for &q in &v {
            self.remove_edge(node, q, sm);
        }
        self.values = v;
        self.changes += 1;
        PropagResult::Changed
    }

    /// Require `node`: `Failure` if it is excluded; inserted at once when it
    /// has a single insertion point.
    pub fn require(&mut self, node: u32, sm: &mut S) -> PropagResult {
        if self.domain.is_excluded(node) {
            return PropagResult::Failure;
        }
        if !self.domain.include(node, sm) {
            return PropagResult::NoChange;
        }
        self.changes += 1;
        if self.n_insert(node) == 1 && self.insert_at_only_place(node, sm) == PropagResult::Failure
        {
            return PropagResult::Failure;
        }
        PropagResult::Changed
    }

    fn insert_at_only_place(&mut self, node: u32, sm: &mut S) -> PropagResult {
        let mut v = std::mem::take(&mut self.values);
        v.resize(self.n, 0);
        let k = self.fill_insert(node, &mut v);
        debug_assert_eq!(k, 1, "insertion counter out of sync");
        let p = v[0];
        self.values = v;
        if k == 0 {
            return PropagResult::Failure;
        }
        self.insert(p, node, sm)
    }

    /// True if the members `prev` and `succ` follow each other (possibly
    /// with members between them).
    fn are_following(&self, prev: u32, succ: u32) -> bool {
        if prev == self.end || succ == self.start {
            return false;
        }
        let mut cur = self.member_after(prev);
        while cur != succ {
            if cur == self.start {
                return false;
            }
            cur = self.member_after(cur);
        }
        true
    }

    /// Insert `node` right after the member `prev`. Two members already in
    /// order: `NoChange`; two members out of order (MaxiCP: illegal
    /// argument) or an impossible insertion: `Failure`.
    pub fn insert(&mut self, prev: u32, node: u32, sm: &mut S) -> PropagResult {
        if !self.has_insert(prev, node) {
            if self.is_member(prev) && self.is_member(node) && self.are_following(prev, node) {
                return PropagResult::NoChange;
            }
            return PropagResult::Failure;
        }
        let after = self.member_after(prev);
        self.n_member.set(self.n_member.get() + 1, sm);
        self.succ[prev as usize].set(node as usize, sm);
        self.succ[node as usize].set(after as usize, sm);
        self.pred[node as usize].set(prev as usize, sm);
        self.pred[after as usize].set(node as usize, sm);
        self.remove_edge(prev, after, sm);
        // A member: never inserted by `require`.
        if self.require(node, sm) == PropagResult::Failure {
            return PropagResult::Failure;
        }
        self.insertable.remove(node, sm);
        let mut v = std::mem::take(&mut self.values);
        v.clear();
        v.extend_from_slice(self.node_pred[node as usize].as_slice());
        for &p in &v {
            if self.is_member(p) {
                if p != prev {
                    self.remove_edge(p, node, sm);
                    let next = self.member_after(p);
                    self.remove_edge(node, next, sm);
                }
            } else if self.has_insert(prev, p) {
                let c = &mut self.n_insert[p as usize];
                c.set(c.get() + 1, sm);
            } else {
                // `p` cannot go between prev and after: not next to node.
                self.remove_edge(p, node, sm);
                self.remove_edge(node, p, sm);
            }
        }
        self.values = v;
        self.n_insert[node as usize].set(0, sm);
        self.changes += 1;
        PropagResult::Changed
    }

    /// Forbid `node` from being inserted anywhere between the members
    /// `prev` and `succ` (in order). Excludes it when no insertion point is
    /// left (`Failure` if it is required); inserts it when it is required
    /// and one is left. A member between them: `Failure`. `prev` or `succ`
    /// not member: ignored (`NoChange`; MaxiCP: illegal argument).
    pub fn not_between(&mut self, prev: u32, node: u32, succ: u32, sm: &mut S) -> PropagResult {
        if !self.is_member(prev) || !self.is_member(succ) {
            debug_assert!(
                false,
                "not_between({prev}, {node}, {succ}): endpoints must be members"
            );
            return PropagResult::NoChange;
        }
        if prev == node || node == succ || prev == succ || self.domain.is_excluded(node) {
            return PropagResult::NoChange;
        }
        if prev == self.end || succ == self.start {
            return PropagResult::NoChange;
        }
        let after = self.member_after(prev);
        let following = if after == succ {
            true
        } else {
            let mut cur = after;
            let mut found = cur == node;
            let mut following = false;
            while !following && cur != self.start {
                cur = self.member_after(cur);
                following = cur == succ;
                found = found || cur == node;
            }
            if following && found {
                return PropagResult::Failure;
            }
            following
        };
        if !following {
            return PropagResult::NoChange;
        }
        let mut n_insert = self.n_insert[node as usize].get();
        let mut changed = false;
        let mut p = prev;
        while p != succ {
            if self.has_insert(p, node) {
                self.remove_edge(p, node, sm);
                let q = self.member_after(p);
                self.remove_edge(node, q, sm);
                p = q;
                n_insert -= 1;
                changed = true;
                self.changes += 1;
                if n_insert == 0 && self.exclude(node, sm) == PropagResult::Failure {
                    return PropagResult::Failure;
                }
            } else {
                p = self.member_after(p);
            }
        }
        if !changed {
            return PropagResult::NoChange;
        }
        self.n_insert[node as usize].set(n_insert, sm);
        if n_insert == 1
            && self.domain.is_included(node)
            && self.insert_at_only_place(node, sm) == PropagResult::Failure
        {
            return PropagResult::Failure;
        }
        PropagResult::Changed
    }
}

/// Copy `src` into the front of `dest`; returns its length.
#[inline]
fn copy(src: &[u32], dest: &mut [u32]) -> usize {
    dest[..src.len()].copy_from_slice(src);
    src.len()
}

/// Write the elements of `src` satisfying `keep` into `dest`.
#[inline]
fn filter(
    src: impl Iterator<Item = u32>,
    dest: &mut [u32],
    mut keep: impl FnMut(u32) -> bool,
) -> usize {
    let mut k = 0;
    for i in src {
        if keep(i) {
            dest[k] = i;
            k += 1;
        }
    }
    k
}

impl<S: StateManager> StructVar<S> for SeqVar<S> {
    fn kind(&self) -> &'static str {
        "seqvar"
    }

    /// No possible node, and every required node is a member.
    fn is_fixed(&self) -> bool {
        self.domain.n_possible() == 0 && self.domain.n_included() == self.n_member.get()
    }

    fn changes(&self) -> u64 {
        self.changes
    }

    /// [`OP_INSERT`]: insert / `not_between(pred, node, member_after(pred))`;
    /// [`OP_REQUIRE`]: require / exclude.
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult {
        match op {
            OP_INSERT => {
                let Some((p, node)) = Self::split_insert_arg(arg) else {
                    return PropagResult::Failure;
                };
                if (p as usize) >= self.n || (node as usize) >= self.n {
                    return PropagResult::Failure;
                }
                if positive {
                    self.insert(p, node, sm)
                } else if self.is_member(p) {
                    let q = self.member_after(p);
                    self.not_between(p, node, q, sm)
                } else {
                    PropagResult::Failure
                }
            }
            OP_REQUIRE => match u32::try_from(arg) {
                Ok(node) if (node as usize) < self.n => {
                    if positive {
                        self.require(node, sm)
                    } else {
                        self.exclude(node, sm)
                    }
                }
                _ => PropagResult::Failure,
            },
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

impl<S: StateManager> std::fmt::Debug for SeqVar<S> {
    /// The members in order, joined by ` -> ` (MaxiCP `toString`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let m: Vec<String> = self.members_ordered().iter().map(u32::to_string).collect();
        write!(f, "{}", m.join(" -> "))
    }
}

/// Read access to a sequence variable: implemented by [`SeqVar`] and by
/// the reversed view [`Flip`], so that a filtering algorithm written once
/// against `SeqView` runs in both directions. Same meaning as the
/// [`SeqVar`] methods of the same names.
pub trait SeqView {
    fn n_node(&self) -> usize;
    fn start(&self) -> u32;
    fn end(&self) -> u32;
    fn member_after(&self, node: u32) -> u32;
    fn member_before(&self, node: u32) -> u32;
    fn is_node(&self, node: u32, status: SeqStatus) -> bool;
    fn n_node_with(&self, status: SeqStatus) -> usize;
    fn fill_node(&self, dest: &mut [u32], status: SeqStatus) -> usize;
    fn fill_pred(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize;
    fn fill_succ(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize;
    fn n_pred(&self, node: u32) -> usize;
    fn n_succ(&self, node: u32) -> usize;
    fn fill_insert(&self, node: u32, dest: &mut [u32]) -> usize;
    fn n_insert(&self, node: u32) -> usize;
    fn has_edge(&self, from: u32, to: u32) -> bool;
    fn has_insert(&self, prev: u32, node: u32) -> bool;

    /// The members in sequence order (allocates).
    fn members_ordered(&self) -> Vec<u32> {
        let mut v = vec![0; self.n_node()];
        let k = self.fill_node(&mut v, SeqStatus::MemberOrdered);
        v.truncate(k);
        v
    }
}

/// Write access to a sequence variable (see [`SeqView`]).
pub trait SeqViewMut<S: StateManager>: SeqView {
    fn exclude(&mut self, node: u32, sm: &mut S) -> PropagResult;
    fn require(&mut self, node: u32, sm: &mut S) -> PropagResult;
    fn insert(&mut self, prev: u32, node: u32, sm: &mut S) -> PropagResult;
    fn not_between(&mut self, prev: u32, node: u32, succ: u32, sm: &mut S) -> PropagResult;
}

macro_rules! delegate_view {
    ($t:ty, $($g:tt)*) => {
        impl<$($g)*> SeqView for $t {
            fn n_node(&self) -> usize { (**self).n_node() }
            fn start(&self) -> u32 { (**self).start() }
            fn end(&self) -> u32 { (**self).end() }
            fn member_after(&self, node: u32) -> u32 { (**self).member_after(node) }
            fn member_before(&self, node: u32) -> u32 { (**self).member_before(node) }
            fn is_node(&self, node: u32, status: SeqStatus) -> bool { (**self).is_node(node, status) }
            fn n_node_with(&self, status: SeqStatus) -> usize { (**self).n_node_with(status) }
            fn fill_node(&self, dest: &mut [u32], status: SeqStatus) -> usize {
                (**self).fill_node(dest, status)
            }
            fn fill_pred(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
                (**self).fill_pred(node, dest, status)
            }
            fn fill_succ(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
                (**self).fill_succ(node, dest, status)
            }
            fn n_pred(&self, node: u32) -> usize { (**self).n_pred(node) }
            fn n_succ(&self, node: u32) -> usize { (**self).n_succ(node) }
            fn fill_insert(&self, node: u32, dest: &mut [u32]) -> usize {
                (**self).fill_insert(node, dest)
            }
            fn n_insert(&self, node: u32) -> usize { (**self).n_insert(node) }
            fn has_edge(&self, from: u32, to: u32) -> bool { (**self).has_edge(from, to) }
            fn has_insert(&self, prev: u32, node: u32) -> bool { (**self).has_insert(prev, node) }
        }
    };
}

delegate_view!(&T, T: SeqView + ?Sized);
delegate_view!(&mut T, T: SeqView + ?Sized);

impl<S: StateManager, T: SeqViewMut<S> + ?Sized> SeqViewMut<S> for &mut T {
    fn exclude(&mut self, node: u32, sm: &mut S) -> PropagResult {
        (**self).exclude(node, sm)
    }
    fn require(&mut self, node: u32, sm: &mut S) -> PropagResult {
        (**self).require(node, sm)
    }
    fn insert(&mut self, prev: u32, node: u32, sm: &mut S) -> PropagResult {
        (**self).insert(prev, node, sm)
    }
    fn not_between(&mut self, prev: u32, node: u32, succ: u32, sm: &mut S) -> PropagResult {
        (**self).not_between(prev, node, succ, sm)
    }
}

impl<S: StateManager> SeqView for SeqVar<S> {
    fn n_node(&self) -> usize {
        SeqVar::n_node(self)
    }
    fn start(&self) -> u32 {
        SeqVar::start(self)
    }
    fn end(&self) -> u32 {
        SeqVar::end(self)
    }
    fn member_after(&self, node: u32) -> u32 {
        SeqVar::member_after(self, node)
    }
    fn member_before(&self, node: u32) -> u32 {
        SeqVar::member_before(self, node)
    }
    fn is_node(&self, node: u32, status: SeqStatus) -> bool {
        SeqVar::is_node(self, node, status)
    }
    fn n_node_with(&self, status: SeqStatus) -> usize {
        SeqVar::n_node_with(self, status)
    }
    fn fill_node(&self, dest: &mut [u32], status: SeqStatus) -> usize {
        SeqVar::fill_node(self, dest, status)
    }
    fn fill_pred(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        SeqVar::fill_pred(self, node, dest, status)
    }
    fn fill_succ(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        SeqVar::fill_succ(self, node, dest, status)
    }
    fn n_pred(&self, node: u32) -> usize {
        SeqVar::n_pred(self, node)
    }
    fn n_succ(&self, node: u32) -> usize {
        SeqVar::n_succ(self, node)
    }
    fn fill_insert(&self, node: u32, dest: &mut [u32]) -> usize {
        SeqVar::fill_insert(self, node, dest)
    }
    fn n_insert(&self, node: u32) -> usize {
        SeqVar::n_insert(self, node)
    }
    fn has_edge(&self, from: u32, to: u32) -> bool {
        SeqVar::has_edge(self, from, to)
    }
    fn has_insert(&self, prev: u32, node: u32) -> bool {
        SeqVar::has_insert(self, prev, node)
    }
}

impl<S: StateManager> SeqViewMut<S> for SeqVar<S> {
    fn exclude(&mut self, node: u32, sm: &mut S) -> PropagResult {
        SeqVar::exclude(self, node, sm)
    }
    fn require(&mut self, node: u32, sm: &mut S) -> PropagResult {
        SeqVar::require(self, node, sm)
    }
    fn insert(&mut self, prev: u32, node: u32, sm: &mut S) -> PropagResult {
        SeqVar::insert(self, prev, node, sm)
    }
    fn not_between(&mut self, prev: u32, node: u32, succ: u32, sm: &mut S) -> PropagResult {
        SeqVar::not_between(self, prev, node, succ, sm)
    }
}

/// The reversed view of a sequence variable (MaxiCP `CPSeqVarViewFlip`):
/// start and end swap, `member_after` is the original `member_before`,
/// predecessors are the original successors, and inserting `node` after
/// `prev` is inserting it before `prev` in the original. Wrap a `&SeqVar`
/// for reading, a `&mut SeqVar` for writing; `Flip(Flip(v))` is `v`.
#[derive(Clone, Copy, Debug)]
pub struct Flip<T>(pub T);

impl<T: SeqView> Flip<T> {
    /// Members in flipped order that satisfy `keep`.
    fn fill_ordered(&self, dest: &mut [u32], mut keep: impl FnMut(u32) -> bool) -> usize {
        let (mut k, mut cur, end) = (0, self.start(), self.end());
        loop {
            if keep(cur) {
                dest[k] = cur;
                k += 1;
            }
            if cur == end {
                return k;
            }
            cur = self.member_after(cur);
        }
    }
}

impl<T: SeqView> SeqView for Flip<T> {
    fn n_node(&self) -> usize {
        self.0.n_node()
    }
    fn start(&self) -> u32 {
        self.0.end()
    }
    fn end(&self) -> u32 {
        self.0.start()
    }
    fn member_after(&self, node: u32) -> u32 {
        self.0.member_before(node)
    }
    fn member_before(&self, node: u32) -> u32 {
        self.0.member_after(node)
    }
    fn is_node(&self, node: u32, status: SeqStatus) -> bool {
        self.0.is_node(node, status)
    }
    fn n_node_with(&self, status: SeqStatus) -> usize {
        self.0.n_node_with(status)
    }
    fn fill_node(&self, dest: &mut [u32], status: SeqStatus) -> usize {
        match status {
            SeqStatus::MemberOrdered => self.fill_ordered(dest, |_| true),
            _ => self.0.fill_node(dest, status),
        }
    }
    fn fill_pred(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        match status {
            SeqStatus::MemberOrdered => self.fill_ordered(dest, |i| self.has_edge(i, node)),
            _ => self.0.fill_succ(node, dest, status),
        }
    }
    fn fill_succ(&self, node: u32, dest: &mut [u32], status: SeqStatus) -> usize {
        match status {
            SeqStatus::MemberOrdered => self.fill_ordered(dest, |i| self.has_edge(node, i)),
            _ => self.0.fill_pred(node, dest, status),
        }
    }
    fn n_pred(&self, node: u32) -> usize {
        self.0.n_succ(node)
    }
    fn n_succ(&self, node: u32) -> usize {
        self.0.n_pred(node)
    }
    fn fill_insert(&self, node: u32, dest: &mut [u32]) -> usize {
        let k = self.0.fill_insert(node, dest);
        for p in &mut dest[..k] {
            *p = self.0.member_after(*p);
        }
        k
    }
    fn n_insert(&self, node: u32) -> usize {
        self.0.n_insert(node)
    }
    fn has_edge(&self, from: u32, to: u32) -> bool {
        self.0.has_edge(to, from)
    }
    fn has_insert(&self, prev: u32, node: u32) -> bool {
        self.0.is_node(prev, SeqStatus::Member)
            && self.0.has_insert(self.0.member_before(prev), node)
    }
}

impl<S: StateManager, T: SeqViewMut<S>> SeqViewMut<S> for Flip<T> {
    fn exclude(&mut self, node: u32, sm: &mut S) -> PropagResult {
        self.0.exclude(node, sm)
    }
    fn require(&mut self, node: u32, sm: &mut S) -> PropagResult {
        self.0.require(node, sm)
    }
    /// Insert `node` before `prev` in the original; `Failure` if `prev` is
    /// not a member or is the original start (the flipped end).
    fn insert(&mut self, prev: u32, node: u32, sm: &mut S) -> PropagResult {
        if !self.0.is_node(prev, SeqStatus::Member) || prev == self.0.start() {
            return PropagResult::Failure;
        }
        let p = self.0.member_before(prev);
        self.0.insert(p, node, sm)
    }
    fn not_between(&mut self, prev: u32, node: u32, succ: u32, sm: &mut S) -> PropagResult {
        self.0.not_between(succ, node, prev, sm)
    }
}

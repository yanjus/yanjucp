// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ItemsetPatternVar`: an itemset as one structured variable (report §6.1;
//! the Java prototype's `CPItemsetVarImpl`).

use super::ablation::{ablation, SupportCache};
use super::{PatternVar, OP_COMMIT, OP_TERMINATE};
use crate::data::TransactionDb;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use yanju_core::counters::{bump, Counter};
use yanju_core::state::{RevTriPartition, RevWords, ReversiblePrimitive};
use yanju_core::{PropagResult, StateManager, StructVar};
use yanju_propagators::bitset::{BitSet, ReversibleSparseBitSet};

/// Bits of a cached support value ([`SupportCache::Cached`]).
const VALUE_BITS: u32 = 23;
const VALUE_MASK: u64 = (1 << VALUE_BITS) - 1;
const EXACT_BIT: u64 = 1 << VALUE_BITS;

/// State of the extension-support strategy (see [`SupportCache`]).
enum Supports<S: StateManager> {
    OnDemand,
    /// `memo[i]` = `epoch << 24 | exact << 23 | value`; an entry is valid
    /// when its epoch is the current one. Non-exact entries store `cap - 1`
    /// for the cap they were computed with (the support is below `cap`).
    Cached {
        epoch: S::ReversibleUsize,
        next_epoch: usize,
        memo: Box<[AtomicU64]>,
    },
    /// `counts[i] = |C_M ∩ T_i|`, trailed; `rows[t]` = items of transaction t.
    Incremental {
        counts: RevWords,
        rows: Arc<[Box<[u32]>]>,
    },
}

/// An itemset variable over the items of a [`TransactionDb`].
///
/// Domain: the items `0..db.n_items()` are partitioned into required (`M`),
/// possible (`O`) and excluded (`X`) items; the domain is
/// `{p : M ⊆ p ⊆ M ∪ O}` and the variable is fixed when `O` is empty.
/// Item 0 (epsilon) starts excluded.
///
/// Occurrence kernel: the cover `C_M = ∩_{i∈M} T_i` of the required items
/// (a [`ReversibleSparseBitSet`] over the transactions) and the static
/// columns `T_i`. `require(i)` intersects the cover with `T_i`; `exclude`
/// leaves it alone. Every operation is allocation-free; `require` and the
/// support queries are O(live words of the cover). The reversible sparse
/// bitset cover is the data structure of the author's paper: P. Schaus,
/// J. O. R. Aoga, T. Guns, "CoverSize: a global constraint for
/// frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>.
///
/// Invariants (checked by the tests after every update and restore):
/// `M`, `O`, `X` partition the items; `cover == ∩_{i∈M} T_i`.
pub struct ItemsetPatternVar<S: StateManager> {
    part: RevTriPartition<S>,
    cover: ReversibleSparseBitSet<S>,
    /// `columns[i]` = transactions containing item `i`; shared by every
    /// variable built from the same columns ([`with_columns`](Self::with_columns)).
    columns: Arc<[BitSet]>,
    changes: u64,
    supports: Supports<S>,
    /// 1 when the itemset must strictly grow (termination at the
    /// current required items forbidden); reset by the next require.
    grow: S::ReversibleUsize,
    /// Events raised, per kind (monotone, never restored), for the
    /// event-driven fix-point.
    ev: yanju_core::events::EventCounts,
}

impl<S: StateManager> ItemsetPatternVar<S> {
    /// A variable over every item of `db` (item 0 excluded), with the full
    /// cover. Create it at depth 0.
    pub fn new(db: &TransactionDb, sm: &mut S) -> Self {
        Self::with_columns(Self::columns_of(db), db.n_trans(), sm)
    }

    /// The vertical representation of `db` (`T_i` per item id), to share
    /// between variables over the same database.
    pub fn columns_of(db: &TransactionDb) -> Arc<[BitSet]> {
        let n_trans = db.n_trans();
        db.vertical_bitsets()
            .into_iter()
            .map(|w| BitSet::from_words(n_trans, w))
            .collect()
    }

    /// A variable over items `0..columns.len()` and `n_trans` transactions.
    /// Panics if a column's universe is not `n_trans`.
    pub fn with_columns(columns: Arc<[BitSet]>, n_trans: usize, sm: &mut S) -> Self {
        assert!(
            columns.iter().all(|c| c.universe() == n_trans),
            "ItemsetPatternVar: every column must range over the {n_trans} transactions"
        );
        let mut part = RevTriPartition::new(columns.len(), sm);
        part.exclude(0, sm); // epsilon (no-op when there is no item at all)
        let supports = match ablation().support_cache {
            SupportCache::OnDemand => Supports::OnDemand,
            // Values must fit in the packed entries; otherwise on demand.
            SupportCache::Cached if (n_trans as u64) < VALUE_MASK => Supports::Cached {
                epoch: sm.make_reversible_usize(1),
                next_epoch: 2,
                memo: (0..columns.len()).map(|_| AtomicU64::new(0)).collect(),
            },
            SupportCache::Cached => Supports::OnDemand,
            SupportCache::Incremental => {
                let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n_trans];
                for (i, c) in columns.iter().enumerate() {
                    for t in c.iter() {
                        rows[t].push(i as u32);
                    }
                }
                Supports::Incremental {
                    counts: RevWords::from_words(
                        columns.iter().map(|c| c.count() as u64).collect(),
                    ),
                    rows: rows.into_iter().map(Vec::into_boxed_slice).collect(),
                }
            }
        };
        ItemsetPatternVar {
            part,
            cover: ReversibleSparseBitSet::full(n_trans, sm),
            columns,
            changes: 0,
            supports,
            grow: sm.make_reversible_usize(0),
            ev: Default::default(),
        }
    }

    /// Intersect the cover with `T_i`, keeping the support strategy's state
    /// up to date.
    fn intersect_cover(&mut self, i: u32, sm: &mut S) {
        let col = &self.columns[i as usize];
        match &mut self.supports {
            Supports::OnDemand => {}
            Supports::Cached {
                epoch, next_epoch, ..
            } => {
                epoch.set(*next_epoch, sm);
                *next_epoch += 1;
            }
            Supports::Incremental { counts, rows } => {
                for t in self.cover.iter() {
                    if !col.contains(t) {
                        for &j in rows[t].iter() {
                            let j = j as usize;
                            counts.set(j, counts.get(j) - 1, sm);
                        }
                    }
                }
            }
        }
        self.cover.intersect_with(col, sm);
    }

    /// Number of item ids (`db.n_items()`, epsilon included).
    #[inline]
    pub fn n_items(&self) -> usize {
        self.part.universe()
    }

    /// Number of transactions.
    #[inline]
    pub fn n_trans(&self) -> usize {
        self.cover.universe()
    }

    /// Required items `M`, in unspecified order.
    #[inline]
    pub fn required(&self) -> &[u32] {
        self.part.included()
    }

    /// Possible items `O`, in unspecified order.
    #[inline]
    pub fn possible(&self) -> &[u32] {
        self.part.possible()
    }

    /// Excluded items `X` (epsilon included), in unspecified order.
    #[inline]
    pub fn excluded(&self) -> &[u32] {
        self.part.excluded()
    }

    #[inline]
    pub fn is_required(&self, i: u32) -> bool {
        self.part.is_included(i)
    }

    #[inline]
    pub fn is_possible(&self, i: u32) -> bool {
        self.part.is_possible(i)
    }

    /// True for excluded items and for ids outside `0..n_items`.
    #[inline]
    pub fn is_excluded(&self, i: u32) -> bool {
        !self.part.is_included(i) && !self.part.is_possible(i)
    }

    /// The cover `C_M` of the required items.
    #[inline]
    pub fn cover(&self) -> &ReversibleSparseBitSet<S> {
        &self.cover
    }

    /// The column `T_i` of item `i`. Panics if `i >= n_items`.
    #[inline]
    pub fn column(&self, i: u32) -> &BitSet {
        &self.columns[i as usize]
    }

    /// The shared columns.
    pub fn columns(&self) -> &Arc<[BitSet]> {
        &self.columns
    }

    /// `|C_M|`: the support of the required items, an upper bound of the
    /// support of every itemset in the domain.
    #[inline]
    pub fn cover_size(&self) -> usize {
        self.cover.count()
    }

    /// `|C_M ∩ T_i|` with early stop at `cap` (exact when `>= cap`; a cap
    /// above the number of transactions, e.g. `usize::MAX`, counts exactly).
    #[inline]
    pub fn support_after(&self, i: u32, cap: usize) -> usize {
        match &self.supports {
            Supports::OnDemand => self.count_after(i, cap),
            Supports::Incremental { counts, .. } => {
                bump(Counter::CacheHits, 1);
                counts.get(i as usize) as usize
            }
            Supports::Cached { epoch, memo, .. } => {
                let ep = epoch.get() as u64;
                let slot = &memo[i as usize];
                let entry = slot.load(Ordering::Relaxed);
                if entry >> 24 == ep {
                    let v = (entry & VALUE_MASK) as usize;
                    // exact, or the support is <= v < cap
                    if entry & EXACT_BIT != 0 || v < cap {
                        bump(Counter::CacheHits, 1);
                        return v;
                    }
                }
                bump(Counter::CacheMisses, 1);
                let v = self.count_after(i, cap);
                let exact = cap > self.n_trans() || v >= cap;
                let stored = if exact {
                    v as u64 | EXACT_BIT
                } else {
                    cap as u64 - 1
                };
                slot.store(ep << 24 | stored, Ordering::Relaxed);
                v
            }
        }
    }

    /// [`support_after`](Self::support_after) by a bitset count.
    #[inline]
    fn count_after(&self, i: u32, cap: usize) -> usize {
        let col = &self.columns[i as usize];
        if cap > self.n_trans() {
            // The bounded count would give up at once: no count reaches cap.
            self.cover.intersect_count(col)
        } else {
            self.cover.intersect_count_bounded(col, cap)
        }
    }

    /// `C_M ⊆ T_i`: requiring `i` would not change the cover (closure test).
    #[inline]
    pub fn cover_subset_of(&self, i: u32) -> bool {
        self.cover.is_subset_of(&self.columns[i as usize])
    }

    /// `|∩_{i∈M∪O} T_i|`: the support of the largest itemset of the domain,
    /// a lower bound of every support in the domain. O(|O| · live words).
    pub fn support_lower_bound(&self) -> usize {
        self.cover
            .intersect_count_all(&self.columns, self.part.possible())
    }

    /// Require item `i`: `Failure` if it is excluded (or not an item),
    /// `NoChange` if it is already required.
    pub fn require(&mut self, i: u32, sm: &mut S) -> PropagResult {
        if self.part.is_included(i) {
            return PropagResult::NoChange;
        }
        if !self.part.include(i, sm) {
            return PropagResult::Failure;
        }
        self.intersect_cover(i, sm);
        if self.grow.get() != 0 {
            self.grow.set(0, sm);
        }
        self.changes += 1;
        self.ev.raise(
            yanju_core::events::KERNEL
                | yanju_core::events::COVER
                | yanju_core::events::SUPPORT
                | yanju_core::events::FRONTIER
                | self.fix_bit(),
        );
        bump(Counter::RefinementsCommitted, 1);
        PropagResult::Changed
    }

    /// Exclude item `i`: `Failure` if it is required, `NoChange` if it is
    /// already excluded or not an item.
    pub fn exclude(&mut self, i: u32, sm: &mut S) -> PropagResult {
        if self.part.is_included(i) {
            return PropagResult::Failure;
        }
        if !self.part.exclude(i, sm) {
            return PropagResult::NoChange;
        }
        self.changes += 1;
        self.ev.raise(
            yanju_core::events::REMOVAL
                | yanju_core::events::FRONTIER
                | yanju_core::events::SUPPORT
                | self.fix_bit(),
        );
        bump(Counter::RefinementsRemoved, 1);
        if self.grow.get() != 0 && self.part.n_possible() == 0 {
            return PropagResult::Failure; // had to grow, nothing left
        }
        PropagResult::Changed
    }

    /// Require every possible item (fixes the variable).
    pub fn require_all(&mut self, sm: &mut S) -> PropagResult {
        if self.part.n_possible() == 0 {
            return PropagResult::NoChange;
        }
        for k in 0..self.part.n_possible() {
            let i = self.part.possible()[k];
            self.intersect_cover(i, sm);
        }
        self.part.include_all_possible(sm);
        if self.grow.get() != 0 {
            self.grow.set(0, sm);
        }
        self.changes += 1;
        self.ev.raise(
            yanju_core::events::KERNEL
                | yanju_core::events::COVER
                | yanju_core::events::SUPPORT
                | yanju_core::events::FRONTIER
                | yanju_core::events::FIX,
        );
        PropagResult::Changed
    }

    /// Exclude every possible item (fixes the variable): `Failure` when
    /// termination is forbidden ([`forbid_terminate`](Self::forbid_terminate)).
    pub fn exclude_all(&mut self, sm: &mut S) -> PropagResult {
        if self.part.n_possible() == 0 {
            return PropagResult::NoChange;
        }
        if self.grow.get() != 0 {
            return PropagResult::Failure;
        }
        self.part.exclude_all_possible(sm);
        self.changes += 1;
        self.ev.raise(
            yanju_core::events::REMOVAL
                | yanju_core::events::FRONTIER
                | yanju_core::events::SUPPORT
                | yanju_core::events::FIX,
        );
        PropagResult::Changed
    }
}

impl<S: StateManager> ItemsetPatternVar<S> {
    /// The FIX event bit when the variable is fixed now.
    #[inline]
    fn fix_bit(&self) -> u32 {
        if self.part.n_possible() == 0 {
            yanju_core::events::FIX
        } else {
            0
        }
    }

    /// The itemset must strictly contain the required items: `Failure`
    /// if nothing is possible, `NoChange` if already forbidden.
    pub fn forbid_grow(&mut self, sm: &mut S) -> PropagResult {
        if self.grow.get() != 0 {
            return PropagResult::NoChange;
        }
        if self.part.n_possible() == 0 {
            return PropagResult::Failure;
        }
        self.grow.set(1, sm);
        self.changes += 1;
        self.ev.raise(yanju_core::events::FRONTIER);
        PropagResult::Changed
    }
}

impl<S: StateManager> StructVar<S> for ItemsetPatternVar<S> {
    fn kind(&self) -> &'static str {
        "itemset"
    }

    #[inline]
    fn is_fixed(&self) -> bool {
        self.part.n_possible() == 0
    }

    #[inline]
    fn changes(&self) -> u64 {
        self.changes
    }

    #[inline]
    fn event_count(&self, mask: u32) -> u64 {
        self.ev.sum(mask)
    }

    /// `OP_COMMIT`: require `arg` (refutation: exclude `arg`);
    /// `OP_TERMINATE`: the itemset is exactly the required items
    /// (exclude every possible item; refutation: it must strictly grow).
    /// Any other op, or an `arg` that is not a `u32`, fails.
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult {
        let Ok(i) = u32::try_from(arg) else {
            return PropagResult::Failure;
        };
        match (op, positive) {
            (OP_COMMIT, true) => self.require(i, sm),
            (OP_COMMIT, false) => self.exclude(i, sm),
            (OP_TERMINATE, true) => self.exclude_all(sm),
            (OP_TERMINATE, false) => self.forbid_grow(sm),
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

impl<S: StateManager> PatternVar<S> for ItemsetPatternVar<S> {
    #[inline]
    fn candidates(&self) -> &[u32] {
        self.possible()
    }

    #[inline]
    fn is_candidate(&self, e: u32) -> bool {
        self.is_possible(e)
    }

    fn support_lower_bound(&self) -> usize {
        ItemsetPatternVar::support_lower_bound(self)
    }

    #[inline]
    fn kernel_len(&self) -> usize {
        self.part.n_included()
    }

    #[inline]
    fn can_terminate(&self) -> bool {
        self.grow.get() == 0
    }

    #[inline]
    fn termination_open(&self) -> bool {
        self.grow.get() == 0 && self.part.n_possible() > 0
    }

    fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult {
        self.forbid_grow(sm)
    }

    #[inline]
    fn support(&self) -> usize {
        self.cover_size()
    }

    #[inline]
    fn support_after(&self, e: u32, cap: usize) -> usize {
        ItemsetPatternVar::support_after(self, e, cap)
    }

    #[inline]
    fn commit(&mut self, e: u32, sm: &mut S) -> PropagResult {
        self.require(e, sm)
    }

    #[inline]
    fn refute(&mut self, e: u32, sm: &mut S) -> PropagResult {
        self.exclude(e, sm)
    }
}

impl<S: StateManager> std::fmt::Debug for ItemsetPatternVar<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut m = self.required().to_vec();
        m.sort_unstable();
        f.debug_struct("ItemsetPatternVar")
            .field("required", &m)
            .field("n_possible", &self.part.n_possible())
            .field("cover_size", &self.cover_size())
            .finish()
    }
}

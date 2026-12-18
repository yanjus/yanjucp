// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible containers built on a [`StateManager`]: the word array
//! [`RevWords`], the sparse set [`RevSparseSet`] and the tri-partition
//! [`RevTriPartition`]. Re-exported from [`crate::state`] and the crate root.
//! Unit tests: #[cfg(test)] at bottom of this file.

use crate::state::{builtin, Builtin, ReversiblePrimitive, StateManager};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

// ---- Reversible word array ----------------------------------------------

/// A reversible, fixed-length array of `u64` words: the storage of a
/// reversible sparse bitset (OscaR's `ReversibleSparseBitSet2`, MaxiCP's
/// `StateSparseBitSet`), usable by any data structure that needs many
/// independently trailed words. Reversible sparse bitsets come from
/// J. Demeulenaere, R. Hartert, C. Lecoutre, G. Perez, L. Perron,
/// J.-C. Régin, P. Schaus, "Compact-Table: Efficiently filtering table
/// constraints with reversible sparse bit-sets", CP 2016,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>; OscaR:
/// <https://bitbucket.org/oscarlib/oscar>, MaxiCP:
/// <https://github.com/aia-uclouvain/maxicp>.
///
/// * [`get`](Self::get) is a single `Relaxed` load.
/// * [`set`](Self::set) writes one word. Under [`TrailingStateManager`](crate::state::TrailingStateManager) the
///   old word is trailed **at most once per word per search level** (per-word
///   level stamp, the MaxiCP/OscaR "magic number"), into flat buffers of the
///   manager (no heap allocation once they have grown). Under
///   [`CopyingStateManager`](crate::state::CopyingStateManager) the array is registered on its first write
///   above level 0 and snapshotted on every later `push()`, like domains.
/// * Writes at level 0 are permanent (nothing to restore to), consistent
///   with the reversible primitives.
///
/// Like variable domains, word arrays are only reversible under the two
/// built-in managers (closed-world contract of [`StateManager`]): with any
/// other manager `set` writes without saving and only a `debug_assert!`
/// reports it.
///
/// The words live in a shared `Arc` cell co-owned with the manager, so the
/// array may be dropped at any time (the manager keeps the cell alive until
/// the trail entries referring to it are unwound).
pub struct RevWords {
    pub(crate) words: Arc<[AtomicU64]>,
    /// Per-word token of the trailing level at which the word was last saved.
    pub(crate) stamps: Box<[u64]>,
    /// Trailing: token of the level at which `words` was given a slot in the
    /// manager's cell list (`slot`). Copying: the manager's identity token
    /// once registered.
    pub(crate) cell_stamp: u64,
    /// Index of `words` in `TrailingStateManager::trail_word_cells` for the
    /// level identified by `cell_stamp`.
    pub(crate) slot: u32,
}

impl RevWords {
    /// `len` words, all equal to `init`.
    pub fn new(len: usize, init: u64) -> Self {
        Self::from_words(vec![init; len])
    }

    /// An array holding exactly `words`.
    pub fn from_words(words: Vec<u64>) -> Self {
        let len = words.len();
        RevWords {
            words: words.into_iter().map(AtomicU64::new).collect(),
            stamps: vec![0; len].into_boxed_slice(),
            cell_stamp: 0,
            slot: 0,
        }
    }

    /// Number of words.
    #[inline]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// True if the array holds no word.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Word `i`. Panics if `i >= len()`.
    #[inline]
    pub fn get(&self, i: usize) -> u64 {
        self.words[i].load(Relaxed)
    }

    /// Iterator over the current words, in index order.
    pub fn words(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.words.iter().map(|w| w.load(Relaxed))
    }

    /// Set word `i` to `w`, saving the old word first so that the next
    /// `pop()` restores it (see the type docs). Writing the current value is
    /// a no-op. Panics if `i >= len()`.
    #[inline]
    pub fn set<S: StateManager>(&mut self, i: usize, w: u64, sm: &mut S) {
        let old = self.words[i].load(Relaxed);
        if old == w {
            return;
        }
        match builtin(sm) {
            Builtin::Trailing(t) => t.save_word_once(self, i, old),
            Builtin::Copying(c) => c.register_words(self),
            Builtin::Other => {
                debug_assert!(
                    false,
                    "unsupported StateManager: only TrailingStateManager and \
                     CopyingStateManager can restore RevWords"
                );
            }
        }
        self.words[i].store(w, Relaxed);
    }
}

impl std::fmt::Debug for RevWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.words()).finish()
    }
}

// ---- Reversible sparse set ---------------------------------------------

/// A reversible subset of `0..n` (OscaR's `ReversibleSparseSet` idiom).
///
/// Sparse-set representation of P. Briggs, L. Torczon, "An efficient
/// representation for sparse sets", ACM LOPLAS 2(1–4), 1993,
/// <https://doi.org/10.1145/176454.176484>, made reversible by trailing only
/// the size as in V. le Clément de Saint-Marcq, P. Schaus, C. Solnon,
/// C. Lecoutre, "Sparse-sets for domain implementation", TRICS 2013,
/// <https://hal.science/hal-01339250>.
///
/// `values` is a permutation of `0..n` whose prefix `values[..size]` holds
/// the live elements; `index` is its inverse. Removing an element swaps it
/// just past the live prefix and decrements the reversible `size`
/// ([`StateManager::ReversibleUsize`]). The permutation itself is **never
/// trailed**: after a `pop()` only `size` is restored, and the restored
/// prefix holds exactly the elements that were live at the matching
/// `push()` (removals since then only swapped elements inside that prefix),
/// just possibly in another order. Every operation is O(1) except
/// [`clear`](Self::clear) (O(1)) and [`retain`](Self::retain) (O(size));
/// none allocates.
///
/// Iteration order is unspecified (it changes with removals).
pub struct RevSparseSet<S: StateManager> {
    values: Box<[u32]>,
    index: Box<[u32]>,
    size: S::ReversibleUsize,
}

impl<S: StateManager> RevSparseSet<S> {
    /// The full set `{0, .., n-1}`. Panics if `n > u32::MAX as usize + 1`
    /// (values are `u32`).
    pub fn new(n: usize, sm: &mut S) -> Self {
        assert!(
            n <= u32::MAX as usize + 1,
            "RevSparseSet::new: n = {n} exceeds the u32 value range"
        );
        // `n <= u32::MAX + 1`, so every value `0..n` fits in a `u32`.
        let values: Box<[u32]> = (0..n).map(|v| v as u32).collect();
        RevSparseSet {
            index: values.clone(),
            values,
            size: sm.make_reversible_usize(n),
        }
    }

    /// Size `n` of the universe `0..n`.
    #[inline]
    pub fn universe(&self) -> usize {
        self.values.len()
    }

    /// Number of live elements.
    #[inline]
    pub fn size(&self) -> usize {
        self.size.get()
    }

    /// True if no element is live.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// True if `v` is live (`false` for values outside the universe).
    #[inline]
    pub fn contains(&self, v: u32) -> bool {
        self.index
            .get(v as usize)
            .is_some_and(|&i| (i as usize) < self.size())
    }

    /// The live elements, in unspecified order.
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.values[..self.size()]
    }

    /// The removed elements (`values[size..]`), in unspecified order.
    #[inline]
    pub fn removed(&self) -> &[u32] {
        &self.values[self.size()..]
    }

    /// Iterator over the live elements, in unspecified order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.as_slice().iter().copied()
    }

    /// Swap the elements at positions `i` and `j` of the permutation.
    #[inline]
    fn swap(&mut self, i: usize, j: usize) {
        let (vi, vj) = (self.values[i], self.values[j]);
        self.values[i] = vj;
        self.values[j] = vi;
        // Positions are `< n <= u32::MAX + 1`, so they fit in a `u32`.
        self.index[vj as usize] = i as u32;
        self.index[vi as usize] = j as u32;
    }

    /// Remove `v`; returns `true` if it was live.
    #[inline]
    pub fn remove(&mut self, v: u32, sm: &mut S) -> bool {
        if !self.contains(v) {
            return false;
        }
        self.remove_at(self.index[v as usize] as usize, sm);
        true
    }

    /// Remove the live element at position `i` of [`as_slice`](Self::as_slice)
    /// (it is swapped with the last live element). Meant for in-place
    /// filtering while iterating positions **backwards** (`for i in
    /// (0..set.size()).rev()`): the element moved into position `i` has
    /// already been visited. Panics if `i >= size()`.
    #[inline]
    pub fn remove_at(&mut self, i: usize, sm: &mut S) {
        let size = self.size();
        assert!(
            i < size,
            "RevSparseSet::remove_at: position {i} >= size {size}"
        );
        let last = size - 1;
        self.swap(i, last);
        self.size.set(last, sm);
    }

    /// Remove every element.
    #[inline]
    pub fn clear(&mut self, sm: &mut S) {
        self.size.set(0, sm);
    }

    /// Keep only the live elements for which `keep` returns `true`
    /// (each live element is visited once, in unspecified order). Returns
    /// the number of elements removed.
    pub fn retain(&mut self, mut keep: impl FnMut(u32) -> bool, sm: &mut S) -> usize {
        let before = self.size();
        let mut size = before;
        for i in (0..before).rev() {
            if !keep(self.values[i]) {
                size -= 1;
                self.swap(i, size);
            }
        }
        self.size.set(size, sm);
        before - size
    }
}

impl<S: StateManager> std::fmt::Debug for RevSparseSet<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

// ---- Reversible tri-partition -------------------------------------------

/// A reversible partition of `0..n` into *included*, *possible* and
/// *excluded* elements (MaxiCP's `StateTriPartition`,
/// <https://github.com/aia-uclouvain/maxicp>; the mandatory / optional /
/// excluded sets of a set or itemset variable). A sparse-set layout
/// (Briggs & Torczon 1993, see [`RevSparseSet`]) with two reversible
/// boundaries.
///
/// `values` is a permutation of `0..n` laid out as
/// `[included | possible | excluded]`; `index` is its inverse. Only the two
/// region sizes are reversible. [`include`](Self::include) swaps a possible
/// element to the first possible position and grows the included prefix;
/// [`exclude`](Self::exclude) swaps it to the last possible position and grows
/// the excluded suffix. Elements outside the possible region are never
/// moved, so after a `pop()` the restored boundaries delimit exactly the
/// sets of the matching `push()` (the permutation is not trailed, as in
/// [`RevSparseSet`]). Every operation is O(1) except the bulk ones
/// (O(#possible)); none allocates.
pub struct RevTriPartition<S: StateManager> {
    values: Box<[u32]>,
    index: Box<[u32]>,
    n_included: S::ReversibleUsize,
    n_excluded: S::ReversibleUsize,
}

impl<S: StateManager> RevTriPartition<S> {
    /// Every element of `0..n` possible. Panics if `n > u32::MAX as usize + 1`.
    pub fn new(n: usize, sm: &mut S) -> Self {
        assert!(
            n <= u32::MAX as usize + 1,
            "RevTriPartition::new: n = {n} exceeds the u32 value range"
        );
        // `n <= u32::MAX + 1`, so every value `0..n` fits in a `u32`.
        let values: Box<[u32]> = (0..n).map(|v| v as u32).collect();
        RevTriPartition {
            index: values.clone(),
            values,
            n_included: sm.make_reversible_usize(0),
            n_excluded: sm.make_reversible_usize(0),
        }
    }

    /// Size `n` of the universe `0..n`.
    #[inline]
    pub fn universe(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn n_included(&self) -> usize {
        self.n_included.get()
    }

    #[inline]
    pub fn n_excluded(&self) -> usize {
        self.n_excluded.get()
    }

    #[inline]
    pub fn n_possible(&self) -> usize {
        self.universe() - self.n_included() - self.n_excluded()
    }

    /// End of the possible region (start of the excluded one).
    #[inline]
    fn possible_end(&self) -> usize {
        self.universe() - self.n_excluded()
    }

    /// Position of `v` in the permutation (`None` outside the universe).
    #[inline]
    fn pos(&self, v: u32) -> Option<usize> {
        self.index.get(v as usize).map(|&i| i as usize)
    }

    #[inline]
    pub fn is_included(&self, v: u32) -> bool {
        self.pos(v).is_some_and(|p| p < self.n_included())
    }

    #[inline]
    pub fn is_possible(&self, v: u32) -> bool {
        self.pos(v)
            .is_some_and(|p| p >= self.n_included() && p < self.possible_end())
    }

    #[inline]
    pub fn is_excluded(&self, v: u32) -> bool {
        self.pos(v).is_some_and(|p| p >= self.possible_end())
    }

    /// The included elements, in unspecified order.
    #[inline]
    pub fn included(&self) -> &[u32] {
        &self.values[..self.n_included()]
    }

    /// The possible elements, in unspecified order.
    #[inline]
    pub fn possible(&self) -> &[u32] {
        &self.values[self.n_included()..self.possible_end()]
    }

    /// The excluded elements, in unspecified order.
    #[inline]
    pub fn excluded(&self) -> &[u32] {
        &self.values[self.possible_end()..]
    }

    #[inline]
    fn swap(&mut self, i: usize, j: usize) {
        let (vi, vj) = (self.values[i], self.values[j]);
        self.values[i] = vj;
        self.values[j] = vi;
        // Positions are `< n <= u32::MAX + 1`, so they fit in a `u32`.
        self.index[vj as usize] = i as u32;
        self.index[vi as usize] = j as u32;
    }

    /// Move the possible element `v` to the included set; returns `false`
    /// (and does nothing) if `v` is not possible.
    #[inline]
    pub fn include(&mut self, v: u32, sm: &mut S) -> bool {
        if !self.is_possible(v) {
            return false;
        }
        let ni = self.n_included();
        self.swap(self.index[v as usize] as usize, ni);
        self.n_included.set(ni + 1, sm);
        true
    }

    /// Move the possible element `v` to the excluded set; returns `false`
    /// (and does nothing) if `v` is not possible.
    #[inline]
    pub fn exclude(&mut self, v: u32, sm: &mut S) -> bool {
        if !self.is_possible(v) {
            return false;
        }
        let last = self.possible_end() - 1;
        self.swap(self.index[v as usize] as usize, last);
        self.n_excluded.set(self.n_excluded() + 1, sm);
        true
    }

    /// Include every possible element. O(1).
    #[inline]
    pub fn include_all_possible(&mut self, sm: &mut S) {
        let end = self.possible_end();
        self.n_included.set(end, sm);
    }

    /// Exclude every possible element. O(1).
    #[inline]
    pub fn exclude_all_possible(&mut self, sm: &mut S) {
        let ni = self.n_included();
        self.n_excluded.set(self.universe() - ni, sm);
    }
}

impl<S: StateManager> std::fmt::Debug for RevTriPartition<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RevTriPartition")
            .field("included", &self.included())
            .field("possible", &self.possible())
            .field("excluded", &self.excluded())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{CopyingStateManager, TrailingStateManager};

    fn words_of(w: &RevWords) -> Vec<u64> {
        w.words().collect()
    }

    fn rev_words_nested<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut w = RevWords::new(4, u64::MAX);
        assert_eq!(w.len(), 4);
        w.set(0, 7, &mut sm); // level 0: permanent
        sm.push();
        w.set(1, 1, &mut sm);
        w.set(1, 2, &mut sm);
        w.set(3, 0, &mut sm);
        sm.push();
        w.set(1, 3, &mut sm);
        w.set(2, 5, &mut sm);
        assert_eq!(words_of(&w), vec![7, 3, 5, 0]);
        sm.pop();
        assert_eq!(words_of(&w), vec![7, 2, u64::MAX, 0]);
        w.set(2, 9, &mut sm); // after a pop, the level is a new one
        sm.pop();
        assert_eq!(words_of(&w), vec![7, u64::MAX, u64::MAX, u64::MAX]);
        assert_eq!(sm.level(), 0);
    }

    #[test]
    fn test_rev_words_nested_push_pop_both_managers() {
        rev_words_nested::<TrailingStateManager>();
        rev_words_nested::<CopyingStateManager>();
    }

    #[test]
    fn test_rev_words_copying_late_registration_and_drop() {
        let mut sm = CopyingStateManager::new();
        let mut a = RevWords::new(2, 1);
        sm.push();
        sm.push();
        let mut late = RevWords::new(1, 5); // created above level 0
        a.set(0, 2, &mut sm);
        late.set(0, 6, &mut sm);
        sm.push();
        late.set(0, 7, &mut sm);
        sm.pop();
        assert_eq!(late.get(0), 6);
        drop(late);
        sm.pop();
        sm.pop();
        assert_eq!(words_of(&a), vec![1, 1]);
        sm.push();
        sm.pop();
    }

    #[test]
    fn test_rev_words_dropped_before_pop_is_safe_trailing() {
        let mut sm = TrailingStateManager::new();
        sm.push();
        let mut w = RevWords::new(8, 0);
        w.set(5, 1, &mut sm);
        drop(w);
        sm.pop();
        assert_eq!(sm.level(), 0);
    }

    fn sorted(mut v: Vec<u32>) -> Vec<u32> {
        v.sort_unstable();
        v
    }

    fn sparse_set_walk<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut set = RevSparseSet::new(6, &mut sm);
        assert_eq!((set.size(), set.universe()), (6, 6));
        assert!(set.remove(0, &mut sm)); // level 0: permanent
        sm.push();
        assert!(set.remove(3, &mut sm));
        assert!(!set.remove(3, &mut sm));
        assert!(!set.remove(17, &mut sm));
        assert!(!set.contains(3) && !set.contains(99) && set.contains(4));
        sm.push();
        assert_eq!(set.retain(|v| v % 2 == 0, &mut sm), 2); // drops 1, 5
        assert_eq!(sorted(set.iter().collect()), vec![2, 4]);
        assert_eq!(sorted(set.removed().to_vec()), vec![0, 1, 3, 5]);
        sm.push();
        set.clear(&mut sm);
        assert!(set.is_empty());
        sm.pop();
        assert_eq!(set.size(), 2);
        sm.pop();
        assert_eq!(sorted(set.as_slice().to_vec()), vec![1, 2, 4, 5]);
        // In-loop backwards removal.
        sm.push();
        for i in (0..set.size()).rev() {
            if set.as_slice()[i] > 2 {
                set.remove_at(i, &mut sm);
            }
        }
        assert_eq!(sorted(set.iter().collect()), vec![1, 2]);
        sm.pop();
        sm.pop();
        assert_eq!(sorted(set.iter().collect()), vec![1, 2, 3, 4, 5]);
        assert!(!set.contains(0));
        for v in 0..6u32 {
            assert_eq!(set.contains(v), set.as_slice().contains(&v));
        }
    }

    #[test]
    fn test_rev_sparse_set_both_managers() {
        sparse_set_walk::<TrailingStateManager>();
        sparse_set_walk::<CopyingStateManager>();
    }

    fn tri_partition_walk<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut p = RevTriPartition::new(6, &mut sm);
        assert_eq!((p.n_included(), p.n_possible(), p.n_excluded()), (0, 6, 0));
        assert!(p.exclude(0, &mut sm)); // level 0: permanent
        sm.push();
        assert!(p.include(3, &mut sm));
        assert!(!p.include(3, &mut sm) && !p.exclude(3, &mut sm));
        assert!(!p.include(0, &mut sm) && !p.include(17, &mut sm));
        assert!(p.exclude(5, &mut sm));
        assert!(p.include(1, &mut sm));
        assert_eq!(sorted(p.included().to_vec()), vec![1, 3]);
        assert_eq!(sorted(p.possible().to_vec()), vec![2, 4]);
        assert_eq!(sorted(p.excluded().to_vec()), vec![0, 5]);
        assert!(p.is_included(3) && p.is_possible(2) && p.is_excluded(5));
        assert!(!p.is_included(99) && !p.is_possible(99) && !p.is_excluded(99));
        sm.push();
        p.include_all_possible(&mut sm);
        assert_eq!((p.n_included(), p.n_possible()), (4, 0));
        sm.pop();
        sm.push();
        p.exclude_all_possible(&mut sm);
        assert_eq!((p.n_excluded(), p.n_possible()), (4, 0));
        sm.pop();
        assert_eq!(sorted(p.possible().to_vec()), vec![2, 4]);
        sm.pop();
        assert_eq!(sorted(p.possible().to_vec()), vec![1, 2, 3, 4, 5]);
        assert_eq!(p.excluded(), &[0]);
        assert_eq!(p.n_included(), 0);
    }

    #[test]
    fn test_rev_tri_partition_both_managers() {
        tri_partition_walk::<TrailingStateManager>();
        tri_partition_walk::<CopyingStateManager>();
    }

    #[test]
    fn test_rev_structures_are_send_sync() {
        fn check<T: Send + Sync + 'static>() {}
        check::<RevWords>();
        check::<RevSparseSet<TrailingStateManager>>();
        check::<RevSparseSet<CopyingStateManager>>();
        check::<RevTriPartition<TrailingStateManager>>();
        check::<RevTriPartition<CopyingStateManager>>();
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible sparse bitset — the core of Compact-Table style propagators
//! (Demeulenaere et al., CP 2016) and of coverage-based globals such as
//! CoverSize (Schaus, Aoga, Guns, CP 2017). Full references on
//! [`ReversibleSparseBitSet`].
//!
//! * [`BitSet`]: a static (non-reversible) set of positions over a universe
//!   `0..n`, used as a mask (a table row's supports, an item's cover, ...).
//! * [`ReversibleSparseBitSet`]: a reversible subset of `0..n` that only
//!   ever shrinks during search. Its words live in a yanju-core
//!   [`RevWords`] (each word trailed at most once per search level); a
//!   permutation of the word indices whose prefix lists the non-zero words
//!   (OscaR's `nonZeroIdx` / `nNonZero`) makes every operation cost
//!   `O(#non-zero words)` instead of `O(n / 64)`.
//!
//! Every operation is allocation-free after construction. All masks given to
//! a [`ReversibleSparseBitSet`] must be over the same universe size `n`
//! (checked by `debug_assert!`).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use yanju_core::counters::{bump, Counter};
use yanju_core::state::{RevWords, ReversiblePrimitive, StateManager};

/// Number of `u64` words needed for `n` bits.
#[inline]
fn word_count(n: usize) -> usize {
    n.div_ceil(64)
}

/// Mask of the valid bits of the last word of a universe of `n` bits
/// (all ones when `n` is a multiple of 64).
#[inline]
fn last_word_mask(n: usize) -> u64 {
    match n % 64 {
        0 => !0,
        r => (1u64 << r) - 1,
    }
}

// ---- Static bitset -------------------------------------------------------

/// A static set of positions over the universe `0..n`, stored as `u64`
/// words (bit `p % 64` of word `p / 64`). Bits at positions `>= n` are
/// always zero.
///
/// Used as the immutable operand of [`ReversibleSparseBitSet`] operations;
/// it also carries the *residual support* of
/// [`ReversibleSparseBitSet::intersects`] (the index of the word where the
/// last non-empty intersection was found), kept in a relaxed atomic so that
/// masks can be shared (`&BitSet`, `Arc<[BitSet]>`) between propagators.
pub struct BitSet {
    n: usize,
    words: Box<[u64]>,
    last_support: AtomicU32,
}

impl BitSet {
    /// The empty set over `0..n`.
    pub fn new(n: usize) -> Self {
        BitSet {
            n,
            words: vec![0; word_count(n)].into_boxed_slice(),
            last_support: AtomicU32::new(0),
        }
    }

    /// The full set `{0, .., n-1}`.
    pub fn full(n: usize) -> Self {
        let mut b = Self::new(n);
        b.words.iter_mut().for_each(|w| *w = !0);
        b.clear_padding();
        b
    }

    /// The set of the given positions over `0..n` (duplicates allowed).
    /// Panics if a position is `>= n`.
    pub fn from_positions<I>(n: usize, positions: I) -> Self
    where
        I: IntoIterator,
        I::Item: TryInto<usize>,
    {
        let mut b = Self::new(n);
        for p in positions {
            let p: usize = p
                .try_into()
                .ok()
                .filter(|&p| p < n)
                .unwrap_or_else(|| panic!("BitSet::from_positions: position out of 0..{n}"));
            b.insert(p);
        }
        b
    }

    /// The set whose words are `words` (`words.len()` must be `ceil(n / 64)`,
    /// panics otherwise). Bits beyond `n` are cleared.
    pub fn from_words(n: usize, words: Vec<u64>) -> Self {
        assert_eq!(
            words.len(),
            word_count(n),
            "BitSet::from_words: {} words for a universe of {n} bits",
            words.len()
        );
        let mut b = BitSet {
            n,
            words: words.into_boxed_slice(),
            last_support: AtomicU32::new(0),
        };
        b.clear_padding();
        b
    }

    fn clear_padding(&mut self) {
        if let Some(last) = self.words.last_mut() {
            *last &= last_word_mask(self.n);
        }
    }

    /// Size `n` of the universe `0..n`.
    #[inline]
    pub fn universe(&self) -> usize {
        self.n
    }

    /// The words of the set (`ceil(n / 64)` of them).
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// True if `p` is in the set (`false` for `p >= n`).
    #[inline]
    pub fn contains(&self, p: usize) -> bool {
        p < self.n && self.words[p / 64] & (1 << (p % 64)) != 0
    }

    /// Add `p`. Panics if `p >= n`.
    #[inline]
    pub fn insert(&mut self, p: usize) {
        assert!(p < self.n, "BitSet::insert: {p} out of 0..{}", self.n);
        self.words[p / 64] |= 1 << (p % 64);
    }

    /// Remove `p` (no-op for `p >= n`).
    #[inline]
    pub fn remove(&mut self, p: usize) {
        if p < self.n {
            self.words[p / 64] &= !(1 << (p % 64));
        }
    }

    /// Number of positions in the set.
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// True if the set is empty (OscaR `isZero`).
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Smallest position in the set, if any.
    pub fn first(&self) -> Option<usize> {
        self.words
            .iter()
            .position(|&w| w != 0)
            .map(|i| i * 64 + self.words[i].trailing_zeros() as usize)
    }

    /// Positions in the set, ascending.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(i, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(i * 64 + b)
            })
        })
    }

    #[inline]
    fn check_same_universe(&self, other: &BitSet) {
        debug_assert_eq!(self.n, other.n, "BitSet: operands over different universes");
    }

    /// `self &= other` (OscaR `&=`).
    pub fn and_assign(&mut self, other: &BitSet) {
        self.check_same_universe(other);
        self.words
            .iter_mut()
            .zip(other.words.iter())
            .for_each(|(a, b)| *a &= b);
    }

    /// `self &= !other`, i.e. set difference (OscaR `&~=`).
    pub fn and_not_assign(&mut self, other: &BitSet) {
        self.check_same_universe(other);
        self.words
            .iter_mut()
            .zip(other.words.iter())
            .for_each(|(a, b)| *a &= !b);
    }

    /// `self |= other` (OscaR `|=`).
    pub fn or_assign(&mut self, other: &BitSet) {
        self.check_same_universe(other);
        self.words
            .iter_mut()
            .zip(other.words.iter())
            .for_each(|(a, b)| *a |= b);
    }

    /// Complement within `0..n` (OscaR `unary_~`).
    pub fn complement(&mut self) {
        self.words.iter_mut().for_each(|w| *w = !*w);
        self.clear_padding();
    }

    /// Apply `f` to every word (OscaR `operation(fct)`); bits beyond `n`
    /// are cleared afterwards.
    pub fn map_words(&mut self, mut f: impl FnMut(u64) -> u64) {
        self.words.iter_mut().for_each(|w| *w = f(*w));
        self.clear_padding();
    }

    /// `self[i] = f(self[i], other[i])` for every word (OscaR
    /// `operation(fct, bs)`); bits beyond `n` are cleared afterwards.
    pub fn zip_words(&mut self, other: &BitSet, mut f: impl FnMut(u64, u64) -> u64) {
        self.check_same_universe(other);
        self.words
            .iter_mut()
            .zip(other.words.iter())
            .for_each(|(a, &b)| *a = f(*a, b));
        self.clear_padding();
    }
}

impl Clone for BitSet {
    fn clone(&self) -> Self {
        BitSet {
            n: self.n,
            words: self.words.clone(),
            last_support: AtomicU32::new(self.last_support.load(Relaxed)),
        }
    }
}

impl PartialEq for BitSet {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n && self.words == other.words
    }
}

impl Eq for BitSet {}

impl std::fmt::Debug for BitSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

// ---- Reversible sparse bitset ---------------------------------------------

/// Process-wide switch read when a [`ReversibleSparseBitSet`] is built:
/// with dense mode on, zero words stay in the live prefix, so every
/// operation scans all words (the "reversible bitset that does not check for
/// zero words" baseline of the CoverSize paper, experiment A1.1). Off by
/// default; meant for one-model-per-process experiment runners.
static DENSE_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn dense mode on or off for the bitsets built afterwards.
///
/// Process-wide (every solver and thread of the process): meant for
/// experiment binaries that build one configuration at a time, not for
/// libraries or concurrent solvers.
pub fn set_dense_mode(on: bool) {
    DENSE_MODE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// True if bitsets built now are dense ([`set_dense_mode`]).
pub fn dense_mode() -> bool {
    DENSE_MODE.load(std::sync::atomic::Ordering::Relaxed)
}

/// A reversible subset of `0..n` with a sparse index of its non-zero words
/// (OscaR's `ReversibleSparseBitSet2`, <https://bitbucket.org/oscarlib/oscar>;
/// MaxiCP's `StateSparseBitSet`, <https://github.com/aia-uclouvain/maxicp>).
///
/// The data structure is the reversible sparse bitset of J. Demeulenaere,
/// R. Hartert, C. Lecoutre, G. Perez, L. Perron, J.-C. Régin, P. Schaus,
/// "Compact-Table: Efficiently filtering table constraints with reversible
/// sparse bit-sets", CP 2016, LNCS 9892, pp. 207–223,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>. The coverage queries
/// (counts with early stop, sparse collect) serve CoverSize, from the
/// author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a global
/// constraint for frequency-based itemset mining", CP 2017, LNCS 10416,
/// pp. 529–546, <https://doi.org/10.1007/978-3-319-66158-2_34>.
///
/// The set only shrinks through its operations (intersections, removals);
/// every change is undone by the state manager's `pop()`. Words are stored
/// in a [`RevWords`]; the non-zero words are the prefix
/// `non_zero[..n_non_zero]` of a permutation of the word indices, with
/// `n_non_zero` a reversible counter. When a word becomes zero it is
/// swapped just past the prefix; the permutation itself is never trailed
/// (restoring the counter restores the prefix as a set, as in
/// `yanju_core::RevSparseSet`).
///
/// **Collected mask.** A scratch (non-reversible) mask supports the
/// Compact-Table "collect then intersect" idiom:
/// [`clear_collected`](Self::clear_collected), [`collect`](Self::collect),
/// [`collect_by_intersect`](Self::collect_by_intersect),
/// [`reverse_collected`](Self::reverse_collected), then
/// [`intersect_collected`](Self::intersect_collected) or
/// [`remove_collected`](Self::remove_collected). Only the words that are
/// currently non-zero in the set are meaningful in the collected mask.
/// The *sparse collect* variant ([`reset_sparse_collect`](Self::reset_sparse_collect),
/// [`sparse_intersect_collect`](Self::sparse_intersect_collect),
/// [`sparse_remove_collect`](Self::sparse_remove_collect),
/// [`count_collected`](Self::count_collected)) additionally tracks which
/// collected words are non-zero, so a chain of intersections can stop as
/// soon as the collected mask is empty (used by CoverSizeSR).
///
/// Every operation costs `O(#non-zero words)` (or less) and allocates
/// nothing.
pub struct ReversibleSparseBitSet<S: StateManager> {
    n: usize,
    words: RevWords,
    /// Permutation of `0..word_count`; `non_zero[..n_non_zero]` are the
    /// indices of the non-zero words.
    non_zero: Box<[u32]>,
    n_non_zero: S::ReversibleUsize,
    /// Scratch mask of the collect operations.
    temp: Box<[u64]>,
    /// Sparse collect: `non_zero[..n_collect]` are the live words whose
    /// collected word is non-zero (`n_collect <= n_non_zero`).
    n_collect: usize,
    /// Dense mode ([`set_dense_mode`]): zero words are never swapped out.
    dense: bool,
}

impl<S: StateManager> ReversibleSparseBitSet<S> {
    /// The subset of `0..n` holding `initial` (duplicates allowed).
    /// Panics if a value is `>= n`, or if `n / 64` exceeds `u32::MAX`.
    pub fn new<I>(n: usize, initial: I, sm: &mut S) -> Self
    where
        I: IntoIterator,
        I::Item: TryInto<usize>,
    {
        Self::from_bitset(&BitSet::from_positions(n, initial), sm)
    }

    /// The full set `{0, .., n-1}`.
    pub fn full(n: usize, sm: &mut S) -> Self {
        Self::from_bitset(&BitSet::full(n), sm)
    }

    /// The set holding the positions of `init`.
    pub fn from_bitset(init: &BitSet, sm: &mut S) -> Self {
        Self::from_bitset_with_mode(init, dense_mode(), sm)
    }

    /// As [`from_bitset`](Self::from_bitset) with an explicit mode
    /// (`dense`: see [`set_dense_mode`]).
    pub fn from_bitset_with_mode(init: &BitSet, dense: bool, sm: &mut S) -> Self {
        let nw = init.words.len();
        assert!(
            nw <= u32::MAX as usize,
            "ReversibleSparseBitSet: too many words ({nw})"
        );
        // `nw <= u32::MAX`, so every word index fits in a `u32`.
        let mut non_zero: Box<[u32]> = (0..nw).map(|i| i as u32).collect();
        // Move the zero words past the prefix (OscaR's constructor loop).
        let mut nnz = nw;
        let mut i = if dense { 0 } else { nw };
        while i > 0 {
            i -= 1;
            if init.words[non_zero[i] as usize] == 0 {
                nnz -= 1;
                non_zero.swap(i, nnz);
            }
        }
        ReversibleSparseBitSet {
            n: init.n,
            words: RevWords::from_words(init.words.to_vec()),
            non_zero,
            n_non_zero: sm.make_reversible_usize(nnz),
            temp: vec![0; nw].into_boxed_slice(),
            n_collect: 0,
            dense,
        }
    }

    /// Size `n` of the universe `0..n`.
    #[inline]
    pub fn universe(&self) -> usize {
        self.n
    }

    /// Number of words (`ceil(n / 64)`).
    #[inline]
    pub fn word_count(&self) -> usize {
        self.words.len()
    }

    /// Number of non-zero words.
    #[inline]
    pub fn non_zero_words(&self) -> usize {
        self.n_non_zero.get()
    }

    /// Word `i` of the current set (`0` for a zero word).
    #[inline]
    pub fn word(&self, i: usize) -> u64 {
        self.words.get(i)
    }

    /// True if the set is empty (`O(1)`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        if self.dense {
            return self.live().iter().all(|&o| self.words.get(o as usize) == 0);
        }
        self.n_non_zero.get() == 0
    }

    /// True if `p` is in the set (`false` for `p >= n`).
    #[inline]
    pub fn contains(&self, p: usize) -> bool {
        p < self.n && self.words.get(p / 64) & (1 << (p % 64)) != 0
    }

    /// Number of elements of the set.
    pub fn count(&self) -> usize {
        self.live()
            .iter()
            .map(|&o| self.words.get(o as usize).count_ones() as usize)
            .sum()
    }

    /// Elements of the set, in unspecified word order (ascending within a
    /// word).
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.live().iter().flat_map(move |&o| {
            let o = o as usize;
            let mut w = self.words.get(o);
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(o * 64 + b)
            })
        })
    }

    /// A static copy of the current set.
    pub fn to_bitset(&self) -> BitSet {
        BitSet::from_words(self.n, self.words.words().collect())
    }

    /// Overwrite `out` (same universe) with the current set, without
    /// allocating: zero words then the live words. O(words).
    pub fn copy_into(&self, out: &mut BitSet) {
        self.check_mask(out);
        out.words.iter_mut().for_each(|w| *w = 0);
        for &o in self.live() {
            let o = o as usize;
            out.words[o] = self.words.get(o);
        }
    }

    /// Indices of the non-zero words.
    #[inline]
    fn live(&self) -> &[u32] {
        &self.non_zero[..self.n_non_zero.get()]
    }

    #[inline]
    fn check_mask(&self, mask: &BitSet) {
        debug_assert_eq!(
            mask.n, self.n,
            "ReversibleSparseBitSet: mask over a different universe"
        );
    }

    /// Set the word at position `i` of the live prefix (index `offset`) to
    /// `new`; if it becomes zero, swap it out of the prefix of length
    /// `*nnz`. Returns `true` if the word changed.
    #[inline]
    fn write_word(
        &mut self,
        i: usize,
        offset: usize,
        new: u64,
        nnz: &mut usize,
        sm: &mut S,
    ) -> bool {
        let old = self.words.get(offset);
        if old == new {
            return false;
        }
        bump(Counter::BitsetWordsChanged, 1);
        self.words.set(offset, new, sm);
        if new == 0 && !self.dense {
            *nnz -= 1;
            self.non_zero.swap(i, *nnz);
        }
        true
    }

    /// Keep only the elements also in `mask` (OscaR `intersectWith`).
    /// Returns `true` if the set changed.
    pub fn intersect_with(&mut self, mask: &BitSet, sm: &mut S) -> bool {
        self.check_mask(mask);
        bump(Counter::BitsetOps, 1);
        let mut nnz = self.n_non_zero.get();
        let mut changed = false;
        let mut i = nnz;
        while i > 0 {
            i -= 1;
            let offset = self.non_zero[i] as usize;
            let new = self.words.get(offset) & mask.words[offset];
            changed |= self.write_word(i, offset, new, &mut nnz, sm);
        }
        self.n_non_zero.set(nnz, sm);
        self.n_collect = self.n_collect.min(nnz);
        changed
    }

    /// Remove the elements of `mask` from the set. Returns `true` if the set
    /// changed.
    pub fn remove_all(&mut self, mask: &BitSet, sm: &mut S) -> bool {
        self.check_mask(mask);
        bump(Counter::BitsetOps, 1);
        let mut nnz = self.n_non_zero.get();
        let mut changed = false;
        let mut i = nnz;
        while i > 0 {
            i -= 1;
            let offset = self.non_zero[i] as usize;
            let new = self.words.get(offset) & !mask.words[offset];
            changed |= self.write_word(i, offset, new, &mut nnz, sm);
        }
        self.n_non_zero.set(nnz, sm);
        self.n_collect = self.n_collect.min(nnz);
        changed
    }

    // ---- collected mask ----

    /// Empty the collected mask (OscaR `clearCollected`).
    pub fn clear_collected(&mut self) {
        let nnz = self.n_non_zero.get();
        for &o in &self.non_zero[..nnz] {
            self.temp[o as usize] = 0;
        }
        self.n_collect = nnz;
    }

    /// Add the elements of `mask` to the collected mask (OscaR `collect`).
    pub fn collect(&mut self, mask: &BitSet) {
        self.check_mask(mask);
        let nnz = self.n_non_zero.get();
        for &o in &self.non_zero[..nnz] {
            self.temp[o as usize] |= mask.words[o as usize];
        }
    }

    /// Intersect the collected mask with `mask` (OscaR `collectByIntersect`).
    pub fn collect_by_intersect(&mut self, mask: &BitSet) {
        self.check_mask(mask);
        let nnz = self.n_non_zero.get();
        for &o in &self.non_zero[..nnz] {
            self.temp[o as usize] &= mask.words[o as usize];
        }
    }

    /// Complement the collected mask (on the non-zero words of the set;
    /// OscaR `reverseCollected`).
    pub fn reverse_collected(&mut self) {
        let nnz = self.n_non_zero.get();
        let last = (self.n.max(1) - 1) / 64;
        let pad = if self.n % 64 == 0 {
            !0u64
        } else {
            (1u64 << (self.n % 64)) - 1
        };
        for &o in &self.non_zero[..nnz] {
            let o = o as usize;
            self.temp[o] = !self.temp[o];
            if o == last {
                // Bits past `n` stay clear.
                self.temp[o] &= pad;
            }
        }
    }

    /// Keep only the elements also in the collected mask (OscaR
    /// `intersectCollected`; ignore the result for
    /// `intersectCollectedWithoutFeedback`). Returns `true` if the set
    /// changed.
    pub fn intersect_collected(&mut self, sm: &mut S) -> bool {
        bump(Counter::BitsetOps, 1);
        let mut nnz = self.n_non_zero.get();
        let mut changed = false;
        let mut i = nnz;
        while i > 0 {
            i -= 1;
            let offset = self.non_zero[i] as usize;
            let new = self.words.get(offset) & self.temp[offset];
            changed |= self.write_word(i, offset, new, &mut nnz, sm);
        }
        self.n_non_zero.set(nnz, sm);
        self.n_collect = self.n_collect.min(nnz);
        changed
    }

    /// Remove the elements of the collected mask from the set (OscaR
    /// `removeCollected`). Returns `true` if the set changed.
    pub fn remove_collected(&mut self, sm: &mut S) -> bool {
        bump(Counter::BitsetOps, 1);
        let mut nnz = self.n_non_zero.get();
        let mut changed = false;
        let mut i = nnz;
        while i > 0 {
            i -= 1;
            let offset = self.non_zero[i] as usize;
            let new = self.words.get(offset) & !self.temp[offset];
            changed |= self.write_word(i, offset, new, &mut nnz, sm);
        }
        self.n_non_zero.set(nnz, sm);
        self.n_collect = self.n_collect.min(nnz);
        changed
    }

    /// Sparse collect: the collected mask becomes a copy of the set
    /// (OscaR `resetSparseCollect`).
    pub fn reset_sparse_collect(&mut self) {
        let nnz = self.n_non_zero.get();
        self.n_collect = nnz;
        for &o in &self.non_zero[..nnz] {
            self.temp[o as usize] = self.words.get(o as usize);
        }
    }

    /// Sparse collect: intersect the collected mask with `mask`, dropping
    /// the words that become zero from the collected index. Returns the
    /// number of non-zero collected words (`0`: the collected mask is
    /// empty). OscaR `sparseIntersectCollect`.
    pub fn sparse_intersect_collect(&mut self, mask: &BitSet) -> usize {
        self.check_mask(mask);
        self.sparse_collect_with(mask, false)
    }

    /// Sparse collect: remove the elements of `mask` from the collected
    /// mask; same contract as
    /// [`sparse_intersect_collect`](Self::sparse_intersect_collect). OscaR
    /// `sparseIntersectCollectBis`.
    pub fn sparse_remove_collect(&mut self, mask: &BitSet) -> usize {
        self.check_mask(mask);
        self.sparse_collect_with(mask, true)
    }

    fn sparse_collect_with(&mut self, mask: &BitSet, negate: bool) -> usize {
        // Swaps stay inside `non_zero[..n_collect]`, a subset of the live
        // prefix, so the live prefix is unchanged as a set. Clamp first: the
        // set may have shrunk since the last reset.
        self.n_collect = self.n_collect.min(self.n_non_zero.get());
        let mut i = self.n_collect;
        while i > 0 {
            i -= 1;
            let o = self.non_zero[i] as usize;
            let m = if negate {
                !mask.words[o]
            } else {
                mask.words[o]
            };
            self.temp[o] &= m;
            if self.temp[o] == 0 {
                self.n_collect -= 1;
                self.non_zero.swap(i, self.n_collect);
            }
        }
        self.n_collect
    }

    /// Number of elements of the collected mask, over the words tracked by
    /// the sparse collect index (after [`clear_collected`](Self::clear_collected)
    /// these are all the non-zero words of the set). OscaR `countCollected`.
    pub fn count_collected(&self) -> usize {
        let k = self.n_collect.min(self.n_non_zero.get());
        self.non_zero[..k]
            .iter()
            .map(|&o| self.temp[o as usize].count_ones() as usize)
            .sum()
    }

    // ---- queries ----

    /// True if the set and `mask` intersect (OscaR `intersect`). The word
    /// where the last non-empty intersection was found is kept in `mask`
    /// as a residual support and tried first.
    pub fn intersects(&self, mask: &BitSet) -> bool {
        self.check_mask(mask);
        let support = mask.last_support.load(Relaxed) as usize;
        if support < mask.words.len() && self.words.get(support) & mask.words[support] != 0 {
            return true;
        }
        for &o in self.live() {
            if self.words.get(o as usize) & mask.words[o as usize] != 0 {
                mask.last_support.store(o, Relaxed);
                return true;
            }
        }
        false
    }

    /// `|self ∩ mask|` (OscaR `intersectCount(set)`).
    pub fn intersect_count(&self, mask: &BitSet) -> usize {
        bump(Counter::SupportCounts, 1);
        self.check_mask(mask);
        self.live()
            .iter()
            .map(|&o| (self.words.get(o as usize) & mask.words[o as usize]).count_ones() as usize)
            .sum()
    }

    /// `|self ∩ mask|` with early stop (OscaR `intersectCount(set, minsup)`):
    /// the result is exact if it is `>= threshold`; otherwise it is some
    /// value `< threshold` (a lower bound of the exact count, which is then
    /// also `< threshold`). The scan stops as soon as the remaining words
    /// (64 bits each) cannot lift the count to `threshold`.
    pub fn intersect_count_bounded(&self, mask: &BitSet, threshold: usize) -> usize {
        bump(Counter::SupportCounts, 1);
        self.check_mask(mask);
        let live = self.live();
        let mut count = 0usize;
        let mut i = live.len();
        while i > 0 && i * 64 >= threshold.saturating_sub(count) {
            i -= 1;
            let o = live[i] as usize;
            let m = mask.words[o];
            if m != 0 {
                count += (self.words.get(o) & m).count_ones() as usize;
            }
        }
        count
    }

    /// Per class `k`: `out[k] = |self ∩ ⋂_{j ∈ selected} cols[j] ∩ classes[k]|`,
    /// in one scan of the set (with `selected` empty: `|self ∩ classes[k]|`).
    pub fn class_counts(
        &self,
        classes: &[BitSet],
        cols: &[BitSet],
        selected: &[u32],
        out: &mut [usize],
    ) {
        bump(Counter::SupportCounts, 1);
        debug_assert_eq!(classes.len(), out.len());
        out.fill(0);
        for &o in self.live() {
            let o = o as usize;
            let mut w = self.words.get(o);
            for &j in selected {
                if w == 0 {
                    break;
                }
                w &= cols[j as usize].words[o];
            }
            if w == 0 {
                continue;
            }
            for (c, m) in out.iter_mut().zip(classes) {
                self.check_mask(m);
                *c += (w & m.words[o]).count_ones() as usize;
            }
        }
    }

    /// True iff `|self ∩ col ∩ classes[k]| >= need[k]` for every class `k`,
    /// in one scan of the set with early stop: it stops as soon as every
    /// class reached its threshold, or one class cannot reach it in the
    /// remaining words (64 bits each), the bound of
    /// [`intersect_count_bounded`](Self::intersect_count_bounded). `need` is
    /// used as scratch (left with the counts still missing).
    pub fn reaches_class_counts(
        &self,
        col: &BitSet,
        classes: &[BitSet],
        need: &mut [usize],
    ) -> bool {
        bump(Counter::SupportCounts, 1);
        self.check_mask(col);
        debug_assert_eq!(classes.len(), need.len());
        let mut open = need.iter().filter(|&&x| x > 0).count();
        let live = self.live();
        let mut i = live.len();
        while open > 0 {
            let room = i * 64;
            if i == 0 || need.iter().any(|&x| x > room) {
                return false;
            }
            i -= 1;
            let o = live[i] as usize;
            let c = col.words[o];
            if c == 0 {
                continue;
            }
            let w = self.words.get(o) & c;
            if w == 0 {
                continue;
            }
            for (x, m) in need.iter_mut().zip(classes) {
                if *x > 0 {
                    let n = (w & m.words[o]).count_ones() as usize;
                    if n >= *x {
                        *x = 0;
                        open -= 1;
                    } else {
                        *x -= n;
                    }
                }
            }
        }
        true
    }

    /// [`reaches_class_counts`](Self::reaches_class_counts) for two classes
    /// `a`, `b` with thresholds `na`, `nb`: branch-free counting per word.
    pub fn reaches_two_class_counts(
        &self,
        col: &BitSet,
        a: &BitSet,
        b: &BitSet,
        mut na: usize,
        mut nb: usize,
    ) -> bool {
        bump(Counter::SupportCounts, 1);
        self.check_mask(col);
        let live = self.live();
        let mut i = live.len();
        while na > 0 || nb > 0 {
            if na.max(nb) > i * 64 {
                return false;
            }
            i -= 1;
            let o = live[i] as usize;
            let w = self.words.get(o) & col.words[o];
            na = na.saturating_sub((w & a.words[o]).count_ones() as usize);
            nb = nb.saturating_sub((w & b.words[o]).count_ones() as usize);
        }
        true
    }

    /// `|self ∩ a ∩ b|` with early stop: the count is exact when it is
    /// `>= threshold`, otherwise some value `< threshold` (as
    /// [`intersect_count_bounded`](Self::intersect_count_bounded)).
    pub fn intersect_count2_bounded(&self, a: &BitSet, b: &BitSet, threshold: usize) -> usize {
        bump(Counter::SupportCounts, 1);
        self.check_mask(a);
        self.check_mask(b);
        let live = self.live();
        let mut count = 0usize;
        for (k, &o) in live.iter().enumerate() {
            if count + (live.len() - k) * 64 < threshold {
                return count;
            }
            let o = o as usize;
            count += (self.words.get(o) & a.words[o] & b.words[o]).count_ones() as usize;
        }
        count
    }

    /// `|self ∩ a ∩ b|` (OscaR `intersectCount(set1, set2)`).
    pub fn intersect_count2(&self, a: &BitSet, b: &BitSet) -> usize {
        bump(Counter::SupportCounts, 1);
        self.check_mask(a);
        self.check_mask(b);
        self.live()
            .iter()
            .map(|&o| {
                let o = o as usize;
                (self.words.get(o) & a.words[o] & b.words[o]).count_ones() as usize
            })
            .sum()
    }

    /// `|self ∩ ⋂_{k ∈ selected} masks[k]|` (OscaR `intersectCountAll`);
    /// with `selected` empty this is [`count`](Self::count).
    pub fn intersect_count_all(&self, masks: &[BitSet], selected: &[u32]) -> usize {
        bump(Counter::SupportCounts, 1);
        let mut count = 0usize;
        for &o in self.live() {
            let o = o as usize;
            let mut w = self.words.get(o);
            for &k in selected {
                if w == 0 {
                    break;
                }
                let m = &masks[k as usize];
                self.check_mask(m);
                w &= m.words[o];
            }
            count += w.count_ones() as usize;
        }
        count
    }

    /// `|self ∩ ⋂_{k ∈ incl} masks[k] \ ⋃_{k ∈ excl} masks[k]|` (OscaR
    /// `intersectCountAll2`, used by CoverSizeSR with included / excluded
    /// feature columns).
    pub fn intersect_count_all_except(
        &self,
        masks: &[BitSet],
        incl: &[u32],
        excl: &[u32],
    ) -> usize {
        let mut count = 0usize;
        for &o in self.live() {
            let o = o as usize;
            let mut w = self.words.get(o);
            for &k in incl {
                if w == 0 {
                    break;
                }
                w &= masks[k as usize].words[o];
            }
            for &k in excl {
                if w == 0 {
                    break;
                }
                w &= !masks[k as usize].words[o];
            }
            count += w.count_ones() as usize;
        }
        count
    }

    /// True if the set is a subset of `mask` (OscaR `isSubSetOf`).
    pub fn is_subset_of(&self, mask: &BitSet) -> bool {
        self.check_mask(mask);
        self.live()
            .iter()
            .all(|&o| self.words.get(o as usize) & !mask.words[o as usize] == 0)
    }

    /// True if `self ∩ a ⊆ b` (equivalently `self ∩ a ⊆ self ∩ b`; OscaR
    /// `isCInIncludeInCOut` / `isCInIncludeInCOut2`).
    pub fn intersection_is_subset_of(&self, a: &BitSet, b: &BitSet) -> bool {
        self.check_mask(a);
        self.check_mask(b);
        self.live().iter().all(|&o| {
            let o = o as usize;
            self.words.get(o) & a.words[o] & !b.words[o] == 0
        })
    }
}

impl<S: StateManager> std::fmt::Debug for ReversibleSparseBitSet<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut v: Vec<usize> = self.iter().collect();
        v.sort_unstable();
        f.debug_set().entries(v).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::state::{CopyingStateManager, TrailingStateManager};

    fn sorted<S: StateManager>(s: &ReversibleSparseBitSet<S>) -> Vec<usize> {
        let mut v: Vec<usize> = s.iter().collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn bitset_basics() {
        let mut a = BitSet::from_positions(130, [0usize, 5, 64, 129, 5]);
        assert_eq!(a.count(), 4);
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 5, 64, 129]);
        assert!(a.contains(129) && !a.contains(130) && !a.contains(1));
        assert_eq!(a.first(), Some(0));
        let b = BitSet::from_positions(130, [5u32, 64, 100]);
        a.and_assign(&b);
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![5, 64]);
        a.or_assign(&b);
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![5, 64, 100]);
        a.and_not_assign(&BitSet::from_positions(130, [64usize]));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![5, 100]);
        a.complement();
        assert_eq!(a.count(), 128);
        assert!(!a.contains(5) && a.contains(129));
        assert_eq!(BitSet::full(64).count(), 64);
        assert_eq!(BitSet::full(65).count(), 65);
        assert!(BitSet::new(0).is_empty());
        assert_eq!(BitSet::from_words(3, vec![!0]).count(), 3);
        let mut c = BitSet::new(10);
        c.map_words(|w| !w);
        assert_eq!(c.count(), 10);
        c.zip_words(&BitSet::from_positions(10, [1usize]), |a, b| a ^ b);
        assert_eq!(c.count(), 9);
        assert_eq!(c.clone(), c);
    }

    /// A shrinking op between `reset_sparse_collect` and a sparse collect
    /// must not let a dead word back into the live index.
    #[test]
    fn sparse_collect_after_shrink_keeps_live_index() {
        let mut sm = TrailingStateManager::default();
        let mut s = ReversibleSparseBitSet::new(256, 0..256usize, &mut sm);
        s.reset_sparse_collect();
        // Kill words 0 and 2.
        let keep = BitSet::from_positions(256, (64..128usize).chain(192..256));
        s.intersect_with(&keep, &mut sm);
        assert_eq!(s.non_zero_words(), 2);
        let all = BitSet::full(256);
        assert_eq!(s.sparse_intersect_collect(&all), 2);
        assert_eq!(s.non_zero_words(), 2);
        assert_eq!(s.count(), 128);
        assert_eq!(sorted(&s), (64..128).chain(192..256).collect::<Vec<_>>());
    }

    /// `reverse_collected` leaves the bits past `n` clear.
    #[test]
    fn reverse_collected_keeps_padding_clear() {
        let mut sm = TrailingStateManager::default();
        let mut s = ReversibleSparseBitSet::new(70, 0..70usize, &mut sm);
        s.clear_collected();
        s.reverse_collected();
        assert_eq!(s.count_collected(), 70);
        assert!(s.remove_collected(&mut sm));
        assert_eq!(s.count(), 0);
    }

    #[test]
    #[should_panic]
    fn bitset_out_of_range_panics() {
        let _ = BitSet::from_positions(10, [10usize]);
    }

    fn reversible_ops<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut s = ReversibleSparseBitSet::new(200, 0..200usize, &mut sm);
        assert_eq!(s.count(), 200);
        assert_eq!(s.non_zero_words(), 4);
        let evens = BitSet::from_positions(200, (0..200usize).step_by(2));
        let low = BitSet::from_positions(200, 0..64usize);
        sm.push();
        assert!(s.intersect_with(&evens, &mut sm));
        assert!(!s.intersect_with(&evens, &mut sm));
        assert_eq!(s.count(), 100);
        assert!(s.is_subset_of(&evens));
        assert!(!s.is_subset_of(&low));
        assert_eq!(s.intersect_count(&low), 32);
        assert!(s.intersects(&low));
        sm.push();
        assert!(s.intersect_with(&low, &mut sm));
        assert_eq!(s.non_zero_words(), 1);
        assert_eq!(s.count(), 32);
        assert!(!s.intersects(&BitSet::from_positions(200, [1usize, 65, 199])));
        sm.push();
        assert!(s.remove_all(&low, &mut sm));
        assert!(s.is_empty());
        assert_eq!(s.count(), 0);
        sm.pop();
        assert_eq!(s.count(), 32);
        sm.pop();
        assert_eq!(s.count(), 100);
        assert_eq!(s.non_zero_words(), 4);
        sm.pop();
        assert_eq!(sorted(&s), (0..200).collect::<Vec<_>>());
    }

    #[test]
    fn reversible_ops_both_managers() {
        reversible_ops::<TrailingStateManager>();
        reversible_ops::<CopyingStateManager>();
    }

    fn collect_ops<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut s = ReversibleSparseBitSet::new(150, (0..150usize).filter(|p| p % 3 != 0), &mut sm);
        let a = BitSet::from_positions(150, (0..150usize).filter(|p| p % 2 == 0));
        let b = BitSet::from_positions(150, 100..150usize);
        sm.push();
        s.clear_collected();
        s.collect(&a);
        s.collect(&b);
        let expected: Vec<usize> = (0..150)
            .filter(|p| p % 3 != 0 && (p % 2 == 0 || *p >= 100))
            .collect();
        assert!(s.intersect_collected(&mut sm));
        assert_eq!(sorted(&s), expected);
        sm.pop();
        sm.push();
        s.clear_collected();
        s.collect(&a);
        assert!(s.remove_collected(&mut sm));
        assert_eq!(
            sorted(&s),
            (0..150)
                .filter(|p| p % 3 != 0 && p % 2 != 0)
                .collect::<Vec<_>>()
        );
        sm.pop();
        // reverse + intersect == remove
        sm.push();
        s.clear_collected();
        s.collect(&b);
        s.reverse_collected();
        s.intersect_collected(&mut sm);
        assert_eq!(
            sorted(&s),
            (0..100).filter(|p| p % 3 != 0).collect::<Vec<_>>()
        );
        sm.pop();
        // collect_by_intersect: the collected mask is (a ∩ b) on the live
        // words (count_collected counts the mask, not its intersection
        // with the set).
        s.clear_collected();
        s.collect(&a);
        s.collect_by_intersect(&b);
        assert_eq!(
            s.count_collected(),
            (100..150).filter(|p| p % 2 == 0).count()
        );
        // sparse collect chain
        s.reset_sparse_collect();
        assert_eq!(s.count_collected(), s.count());
        assert!(s.sparse_intersect_collect(&b) > 0);
        assert_eq!(
            s.count_collected(),
            (100..150).filter(|p| p % 3 != 0).count()
        );
        assert!(s.sparse_remove_collect(&b) == 0);
        assert_eq!(s.count_collected(), 0);
        // The set itself is untouched by collect operations.
        assert_eq!(s.count(), 100);
    }

    #[test]
    fn collect_ops_both_managers() {
        collect_ops::<TrailingStateManager>();
        collect_ops::<CopyingStateManager>();
    }

    #[test]
    fn counting_queries() {
        let mut sm = TrailingStateManager::new();
        let s = ReversibleSparseBitSet::new(300, (0..300usize).filter(|p| p % 5 != 0), &mut sm);
        let masks: Vec<BitSet> = (2..6usize)
            .map(|k| BitSet::from_positions(300, (0..300usize).filter(|p| p % k == 0)))
            .collect();
        let naive =
            |pred: &dyn Fn(usize) -> bool| (0..300).filter(|&p| p % 5 != 0 && pred(p)).count();
        assert_eq!(s.intersect_count(&masks[0]), naive(&|p| p % 2 == 0));
        assert_eq!(
            s.intersect_count2(&masks[0], &masks[1]),
            naive(&|p| p % 6 == 0)
        );
        assert_eq!(s.intersect_count_all(&masks, &[]), s.count());
        assert_eq!(
            s.intersect_count_all(&masks, &[0, 1]),
            naive(&|p| p % 6 == 0)
        );
        assert_eq!(
            s.intersect_count_all_except(&masks, &[0], &[1]),
            naive(&|p| p % 2 == 0 && p % 3 != 0)
        );
        let exact = s.intersect_count(&masks[0]);
        assert_eq!(s.intersect_count_bounded(&masks[0], exact), exact);
        assert_eq!(s.intersect_count_bounded(&masks[0], 0), exact);
        assert!(s.intersect_count_bounded(&masks[0], exact + 1) <= exact);
        assert!(s.intersect_count_bounded(&masks[0], 10_000) < 10_000);
        assert!(s.intersection_is_subset_of(&masks[2], &masks[0]));
        assert!(!s.intersection_is_subset_of(&masks[0], &masks[2]));
        assert!(s.intersects(&masks[1]));
        // The residual support is reused and still correct.
        assert!(s.intersects(&masks[1]));
        assert!(!s.intersects(&BitSet::from_positions(300, [0usize, 5, 295])));
        assert_eq!(s.to_bitset().count(), s.count());
        assert!(format!("{s:?}").starts_with("{1, 2, 3, 4, 6"));
    }

    #[test]
    fn empty_universe() {
        let mut sm = TrailingStateManager::new();
        let mut s = ReversibleSparseBitSet::new(0, std::iter::empty::<usize>(), &mut sm);
        let m = BitSet::new(0);
        assert!(s.is_empty());
        assert!(!s.intersect_with(&m, &mut sm));
        assert!(!s.intersects(&m));
        assert!(s.is_subset_of(&m));
        assert_eq!(s.count(), 0);
    }

    #[test]
    fn send_sync() {
        fn check<T: Send + Sync + 'static>() {}
        check::<BitSet>();
        check::<ReversibleSparseBitSet<TrailingStateManager>>();
        check::<ReversibleSparseBitSet<CopyingStateManager>>();
    }

    // ---- proptest: model = Vec<bool> stack under random push/pop ----

    use proptest::prelude::*;

    #[derive(Debug, Clone)]
    enum Op {
        Push,
        Pop,
        Intersect(usize),
        Remove(usize),
        CollectIntersect(usize, usize),
        RemoveCollected(usize),
        SparseChain(usize, usize),
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            2 => Just(Op::Push),
            2 => Just(Op::Pop),
            3 => (0..6usize).prop_map(Op::Intersect),
            2 => (0..6usize).prop_map(Op::Remove),
            2 => (0..6usize, 0..6usize).prop_map(|(a, b)| Op::CollectIntersect(a, b)),
            1 => (0..6usize).prop_map(Op::RemoveCollected),
            1 => (0..6usize, 0..6usize).prop_map(|(a, b)| Op::SparseChain(a, b)),
        ]
    }

    fn check_against_model<S: StateManager>(
        s: &ReversibleSparseBitSet<S>,
        model: &[bool],
        masks: &[BitSet],
        mask_models: &[Vec<bool>],
    ) -> Result<(), TestCaseError> {
        let n = model.len();
        let expected: Vec<usize> = (0..n).filter(|&p| model[p]).collect();
        prop_assert_eq!(sorted(s), expected.clone());
        prop_assert_eq!(s.count(), expected.len());
        prop_assert_eq!(s.is_empty(), expected.is_empty());
        let nz = (0..s.word_count()).filter(|&w| s.word(w) != 0).count();
        if s.dense {
            prop_assert_eq!(s.non_zero_words(), s.word_count());
        } else {
            prop_assert_eq!(s.non_zero_words(), nz);
        }
        for (p, &m) in model.iter().enumerate() {
            prop_assert_eq!(s.contains(p), m);
        }
        for (m, mm) in masks.iter().zip(mask_models) {
            let inter = (0..n).filter(|&p| model[p] && mm[p]).count();
            prop_assert_eq!(s.intersect_count(m), inter);
            prop_assert_eq!(s.intersects(m), inter > 0);
            prop_assert_eq!(s.is_subset_of(m), (0..n).all(|p| !model[p] || mm[p]));
            for t in [0, 1, inter, inter + 1, 70, n + 1] {
                let b = s.intersect_count_bounded(m, t);
                if inter >= t {
                    prop_assert_eq!(b, inter);
                } else {
                    prop_assert!(b < t && b <= inter);
                }
            }
        }
        let all = (0..n)
            .filter(|&p| model[p] && mask_models[0][p] && mask_models[1][p])
            .count();
        prop_assert_eq!(s.intersect_count_all(masks, &[0, 1]), all);
        let sub = (0..n).all(|p| !(model[p] && mask_models[2][p]) || mask_models[3][p]);
        prop_assert_eq!(s.intersection_is_subset_of(&masks[2], &masks[3]), sub);
        Ok(())
    }

    fn run_ops<S: StateManager + Default>(
        dense: bool,
        n: usize,
        init: Vec<bool>,
        mask_models: Vec<Vec<bool>>,
        ops: Vec<Op>,
    ) -> Result<(), TestCaseError> {
        let mut sm = S::default();
        let masks: Vec<BitSet> = mask_models
            .iter()
            .map(|m| BitSet::from_positions(n, (0..n).filter(|&p| m[p])))
            .collect();
        let init_bs = BitSet::from_positions(n, (0..n).filter(|&p| init[p]));
        let mut s = ReversibleSparseBitSet::from_bitset_with_mode(&init_bs, dense, &mut sm);
        let mut stack: Vec<Vec<bool>> = Vec::new();
        let mut model = init;
        check_against_model(&s, &model, &masks, &mask_models)?;
        for op in ops {
            match op {
                Op::Push => {
                    sm.push();
                    stack.push(model.clone());
                }
                Op::Pop => {
                    if let Some(m) = stack.pop() {
                        sm.pop();
                        model = m;
                    }
                }
                Op::Intersect(k) => {
                    let new: Vec<bool> = (0..n).map(|p| model[p] && mask_models[k][p]).collect();
                    prop_assert_eq!(s.intersect_with(&masks[k], &mut sm), new != model);
                    model = new;
                }
                Op::Remove(k) => {
                    let new: Vec<bool> = (0..n).map(|p| model[p] && !mask_models[k][p]).collect();
                    prop_assert_eq!(s.remove_all(&masks[k], &mut sm), new != model);
                    model = new;
                }
                Op::CollectIntersect(a, b) => {
                    s.clear_collected();
                    s.collect(&masks[a]);
                    s.collect(&masks[b]);
                    let new: Vec<bool> = (0..n)
                        .map(|p| model[p] && (mask_models[a][p] || mask_models[b][p]))
                        .collect();
                    prop_assert_eq!(s.intersect_collected(&mut sm), new != model);
                    model = new;
                }
                Op::RemoveCollected(k) => {
                    s.clear_collected();
                    s.collect(&masks[k]);
                    let new: Vec<bool> = (0..n).map(|p| model[p] && !mask_models[k][p]).collect();
                    prop_assert_eq!(s.remove_collected(&mut sm), new != model);
                    model = new;
                }
                Op::SparseChain(a, b) => {
                    s.reset_sparse_collect();
                    let r1 = s.sparse_intersect_collect(&masks[a]);
                    let r2 = s.sparse_remove_collect(&masks[b]);
                    let exp: Vec<bool> = (0..n)
                        .map(|p| model[p] && mask_models[a][p] && !mask_models[b][p])
                        .collect();
                    prop_assert!(r2 <= r1);
                    prop_assert_eq!(r2 == 0, !exp.contains(&true));
                    prop_assert_eq!(s.count_collected(), exp.iter().filter(|&&x| x).count());
                }
            }
            check_against_model(&s, &model, &masks, &mask_models)?;
        }
        Ok(())
    }

    fn case() -> impl Strategy<Value = (usize, Vec<bool>, Vec<Vec<bool>>, Vec<Op>)> {
        (0usize..260).prop_flat_map(|n| {
            (
                Just(n),
                proptest::collection::vec(prop::bool::weighted(0.8), n),
                proptest::collection::vec(
                    proptest::collection::vec(prop::bool::weighted(0.6), n),
                    6,
                ),
                proptest::collection::vec(op(), 0..40),
            )
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]
        #[test]
        fn prop_matches_naive_model_trailing((n, init, masks, ops) in case()) {
            run_ops::<TrailingStateManager>(false, n, init, masks, ops)?;
        }

        #[test]
        fn prop_dense_matches_naive_model((n, init, masks, ops) in case()) {
            run_ops::<TrailingStateManager>(true, n, init, masks, ops)?;
        }

        #[test]
        fn prop_matches_naive_model_copying((n, init, masks, ops) in case()) {
            run_ops::<CopyingStateManager>(false, n, init, masks, ops)?;
        }
    }
}

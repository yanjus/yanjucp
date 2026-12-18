// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain: activity bitset + interval cache for integer variable domains.
//! See specs.md § Feature 1 — Variable types / Domain representation.
//! Unit tests: #[cfg(test)] at bottom of this file.
//!
//! # Storage model
//!
//! A domain is an *activity bitmap* over an immutable *universe* plus a
//! `(min, max, size)` cache. Two universes exist ([`DomainStorage`]):
//!
//! * **Bitset** — the numeric span `[offset, offset + 64·words)`: bit `i` is
//!   value `offset + i` (holes included). O(1) membership; capped at
//!   [`MAX_DOMAIN_WIDTH`] values of span.
//! * **Discrete** — an explicit sorted `Arc<[i64]>` of distinct values: bit
//!   `i` is the `i`-th smallest value of the universe (its *rank*).
//!   O(log n) membership, but memory, iteration, bound updates and trail
//!   saves are proportional to the number of values, not the span, so a
//!   handful of values spread over the whole `i64` range is cheap. Capped at
//!   [`MAX_DISCRETE_CARDINALITY`] values. The universe is never mutated after
//!   construction and is shared (an `Arc` clone) by `Clone`, state-manager
//!   snapshots and `empty_like`; only the activity words are ever copied.
//!
//! **Lazy bounds.** Only the bits between the indices of the cached `min`
//! and `max` are meaningful (bit set iff the value is in the domain); bits
//! outside `[min, max]` are stale and never read. Bound updates, `assign`
//! and emptying therefore write no word: they move the cache, in O(1) for a
//! domain without holes, and the trail saves only `(min, max, size)` for
//! them (`RevDomain::save_bounds`), so a wide interval variable (an
//! objective, a sum) costs O(1) per bound change instead of O(words).
//! Original technique of J. O. R. Aoga (YAnJu); no published reference.
//!
//! Ranks never leak: iteration, bounds, `next_value`/`prev_value` and every
//! mutator speak real `i64` values, so propagators are storage-agnostic.
//!
//! The activity words and the `(min, max, size)` cache are stored in `Relaxed`
//! atomics. This makes `Domain` interior-mutable through `&Domain` for the
//! crate-private `*_shared` operations, which is what lets a state manager
//! and a variable share one `Arc<Domain>` **without any `unsafe`** (see
//! `state.rs`). The public API is a normal value type: mutators take
//! `&mut self`, and `Clone`/`PartialEq`/`Serialize` have value semantics. On
//! every tier-1 target a `Relaxed` load/store compiles to a plain `mov`, so
//! the hot path pays nothing for this.

use smallvec::SmallVec;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// Result of a domain filtering operation.
/// Used in the hot path — no heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropagResult {
    /// Domain changed but is non-empty: continue propagation.
    Changed,
    /// Domain unchanged.
    NoChange,
    /// Domain became empty: trigger backtrack.
    Failure,
}

impl PropagResult {
    /// Combine two results. Failure > Changed > NoChange.
    pub fn combine(self, other: PropagResult) -> PropagResult {
        match (self, other) {
            (PropagResult::Failure, _) | (_, PropagResult::Failure) => PropagResult::Failure,
            (PropagResult::Changed, _) | (_, PropagResult::Changed) => PropagResult::Changed,
            _ => PropagResult::NoChange,
        }
    }
}

/// Largest number of values (`hi - lo + 1`) a **Bitset** domain may span:
/// 2^24 = 16 777 216 values = 2 MiB of bitset. A range wider than this is
/// rejected (`from_range` gives an empty domain, `try_from_range` gives
/// `None`); a wider but sparse value set is stored as
/// [`DomainStorage::Discrete`] instead (see [`Domain::from_values`]).
pub const MAX_DOMAIN_WIDTH: u64 = 1 << 24;

/// Largest number of distinct values of a **Discrete** universe: 2^20.
///
/// Memory: the immutable universe costs at most 8 MiB (allocated once per
/// variable, shared by every clone and snapshot) and the mutable activity
/// words at most 2^14 words = 128 KiB, so what the trail / copying manager
/// saves per touched domain is 16× smaller than for the largest Bitset
/// (2 MiB). The universe of [`Domain::from_values`] is a sorted copy of the
/// caller's values (no amplification); only
/// [`Domain::try_from_intervals_with_storage`] can turn a few bytes of input
/// into a universe, and this cap bounds that to 8 MiB per domain.
pub const MAX_DISCRETE_CARDINALITY: usize = 1 << 20;

/// Largest span that always uses the Bitset under [`DomainStorage::Auto`]:
/// 256 values = 4 words, held inline by the `SmallVec` (no heap at all),
/// where a Discrete universe would need its own allocation.
const AUTO_INLINE_WIDTH: u128 = 256;

/// Integer-domain storage requested from a constructor
/// ([`Domain::try_from_values_with_storage`],
/// [`Domain::try_from_intervals_with_storage`]). A constructed domain reports
/// [`Bitset`](Self::Bitset) or [`Discrete`](Self::Discrete) through
/// [`Domain::storage`], never `Auto`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DomainStorage {
    /// Bitmap over the numeric span, holes included (≤ [`MAX_DOMAIN_WIDTH`]).
    Bitset,
    /// Sorted explicit `i64` universe, activity bitmap indexed by rank
    /// (≤ [`MAX_DISCRETE_CARDINALITY`] values, any span).
    Discrete,
    /// Pick the representation with the smaller payload (the default, used by
    /// [`Domain::from_range`] / [`Domain::from_values`]): Bitset when the span
    /// is at most 256 values, or when its `⌈width/64⌉` words do not exceed
    /// the Discrete cost of `card + ⌈card/64⌉` words (density ≥ ~1/64);
    /// Discrete otherwise; whichever fits when only one does; `None` if
    /// neither fits. A range is always dense, hence always a Bitset.
    #[default]
    Auto,
}

/// Wire marker of a Discrete domain: the reserved offset `i64::MAX` (at which
/// a valid dense encoding can only have bit 0 set) together with this first
/// word, whose bits above 0 are set. Dense (Bitset) encodings are therefore
/// never ambiguous with it and keep the plain `{bits, offset}` bytes.
const DISCRETE_WIRE_OFFSET: i64 = i64::MAX;
const DISCRETE_WIRE_TAG: u64 = 0x5243_5044_4953_4331; // "RCPDISC1"

/// Largest number of words a valid wire encoding can hold (a full Discrete
/// envelope; a dense one is at most 2^18 words). Deserialisation never
/// buffers more than this, whatever length the input announces.
const MAX_WIRE_WORDS: usize = 2 + MAX_DISCRETE_CARDINALITY + MAX_DISCRETE_CARDINALITY / 64;

/// Integer domain: `SmallVec<[u64; 4]>` activity bitset (≤256 bits inline,
/// heap for larger) over a span or an explicit universe (see the module
/// docs), plus an interval cache `(min, max)` for fast bounds queries.
/// See specs.md § Data Model.
///
/// Two domains are equal iff they contain the same set of values (the
/// universe/offset/storage they were built over does not matter).
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(try_from = "DomainRepr", into = "DomainRepr")]
pub struct Domain {
    /// Activity bitmap: bit i is set iff the i-th universe value is in the
    /// domain (`offset + i` for a Bitset, `universe[i]` for a Discrete).
    bits: SmallVec<[AtomicU64; 4]>,
    /// Bitset: the value corresponding to bit 0. Unused (0) when Discrete.
    offset: i64,
    /// Bitset: number of bit positions of the span (`64 × words`), cached so
    /// that the hot span test is one load. 0 for a Discrete domain, so that
    /// test always misses and the storage is only examined on a miss.
    span: usize,
    /// Discrete: immutable, sorted, distinct universe; `None` for a Bitset.
    universe: Option<Arc<[i64]>>,
    /// Cached minimum (inclusive).
    min: AtomicI64,
    /// Cached maximum (inclusive).
    max: AtomicI64,
    /// Current cardinality.
    size: AtomicUsize,
    /// Modification counter: bumped by every effective change of the
    /// contents, including a state manager's restore on `pop()`. Never
    /// trailed and never decreased, so for one cell an unchanged counter
    /// means unchanged contents (see [`VarStamp`](crate::variables::VarStamp)).
    /// Not part of the value: ignored by `PartialEq` and serialisation.
    version: AtomicU64,
}

/// Canonical wire format: `{bits, offset}`; the `(min, max, size)` cache is
/// recomputed on deserialisation.
///
/// * Bitset: exactly the plain encoding (activity words + offset), byte for
///   byte.
/// * Discrete: `offset = i64::MAX` and `bits = [DISCRETE_WIRE_TAG, n,
///   universe as two's-complement u64 × n, ⌈n/64⌉ activity words]`.
///
/// Decoding validates everything (`TryFrom`) and buffers at most
/// [`MAX_WIRE_WORDS`] words.
#[derive(serde::Serialize, serde::Deserialize)]
struct DomainRepr {
    bits: WireWords,
    offset: i64,
}

/// A `SmallVec<[u64; 4]>` that serialises exactly like one (a sequence of
/// `u64`) but deserialises with a hard length cap and without trusting the
/// announced length for pre-allocation.
struct WireWords(SmallVec<[u64; 4]>);

impl serde::Serialize for WireWords {
    fn serialize<Ser: serde::Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
        self.0.serialize(s)
    }
}

impl<'de> serde::Deserialize<'de> for WireWords {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = WireWords;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(f, "a sequence of at most {MAX_WIRE_WORDS} u64 words")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<WireWords, A::Error> {
                use serde::de::Error;
                // The announced length is untrusted: pre-allocate a little,
                // grow only as words actually arrive.
                let hint = seq.size_hint().unwrap_or(0);
                if hint > MAX_WIRE_WORDS {
                    return Err(A::Error::invalid_length(hint, &self));
                }
                let mut out: SmallVec<[u64; 4]> = SmallVec::with_capacity(hint.min(4096));
                while let Some(w) = seq.next_element::<u64>()? {
                    if out.len() == MAX_WIRE_WORDS {
                        return Err(A::Error::invalid_length(out.len() + 1, &self));
                    }
                    out.push(w);
                }
                Ok(WireWords(out))
            }
        }
        d.deserialize_seq(Visitor)
    }
}

impl TryFrom<DomainRepr> for Domain {
    type Error = &'static str;

    fn try_from(r: DomainRepr) -> Result<Self, Self::Error> {
        let bits = r.bits.0;
        if r.offset == DISCRETE_WIRE_OFFSET && bits.first() == Some(&DISCRETE_WIRE_TAG) {
            let n = bits
                .get(1)
                .and_then(|&n| usize::try_from(n).ok())
                .filter(|&n| n <= MAX_DISCRETE_CARDINALITY)
                .ok_or("discrete domain: invalid value count")?;
            let start = 2 + n;
            let nwords = n.div_ceil(64);
            if bits.len() != start + nwords {
                return Err("discrete domain: payload length does not match the value count");
            }
            // Two's-complement reinterpretation, the inverse of `into`.
            let universe: Vec<i64> = bits[2..start].iter().map(|&v| v as i64).collect();
            if !universe.windows(2).all(|p| p[0] < p[1]) {
                return Err("discrete domain: universe must be strictly increasing");
            }
            let words = &bits[start..];
            if n % 64 != 0 && words[nwords - 1] >> (n % 64) != 0 {
                return Err("discrete domain: activity bit outside the universe");
            }
            return Ok(Self::from_words(
                words.iter().copied(),
                0,
                Some(universe.into()),
            ));
        }
        if bits.len() as u64 > MAX_DOMAIN_WIDTH.div_ceil(64) {
            return Err("dense domain wider than MAX_DOMAIN_WIDTH");
        }
        if let Some((w, &last)) = bits.iter().enumerate().rfind(|(_, w)| **w != 0) {
            let top = (w * 64 + 63 - last.leading_zeros() as usize) as i64;
            if r.offset.checked_add(top).is_none() {
                return Err("dense domain: active bit beyond i64::MAX");
            }
        }
        Ok(Self::from_words(bits.into_iter(), r.offset, None))
    }
}

impl From<Domain> for DomainRepr {
    fn from(d: Domain) -> Self {
        let activity: SmallVec<[u64; 4]> = d.canonical_words();
        let activity = activity.into_iter();
        match &d.universe {
            None => DomainRepr {
                bits: WireWords(activity.collect()),
                offset: d.offset,
            },
            Some(u) => {
                let mut bits = SmallVec::with_capacity(2 + u.len() + d.bits.len());
                bits.extend([DISCRETE_WIRE_TAG, u.len() as u64]);
                // Two's-complement reinterpretation (lossless).
                bits.extend(u.iter().map(|&v| v as u64));
                bits.extend(activity);
                DomainRepr {
                    bits: WireWords(bits),
                    offset: DISCRETE_WIRE_OFFSET,
                }
            }
        }
    }
}

/// Compact form: storage, size, bounds and at most the first 16 values, so
/// that a Discrete universe of up to 2^20 values never floods logs or panics.
impl std::fmt::Debug for Domain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const SHOWN: usize = 16;
        let mut values: Vec<i64> = self.iter().take(SHOWN + 1).collect();
        let more = values.len() > SHOWN;
        values.truncate(SHOWN);
        let mut d = f.debug_struct("Domain");
        d.field("storage", &self.storage())
            .field("size", &self.size());
        if self.size() > 0 {
            d.field("min", &self.min()).field("max", &self.max());
        }
        d.field("values", &values);
        if more {
            d.field("truncated", &true);
        }
        d.finish()
    }
}

impl Clone for Domain {
    fn clone(&self) -> Self {
        Domain {
            bits: self
                .bits
                .iter()
                .map(|w| AtomicU64::new(w.load(Relaxed)))
                .collect(),
            offset: self.offset,
            span: self.span,
            // Shared, never copied.
            universe: self.universe.clone(),
            min: AtomicI64::new(self.min()),
            max: AtomicI64::new(self.max()),
            size: AtomicUsize::new(self.size()),
            version: AtomicU64::new(self.version()),
        }
    }
}

impl PartialEq for Domain {
    fn eq(&self, other: &Self) -> bool {
        self.size() == other.size()
            && self.min() == other.min()
            && self.max() == other.max()
            && self.iter().eq(other.iter())
    }
}

impl Eq for Domain {}

/// How bit indices map to values. Every hot operation is written once,
/// generic over this trait, and monomorphised for both storages
/// ([`with_universe!`]): the Bitset instance is exactly the span arithmetic
/// (no per-step storage test), the Discrete one does rank searches.
trait Universe: Copy {
    /// Bit index of `val`, if `val` belongs to the universe.
    fn index_of(self, val: i64) -> Option<usize>;
    /// Bit index of the smallest universe value `>= v`, active or not.
    /// Callers guarantee `min < v <= max` (`v` inside the universe hull).
    fn index_at_or_after(self, v: i64) -> Option<usize>;
    /// Bit index of the largest universe value `<= v`, active or not.
    /// Callers guarantee `min <= v < max`.
    fn index_at_or_before(self, v: i64) -> Option<usize>;
    /// Value at bit index `idx` (callers guarantee the bit is set, so the
    /// index is in range and, for a span, the sum cannot overflow: the span
    /// was built with checked math).
    fn value_at(self, idx: usize) -> i64;
}

/// Bitset universe of a domain: bit `i` is `offset + i`. Holds the domain
/// itself so that the capacity is only read when needed (plain span
/// arithmetic, no storage test).
#[derive(Clone, Copy)]
struct Span<'a>(&'a Domain);

impl Universe for Span<'_> {
    #[inline]
    fn index_of(self, val: i64) -> Option<usize> {
        let off = val.checked_sub(self.0.offset)?;
        if off < 0 {
            return None;
        }
        let idx = usize::try_from(off).ok()?;
        (idx < self.0.span).then_some(idx)
    }
    #[inline]
    fn index_at_or_after(self, v: i64) -> Option<usize> {
        self.index_of(v)
    }
    #[inline]
    fn index_at_or_before(self, v: i64) -> Option<usize> {
        self.index_of(v)
    }
    #[inline]
    fn value_at(self, idx: usize) -> i64 {
        self.0.offset.wrapping_add(idx as i64)
    }
}

/// Discrete universe: bit `i` is the `i`-th smallest value (its rank).
#[derive(Clone, Copy)]
struct Ranks<'a>(&'a [i64]);

impl Universe for Ranks<'_> {
    #[inline]
    fn index_of(self, val: i64) -> Option<usize> {
        self.0.binary_search(&val).ok()
    }
    #[inline]
    fn index_at_or_after(self, v: i64) -> Option<usize> {
        let i = self.0.partition_point(|&x| x < v);
        (i < self.0.len()).then_some(i)
    }
    #[inline]
    fn index_at_or_before(self, v: i64) -> Option<usize> {
        self.0.partition_point(|&x| x <= v).checked_sub(1)
    }
    #[inline]
    fn value_at(self, idx: usize) -> i64 {
        self.0[idx]
    }
}

/// `with_universe!(self.op_in(arg: T, ...) -> R)` calls the generic
/// `op_in(universe, args...)` monomorphised for the domain's storage: one
/// storage test per operation, then monomorphic code. The Discrete instance
/// lives in a separate never-inlined function, so the Bitset instance
/// compiles to small, frame-less leaf code (measured with cachegrind:
/// inlining both instances makes `contains` ~50% more expensive on the
/// dense n-queens benchmark).
macro_rules! with_universe {
    ($d:ident . $inner:ident ( $($arg:ident : $ty:ty),* ) -> $ret:ty) => {{
        #[inline(never)]
        fn sparse(d: &Domain, r: &[i64] $(, $arg: $ty)*) -> $ret {
            d.$inner(Ranks(r) $(, $arg)*)
        }
        match &$d.universe {
            None => $d.$inner(Span($d) $(, $arg)*),
            Some(r) => sparse($d, r $(, $arg)*),
        }
    }};
}

/// `⌈width / 64⌉ <= card + ⌈card / 64⌉`: the Bitset payload is no larger
/// than the Discrete one (universe values + activity words).
#[inline]
fn bitset_is_cheaper(width: u128, card: u128) -> bool {
    width.div_ceil(64) <= card + card.div_ceil(64)
}

/// Concrete storage for a request, from the span `width` and cardinality
/// `card` of the value set (`None` when the request cannot be honoured).
fn choose_storage(request: DomainStorage, width: u128, card: u128) -> Option<DomainStorage> {
    use DomainStorage::{Auto, Bitset, Discrete};
    let fits_bitset = width <= u128::from(MAX_DOMAIN_WIDTH);
    let fits_discrete = card <= MAX_DISCRETE_CARDINALITY as u128;
    match request {
        Bitset => fits_bitset.then_some(Bitset),
        Discrete => fits_discrete.then_some(Discrete),
        Auto if fits_bitset
            && (!fits_discrete || width <= AUTO_INLINE_WIDTH || bitset_is_cheaper(width, card)) =>
        {
            Some(Bitset)
        }
        Auto => fits_discrete.then_some(Discrete),
    }
}

impl Domain {
    /// Empty domain with no representable values.
    fn empty_at(offset: i64) -> Self {
        Domain {
            bits: SmallVec::new(),
            offset,
            span: 0,
            universe: None,
            min: AtomicI64::new(i64::MAX),
            max: AtomicI64::new(i64::MIN),
            size: AtomicUsize::new(0),
            version: AtomicU64::new(0),
        }
    }

    /// Domain over the given activity words and universe; cache recomputed.
    fn from_words(
        words: impl Iterator<Item = u64>,
        offset: i64,
        universe: Option<Arc<[i64]>>,
    ) -> Self {
        let mut d = Self::empty_at(offset);
        d.bits = words.map(AtomicU64::new).collect();
        d.span = if universe.is_none() { d.capacity() } else { 0 };
        d.universe = universe;
        d.recompute_cache();
        d
    }

    /// Discrete domain holding every value of `sorted` (strictly increasing).
    fn discrete_from_sorted(sorted: Vec<i64>) -> Self {
        let n = sorted.len();
        let words = (0..n.div_ceil(64)).map(move |w| u64::MAX >> (64 - (n - w * 64).min(64)));
        Self::from_words(words, 0, Some(sorted.into()))
    }

    /// Sorted, deduplicated copy of `vals`; `None` if it cannot be allocated
    /// or holds more than [`MAX_DISCRETE_CARDINALITY`] distinct values.
    fn sorted_distinct(vals: &[i64]) -> Option<Vec<i64>> {
        let mut v = Vec::new();
        v.try_reserve_exact(vals.len()).ok()?;
        v.extend_from_slice(vals);
        v.sort_unstable();
        v.dedup();
        (v.len() <= MAX_DISCRETE_CARDINALITY).then_some(v)
    }

    /// Bitset over `[lo, hi]` (the hull of `vals`) holding exactly `vals`.
    fn bitset_from_values(vals: &[i64], lo: i64, hi: i64) -> Option<Self> {
        let d = Self::try_from_range(lo, hi)?;
        d.make_empty();
        for &v in vals {
            let _ = d.insert_shared(v);
        }
        Some(d)
    }

    /// The concrete storage of this domain: [`DomainStorage::Bitset`] or
    /// [`DomainStorage::Discrete`] (never `Auto`).
    pub fn storage(&self) -> DomainStorage {
        if self.universe.is_some() {
            DomainStorage::Discrete
        } else {
            DomainStorage::Bitset
        }
    }

    /// Modification counter (see the `version` field).
    #[inline]
    pub(crate) fn version(&self) -> u64 {
        self.version.load(Relaxed)
    }

    /// Record an effective change. A load + store rather than `fetch_add`:
    /// a domain is only mutated by its single-threaded (store, manager) pair.
    #[inline]
    fn touch(&self) {
        self.version
            .store(self.version.load(Relaxed).wrapping_add(1), Relaxed);
    }

    /// Number of representable values (bit positions) in the universe.
    fn capacity(&self) -> usize {
        self.bits.len() * 64
    }

    #[inline]
    fn word(&self, w: usize) -> u64 {
        self.bits[w].load(Relaxed)
    }

    #[inline]
    fn set_word(&self, w: usize, v: u64) {
        self.bits[w].store(v, Relaxed);
    }

    /// Value at bit index `idx` (see [`Universe::value_at`]).
    #[inline]
    fn value_at(&self, idx: usize) -> i64 {
        with_universe!(self.value_at_in(idx: usize) -> i64)
    }

    #[inline]
    fn value_at_in<U: Universe>(&self, u: U, idx: usize) -> i64 {
        u.value_at(idx)
    }

    #[inline]
    fn bit_set(&self, idx: usize) -> bool {
        (self.word(idx / 64) >> (idx % 64)) & 1 == 1
    }

    /// Bit index of a value of the domain (a cached bound).
    #[inline]
    fn idx_in<U: Universe>(&self, u: U, v: i64) -> usize {
        u.index_of(v)
            .expect("Domain: a bound of a non-empty domain is in its universe")
    }

    /// `(index of min, index of max)`; `None` if empty.
    fn bound_indices(&self) -> Option<(usize, usize)> {
        if self.is_empty() {
            return None;
        }
        let (lo, hi) = (self.min(), self.max());
        Some(match &self.universe {
            None => (self.idx_in(Span(self), lo), self.idx_in(Span(self), hi)),
            Some(r) => (self.idx_in(Ranks(r), lo), self.idx_in(Ranks(r), hi)),
        })
    }

    /// Set bits in the index range `[lo, hi]` (empty if `lo > hi`).
    fn count_bits(&self, lo: usize, hi: usize) -> usize {
        if lo > hi {
            return 0;
        }
        let (lw, hw) = (lo / 64, hi / 64);
        let lmask = u64::MAX << (lo % 64);
        let hmask = u64::MAX >> (63 - hi % 64);
        if lw == hw {
            return (self.word(lw) & lmask & hmask).count_ones() as usize;
        }
        let mut c = (self.word(lw) & lmask).count_ones() + (self.word(hw) & hmask).count_ones();
        for w in lw + 1..hw {
            c += self.word(w).count_ones();
        }
        c as usize
    }

    /// Clear the bits in the index range `[lo, hi]` (empty if `lo > hi`).
    fn clear_bits(&self, lo: usize, hi: usize) {
        if lo > hi {
            return;
        }
        let (lw, hw) = (lo / 64, hi / 64);
        let lmask = u64::MAX << (lo % 64);
        let hmask = u64::MAX >> (63 - hi % 64);
        if lw == hw {
            self.set_word(lw, self.word(lw) & !(lmask & hmask));
            return;
        }
        self.set_word(lw, self.word(lw) & !lmask);
        self.set_word(hw, self.word(hw) & !hmask);
        for w in lw + 1..hw {
            self.set_word(w, 0);
        }
    }

    /// The activity words with the stale bits (outside `[min, max]`)
    /// cleared: the canonical form (wire format).
    fn canonical_words(&self) -> SmallVec<[u64; 4]> {
        let mut out: SmallVec<[u64; 4]> = self.bits.iter().map(|_| 0).collect();
        if let Some((lo, hi)) = self.bound_indices() {
            let (lw, hw) = (lo / 64, hi / 64);
            for (w, o) in out.iter_mut().enumerate().take(hw + 1).skip(lw) {
                let mut x = self.word(w);
                if w == lw {
                    x &= u64::MAX << (lo % 64);
                }
                if w == hw {
                    x &= u64::MAX >> (63 - hi % 64);
                }
                *o = x;
            }
        }
        out
    }

    /// Smallest set bit at or after `from`, if any.
    fn next_set_bit(&self, from: usize) -> Option<usize> {
        let mut w = from / 64;
        if w >= self.bits.len() {
            return None;
        }
        let mut word = self.word(w) & (u64::MAX << (from % 64));
        loop {
            if word != 0 {
                return Some(w * 64 + word.trailing_zeros() as usize);
            }
            w += 1;
            if w >= self.bits.len() {
                return None;
            }
            word = self.word(w);
        }
    }

    /// Largest set bit at or before `from`, if any.
    fn prev_set_bit(&self, from: usize) -> Option<usize> {
        let mut w = from / 64;
        if w >= self.bits.len() {
            return None;
        }
        let shift = 63 - (from % 64);
        let mut word = (self.word(w) << shift) >> shift;
        loop {
            if word != 0 {
                return Some(w * 64 + 63 - word.leading_zeros() as usize);
            }
            if w == 0 {
                return None;
            }
            w -= 1;
            word = self.word(w);
        }
    }

    fn popcount(&self) -> usize {
        self.bits
            .iter()
            .map(|w| w.load(Relaxed).count_ones() as usize)
            .sum()
    }

    /// Recompute `(min, max, size)` from the bitset.
    fn recompute_cache(&self) {
        let size = self.popcount();
        self.size.store(size, Relaxed);
        if size == 0 {
            self.min.store(i64::MAX, Relaxed);
            self.max.store(i64::MIN, Relaxed);
            return;
        }
        if let Some(i) = self.next_set_bit(0) {
            self.min.store(self.value_at(i), Relaxed);
        }
        if let Some(i) = self.prev_set_bit(self.capacity() - 1) {
            self.max.store(self.value_at(i), Relaxed);
        }
    }

    /// Mark the domain as empty (all Failure paths leave the domain empty).
    fn make_empty(&self) -> PropagResult {
        // Lazy bounds: every bit is stale once `min > max`.
        self.touch();
        self.size.store(0, Relaxed);
        self.min.store(i64::MAX, Relaxed);
        self.max.store(i64::MIN, Relaxed);
        PropagResult::Failure
    }

    /// Create a domain from a contiguous range [lo, hi].
    /// Returns an empty domain if `lo > hi` **or** if the range spans more
    /// than [`MAX_DOMAIN_WIDTH`] values (never panics, never allocates).
    /// A range is dense, so it is always stored as a Bitset (this is what
    /// [`DomainStorage::Auto`] picks for it).
    /// See tests: test_domain_from_range_*
    pub fn from_range(lo: i64, hi: i64) -> Self {
        Self::try_from_range(lo, hi).unwrap_or_else(|| Self::empty_at(lo))
    }

    /// Like [`Domain::from_range`], but `None` when the range is wider than
    /// [`MAX_DOMAIN_WIDTH`] (an empty range `lo > hi` is `Some(empty)`).
    pub fn try_from_range(lo: i64, hi: i64) -> Option<Self> {
        if lo > hi {
            return Some(Self::empty_at(lo));
        }
        // `hi.abs_diff(lo)` fits in u64 for every i64 pair (it is u64::MAX for
        // the full range), so compare before adding the +1.
        let span = hi.abs_diff(lo);
        if span >= MAX_DOMAIN_WIDTH {
            return None;
        }
        let width = usize::try_from(span + 1).ok()?;
        let words = width.div_ceil(64);
        let mut bits: SmallVec<[AtomicU64; 4]> = SmallVec::with_capacity(words);
        bits.resize_with(words, || AtomicU64::new(u64::MAX));
        let rem = width % 64;
        if rem != 0 {
            bits[words - 1].store(u64::MAX >> (64 - rem), Relaxed);
        }
        Some(Domain {
            bits,
            offset: lo,
            span: words * 64,
            universe: None,
            min: AtomicI64::new(lo),
            max: AtomicI64::new(hi),
            size: AtomicUsize::new(width),
            version: AtomicU64::new(0),
        })
    }

    /// Create a domain from an explicit list of values (duplicates allowed,
    /// any order), choosing the storage with [`DomainStorage::Auto`]: a Bitset
    /// for dense or small-span sets, a Discrete universe for sparse ones, so
    /// a few values spread over the whole `i64` range are fine. Empty only if
    /// the set fits neither storage (more than [`MAX_DISCRETE_CARDINALITY`]
    /// distinct values **and** a span wider than [`MAX_DOMAIN_WIDTH`]); use
    /// [`Domain::try_from_values`] to tell that case apart.
    pub fn from_values(vals: &[i64]) -> Self {
        Self::try_from_values(vals).unwrap_or_else(|| Self::empty_at(0))
    }

    /// [`Domain::from_values`], but `None` when the set fits neither storage.
    pub fn try_from_values(vals: &[i64]) -> Option<Self> {
        Self::try_from_values_with_storage(vals, DomainStorage::Auto)
    }

    /// Domain holding exactly the given values (duplicates allowed, any
    /// order) in the requested storage. `None` when a forced Bitset would
    /// span more than [`MAX_DOMAIN_WIDTH`] values, a forced Discrete would
    /// hold more than [`MAX_DISCRETE_CARDINALITY`] distinct values, `Auto`
    /// fits neither, or the scratch copy cannot be allocated. No values give
    /// an empty domain (`Some`).
    ///
    /// Cost: O(n) with no allocation beyond the result for a Bitset; a sort
    /// of a copy of `vals` (O(n log n)) for a Discrete. `Auto` only sorts
    /// when the span is too wide for a Bitset or when even `n` distinct
    /// values would be cheaper as Discrete; otherwise it builds the Bitset
    /// (at most as many words as `n + n/64`) and converts it if duplicates
    /// made it sparse.
    pub fn try_from_values_with_storage(vals: &[i64], storage: DomainStorage) -> Option<Self> {
        let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max()) else {
            return Some(match storage {
                DomainStorage::Discrete => Self::discrete_from_sorted(Vec::new()),
                _ => Self::empty_at(0),
            });
        };
        let width = u128::from(hi.abs_diff(lo)) + 1;
        match storage {
            DomainStorage::Bitset => Self::bitset_from_values(vals, lo, hi),
            DomainStorage::Discrete => {
                Some(Self::discrete_from_sorted(Self::sorted_distinct(vals)?))
            }
            DomainStorage::Auto => {
                let n = vals.len() as u128;
                let fits_bitset = width <= u128::from(MAX_DOMAIN_WIDTH);
                if fits_bitset && (width <= AUTO_INLINE_WIDTH || bitset_is_cheaper(width, n)) {
                    let d = Self::bitset_from_values(vals, lo, hi)?;
                    let card = d.size() as u128;
                    if choose_storage(DomainStorage::Auto, width, card)
                        == Some(DomainStorage::Bitset)
                    {
                        return Some(d);
                    }
                    // Duplicates made it sparse: card < width/64 ≤ 2^18.
                    let mut sorted = Vec::new();
                    sorted.try_reserve_exact(d.size()).ok()?;
                    sorted.extend(d.iter());
                    return Some(Self::discrete_from_sorted(sorted));
                }
                // Either too wide for a Bitset, or sparse even with n
                // distinct values (then card ≤ n < width/64 ≤ 2^18).
                let sorted = Self::sorted_distinct(vals);
                match sorted {
                    Some(s) => Some(Self::discrete_from_sorted(s)),
                    // More than 2^20 distinct values: only a Bitset could
                    // hold them.
                    None if fits_bitset => Self::bitset_from_values(vals, lo, hi),
                    None => None,
                }
            }
        }
    }

    /// Union of inclusive intervals `(lo, hi)` in the requested storage
    /// (overlapping, adjacent, duplicate and unsorted intervals are merged;
    /// a reversed interval `lo > hi` is empty, as in
    /// [`Domain::try_from_range`]). A Bitset is filled a word at a time,
    /// never value by value. `None` under the same conditions as
    /// [`Domain::try_from_values_with_storage`] (span / cardinality caps).
    pub fn try_from_intervals_with_storage(
        intervals: &[(i64, i64)],
        storage: DomainStorage,
    ) -> Option<Self> {
        let mut merged: Vec<(i64, i64)> = Vec::new();
        merged.try_reserve_exact(intervals.len()).ok()?;
        merged.extend(intervals.iter().copied().filter(|&(lo, hi)| lo <= hi));
        merged.sort_unstable();
        let mut n = 0;
        for i in 0..merged.len() {
            let (lo, hi) = merged[i];
            if n > 0 && lo <= merged[n - 1].1.saturating_add(1) {
                merged[n - 1].1 = merged[n - 1].1.max(hi);
            } else {
                merged[n] = (lo, hi);
                n += 1;
            }
        }
        merged.truncate(n);
        let (Some(&(lo, _)), Some(&(_, hi))) = (merged.first(), merged.last()) else {
            return Self::try_from_values_with_storage(&[], storage);
        };
        let width = u128::from(hi.abs_diff(lo)) + 1;
        let card: u128 = merged
            .iter()
            .map(|&(a, b)| u128::from(b.abs_diff(a)) + 1)
            .sum();
        match choose_storage(storage, width, card)? {
            DomainStorage::Discrete => {
                let mut vals = Vec::new();
                // card ≤ MAX_DISCRETE_CARDINALITY, checked by choose_storage.
                vals.try_reserve_exact(card as usize).ok()?;
                for (a, b) in merged {
                    vals.extend(a..=b);
                }
                Some(Self::discrete_from_sorted(vals))
            }
            _ => {
                // width ≤ MAX_DOMAIN_WIDTH, checked by choose_storage.
                let nwords = (width as usize).div_ceil(64);
                let mut words: Vec<u64> = Vec::new();
                words.try_reserve_exact(nwords).ok()?;
                words.resize(nwords, 0);
                for (a, b) in merged {
                    // Both offsets lie inside the checked span.
                    let (first, last) = (a.abs_diff(lo) as usize, b.abs_diff(lo) as usize);
                    let (wa, wb) = (first / 64, last / 64);
                    let ma = u64::MAX << (first % 64);
                    let mb = u64::MAX >> (63 - last % 64);
                    if wa == wb {
                        words[wa] |= ma & mb;
                    } else {
                        words[wa] |= ma;
                        words[wa + 1..wb].fill(u64::MAX);
                        words[wb] |= mb;
                    }
                }
                Some(Self::from_words(words.into_iter(), lo, None))
            }
        }
    }

    /// Domain over the same universe as `other` but with no values.
    pub(crate) fn empty_like(other: &Domain) -> Self {
        let d = other.clone();
        d.make_empty();
        d
    }

    /// True if both domains index the same universe (same storage, same
    /// offset and word count, and for Discrete the same shared values).
    fn same_universe(&self, other: &Domain) -> bool {
        self.offset == other.offset
            && self.bits.len() == other.bits.len()
            && match (&self.universe, &other.universe) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
                _ => false,
            }
    }

    /// Overwrite this domain's contents with `src`'s. Both must have been
    /// created over the same universe (same offset and width, or the same
    /// shared Discrete values) — true for every snapshot a state manager
    /// takes of a cell.
    pub(crate) fn restore_from(&self, src: &Domain) {
        debug_assert!(
            self.same_universe(src),
            "Domain::restore_from: universe mismatch"
        );
        // Only an effective restore counts as a change: the copying manager
        // restores every registered cell on each `pop()`.
        // Bounds too: under lazy bounds equal words and size do not imply
        // equal contents.
        let mut changed =
            self.size() != src.size() || self.min() != src.min() || self.max() != src.max();
        for (dst, s) in self.bits.iter().zip(src.bits.iter()) {
            let w = s.load(Relaxed);
            changed |= dst.load(Relaxed) != w;
            dst.store(w, Relaxed);
        }
        if changed {
            self.touch();
        }
        self.min.store(src.min(), Relaxed);
        self.max.store(src.max(), Relaxed);
        self.size.store(src.size(), Relaxed);
    }

    /// Append the raw activity words to `out` and return the
    /// `(min, max, size)` cache: a flat, allocation-free (amortised) snapshot
    /// for the trail. The universe is immutable, so it is never saved.
    #[inline]
    pub(crate) fn save_raw(&self, out: &mut Vec<u64>) -> (i64, i64, usize) {
        out.extend(self.bits.iter().map(|w| w.load(Relaxed)));
        (self.min(), self.max(), self.size())
    }

    /// Inverse of [`Domain::save_raw`]: `words` must hold exactly this
    /// domain's word count (same universe).
    #[inline]
    pub(crate) fn restore_raw(&self, words: &[u64], min: i64, max: i64, size: usize) {
        debug_assert_eq!(
            self.bits.len(),
            words.len(),
            "Domain::restore_raw: universe mismatch"
        );
        self.touch();
        for (dst, &w) in self.bits.iter().zip(words.iter()) {
            dst.store(w, Relaxed);
        }
        self.min.store(min, Relaxed);
        self.max.store(max, Relaxed);
        self.size.store(size, Relaxed);
    }

    /// Restore the `(min, max, size)` cache saved by a bounds-only trail
    /// entry: valid because bound updates write no word (lazy bounds), and
    /// any word write at the same level was preceded by a full save, which
    /// is unwound first.
    #[inline]
    pub(crate) fn restore_bounds(&self, min: i64, max: i64, size: usize) {
        self.touch();
        self.min.store(min, Relaxed);
        self.max.store(max, Relaxed);
        self.size.store(size, Relaxed);
    }

    /// Add `val` back into the domain. `Failure` if `val` lies outside the
    /// universe this domain was created with (the universe never grows: a
    /// Bitset's span, or a Discrete's explicit values).
    pub(crate) fn insert_shared(&self, val: i64) -> PropagResult {
        with_universe!(self.insert_in(val: i64) -> PropagResult)
    }

    #[inline]
    fn insert_in<U: Universe>(&self, u: U, val: i64) -> PropagResult {
        let Some(idx) = u.index_of(val) else {
            return PropagResult::Failure;
        };
        let (min, max) = (self.min(), self.max());
        if self.is_empty() {
            // Every bit is stale.
            self.touch();
            for w in self.bits.iter() {
                w.store(0, Relaxed);
            }
            self.min.store(val, Relaxed);
            self.max.store(val, Relaxed);
        } else if val < min {
            // The bits between `val` and the old min are stale.
            self.touch();
            self.clear_bits(idx, self.idx_in(u, min) - 1);
            self.min.store(val, Relaxed);
        } else if val > max {
            self.touch();
            self.clear_bits(self.idx_in(u, max) + 1, idx);
            self.max.store(val, Relaxed);
        } else if self.bit_set(idx) {
            return PropagResult::NoChange;
        } else {
            self.touch();
        }
        self.set_word(idx / 64, self.word(idx / 64) | (1u64 << (idx % 64)));
        self.size.fetch_add(1, Relaxed);
        PropagResult::Changed
    }

    /// True if the domain is empty.
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// True if the domain has exactly one value.
    pub fn is_fixed(&self) -> bool {
        self.size() == 1
    }

    /// Number of values in the domain.
    #[inline]
    pub fn size(&self) -> usize {
        self.size.load(Relaxed)
    }

    /// Current minimum.
    #[inline]
    pub fn min(&self) -> i64 {
        self.min.load(Relaxed)
    }

    /// Current maximum.
    #[inline]
    pub fn max(&self) -> i64 {
        self.max.load(Relaxed)
    }

    /// True if `val` is in the domain. O(1) for a Bitset; O(log n) for a
    /// Discrete domain (O(1) when `val` is outside `[min, max]`).
    pub fn contains(&self, val: i64) -> bool {
        // The span test always misses on a Discrete domain (`span == 0`), so
        // the dense hit path never looks at the storage.
        if let Some(idx) = Span(self).index_of(val) {
            return val >= self.min() && val <= self.max() && self.bit_set(idx);
        }
        match &self.universe {
            None => false,
            Some(r) => self.contains_sparse(r, val),
        }
    }

    #[inline(never)]
    fn contains_sparse(&self, r: &[i64], val: i64) -> bool {
        if val < self.min() || val > self.max() {
            return false;
        }
        match Ranks(r).index_of(val) {
            Some(idx) => self.bit_set(idx),
            None => false,
        }
    }

    /// Remove `val` from the domain.
    /// Returns Failure if the domain becomes empty; Changed if the domain shrank; NoChange if val wasn't present.
    /// Edge case: removing last value → Failure.
    pub fn remove(&mut self, val: i64) -> PropagResult {
        self.remove_shared(val)
    }

    pub(crate) fn remove_shared(&self, val: i64) -> PropagResult {
        with_universe!(self.remove_in(val: i64) -> PropagResult)
    }

    #[inline]
    fn remove_in<U: Universe>(&self, u: U, val: i64) -> PropagResult {
        let Some(idx) = u.index_of(val) else {
            return PropagResult::NoChange;
        };
        if val < self.min() || val > self.max() || !self.bit_set(idx) {
            return PropagResult::NoChange;
        }
        if self.size() == 1 {
            return self.make_empty();
        }
        self.touch();
        self.set_word(idx / 64, self.word(idx / 64) & !(1u64 << (idx % 64)));
        self.size.fetch_sub(1, Relaxed);
        if val == self.min() {
            match self.next_set_bit(idx + 1) {
                Some(i) => self.min.store(u.value_at(i), Relaxed),
                None => return self.make_empty(),
            }
        }
        if val == self.max() {
            match idx.checked_sub(1).and_then(|i| self.prev_set_bit(i)) {
                Some(i) => self.max.store(u.value_at(i), Relaxed),
                None => return self.make_empty(),
            }
        }
        PropagResult::Changed
    }

    /// Fix the domain to a single value.
    /// Returns Failure if `val` is not in the domain.
    pub fn assign(&mut self, val: i64) -> PropagResult {
        self.assign_shared(val)
    }

    pub(crate) fn assign_shared(&self, val: i64) -> PropagResult {
        with_universe!(self.assign_in(val: i64) -> PropagResult)
    }

    #[inline]
    fn assign_in<U: Universe>(&self, u: U, val: i64) -> PropagResult {
        let Some(idx) = u.index_of(val) else {
            return self.make_empty();
        };
        if val < self.min() || val > self.max() || !self.bit_set(idx) {
            return self.make_empty();
        }
        if self.size() == 1 {
            return PropagResult::NoChange;
        }
        // Lazy bounds: the other bits become stale, none is written.
        self.touch();
        self.size.store(1, Relaxed);
        self.min.store(val, Relaxed);
        self.max.store(val, Relaxed);
        PropagResult::Changed
    }

    /// Remove all values strictly below `new_min`.
    pub fn update_min(&mut self, new_min: i64) -> PropagResult {
        self.update_min_shared(new_min)
    }

    pub(crate) fn update_min_shared(&self, new_min: i64) -> PropagResult {
        with_universe!(self.update_min_in(new_min: i64) -> PropagResult)
    }

    #[inline]
    fn update_min_in<U: Universe>(&self, u: U, new_min: i64) -> PropagResult {
        if self.size() == 0 {
            return PropagResult::Failure;
        }
        if new_min <= self.min() {
            return PropagResult::NoChange;
        }
        if new_min > self.max() {
            return self.make_empty();
        }
        // new_min is within (min, max]: inside a Bitset's span; for a
        // Discrete universe it may fall in a hole, so take the next value.
        let Some(idx) = u.index_at_or_after(new_min) else {
            return self.make_empty();
        };
        // idx <= index of max, whose bit is set: `first` is within bounds.
        let Some(first) = self.next_set_bit(idx) else {
            return self.make_empty();
        };
        let (lo, hi) = (self.idx_in(u, self.min()), self.idx_in(u, self.max()));
        let size = self.size();
        // Lazy bounds: no word is written; count the smaller side.
        let new_size = if size == hi - lo + 1 {
            hi - first + 1
        } else if first - lo <= hi - first {
            size - self.count_bits(lo, first - 1)
        } else {
            self.count_bits(first, hi)
        };
        self.touch();
        self.min.store(u.value_at(first), Relaxed);
        self.size.store(new_size, Relaxed);
        PropagResult::Changed
    }

    /// Remove all values strictly above `new_max`.
    pub fn update_max(&mut self, new_max: i64) -> PropagResult {
        self.update_max_shared(new_max)
    }

    pub(crate) fn update_max_shared(&self, new_max: i64) -> PropagResult {
        with_universe!(self.update_max_in(new_max: i64) -> PropagResult)
    }

    #[inline]
    fn update_max_in<U: Universe>(&self, u: U, new_max: i64) -> PropagResult {
        if self.size() == 0 {
            return PropagResult::Failure;
        }
        if new_max >= self.max() {
            return PropagResult::NoChange;
        }
        if new_max < self.min() {
            return self.make_empty();
        }
        // new_max is within [min, max): inside a Bitset's span; for a
        // Discrete universe it may fall in a hole, so take the previous value.
        let Some(idx) = u.index_at_or_before(new_max) else {
            return self.make_empty();
        };
        // idx >= index of min, whose bit is set: `last` is within bounds.
        let Some(last) = self.prev_set_bit(idx) else {
            return self.make_empty();
        };
        let (lo, hi) = (self.idx_in(u, self.min()), self.idx_in(u, self.max()));
        let size = self.size();
        let new_size = if size == hi - lo + 1 {
            last - lo + 1
        } else if hi - last <= last - lo {
            size - self.count_bits(last + 1, hi)
        } else {
            self.count_bits(lo, last)
        };
        self.touch();
        self.max.store(u.value_at(last), Relaxed);
        self.size.store(new_size, Relaxed);
        PropagResult::Changed
    }

    /// Return the unique value (panics if not fixed).
    pub fn value(&self) -> i64 {
        assert!(
            self.is_fixed(),
            "Domain::value() called on a non-fixed domain (size {})",
            self.size()
        );
        self.min()
    }

    /// Smallest value of the domain that is `>= v`, or `None` if there is
    /// none. O(words) bit scan from `v`'s word (plus an O(log n) rank search
    /// for a Discrete domain), no allocation; O(1) when `v` is at or below
    /// the cached minimum. Use it to walk the values of a sparse domain
    /// without scanning every integer of `[min, max]`.
    pub fn next_value(&self, v: i64) -> Option<i64> {
        if self.is_empty() || v > self.max() {
            return None;
        }
        if v <= self.min() {
            return Some(self.min());
        }
        with_universe!(self.next_value_in(v: i64) -> Option<i64>)
    }

    #[inline]
    fn next_value_in<U: Universe>(&self, u: U, v: i64) -> Option<i64> {
        // min < v <= max: inside the span (Bitset) or the hull (Discrete).
        let idx = u.index_at_or_after(v)?;
        self.next_set_bit(idx).map(|i| u.value_at(i))
    }

    /// Largest value of the domain that is `<= v`, or `None` if there is
    /// none. Mirror of [`Domain::next_value`].
    pub fn prev_value(&self, v: i64) -> Option<i64> {
        if self.is_empty() || v < self.min() {
            return None;
        }
        if v >= self.max() {
            return Some(self.max());
        }
        with_universe!(self.prev_value_in(v: i64) -> Option<i64>)
    }

    #[inline]
    fn prev_value_in<U: Universe>(&self, u: U, v: i64) -> Option<i64> {
        // min <= v < max: inside the span (Bitset) or the hull (Discrete).
        let idx = u.index_at_or_before(v)?;
        self.prev_set_bit(idx).map(|i| u.value_at(i))
    }

    /// Iterator over all values currently in the domain, ascending.
    pub fn iter(&self) -> impl Iterator<Item = i64> + '_ {
        // Only the words of `[min, max]`, masked (the other bits are stale).
        match self.bound_indices() {
            Some((lo, hi)) => {
                let (wi, hw) = (lo / 64, hi / 64);
                let hmask = u64::MAX >> (63 - hi % 64);
                let mut word = self.word(wi) & (u64::MAX << (lo % 64));
                if wi == hw {
                    word &= hmask;
                }
                ValueIter {
                    d: self,
                    ranks: self.universe.as_deref(),
                    wi,
                    hw,
                    hmask,
                    word,
                }
            }
            None => ValueIter {
                d: self,
                ranks: None,
                wi: 0,
                hw: 0,
                hmask: 0,
                word: 0,
            },
        }
    }
}

/// Values of a domain, ascending: the set bits of the words `wi..=hw`
/// (`word` is the rest of word `wi`; word `hw` is masked with `hmask`).
struct ValueIter<'a> {
    d: &'a Domain,
    ranks: Option<&'a [i64]>,
    wi: usize,
    hw: usize,
    hmask: u64,
    word: u64,
}

impl Iterator for ValueIter<'_> {
    type Item = i64;
    #[inline]
    fn next(&mut self) -> Option<i64> {
        while self.word == 0 {
            if self.wi >= self.hw {
                return None;
            }
            self.wi += 1;
            self.word = self.d.word(self.wi);
            if self.wi == self.hw {
                self.word &= self.hmask;
            }
        }
        let i = self.wi * 64 + self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(match self.ranks {
            None => Span(self.d).value_at(i),
            Some(r) => Ranks(r).value_at(i),
        })
    }
}

impl From<std::ops::RangeInclusive<i64>> for Domain {
    fn from(r: std::ops::RangeInclusive<i64>) -> Self {
        Domain::from_range(*r.start(), *r.end())
    }
}

impl From<Vec<i64>> for Domain {
    fn from(vals: Vec<i64>) -> Self {
        Domain::from_values(&vals)
    }
}

impl From<&[i64]> for Domain {
    fn from(vals: &[i64]) -> Self {
        Domain::from_values(vals)
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_domain_from_range_contains_all_values_in_range() {
        let d = Domain::from_range(1, 5);
        for v in 1..=5 {
            assert!(d.contains(v), "expected {v} to be in domain");
        }
    }

    #[test]
    fn test_domain_from_range_does_not_contain_values_outside_range() {
        let d = Domain::from_range(1, 5);
        assert!(!d.contains(0));
        assert!(!d.contains(6));
    }

    #[test]
    fn test_domain_from_range_size_is_correct() {
        let d = Domain::from_range(1, 9);
        assert_eq!(d.size(), 9);
    }

    #[test]
    fn test_domain_from_range_min_max_are_correct() {
        let d = Domain::from_range(3, 7);
        assert_eq!(d.min(), 3);
        assert_eq!(d.max(), 7);
    }

    #[test]
    fn test_domain_from_values_contains_exact_values() {
        let d = Domain::from_values(&[1, 3, 5, 7]);
        assert!(d.contains(1));
        assert!(d.contains(3));
        assert!(d.contains(5));
        assert!(d.contains(7));
        assert!(!d.contains(2));
        assert!(!d.contains(4));
    }

    #[test]
    fn test_domain_from_values_size_is_correct() {
        let d = Domain::from_values(&[2, 4, 6]);
        assert_eq!(d.size(), 3);
    }

    #[test]
    fn test_domain_remove_value_changes_domain_and_decreases_size() {
        let mut d = Domain::from_range(1, 5);
        let result = d.remove(3);
        assert_eq!(result, PropagResult::Changed);
        assert!(!d.contains(3));
        assert_eq!(d.size(), 4);
    }

    #[test]
    fn test_domain_remove_absent_value_returns_no_change() {
        let mut d = Domain::from_range(1, 5);
        let result = d.remove(10);
        assert_eq!(result, PropagResult::NoChange);
        assert_eq!(d.size(), 5);
    }

    #[test]
    fn test_domain_remove_last_value_returns_failure() {
        let mut d = Domain::from_values(&[42]);
        let result = d.remove(42);
        assert_eq!(result, PropagResult::Failure);
        assert!(d.is_empty());
    }

    #[test]
    fn test_domain_assign_to_valid_value_returns_changed() {
        let mut d = Domain::from_range(1, 5);
        let result = d.assign(3);
        assert_ne!(result, PropagResult::Failure);
        assert!(d.is_fixed());
        assert_eq!(d.value(), 3);
    }

    #[test]
    fn test_domain_assign_to_absent_value_returns_failure() {
        let mut d = Domain::from_range(1, 5);
        let result = d.assign(10);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_domain_assign_to_already_fixed_same_value_returns_no_change() {
        let mut d = Domain::from_values(&[7]);
        let result = d.assign(7);
        assert_eq!(result, PropagResult::NoChange);
    }

    #[test]
    fn test_domain_update_min_removes_values_below_new_min() {
        let mut d = Domain::from_range(1, 9);
        let result = d.update_min(5);
        assert_ne!(result, PropagResult::Failure);
        assert_eq!(d.min(), 5);
        for v in 1..5 {
            assert!(!d.contains(v));
        }
    }

    #[test]
    fn test_domain_update_min_above_max_returns_failure() {
        let mut d = Domain::from_range(1, 5);
        let result = d.update_min(10);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_domain_update_max_removes_values_above_new_max() {
        let mut d = Domain::from_range(1, 9);
        let result = d.update_max(5);
        assert_ne!(result, PropagResult::Failure);
        assert_eq!(d.max(), 5);
        for v in 6..=9 {
            assert!(!d.contains(v));
        }
    }

    #[test]
    fn test_domain_update_max_below_min_returns_failure() {
        let mut d = Domain::from_range(5, 9);
        let result = d.update_max(2);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_domain_is_fixed_when_singleton() {
        let d = Domain::from_values(&[42]);
        assert!(d.is_fixed());
    }

    #[test]
    fn test_domain_is_not_fixed_when_multiple_values() {
        let d = Domain::from_range(1, 3);
        assert!(!d.is_fixed());
    }

    #[test]
    fn test_domain_is_empty_after_all_values_removed() {
        let mut d = Domain::from_values(&[1]);
        d.remove(1);
        assert!(d.is_empty());
    }

    #[test]
    fn test_domain_propagresult_combine_failure_dominates() {
        assert_eq!(
            PropagResult::Failure.combine(PropagResult::Changed),
            PropagResult::Failure
        );
        assert_eq!(
            PropagResult::NoChange.combine(PropagResult::Failure),
            PropagResult::Failure
        );
    }

    #[test]
    fn test_domain_propagresult_combine_changed_over_nochange() {
        assert_eq!(
            PropagResult::Changed.combine(PropagResult::NoChange),
            PropagResult::Changed
        );
    }

    #[test]
    fn test_domain_arithmetic_at_i64_extremes_does_not_overflow() {
        // AGENT.md Feature 1: "integer overflow in domain arithmetic → checked ops, Failure".
        // Universe hugging i64::MAX: every probe with far-away values must be
        // answered with NoChange/Failure, never a panic or wrap-around.
        let mut hi = Domain::from_range(i64::MAX - 3, i64::MAX);
        assert_eq!(hi.size(), 4);
        assert_eq!(hi.max(), i64::MAX);
        assert!(!hi.contains(i64::MIN));
        assert_eq!(hi.remove(i64::MIN), PropagResult::NoChange);
        assert_eq!(hi.update_min(i64::MIN), PropagResult::NoChange);
        assert_eq!(hi.update_max(i64::MAX), PropagResult::NoChange);
        assert_eq!(hi.update_min(i64::MAX), PropagResult::Changed);
        assert!(hi.is_fixed());
        assert_eq!(hi.value(), i64::MAX);
        assert_eq!(hi.update_max(i64::MIN), PropagResult::Failure);
        assert!(hi.is_empty());

        // Universe hugging i64::MIN.
        let mut lo = Domain::from_range(i64::MIN, i64::MIN + 3);
        assert_eq!(lo.size(), 4);
        assert_eq!(lo.min(), i64::MIN);
        assert!(!lo.contains(i64::MAX));
        assert_eq!(lo.remove(i64::MAX), PropagResult::NoChange);
        assert_eq!(lo.assign(i64::MAX), PropagResult::Failure);
        assert!(lo.is_empty());

        // Once empty, bound updates keep reporting Failure (no resurrection).
        assert_eq!(lo.update_min(i64::MIN), PropagResult::Failure);
        assert_eq!(lo.update_max(i64::MAX), PropagResult::Failure);
    }

    #[test]
    fn test_domain_update_bounds_on_empty_domain_returns_failure() {
        // AGENT.md Feature 1: "empty domain during propagation → Failure (no panic)".
        let mut d = Domain::from_values(&[5]);
        assert_eq!(d.remove(5), PropagResult::Failure);
        assert!(d.is_empty());
        assert_eq!(d.update_min(0), PropagResult::Failure);
        assert_eq!(d.update_max(10), PropagResult::Failure);
        assert_eq!(d.assign(5), PropagResult::Failure);
        // `remove` is documented as "NoChange if val wasn't present", so on an
        // empty domain it reports NoChange rather than Failure (unlike the
        // bound updates above). Pin that so any change is deliberate.
        assert_eq!(d.remove(5), PropagResult::NoChange);
        assert!(!d.contains(5));
        assert_eq!(d.size(), 0);
    }

    #[test]
    fn test_domain_negative_range_works() {
        let d = Domain::from_range(-5, 5);
        assert!(d.contains(-5));
        assert!(d.contains(0));
        assert!(d.contains(5));
        assert_eq!(d.size(), 11);
    }
}

#[cfg(test)]
mod construction_and_value_tests {
    use super::*;

    #[test]
    fn test_domain_from_range_full_i64_is_empty_and_does_not_panic() {
        let d = Domain::from_range(i64::MIN, i64::MAX);
        assert!(d.is_empty());
        assert_eq!(d.size(), 0);
        assert!(!d.contains(0));
        assert!(Domain::try_from_range(i64::MIN, i64::MAX).is_none());
    }

    #[test]
    fn test_domain_from_values_wide_sparse_is_discrete() {
        // The span exceeds MAX_DOMAIN_WIDTH, so no Bitset can hold it: Auto
        // stores the two values discretely.
        let d = Domain::from_values(&[0, 1_000_000_000_000]);
        assert_eq!(d.storage(), DomainStorage::Discrete);
        assert_eq!(d.iter().collect::<Vec<_>>(), [0, 1_000_000_000_000]);
        assert!(d.contains(0));
        assert!(!d.contains(1));
    }

    #[test]
    fn test_domain_from_values_too_many_and_too_wide_is_empty() {
        // Fits neither storage: > MAX_DISCRETE_CARDINALITY distinct values
        // spread over more than MAX_DOMAIN_WIDTH.
        let n = MAX_DISCRETE_CARDINALITY as i64 + 1;
        let vals: Vec<i64> = (0..n).map(|i| i * 64).collect();
        assert!(Domain::try_from_values(&vals).is_none());
        let d = Domain::from_values(&vals);
        assert!(d.is_empty());
        assert!(!d.contains(0));
    }

    #[test]
    fn test_domain_max_width_boundary() {
        let hi = i64::try_from(MAX_DOMAIN_WIDTH).unwrap();
        assert!(Domain::try_from_range(0, hi - 1).is_some()); // exactly cap
        assert!(Domain::try_from_range(0, hi).is_none()); // cap + 1
        assert!(Domain::try_from_range(5, 1).is_some_and(|d| d.is_empty()));
    }

    #[test]
    fn test_domain_eq_has_value_semantics() {
        let a = Domain::from_values(&[2, 3]);
        let mut b = Domain::from_range(0, 10);
        assert_ne!(a, b);
        assert_eq!(b.update_min(2), PropagResult::Changed);
        assert_eq!(b.update_max(3), PropagResult::Changed);
        assert_eq!(a, b); // same values, different offset/width
        assert_eq!(Domain::from_range(5, 1), Domain::from_values(&[]));
    }

    #[test]
    fn test_domain_clone_is_independent_and_equal() {
        let mut a = Domain::from_range(0, 300);
        let b = a.clone();
        assert_eq!(a, b);
        a.remove(7);
        assert_ne!(a, b);
        assert!(b.contains(7));
    }

    #[test]
    fn test_domain_restore_from_copies_everything() {
        let a = Domain::from_range(-70, 70);
        let b = a.clone();
        assert_eq!(b.update_min_shared(-5), PropagResult::Changed);
        assert_eq!(b.remove_shared(0), PropagResult::Changed);
        b.restore_from(&a);
        assert_eq!(a, b);
        assert_eq!(b.min(), -70);
        assert_eq!(b.size(), 141);
    }

    #[test]
    fn test_domain_serde_roundtrip_recomputes_cache() {
        let mut d = Domain::from_range(-100, 400);
        d.remove(-100);
        d.remove(400);
        d.remove(0);
        let json = serde_json::to_string(&d).unwrap();
        let back: Domain = serde_json::from_str(&json).unwrap();
        assert_eq!(d, back);
        assert_eq!(back.min(), -99);
        assert_eq!(back.max(), 399);
        assert_eq!(back.size(), 498);
        assert!(
            !json.contains("size"),
            "cache must not be serialised: {json}"
        );
    }

    #[test]
    fn test_domain_next_prev_value_basic() {
        let d = Domain::from_values(&[-3, 0, 5, 70, 200]);
        assert_eq!(d.next_value(i64::MIN), Some(-3));
        assert_eq!(d.next_value(-3), Some(-3));
        assert_eq!(d.next_value(-2), Some(0));
        assert_eq!(d.next_value(6), Some(70));
        assert_eq!(d.next_value(71), Some(200));
        assert_eq!(d.next_value(200), Some(200));
        assert_eq!(d.next_value(201), None);
        assert_eq!(d.next_value(i64::MAX), None);
        assert_eq!(d.prev_value(i64::MAX), Some(200));
        assert_eq!(d.prev_value(199), Some(70));
        assert_eq!(d.prev_value(69), Some(5));
        assert_eq!(d.prev_value(-1), Some(-3));
        assert_eq!(d.prev_value(-3), Some(-3));
        assert_eq!(d.prev_value(-4), None);
        assert_eq!(d.prev_value(i64::MIN), None);
    }

    #[test]
    fn test_domain_next_prev_value_empty_and_extremes() {
        let e = Domain::from_values(&[]);
        assert_eq!(e.next_value(0), None);
        assert_eq!(e.prev_value(0), None);
        let mut d = Domain::from_range(0, 9);
        d.remove(3);
        d.remove(4);
        assert_eq!(d.next_value(3), Some(5));
        assert_eq!(d.prev_value(4), Some(2));
        let x = Domain::from_values(&[i64::MAX - 1, i64::MAX]);
        assert_eq!(x.next_value(i64::MAX), Some(i64::MAX));
        assert_eq!(x.prev_value(i64::MAX - 1), Some(i64::MAX - 1));
        let y = Domain::from_values(&[i64::MIN, i64::MIN + 2]);
        assert_eq!(y.next_value(i64::MIN + 1), Some(i64::MIN + 2));
        assert_eq!(y.prev_value(i64::MIN + 1), Some(i64::MIN));
        // Walking the values with next_value matches iter().
        let mut walked = Vec::new();
        let mut v = d.next_value(i64::MIN);
        while let Some(x) = v {
            walked.push(x);
            v = x.checked_add(1).and_then(|n| d.next_value(n));
        }
        assert_eq!(walked, d.iter().collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod storage_tests {
    use super::*;
    use crate::variables::VariableStore;
    use crate::{CopyingStateManager, SolveStatus, Solver, StateManager, TrailingStateManager};
    use std::collections::BTreeSet;

    const ALL: [DomainStorage; 3] = [
        DomainStorage::Bitset,
        DomainStorage::Discrete,
        DomainStorage::Auto,
    ];

    fn values(d: &Domain) -> Vec<i64> {
        d.iter().collect()
    }

    fn discrete(vals: &[i64]) -> Domain {
        Domain::try_from_values_with_storage(vals, DomainStorage::Discrete).unwrap()
    }

    #[test]
    fn auto_keeps_ranges_and_dense_sets_as_bitsets() {
        // Ranges never become Discrete, whatever their width.
        for (lo, hi) in [
            (0, 0),
            (0, 255),
            (0, 256),
            (-5, 1 << 20),
            (0, (1 << 24) - 1),
        ] {
            assert_eq!(Domain::from_range(lo, hi).storage(), DomainStorage::Bitset);
            let iv = Domain::try_from_intervals_with_storage(&[(lo, hi)], DomainStorage::Auto);
            assert_eq!(iv.unwrap().storage(), DomainStorage::Bitset);
        }
        // Small span: always inline Bitset, even if sparse.
        assert_eq!(
            Domain::from_values(&[0, 255]).storage(),
            DomainStorage::Bitset
        );
        // Density 1/64 is still a Bitset (5 words vs 5 + 1).
        let every64: Vec<i64> = (0..5).map(|i| i * 64).collect();
        assert_eq!(
            Domain::from_values(&every64).storage(),
            DomainStorage::Bitset
        );
        // Sparser: Discrete.
        assert_eq!(
            Domain::from_values(&[0, 1_000]).storage(),
            DomainStorage::Discrete
        );
        // Many duplicates of a sparse set: the Bitset fast path converts.
        let dup: Vec<i64> = std::iter::repeat_n([0, 100_000], 4_000).flatten().collect();
        let d = Domain::from_values(&dup);
        assert_eq!(d.storage(), DomainStorage::Discrete);
        assert_eq!(values(&d), [0, 100_000]);
        // More distinct values than a Discrete may hold, narrow span: Bitset.
        let n = MAX_DISCRETE_CARDINALITY as i64 + 1;
        let d = Domain::try_from_intervals_with_storage(&[(0, n - 1)], DomainStorage::Discrete);
        assert!(d.is_none());
        let d = Domain::try_from_intervals_with_storage(&[(0, n - 1)], DomainStorage::Auto);
        assert_eq!(d.unwrap().storage(), DomainStorage::Bitset);
    }

    #[test]
    fn dense_wire_format_is_stable() {
        // The plain `{bits, offset}` encoding a Bitset domain must produce.
        #[derive(serde::Serialize)]
        struct BitsOffset {
            bits: Vec<u64>,
            offset: i64,
        }
        let mut cases = vec![
            (
                Domain::from_values(&[1, 3, 5, 7]),
                "{\"bits\":[85],\"offset\":1}",
            ),
            (Domain::from_range(5, 1), "{\"bits\":[],\"offset\":5}"),
            (Domain::from_values(&[]), "{\"bits\":[],\"offset\":0}"),
        ];
        let mut wide = Domain::from_range(-100, 400);
        wide.remove(0);
        cases.push((wide, ""));
        for (d, expected) in &cases {
            assert_eq!(d.storage(), DomainStorage::Bitset);
            let plain = BitsOffset {
                bits: d.bits.iter().map(|w| w.load(Relaxed)).collect(),
                offset: d.offset,
            };
            let json = serde_json::to_string(d).unwrap();
            assert_eq!(json, serde_json::to_string(&plain).unwrap());
            if !expected.is_empty() {
                assert_eq!(&json, expected);
            }
            assert_eq!(
                bincode::serialize(d).unwrap(),
                bincode::serialize(&plain).unwrap()
            );
            let back: Domain = bincode::deserialize(&bincode::serialize(&plain).unwrap()).unwrap();
            assert_eq!(&back, d);
            assert_eq!(back.storage(), DomainStorage::Bitset);
        }
    }

    #[test]
    fn discrete_wire_round_trips_in_json_and_bincode() {
        let mut d = discrete(&[i64::MIN, -17, 0, 1 << 40, i64::MAX]);
        assert_eq!(d.remove(-17), PropagResult::Changed);
        let json = serde_json::to_string(&d).unwrap();
        let from_json: Domain = serde_json::from_str(&json).unwrap();
        let from_bin: Domain = bincode::deserialize(&bincode::serialize(&d).unwrap()).unwrap();
        for back in [from_json, from_bin] {
            assert_eq!(back, d);
            assert_eq!(back.storage(), DomainStorage::Discrete);
            assert_eq!(back.min(), i64::MIN);
            assert_eq!(back.max(), i64::MAX);
            assert_eq!(back.size(), 4);
            // The universe survives: a removed value can come back.
            assert_eq!(back.insert_shared(-17), PropagResult::Changed);
            assert_eq!(back.insert_shared(-16), PropagResult::Failure);
        }
        // Empty Discrete (forced) round-trips too.
        let e = Domain::try_from_values_with_storage(&[], DomainStorage::Discrete).unwrap();
        let back: Domain = serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert!(back.is_empty());
        assert_eq!(back.storage(), DomainStorage::Discrete);
    }

    #[test]
    fn malformed_wire_input_is_rejected() {
        let tag = DISCRETE_WIRE_TAG;
        let off = DISCRETE_WIRE_OFFSET;
        let bad = [
            // Payload length disagrees with the count.
            serde_json::json!({"bits": [tag, 1, 7, 1, 0], "offset": off}),
            serde_json::json!({"bits": [tag, 2, 7, 9], "offset": off}),
            // Count above the cap.
            serde_json::json!({"bits": [tag, MAX_DISCRETE_CARDINALITY + 1], "offset": off}),
            // Not strictly increasing.
            serde_json::json!({"bits": [tag, 2, 9, 7, 3], "offset": off}),
            serde_json::json!({"bits": [tag, 2, 7, 7, 3], "offset": off}),
            // Activity bit past the universe.
            serde_json::json!({"bits": [tag, 2, 7, 9, 4], "offset": off}),
            // Dense: active bit past i64::MAX (also: the tag at a wrong offset
            // is just dense garbage).
            serde_json::json!({"bits": [2], "offset": off}),
            serde_json::json!({"bits": [0, 1], "offset": i64::MAX - 63}),
        ];
        for b in bad {
            assert!(serde_json::from_value::<Domain>(b.clone()).is_err(), "{b}");
        }
        // Dense wider than MAX_DOMAIN_WIDTH.
        let words = vec![0u64; (MAX_DOMAIN_WIDTH / 64) as usize + 1];
        let wide = serde_json::json!({"bits": words, "offset": 0});
        assert!(serde_json::from_value::<Domain>(wide).is_err());
        // Valid edge: a single value at i64::MAX.
        let ok: Domain =
            serde_json::from_value(serde_json::json!({"bits": [1], "offset": off})).unwrap();
        assert_eq!(values(&ok), [i64::MAX]);
    }

    #[test]
    fn untrusted_length_prefix_does_not_allocate() {
        // bincode: Vec length prefix u64::MAX / 2^40, then nothing. Must fail
        // fast without reserving terabytes.
        for len in [u64::MAX, 1 << 40, MAX_WIRE_WORDS as u64 + 1] {
            let mut bytes = len.to_le_bytes().to_vec();
            bytes.extend([0u8; 16]);
            assert!(bincode::deserialize::<Domain>(&bytes).is_err());
        }
        // Announced length within the cap but data truncated: error, and the
        // buffer only grows with words actually read.
        let mut bytes = (MAX_WIRE_WORDS as u64).to_le_bytes().to_vec();
        bytes.extend(7u64.to_le_bytes());
        assert!(bincode::deserialize::<Domain>(&bytes).is_err());
    }

    #[test]
    fn exact_extreme_values_and_absent_cutoffs() {
        let input = &[i64::MAX, 1_000_000_000_000, -7, i64::MIN, 42, -7];
        assert!(Domain::try_from_values_with_storage(input, DomainStorage::Bitset).is_none());
        for storage in [DomainStorage::Discrete, DomainStorage::Auto] {
            let mut d = Domain::try_from_values_with_storage(input, storage).unwrap();
            assert_eq!(d.storage(), DomainStorage::Discrete);
            assert_eq!(values(&d), [i64::MIN, -7, 42, 1_000_000_000_000, i64::MAX]);
            assert_eq!(d.size(), 5);
            assert_eq!(d.next_value(i64::MIN + 1), Some(-7));
            assert_eq!(d.prev_value(i64::MAX - 1), Some(1_000_000_000_000));
            assert_eq!(d.next_value(43), Some(1_000_000_000_000));
            assert_eq!(d.prev_value(41), Some(-7));
            // Bound updates landing in holes of the universe.
            assert_eq!(d.update_min(-6), PropagResult::Changed);
            assert_eq!(d.min(), 42);
            assert_eq!(d.update_max(999_999_999_999), PropagResult::Changed);
            assert_eq!(d.value(), 42);
            assert_eq!(d.remove(0), PropagResult::NoChange);
            assert_eq!(d.assign(0), PropagResult::Failure);
            assert!(d.is_empty());
            assert_eq!(d.update_min(0), PropagResult::Failure);
        }
    }

    #[test]
    fn union_across_words_and_at_signed_limits() {
        let input = &[
            (-10, -5),
            (0, 130),
            (62, 140),
            (-5, -2),
            (-1, 0),
            (200, 201),
            (5, 1),
        ];
        let wanted: Vec<i64> = (-10..=140).chain(200..=201).collect();
        let built: Vec<Domain> = ALL
            .iter()
            .map(|&s| Domain::try_from_intervals_with_storage(input, s).unwrap())
            .collect();
        for (d, &s) in built.iter().zip(&ALL) {
            assert_eq!(values(d), wanted);
            assert_eq!(d.size(), wanted.len());
            assert!(!d.contains(141));
            assert_eq!(d.next_value(142), Some(200));
            assert_eq!(d.prev_value(199), Some(140));
            if s != DomainStorage::Auto {
                assert_eq!(d.storage(), s);
            }
            // Same set as the value-list constructor.
            assert_eq!(
                d,
                &Domain::try_from_values_with_storage(&wanted, s).unwrap()
            );
        }
        assert_eq!(built[0], built[1]);
        assert_eq!(built[2].storage(), DomainStorage::Bitset);
        let extreme = [
            (i64::MIN, i64::MIN + 1),
            (i64::MAX - 1, i64::MAX),
            (i64::MAX, i64::MAX),
        ];
        let d = Domain::try_from_intervals_with_storage(&extreme, DomainStorage::Auto).unwrap();
        assert_eq!(d.storage(), DomainStorage::Discrete);
        assert_eq!(values(&d), [i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]);
        // Adjacent intervals at i64::MAX merge without overflow.
        let d = Domain::try_from_intervals_with_storage(
            &[(i64::MAX - 3, i64::MAX - 2), (i64::MAX - 1, i64::MAX)],
            DomainStorage::Bitset,
        )
        .unwrap();
        assert_eq!(values(&d), (i64::MAX - 3..=i64::MAX).collect::<Vec<_>>());
    }

    #[test]
    fn oversized_requests_are_rejected_without_expanding() {
        let full = [(i64::MIN, i64::MAX)];
        for s in ALL {
            assert!(Domain::try_from_intervals_with_storage(&full, s).is_none());
            assert!(Domain::try_from_intervals_with_storage(&[], s)
                .unwrap()
                .is_empty());
            assert!(Domain::try_from_intervals_with_storage(&[(3, 2)], s)
                .unwrap()
                .is_empty());
        }
        // Exactly at the Discrete cap: accepted; one more: rejected.
        let cap = MAX_DISCRETE_CARDINALITY as i64;
        let at_cap = [(0, cap / 2 - 1), (1 << 40, (1 << 40) + cap / 2 - 1)];
        let d = Domain::try_from_intervals_with_storage(&at_cap, DomainStorage::Auto).unwrap();
        assert_eq!(d.storage(), DomainStorage::Discrete);
        assert_eq!(d.size(), MAX_DISCRETE_CARDINALITY);
        let over = [(0, cap / 2), (1 << 40, (1 << 40) + cap / 2 - 1)];
        assert!(Domain::try_from_intervals_with_storage(&over, DomainStorage::Auto).is_none());
    }

    #[test]
    fn insertion_respects_the_explicit_universe() {
        let mut d = discrete(&[-1, 500, 3002]);
        assert_eq!(d.remove(500), PropagResult::Changed);
        assert_eq!(d.insert_shared(499), PropagResult::Failure);
        assert_eq!(values(&d), [-1, 3002]);
        assert_eq!(d.insert_shared(500), PropagResult::Changed);
        assert_eq!(values(&d), [-1, 500, 3002]);
        assert_eq!(d.insert_shared(500), PropagResult::NoChange);
    }

    #[test]
    fn clones_snapshots_and_empty_like_share_the_universe() {
        let d = discrete(&[1, 1 << 50, 1 << 60]);
        let c = d.clone();
        let e = Domain::empty_like(&d);
        let (Some(a), Some(b), Some(x)) = (&d.universe, &c.universe, &e.universe) else {
            panic!("expected discrete universes");
        };
        assert!(Arc::ptr_eq(a, b) && Arc::ptr_eq(a, x));
        assert!(e.is_empty());
        assert_eq!(e.insert_shared(1 << 50), PropagResult::Changed);
        assert_eq!(values(&e), [1 << 50]);
        // restore_from copies only activity words.
        c.remove_shared(1);
        c.restore_from(&d);
        assert_eq!(c, d);
    }

    fn state_restoration<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut st = VariableStore::<S>::new();
        let x = st.add_int_var(discrete(&[i64::MIN, -9, 41, i64::MAX]));
        let initial_stamp = st.var_stamp(x);
        sm.push();
        assert_eq!(
            st.get_int_var_mut(x).update_min(0, &mut sm),
            PropagResult::Changed
        );
        let level1_stamp = st.var_stamp(x);
        assert_ne!(level1_stamp, initial_stamp);
        sm.push();
        assert_eq!(
            st.get_int_var_mut(x).assign(17, &mut sm),
            PropagResult::Failure
        );
        let failed_stamp = st.var_stamp(x);
        sm.pop();
        assert_eq!(values(st.get_int_var(x).domain()), [41, i64::MAX]);
        assert_ne!(failed_stamp, st.var_stamp(x));
        sm.push();
        assert_eq!(
            st.get_int_var_mut(x).remove(i64::MAX, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(st.get_int_var(x).domain().value(), 41);
        sm.pop();
        sm.pop();
        assert_eq!(
            values(st.get_int_var(x).domain()),
            [i64::MIN, -9, 41, i64::MAX]
        );
        assert_ne!(initial_stamp, st.var_stamp(x));
        let d = st.get_int_var(x).domain();
        assert_eq!(d.storage(), DomainStorage::Discrete);
        assert_eq!((d.min(), d.max(), d.size()), (i64::MIN, i64::MAX, 4));
    }

    #[test]
    fn insert_outside_lazy_bounds_clears_stale_bits() {
        for d in [
            Domain::from_range(0, 200),
            discrete(&[-500, 0, 7, 9, 60, 150, 199, 900]),
        ] {
            let all: Vec<i64> = d.iter().collect();
            assert_eq!(d.update_min_shared(150), PropagResult::Changed);
            assert_eq!(d.update_max_shared(160), PropagResult::Changed);
            assert_eq!(d.insert_shared(0), PropagResult::Changed);
            assert_eq!(d.insert_shared(199), PropagResult::Changed);
            let want: Vec<i64> = all
                .iter()
                .copied()
                .filter(|&v| v == 0 || v == 199 || (150..=160).contains(&v))
                .collect();
            assert_eq!(values(&d), want);
            assert_eq!(d.size(), want.len());
            assert_eq!(d.assign_shared(0), PropagResult::Changed);
            assert_eq!(d.insert_shared(199), PropagResult::Changed);
            assert_eq!(values(&d), [0, 199]);
            let _ = d.remove_shared(0);
            let _ = d.remove_shared(199);
            assert!(d.is_empty());
            assert_eq!(d.insert_shared(150), PropagResult::Changed);
            assert_eq!(values(&d), [150]);
        }
    }

    #[test]
    fn both_state_managers_restore_wide_sparse_values_and_stamps() {
        state_restoration::<TrailingStateManager>();
        state_restoration::<CopyingStateManager>();
    }

    #[test]
    fn solver_enumerates_actual_i64_values_not_ranks() {
        let expected = [i64::MIN, -2, 7, 1_000_000_000_000, i64::MAX];
        let mut s = Solver::<TrailingStateManager>::new();
        let x = s.add_int_var(discrete(&expected));
        let mut actual = Vec::new();
        let result = s.solve_all(|sol| actual.push(sol[&x]));
        assert_eq!(result.status, SolveStatus::Sat);
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn set_var_over_a_discrete_universe() {
        let mut sm = TrailingStateManager::new();
        let mut st = VariableStore::<TrailingStateManager>::new();
        let s = st.add_set_var(Domain::from_values(&[-(1 << 40), 3, 1 << 40]));
        sm.push();
        let sv = st.get_set_var_mut(s);
        assert_eq!(sv.include(1 << 40, &mut sm), PropagResult::Changed);
        assert_eq!(sv.include(4, &mut sm), PropagResult::Failure);
        sm.pop();
        assert!(st.get_set_var(s).lower_bound().is_empty());
    }

    /// One step of a seeded mutation walk, run on Bitset, Discrete and a
    /// `BTreeSet` model; results and contents must agree.
    #[test]
    fn storage_modes_match_a_set_model_for_seeded_mutation_walks() {
        let mut state = 0x7d3b_f013_cb91_c531u64;
        let mut draw = |m: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % m
        };
        for case in 0..128 {
            let n = 1 + draw(300) as usize;
            let span = [16, 300, 1100, 5000][case % 4];
            let input: Vec<i64> = (0..n)
                .map(|_| draw(span) as i64 - span as i64 / 2)
                .collect();
            let fresh = |s| Domain::try_from_values_with_storage(&input, s).unwrap();
            let mut reference: BTreeSet<i64> = input.iter().copied().collect();
            let (mut dense, mut sparse) =
                (fresh(DomainStorage::Bitset), fresh(DomainStorage::Discrete));
            for _ in 0..80 {
                if reference.is_empty() {
                    dense = fresh(DomainStorage::Bitset);
                    sparse = fresh(DomainStorage::Discrete);
                    reference = input.iter().copied().collect();
                }
                let x = draw(span + 100) as i64 - (span as i64 + 100) / 2;
                let op = draw(10);
                let before = reference.len();
                let run = |d: &mut Domain| match op {
                    0..=4 => d.remove(x),
                    5 => d.update_min(x),
                    6 => d.update_max(x),
                    7 => d.assign(x),
                    _ => PropagResult::NoChange,
                };
                let (a, b) = (run(&mut dense), run(&mut sparse));
                match op {
                    0..=4 => {
                        reference.remove(&x);
                    }
                    5 => reference.retain(|&v| v >= x),
                    6 => reference.retain(|&v| v <= x),
                    7 => reference.retain(|&v| v == x),
                    _ => {}
                }
                let expected = if reference.is_empty() {
                    PropagResult::Failure
                } else if before != reference.len() {
                    PropagResult::Changed
                } else {
                    PropagResult::NoChange
                };
                assert_eq!((a, b), (expected, expected), "op {op} x {x}");
                for d in [&dense, &sparse] {
                    assert!(d.iter().eq(reference.iter().copied()));
                    assert_eq!(d.size(), reference.len());
                    if let (Some(&lo), Some(&hi)) = (reference.first(), reference.last()) {
                        assert_eq!((d.min(), d.max()), (lo, hi));
                    }
                    assert_eq!(d.next_value(x), reference.range(x..).next().copied());
                    assert_eq!(d.prev_value(x), reference.range(..=x).next_back().copied());
                    assert_eq!(d.contains(x), reference.contains(&x));
                }
                assert_eq!(dense, sparse);
            }
        }
    }
}

#[cfg(test)]
mod debug_format_tests {
    use super::*;

    #[test]
    fn debug_is_compact_for_huge_discrete_universes() {
        let vals: Vec<i64> = (0..100_000).map(|i| i * 1_000_000).collect();
        let d = Domain::try_from_values_with_storage(&vals, DomainStorage::Discrete).unwrap();
        let s = format!("{d:?}");
        assert!(s.len() < 400, "{s}");
        assert!(s.contains("Discrete") && s.contains("size: 100000") && s.contains("truncated"));
        let e = format!("{:?}", Domain::from_values(&[]));
        assert!(e.contains("size: 0") && !e.contains("min"), "{e}");
    }
}

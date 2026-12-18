// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! State management: trailing (undo-log) and copy-based (snapshot) implementations.
//! See specs.md § Feature 1 — StateManager.
//! Unit tests: #[cfg(test)] at bottom of this file.
//! Property-based tests: tests/proptest_state.rs
//!
//! # Reversible storage design (zero `unsafe`)
//!
//! Every reversible cell is a **shared, interior-mutable allocation** that the
//! variable (or `Reversible*` handle) and the state manager co-own through an
//! `Arc`. Nothing in this crate stores a raw pointer, so dropping a cell, a
//! `VariableStore`, or the manager — in any order — is always memory safe:
//! a manager that still refers to a dropped variable's cell merely keeps that
//! cell alive until the manager itself is dropped.
//!
//! * **Primitives** (`ReversibleInt/Bool/Usize`) are `Arc<AtomicI64>`,
//!   `Arc<AtomicBool>`, `Arc<AtomicUsize>`. `get(&self)` is a `Relaxed` load,
//!   `set(.., &mut S)` is a `Relaxed` store that first records
//!   `(Arc clone, old value)` on the trail — at most once per level thanks to
//!   the per-cell level stamp (MaxiCP "magic number").
//! * **Domains** (`IntVar`, `SetVar`, `SequenceVar`) are `Arc<Domain>`; the
//!   `Domain` type is itself built on `Relaxed` atomics (see `domain.rs`), so
//!   the variable can hand out `&Domain` for free and the manager can restore
//!   through the same `&Domain` on `pop()`. A domain is saved at most once
//!   per level (`RevDomain::stamp`).
//! * **Word arrays** ([`RevWords`]) are `Arc<[AtomicU64]>`. The trailing
//!   manager saves individual words (at most once per word per level, via a
//!   per-word stamp) in a flat `(cell slot, index, old word)` trail; the
//!   copying manager registers the whole array and snapshots it on `push()`.
//! * **Trailing**: the trail is a set of typed `Vec<(cell, old_value)>` stacks
//!   plus a `Vec<Checkpoint>` of their lengths at each `push()`. `pop()`
//!   unwinds each stack to its checkpoint, writing `old_value` back into the
//!   shared cell. O(#modifications) per level; a cell that is never touched at
//!   a level costs nothing.
//! * **Copying**: the manager keeps a registry (`Vec<Arc<..>>`) of every cell
//!   it has ever seen and, on `push()`, clones every registered value into a
//!   `Snapshot`; `pop()` writes the snapshot back. Domains are registered
//!   lazily on their first mutation above level 0 and existing snapshots are
//!   back-filled with the (still unmodified) current value.
//!
//! The concrete manager is recovered from the generic `S: StateManager` by a
//! `TypeId` check (`builtin`); after monomorphisation this folds to a constant
//! branch. A third-party `StateManager` therefore gets no domain reversibility
//! (only a `debug_assert!`): see the closed-world contract on
//! [`StateManager`] and specs.md open question 11.
//!
//! # References
//!
//! * Trailing with per-cell time stamps (a cell is trailed at most once per
//!   level): A. Aggoun, N. Beldiceanu, "Time stamps techniques for the
//!   trailed data in constraint logic programming systems", SPLT'90,
//!   Trégastel, 1990 (no online copy).
//! * Trailing versus copying: C. Schulte, "Comparing trailing and copying
//!   for constraint programming", ICLP 1999,
//!   <https://doi.org/10.7551/mitpress/4304.003.0027>.
//! * The state-manager interface (trailing and copying managers behind one
//!   trait, level tokens as the "magic number") follows MiniCP
//!   (L. Michel, P. Schaus, P. Van Hentenryck, "MiniCP: a lightweight solver
//!   for constraint programming", Mathematical Programming Computation
//!   13(1), 2021, <https://doi.org/10.1007/s12532-020-00190-7>) and MaxiCP
//!   (<https://github.com/aia-uclouvain/maxicp>).

use crate::domain::Domain;
pub use crate::rev::{RevSparseSet, RevTriPartition, RevWords};
use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// Trait for reversible (backtrackable) state.
/// Generic parameter used at compile time throughout the solver.
///
/// # Threading contract (single-threaded pair)
///
/// A state manager and the [`VariableStore`](crate::variables::VariableStore)
/// whose variables it trails form **one unit that must be driven from one
/// thread at a time**. Both types are `Send + Sync` (cells are `Relaxed`
/// atomics, so there is never undefined behaviour), and the whole pair may be
/// moved to another thread or shared read-only (`&store` + `&sm`) while
/// nobody mutates it. What is *not* supported is reading `&store` on one
/// thread while another thread mutates through `&mut sm` / `&mut store`
/// (e.g. a `push`/`pop` or a propagation): `Relaxed` atomics give no
/// ordering between the words, cache and size of a `Domain`, so such a
/// reader can observe a logically torn domain (e.g. a `size` that does not
/// match its bits). The borrow checker already prevents this for a single
/// `Solver`; it only matters if you split the pair across threads yourself.
/// Parallel search must give each worker its own `(sm, store)` pair (as the
/// portfolio strategy does with one `Solver` per thread).
///
/// # Closed-world contract: implement only via the built-ins
///
/// The trait is public, but **only [`TrailingStateManager`] and
/// [`CopyingStateManager`] give a working solver.** The reversible primitives
/// above (`ReversibleInt` / `Bool` / `Usize`) are all a manager exposes; the
/// variable domains themselves (`Arc<Domain>` cells) are saved and restored by
/// code inside yanju-core that recovers the concrete built-in manager from `S` by
/// a `TypeId` check. For any other `S` that check falls through:
///
/// - the solver compiles and runs, and [`push`](Self::push) /
///   [`pop`](Self::pop) restore every reversible primitive you trail;
/// - but **domain changes are not undone on `pop`**, so search after the first
///   backtrack works on over-pruned domains and silently misses solutions (or
///   reports `Unsat`);
/// - only a `debug_assert!` reports it, so release builds give no warning.
///
/// To change the backtracking behaviour, wrap or extend one of the built-in
/// managers rather than implementing this trait from scratch. Opening the
/// trait (e.g. a `save_domain`-style method so any manager can trail or copy
/// domain cells) is a possible future API change, recorded as specs.md open
/// question 11.
pub trait StateManager: Sized + Send + Sync + 'static {
    type ReversibleInt: ReversiblePrimitive<i64>;
    type ReversibleBool: ReversiblePrimitive<bool>;
    type ReversibleUsize: ReversiblePrimitive<usize>;

    fn push(&mut self);
    fn pop(&mut self);
    fn level(&self) -> usize;
    /// Identity of the open frame at `level` (`0..=self.level()`): minted
    /// when the frame was opened by `push` (level 0: when the manager was
    /// created), unchanged while it stays open, never reused after it is
    /// popped. `None` above the current level. Lets stateless code (a
    /// branching heuristic) cache facts that hold as long as a frame is
    /// open, e.g. "these variables are fixed": domains only shrink inside an
    /// open frame and its descendants.
    ///
    /// Default: `None` for every level (no tokens). Users degrade
    /// gracefully: `yanju_search::StaticOrder` then rescans from the first
    /// variable at every node, and [`QueueFixPoint`](crate::QueueFixPoint)
    /// revises every propagator at every fix-point. Both built-in managers
    /// implement it.
    fn frame_token(&self, level: usize) -> Option<u64> {
        let _ = level;
        None
    }

    fn make_reversible_int(&mut self, initial: i64) -> Self::ReversibleInt;
    fn make_reversible_bool(&mut self, initial: bool) -> Self::ReversibleBool;
    fn make_reversible_usize(&mut self, initial: usize) -> Self::ReversibleUsize;
}

/// A single primitive value that can be restored on backtrack.
pub trait ReversiblePrimitive<T: Copy>: Send + Sync {
    fn get(&self) -> T;
    fn set(&mut self, val: T, sm: &mut impl StateManager);
}

// ---- Shared plumbing ----------------------------------------------------

/// Global token source. Tokens are unique across all state managers in the
/// process, so a `stamp` stored in a variable can never accidentally match a
/// token minted by a different manager (or by the same manager at another
/// search level).
static TOKEN_SOURCE: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_token() -> u64 {
    TOKEN_SOURCE.fetch_add(1, Relaxed)
}

/// The two built-in state managers, recovered from the generic `S` by a
/// `TypeId` comparison. `S: StateManager` implies `S: 'static + Sized`, so
/// the coercion to `dyn Any` is always available; after monomorphisation the
/// comparison folds to a constant branch.
pub(crate) enum Builtin<'a> {
    Trailing(&'a mut TrailingStateManager),
    Copying(&'a mut CopyingStateManager),
    Other,
}

pub(crate) fn builtin<S: StateManager>(sm: &mut S) -> Builtin<'_> {
    let any: &mut dyn Any = sm;
    if any.is::<TrailingStateManager>() {
        any.downcast_mut::<TrailingStateManager>()
            .map_or(Builtin::Other, Builtin::Trailing)
    } else if any.is::<CopyingStateManager>() {
        any.downcast_mut::<CopyingStateManager>()
            .map_or(Builtin::Other, Builtin::Copying)
    } else {
        Builtin::Other
    }
}

/// Shared primitive cell: an atomic the handle and the manager co-own.
/// Sealed: implemented for the three atomics the `StateManager` trait needs.
pub(crate) trait PrimitiveCell: Send + Sync + 'static {
    type Value: Copy + PartialEq + Send + Sync + 'static;
    fn new(v: Self::Value) -> Self;
    fn load(&self) -> Self::Value;
    fn store(&self, v: Self::Value);
}

macro_rules! primitive_cell {
    ($atomic:ty, $value:ty) => {
        impl PrimitiveCell for $atomic {
            type Value = $value;
            #[inline]
            fn new(v: $value) -> Self {
                <$atomic>::new(v)
            }
            #[inline]
            fn load(&self) -> $value {
                self.load(Relaxed)
            }
            #[inline]
            fn store(&self, v: $value) {
                self.store(v, Relaxed)
            }
        }
    };
}

primitive_cell!(AtomicI64, i64);
primitive_cell!(AtomicBool, bool);
primitive_cell!(AtomicUsize, usize);

/// Trail entry / registry slot for a primitive: the shared cell plus the value
/// to write back on `pop()`.
struct Saved<C: PrimitiveCell> {
    cell: Arc<C>,
    old: C::Value,
}

/// Trail entry for a domain cell.
///
/// The old bitset words live in the manager's flat `trail_words` arena
/// starting at `words_start` (the entry's words run to the next entry's
/// start, or to the end of the arena), so saving a domain is a `memcpy` into
/// an amortised buffer instead of a `Domain` clone (no per-save heap
/// allocation for domains wider than 256 values).
struct SavedDomain {
    cell: Arc<Domain>,
    /// [`BOUNDS_ONLY`] for an entry of [`RevDomain::save_bounds`] (no words).
    words_start: usize,
    min: i64,
    max: i64,
    size: usize,
}

/// `words_start` of a bounds-only trail entry.
const BOUNDS_ONLY: usize = usize::MAX;

/// Crate-private reversible domain container used by the variable types.
///
/// Reversibility contract: callers must call [`RevDomain::save`] *before*
/// mutating the payload through the returned `&Domain` (using the
/// `*_shared` operations). Saving is deduplicated per search level through
/// `stamp`, so repeated saves at one level are free.
pub(crate) struct RevDomain {
    cell: Arc<Domain>,
    /// Copying manager: token of the level that registered the cell.
    /// Trailing manager: `token << 1 | full` of the last save, so a full save
    /// and a bounds-only save at one level are both deduplicated without a
    /// second field (the variable stores are scanned by stateless
    /// propagators; every byte of `IntVar` counts).
    stamp: u64,
}

impl RevDomain {
    pub(crate) fn new(value: Domain) -> Self {
        RevDomain {
            cell: Arc::new(value),
            stamp: 0,
        }
    }

    pub(crate) fn get(&self) -> &Domain {
        &self.cell
    }

    /// Direct mutable access WITHOUT recording anything on the trail. Only
    /// for irreversible edits during model construction: `None` once a state
    /// manager has taken a reference to the cell (i.e. after the first
    /// mutation above level 0).
    pub(crate) fn get_mut_untrailed(&mut self) -> Option<&mut Domain> {
        Arc::get_mut(&mut self.cell)
    }

    /// Record the current value so that the next `pop()` restores it, then
    /// hand out shared access for a `*_shared` mutation.
    pub(crate) fn save<S: StateManager>(&mut self, sm: &mut S) -> &Domain {
        match builtin(sm) {
            Builtin::Trailing(t) => t.save_domain(&self.cell, &mut self.stamp),
            Builtin::Copying(c) => c.register_domain(&self.cell, &mut self.stamp),
            Builtin::Other => {
                debug_assert!(
                    false,
                    "unsupported StateManager: only TrailingStateManager and \
                     CopyingStateManager can restore variable domains"
                );
            }
        }
        &self.cell
    }

    /// Like [`save`](Self::save), for a mutation that only moves the bounds
    /// (`update_min`, `update_max`, `assign`: no word is written under lazy
    /// bounds): the trailing manager records only `(min, max, size)`. Any
    /// later word write at the same level goes through `save`, whose full
    /// entry is unwound before this one.
    pub(crate) fn save_bounds<S: StateManager>(&mut self, sm: &mut S) -> &Domain {
        match builtin(sm) {
            Builtin::Trailing(t) => t.save_domain_bounds(&self.cell, &mut self.stamp),
            Builtin::Copying(c) => c.register_domain(&self.cell, &mut self.stamp),
            Builtin::Other => {
                debug_assert!(
                    false,
                    "unsupported StateManager: only TrailingStateManager and \
                     CopyingStateManager can restore variable domains"
                );
            }
        }
        &self.cell
    }
}

/// Trail entry for one word of a [`RevWords`]: `cell` indexes
/// `TrailingStateManager::trail_word_cells`.
#[derive(Clone, Copy)]
struct SavedWord {
    cell: u32,
    index: u32,
    old: u64,
}

// ---- Trailing -----------------------------------------------------------

macro_rules! trailing_primitive {
    ($name:ident, $atomic:ty, $value:ty, $trail:ident) => {
        #[doc = concat!("Reversible `", stringify!($value), "` backed by the trailing state manager.")]
        pub struct $name {
            cell: Arc<$atomic>,
            /// Level token at which this cell was last trailed.
            stamp: u64,
        }

        impl ReversiblePrimitive<$value> for $name {
            #[inline]
            fn get(&self) -> $value {
                PrimitiveCell::load(&*self.cell)
            }

            fn set(&mut self, val: $value, sm: &mut impl StateManager) {
                let old = self.get();
                if old == val {
                    return;
                }
                if let Builtin::Trailing(t) = builtin(sm) {
                    if t.level > 0 && self.stamp != t.token {
                        self.stamp = t.token;
                        t.$trail.push(Saved {
                            cell: Arc::clone(&self.cell),
                            old,
                        });
                    }
                } else {
                    debug_assert!(
                        false,
                        concat!(stringify!($name), " used with a foreign StateManager")
                    );
                }
                PrimitiveCell::store(&*self.cell, val);
            }
        }
    };
}

trailing_primitive!(TrailingReversibleInt, AtomicI64, i64, trail_int);
trailing_primitive!(TrailingReversibleBool, AtomicBool, bool, trail_bool);
trailing_primitive!(TrailingReversibleUsize, AtomicUsize, usize, trail_usize);

/// Trail lengths recorded at `push()` time.
#[derive(Clone, Copy)]
struct Checkpoint {
    ints: usize,
    bools: usize,
    usizes: usize,
    domains: usize,
    words: usize,
    word_cells: usize,
}

/// Trailing state manager. O(modifications) push/pop. Default recommendation.
/// Matches the semantics of the trailing managers of MaxiCP
/// (<https://github.com/aia-uclouvain/maxicp>) and OscaR
/// (<https://bitbucket.org/oscarlib/oscar>).
pub struct TrailingStateManager {
    trail_int: Vec<Saved<AtomicI64>>,
    trail_bool: Vec<Saved<AtomicBool>>,
    trail_usize: Vec<Saved<AtomicUsize>>,
    trail_domain: Vec<SavedDomain>,
    /// Flat arena of the bitset words saved by `trail_domain` entries.
    trail_words: Vec<u64>,
    /// Saved words of [`RevWords`] arrays (`SavedWord::cell` indexes
    /// `trail_word_cells`).
    trail_rev_words: Vec<SavedWord>,
    /// Word-array cells written at the open levels: one entry per array per
    /// level, so a saved word costs no `Arc` refcount update.
    trail_word_cells: Vec<Arc<[AtomicU64]>>,
    level: usize,
    /// [`StateManager::frame_token`] of the open frames (index = level).
    frames: Vec<u64>,
    /// Token of the current level; re-minted on every push and pop so that a
    /// stale `stamp` can never match (MaxiCP "magic number").
    token: u64,
    checkpoints: Vec<Checkpoint>,
}

impl TrailingStateManager {
    pub fn new() -> Self {
        TrailingStateManager {
            trail_int: Vec::new(),
            trail_bool: Vec::new(),
            trail_usize: Vec::new(),
            trail_domain: Vec::new(),
            trail_words: Vec::new(),
            trail_rev_words: Vec::new(),
            trail_word_cells: Vec::new(),
            level: 0,
            frames: vec![next_token()],
            token: next_token(),
            checkpoints: Vec::new(),
        }
    }

    /// `stamp` holds `token << 1 | full` (see [`RevDomain`]).
    fn save_domain(&mut self, cell: &Arc<Domain>, stamp: &mut u64) {
        let full = self.token << 1 | 1;
        if self.level == 0 || *stamp == full {
            return;
        }
        *stamp = full;
        let words_start = self.trail_words.len();
        let (min, max, size) = cell.save_raw(&mut self.trail_words);
        self.trail_domain.push(SavedDomain {
            cell: Arc::clone(cell),
            words_start,
            min,
            max,
            size,
        });
    }

    /// Bounds-only save: nothing to do when this level already saved the cell
    /// (fully or bounds-only).
    fn save_domain_bounds(&mut self, cell: &Arc<Domain>, stamp: &mut u64) {
        if self.level == 0 || *stamp >> 1 == self.token {
            return;
        }
        *stamp = self.token << 1;
        self.trail_domain.push(SavedDomain {
            cell: Arc::clone(cell),
            words_start: BOUNDS_ONLY,
            min: cell.min(),
            max: cell.max(),
            size: cell.size(),
        });
    }

    /// Trail word `index` of `words` (old value `old`) unless this level
    /// already saved it or the manager is at level 0 (nothing to restore to).
    #[inline]
    pub(crate) fn save_word_once(&mut self, words: &mut RevWords, index: usize, old: u64) {
        if self.level > 0 && words.stamps[index] != self.token {
            words.stamps[index] = self.token;
            self.save_word(words, index, old);
        }
    }

    /// Trail word `index` of `words` (the caller checked level > 0 and the
    /// per-word stamp).
    fn save_word(&mut self, words: &mut RevWords, index: usize, old: u64) {
        if words.cell_stamp != self.token {
            words.cell_stamp = self.token;
            words.slot = u32::try_from(self.trail_word_cells.len())
                .expect("more than u32::MAX RevWords written at one level");
            self.trail_word_cells.push(Arc::clone(&words.words));
        }
        self.trail_rev_words.push(SavedWord {
            cell: words.slot,
            index: u32::try_from(index).expect("RevWords index exceeds u32::MAX"),
            old,
        });
    }

    fn unwind_words(&mut self, to_len: usize, to_cells: usize) {
        // Reverse order: the final write holds the word at `push()` time.
        while self.trail_rev_words.len() > to_len {
            if let Some(e) = self.trail_rev_words.pop() {
                self.trail_word_cells[e.cell as usize][e.index as usize].store(e.old, Relaxed);
            }
        }
        self.trail_word_cells.truncate(to_cells);
    }

    fn unwind_primitives<C: PrimitiveCell>(trail: &mut Vec<Saved<C>>, to_len: usize) {
        // Entries are unwound in reverse order so the final write holds the
        // value at `push()` time.
        while trail.len() > to_len {
            if let Some(entry) = trail.pop() {
                entry.cell.store(entry.old);
            }
        }
    }

    fn unwind_domains(trail: &mut Vec<SavedDomain>, words: &mut Vec<u64>, to_len: usize) {
        while trail.len() > to_len {
            if let Some(entry) = trail.pop() {
                if entry.words_start == BOUNDS_ONLY {
                    entry.cell.restore_bounds(entry.min, entry.max, entry.size);
                    continue;
                }
                entry.cell.restore_raw(
                    &words[entry.words_start..],
                    entry.min,
                    entry.max,
                    entry.size,
                );
                words.truncate(entry.words_start);
            }
        }
    }
}

impl Default for TrailingStateManager {
    fn default() -> Self {
        Self::new()
    }
}

impl StateManager for TrailingStateManager {
    type ReversibleInt = TrailingReversibleInt;
    type ReversibleBool = TrailingReversibleBool;
    type ReversibleUsize = TrailingReversibleUsize;

    fn push(&mut self) {
        self.checkpoints.push(Checkpoint {
            ints: self.trail_int.len(),
            bools: self.trail_bool.len(),
            usizes: self.trail_usize.len(),
            domains: self.trail_domain.len(),
            words: self.trail_rev_words.len(),
            word_cells: self.trail_word_cells.len(),
        });
        self.level += 1;
        self.token = next_token();
        self.frames.push(next_token());
    }

    fn pop(&mut self) {
        let Some(cp) = self.checkpoints.pop() else {
            debug_assert!(false, "TrailingStateManager::pop() on empty trail");
            return;
        };
        Self::unwind_primitives(&mut self.trail_int, cp.ints);
        Self::unwind_primitives(&mut self.trail_bool, cp.bools);
        Self::unwind_primitives(&mut self.trail_usize, cp.usizes);
        Self::unwind_domains(&mut self.trail_domain, &mut self.trail_words, cp.domains);
        self.unwind_words(cp.words, cp.word_cells);
        self.level -= 1;
        self.token = next_token();
        self.frames.pop();
    }

    fn level(&self) -> usize {
        self.level
    }

    #[inline]
    fn frame_token(&self, level: usize) -> Option<u64> {
        self.frames.get(level).copied()
    }

    fn make_reversible_int(&mut self, initial: i64) -> TrailingReversibleInt {
        TrailingReversibleInt {
            cell: Arc::new(AtomicI64::new(initial)),
            stamp: 0,
        }
    }

    fn make_reversible_bool(&mut self, initial: bool) -> TrailingReversibleBool {
        TrailingReversibleBool {
            cell: Arc::new(AtomicBool::new(initial)),
            stamp: 0,
        }
    }

    fn make_reversible_usize(&mut self, initial: usize) -> TrailingReversibleUsize {
        TrailingReversibleUsize {
            cell: Arc::new(AtomicUsize::new(initial)),
            stamp: 0,
        }
    }
}

// ---- Copy-based ---------------------------------------------------------

/// Full copy of every registered cell, taken at `push()` time. Index `i` of
/// every vector corresponds to index `i` of the matching registry.
#[derive(Default)]
struct Snapshot {
    ints: Vec<i64>,
    bools: Vec<bool>,
    usizes: Vec<usize>,
    domains: Vec<Domain>,
    /// Words of every registered [`RevWords`], concatenated in registry order.
    words: Vec<u64>,
}

/// Copy-based state manager. O(N) push/pop — clones entire variable state.
/// Useful for restart-heavy strategies or shallow trees.
pub struct CopyingStateManager {
    level: usize,
    /// [`StateManager::frame_token`] of the open frames (index = level).
    frames: Vec<u64>,
    snapshots: Vec<Snapshot>,
    ints: Vec<Arc<AtomicI64>>,
    bools: Vec<Arc<AtomicBool>>,
    usizes: Vec<Arc<AtomicUsize>>,
    domains: Vec<Arc<Domain>>,
    /// Registered [`RevWords`] cells (lazily, on first write above level 0).
    word_cells: Vec<Arc<[AtomicU64]>>,
    /// Identity token of this manager; a domain cell whose stamp equals it
    /// is already registered here.
    token: u64,
}

impl CopyingStateManager {
    pub fn new() -> Self {
        CopyingStateManager {
            level: 0,
            frames: vec![next_token()],
            snapshots: Vec::new(),
            ints: Vec::new(),
            bools: Vec::new(),
            usizes: Vec::new(),
            domains: Vec::new(),
            word_cells: Vec::new(),
            token: next_token(),
        }
    }

    /// Register a primitive cell. Existing snapshots are back-filled with the
    /// current value so that every snapshot covers every registered cell.
    fn register_primitive<C: PrimitiveCell>(
        registry: &mut Vec<Arc<C>>,
        snapshots: &mut [Snapshot],
        pick: fn(&mut Snapshot) -> &mut Vec<C::Value>,
        initial: C::Value,
    ) -> Arc<C> {
        let cell = Arc::new(C::new(initial));
        registry.push(Arc::clone(&cell));
        for snap in snapshots.iter_mut() {
            pick(snap).push(initial);
        }
        cell
    }

    /// Lazily register a domain on its first mutation above level 0.
    /// Back-filling every existing snapshot with the current (pre-mutation)
    /// value is correct because an unregistered cell has, by definition,
    /// never been mutated under this manager since those snapshots were
    /// taken. Nothing is registered at level 0: there is nothing to restore
    /// to, and leaving the `Arc` unique keeps `IntVar::domain_mut()` usable
    /// during model construction.
    fn register_domain(&mut self, cell: &Arc<Domain>, stamp: &mut u64) {
        if self.level == 0 || *stamp == self.token {
            return;
        }
        *stamp = self.token;
        for snap in self.snapshots.iter_mut() {
            snap.domains.push(Domain::clone(cell));
        }
        self.domains.push(Arc::clone(cell));
    }

    /// Lazily register a word array on its first write above level 0 (same
    /// back-filling argument as [`Self::register_domain`]).
    pub(crate) fn register_words(&mut self, words: &mut RevWords) {
        if self.level == 0 || words.cell_stamp == self.token {
            return;
        }
        words.cell_stamp = self.token;
        for snap in self.snapshots.iter_mut() {
            snap.words.extend(words.words());
        }
        self.word_cells.push(Arc::clone(&words.words));
    }

    fn snapshot_primitives<C: PrimitiveCell>(registry: &[Arc<C>], out: &mut Vec<C::Value>) {
        out.reserve(registry.len());
        out.extend(registry.iter().map(|c| c.load()));
    }

    fn restore_primitives<C: PrimitiveCell>(registry: &[Arc<C>], saved: &[C::Value]) {
        for (cell, &v) in registry.iter().zip(saved.iter()) {
            cell.store(v);
        }
    }
}

impl Default for CopyingStateManager {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! copying_primitive {
    ($name:ident, $atomic:ty, $value:ty) => {
        #[doc = concat!("Reversible `", stringify!($value), "` for the copying state manager (shared cell, snapshotted on `push()`).")]
        pub struct $name {
            cell: Arc<$atomic>,
        }

        impl ReversiblePrimitive<$value> for $name {
            #[inline]
            fn get(&self) -> $value {
                PrimitiveCell::load(&*self.cell)
            }
            fn set(&mut self, val: $value, _sm: &mut impl StateManager) {
                PrimitiveCell::store(&*self.cell, val);
            }
        }
    };
}

copying_primitive!(CopyingReversibleInt, AtomicI64, i64);
copying_primitive!(CopyingReversibleBool, AtomicBool, bool);
copying_primitive!(CopyingReversibleUsize, AtomicUsize, usize);

impl StateManager for CopyingStateManager {
    type ReversibleInt = CopyingReversibleInt;
    type ReversibleBool = CopyingReversibleBool;
    type ReversibleUsize = CopyingReversibleUsize;

    fn push(&mut self) {
        let mut snap = Snapshot::default();
        Self::snapshot_primitives(&self.ints, &mut snap.ints);
        Self::snapshot_primitives(&self.bools, &mut snap.bools);
        Self::snapshot_primitives(&self.usizes, &mut snap.usizes);
        snap.domains.reserve(self.domains.len());
        snap.domains
            .extend(self.domains.iter().map(|d| Domain::clone(d)));
        snap.words
            .reserve(self.word_cells.iter().map(|c| c.len()).sum());
        for cell in &self.word_cells {
            snap.words.extend(cell.iter().map(|w| w.load(Relaxed)));
        }
        self.snapshots.push(snap);
        self.level += 1;
        self.frames.push(next_token());
    }

    fn pop(&mut self) {
        let Some(snap) = self.snapshots.pop() else {
            debug_assert!(false, "CopyingStateManager::pop() on empty snapshot stack");
            return;
        };
        Self::restore_primitives(&self.ints, &snap.ints);
        Self::restore_primitives(&self.bools, &snap.bools);
        Self::restore_primitives(&self.usizes, &snap.usizes);
        for (cell, old) in self.domains.iter().zip(snap.domains.iter()) {
            cell.restore_from(old);
        }
        let mut saved = snap.words.iter();
        for cell in &self.word_cells {
            for (w, &old) in cell.iter().zip(saved.by_ref()) {
                w.store(old, Relaxed);
            }
        }
        self.level -= 1;
        self.frames.pop();
    }

    fn level(&self) -> usize {
        self.level
    }

    #[inline]
    fn frame_token(&self, level: usize) -> Option<u64> {
        self.frames.get(level).copied()
    }

    fn make_reversible_int(&mut self, initial: i64) -> CopyingReversibleInt {
        CopyingReversibleInt {
            cell: Self::register_primitive(
                &mut self.ints,
                &mut self.snapshots,
                |s| &mut s.ints,
                initial,
            ),
        }
    }
    fn make_reversible_bool(&mut self, initial: bool) -> CopyingReversibleBool {
        CopyingReversibleBool {
            cell: Self::register_primitive(
                &mut self.bools,
                &mut self.snapshots,
                |s| &mut s.bools,
                initial,
            ),
        }
    }
    fn make_reversible_usize(&mut self, initial: usize) -> CopyingReversibleUsize {
        CopyingReversibleUsize {
            cell: Self::register_primitive(
                &mut self.usizes,
                &mut self.snapshots,
                |s| &mut s.usizes,
                initial,
            ),
        }
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- TrailingStateManager ---

    #[test]
    fn test_trailing_sm_new_has_level_zero() {
        let sm = TrailingStateManager::new();
        assert_eq!(sm.level(), 0);
    }

    #[test]
    fn test_trailing_sm_push_increments_level() {
        let mut sm = TrailingStateManager::new();
        sm.push();
        assert_eq!(sm.level(), 1);
        sm.push();
        assert_eq!(sm.level(), 2);
    }

    #[test]
    fn test_trailing_sm_pop_decrements_level() {
        let mut sm = TrailingStateManager::new();
        sm.push();
        sm.push();
        sm.pop();
        assert_eq!(sm.level(), 1);
        sm.pop();
        assert_eq!(sm.level(), 0);
    }

    #[test]
    fn test_trailing_sm_push_pop_sequence_restores_level() {
        let mut sm = TrailingStateManager::new();
        for _ in 0..5 {
            sm.push();
        }
        assert_eq!(sm.level(), 5);
        for _ in 0..5 {
            sm.pop();
        }
        assert_eq!(sm.level(), 0);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic]
    fn test_trailing_sm_pop_on_empty_trail_panics_in_debug() {
        let mut sm = TrailingStateManager::new();
        sm.pop(); // should debug_assert! panic
    }

    #[test]
    fn test_reversible_int_get_returns_initial_value() {
        let mut sm = TrailingStateManager::new();
        let x = sm.make_reversible_int(42);
        assert_eq!(x.get(), 42);
    }

    #[test]
    fn test_reversible_int_set_updates_value() {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(0);
        x.set(99, &mut sm);
        assert_eq!(x.get(), 99);
    }

    #[test]
    fn test_reversible_int_set_then_pop_restores_old_value() {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(10);
        sm.push();
        x.set(99, &mut sm);
        assert_eq!(x.get(), 99);
        sm.pop();
        assert_eq!(x.get(), 10); // restored
    }

    #[test]
    fn test_reversible_int_multiple_sets_then_pop_restores_to_pre_push() {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(5);
        sm.push();
        x.set(10, &mut sm);
        x.set(20, &mut sm);
        x.set(30, &mut sm);
        sm.pop();
        assert_eq!(x.get(), 5); // restored to value at push time
    }

    #[test]
    fn test_nested_push_pop_correctness() {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(0);
        sm.push(); // level 1
        x.set(1, &mut sm);
        sm.push(); // level 2
        x.set(2, &mut sm);
        assert_eq!(x.get(), 2);
        sm.pop(); // back to level 1
        assert_eq!(x.get(), 1);
        sm.pop(); // back to level 0
        assert_eq!(x.get(), 0);
    }

    #[test]
    fn test_reversible_bool_set_and_restore() {
        let mut sm = TrailingStateManager::new();
        let mut b = sm.make_reversible_bool(false);
        sm.push();
        b.set(true, &mut sm);
        assert!(b.get());
        sm.pop();
        assert!(!b.get());
    }

    // --- CopyingStateManager ---

    #[test]
    fn test_copying_sm_new_has_level_zero() {
        let sm = CopyingStateManager::new();
        assert_eq!(sm.level(), 0);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic]
    fn test_copying_sm_pop_on_empty_stack_panics_in_debug() {
        let mut sm = CopyingStateManager::new();
        sm.pop(); // should debug_assert! panic
    }

    #[test]
    fn test_copying_sm_push_pop_restores_value() {
        let mut sm = CopyingStateManager::new();
        let mut x = sm.make_reversible_int(7);
        sm.push();
        x.set(42, &mut sm);
        assert_eq!(x.get(), 42);
        sm.pop();
        assert_eq!(x.get(), 7);
    }

    #[test]
    fn test_copying_sm_independent_snapshots_at_different_levels() {
        let mut sm = CopyingStateManager::new();
        let mut x = sm.make_reversible_int(0);
        sm.push(); // snapshot: x=0
        x.set(10, &mut sm);
        sm.push(); // snapshot: x=10
        x.set(20, &mut sm);
        sm.pop(); // restore to x=10
        assert_eq!(x.get(), 10);
        sm.pop(); // restore to x=0
        assert_eq!(x.get(), 0);
    }

    #[test]
    fn test_rev_words_trailed_once_per_word_per_level() {
        let mut sm = TrailingStateManager::new();
        let mut a = RevWords::from_words(vec![0; 3]);
        let mut b = RevWords::new(2, 0);
        sm.push();
        for k in 1..100 {
            a.set(0, k, &mut sm);
            a.set(2, k, &mut sm);
            b.set(1, k, &mut sm);
        }
        assert_eq!(sm.trail_rev_words.len(), 3);
        assert_eq!(sm.trail_word_cells.len(), 2);
        sm.push();
        a.set(0, 1000, &mut sm);
        assert_eq!(sm.trail_rev_words.len(), 4);
        sm.pop();
        assert_eq!(sm.trail_rev_words.len(), 3);
        assert_eq!(sm.trail_word_cells.len(), 2);
        assert_eq!(a.words().collect::<Vec<_>>(), vec![99, 0, 99]);
        sm.pop();
        assert!(sm.trail_rev_words.is_empty() && sm.trail_word_cells.is_empty());
        assert_eq!(a.words().collect::<Vec<_>>(), vec![0, 0, 0]);
        assert_eq!(b.words().collect::<Vec<_>>(), vec![0, 0]);
    }
}

#[cfg(test)]
mod cell_lifetime_and_trail_tests {
    use super::*;
    use crate::variables::{Variable, VariableStore};

    #[test]
    fn test_trailing_dropped_cell_before_pop_is_safe() {
        let mut sm = TrailingStateManager::new();
        sm.push();
        let mut x = sm.make_reversible_int(1);
        x.set(2, &mut sm);
        drop(x);
        let fresh = Box::new(777i64);
        sm.pop();
        assert_eq!(*fresh, 777);
        assert_eq!(sm.level(), 0);
    }

    #[test]
    fn test_copying_dropped_cell_and_store_are_safe() {
        let mut sm = CopyingStateManager::new();
        let x = sm.make_reversible_int(1);
        drop(x);
        {
            let mut store = VariableStore::<CopyingStateManager>::new();
            let a = store.add_int_var(Domain::from_range(0, 300));
            sm.push();
            store.get_int_var_mut(a).remove(0, &mut sm);
            sm.pop();
        }
        sm.push();
        sm.pop();
        assert_eq!(sm.level(), 0);
    }

    #[test]
    fn test_trailing_primitive_trailed_once_per_level() {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(0);
        sm.push();
        for i in 1..=1000 {
            x.set(i, &mut sm);
        }
        assert_eq!(sm.trail_int.len(), 1);
        sm.push();
        x.set(-1, &mut sm);
        x.set(-2, &mut sm);
        assert_eq!(sm.trail_int.len(), 2);
        sm.pop();
        assert_eq!(x.get(), 1000);
        sm.pop();
        assert_eq!(x.get(), 0);
    }

    #[test]
    fn test_trailing_domain_trailed_once_per_level_and_re_saved_after_pop() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let a = store.add_int_var(Domain::from_range(0, 9));
        sm.push();
        store.get_int_var_mut(a).remove(0, &mut sm);
        store.get_int_var_mut(a).remove(1, &mut sm);
        assert_eq!(sm.trail_domain.len(), 1);
        sm.push();
        store.get_int_var_mut(a).remove(2, &mut sm);
        sm.pop();
        assert_eq!(store.get_int_var(a).size(), 8);
        store.get_int_var_mut(a).remove(3, &mut sm); // must be saved again
        assert_eq!(sm.trail_domain.len(), 2);
        sm.pop();
        assert_eq!(store.get_int_var(a).size(), 10);
    }

    #[test]
    fn test_copying_late_registration_restores_to_creation_value() {
        let mut sm = CopyingStateManager::new();
        let mut store = VariableStore::<CopyingStateManager>::new();
        let a = store.add_int_var(Domain::from_range(0, 9));
        sm.push();
        sm.push();
        let b = store.add_int_var(Domain::from_range(0, 9));
        store.get_int_var_mut(a).assign(3, &mut sm);
        store.get_int_var_mut(b).assign(4, &mut sm);
        sm.push();
        store.get_int_var_mut(b).remove(4, &mut sm);
        sm.pop();
        assert_eq!(store.get_int_var(b).size(), 1);
        sm.pop();
        sm.pop();
        assert_eq!(store.get_int_var(a).size(), 10);
        assert_eq!(store.get_int_var(b).size(), 10);
    }

    #[test]
    fn test_reversible_usize_and_copying_bool() {
        let mut sm = TrailingStateManager::new();
        let mut u = sm.make_reversible_usize(3);
        sm.push();
        u.set(9, &mut sm);
        assert_eq!(u.get(), 9);
        sm.pop();
        assert_eq!(u.get(), 3);

        let mut cm = CopyingStateManager::new();
        let mut b = cm.make_reversible_bool(true);
        let mut u = cm.make_reversible_usize(1);
        cm.push();
        b.set(false, &mut cm);
        u.set(2, &mut cm);
        cm.pop();
        assert!(b.get());
        assert_eq!(u.get(), 1);
    }
}

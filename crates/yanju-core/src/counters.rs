// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Propagation-behaviour counters for the experiments (§10.5 of the
//! author's research report: J. O. R. Aoga, "Pattern Variables: A Constraint
//! Programming Computational Domain for Constrained Pattern Mining",
//! research report, 2026):
//! bitset intersections and changed words, support counts, projections and
//! projected entries, support-cache hits, refinements removed.
//!
//! Compiled in only with the `instrument` feature: without it [`bump`] is
//! an empty inline function, so timed binaries pay nothing. Counters are
//! process-wide relaxed atomics (one solver per process in the benchmarks).

/// Declares [`Counter`], [`ALL`] (every counter, in declaration order) and
/// [`Counter::name`] from one list of `Variant => "name"` entries.
macro_rules! counters {
    ($($(#[doc = $doc:literal])* $variant:ident => $name:literal,)*) => {
        /// A counter.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub enum Counter {
            $($(#[doc = $doc])* $variant,)*
        }

        /// Every counter, in output order.
        pub const ALL: [Counter; [$(Counter::$variant),*].len()] = [$(Counter::$variant),*];

        impl Counter {
            pub fn name(self) -> &'static str {
                match self {
                    $(Counter::$variant => $name,)*
                }
            }
        }
    };
}

counters! {
    /// Reversible-bitset intersections / removals (one per call).
    BitsetOps => "bitset_ops",
    /// Words written by those operations.
    BitsetWordsChanged => "bitset_words_changed",
    /// Support counts (`|cover ∩ mask|`, bounded or not).
    SupportCounts => "support_counts",
    /// Projections of a sequence prefix by one symbol.
    Projections => "projections",
    /// Pseudo-projected entries (sequences / occurrences) scanned by them.
    ProjectedEntries => "projected_entries",
    /// Extension supports answered from a cache.
    CacheHits => "cache_hits",
    /// Extension supports that had to be counted with a cache enabled.
    CacheMisses => "cache_misses",
    /// Refinements removed from pattern variables (refute / exclude).
    RefinementsRemoved => "refinements_removed",
    /// Refinements committed to pattern variables (require / append).
    RefinementsCommitted => "refinements_committed",
    /// Propagator revisions run by the fix-point.
    PropagatorCalls => "propagator_calls",
    /// Revisions that changed nothing (wasted calls, AB2).
    PropagatorIdle => "propagator_idle",
    /// Revisions skipped by the event-driven fix-point (AB2).
    PropagatorSkips => "propagator_skips",
}

#[cfg(feature = "instrument")]
mod imp {
    use super::{Counter, ALL};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[allow(clippy::declare_interior_mutable_const)]
    const Z: AtomicU64 = AtomicU64::new(0);
    static COUNTS: [AtomicU64; ALL.len()] = [Z; ALL.len()];

    #[inline]
    pub fn bump(c: Counter, n: u64) {
        COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    }

    pub fn snapshot() -> Option<Vec<(&'static str, u64)>> {
        Some(
            ALL.iter()
                .map(|&c| (c.name(), COUNTS[c as usize].load(Ordering::Relaxed)))
                .collect(),
        )
    }
}

#[cfg(not(feature = "instrument"))]
mod imp {
    use super::Counter;

    #[inline(always)]
    pub fn bump(_c: Counter, _n: u64) {}

    pub fn snapshot() -> Option<Vec<(&'static str, u64)>> {
        None
    }
}

/// Add `n` to counter `c` (no-op without the `instrument` feature).
#[inline(always)]
pub fn bump(c: Counter, n: u64) {
    imp::bump(c, n)
}

/// Current values, or `None` when not compiled with `instrument`.
pub fn snapshot() -> Option<Vec<(&'static str, u64)>> {
    imp::snapshot()
}

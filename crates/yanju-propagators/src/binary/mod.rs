// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Textbook arc consistency for binary constraints: AC-3, AC-4, AC-6 and
//! AC-2001 at the level of `(variable, value)` pairs, chosen per constraint
//! with an [`AcAlgo`]. See specs.md § Feature 2 ("Textbook arc consistency
//! for binary constraints").
//!
//! A constraint is a [`BinaryRelation`] over `(x, y)`, given in extension
//! ([`Extension`]), as a closure ([`Intension`]) or as a serialisable
//! arithmetic [`Predicate`], posted with [`BinaryAc`]. These are the
//! published algorithms, unlike the propagation engines of the crate root
//! (`PropFifo`, …), which schedule whole propagators:
//!
//! * AC-3: A. K. Mackworth, "Consistency in networks of relations",
//!   Artificial Intelligence 8(1):99–118, 1977,
//!   <https://doi.org/10.1016/0004-3702(77)90007-8>.
//! * AC-4: R. Mohr, T. C. Henderson, "Arc and path consistency revisited",
//!   Artificial Intelligence 28(2):225–233, 1986,
//!   <https://doi.org/10.1016/0004-3702(86)90083-4>.
//! * AC-6: C. Bessière, "Arc-consistency and arc-consistency again",
//!   Artificial Intelligence 65(1):179–190, 1994,
//!   <https://doi.org/10.1016/0004-3702(94)90041-8>.
//! * AC-2001: C. Bessière, J.-C. Régin, R. H. C. Yap, Y. Zhang, "An optimal
//!   coarse-grained arc consistency algorithm", Artificial Intelligence
//!   165(2):165–185, 2005, <https://doi.org/10.1016/j.artint.2005.02.004>.
//!
//! Unit tests: `binary/tests.rs`; integration tests:
//! `tests/binary_ac.rs`.

mod algos;
mod propagator;
mod relation;
#[cfg(test)]
mod tests;

pub use propagator::BinaryAc;
pub use relation::{Extension, Intension, PredOp, Predicate};

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use yanju_core::variables::VarId;

/// A binary relation over `(x, y)`, the input of [`BinaryAc`].
pub trait BinaryRelation: Send + Sync {
    /// The two variables, `x` first. `x != y`.
    fn vars(&self) -> [VarId; 2];
    /// Is `(a, b)` allowed for `(x, y)`? Pure: same answer for the same pair, no side effects.
    fn check(&self, a: i64, b: i64) -> bool;
    /// Called by [`BinaryAc`] when it lays the constraint out (cold path,
    /// may allocate) with the hulls `[lo[0], hi[0]]` of `x` and
    /// `[lo[1], hi[1]]` of `y` (product at most [`BinaryAc::MAX_PAIRS`]);
    /// later checks are on values of these hulls. A relation may index
    /// itself over them ([`Extension`] builds its bit matrix here). Must not
    /// change the answers of `check`. Default: nothing.
    fn on_hulls(&mut self, lo: [i64; 2], hi: [i64; 2]) {
        let _ = (lo, hi);
    }
}

/// The arc-consistency algorithm of one [`BinaryAc`] constraint. All four
/// give the same domains after every call; they differ in the work done
/// (see [`AcCounters`]) and the memory kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AcAlgo {
    /// AC-3 (Mackworth 1977): full scans, no data structure.
    Ac3,
    /// AC-4 (Mohr, Henderson 1986): support lists and reversible counters.
    Ac4,
    /// AC-6 (Bessière 1994): one current support per value.
    Ac6,
    /// AC-2001 (Bessière, Régin, Yap, Zhang 2005): reversible `Last`
    /// pointers. The default.
    #[default]
    Ac2001,
}

impl AcAlgo {
    /// The four algorithms, in the order of the `CpModel` codes 1 to 4.
    pub const ALL: [AcAlgo; 4] = [AcAlgo::Ac3, AcAlgo::Ac4, AcAlgo::Ac6, AcAlgo::Ac2001];

    /// `"AC3"`, `"AC4"`, `"AC6"` or `"AC2001"`.
    pub fn as_str(self) -> &'static str {
        match self {
            AcAlgo::Ac3 => "AC3",
            AcAlgo::Ac4 => "AC4",
            AcAlgo::Ac6 => "AC6",
            AcAlgo::Ac2001 => "AC2001",
        }
    }
}

impl fmt::Display for AcAlgo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An unknown [`AcAlgo`] name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseAcAlgoError(pub String);

impl fmt::Display for ParseAcAlgoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown arc-consistency algorithm {:?} (expected AC3, AC4, AC6 or AC2001)",
            self.0
        )
    }
}

impl std::error::Error for ParseAcAlgoError {}

impl FromStr for AcAlgo {
    type Err = ParseAcAlgoError;

    /// Case-insensitive, `-` and `_` ignored: `"AC-2001"`, `"ac_3"`, `"Ac6"`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm: String = s
            .chars()
            .filter(|&c| c != '-' && c != '_')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        AcAlgo::ALL
            .into_iter()
            .find(|a| a.as_str() == norm)
            .ok_or_else(|| ParseAcAlgoError(s.to_string()))
    }
}

#[derive(Debug, Default)]
struct CounterCells {
    checks: AtomicU64,
    list_ops: AtomicU64,
    removals: AtomicU64,
}

/// Work counters of [`BinaryAc`] constraints, the measure used to compare
/// the algorithms in the literature. A cloneable handle (`Arc` of
/// `AtomicU64`, `Relaxed`): clones share the counts, and several
/// constraints may share one handle. A constraint counts nothing unless it
/// was given a handle with [`BinaryAc::with_counters`]; each call adds its
/// counts once, when it returns.
#[derive(Clone, Debug, Default)]
pub struct AcCounters(Arc<CounterCells>);

impl AcCounters {
    /// A handle with every count at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Calls to [`BinaryRelation::check`].
    pub fn checks(&self) -> u64 {
        self.0.checks.load(Relaxed)
    }

    /// Support-list and counter updates (`Ac4`, `Ac6`): an entry added to a
    /// support list, a counter decremented.
    pub fn list_ops(&self) -> u64 {
        self.0.list_ops.load(Relaxed)
    }

    /// Values removed from the domains.
    pub fn removals(&self) -> u64 {
        self.0.removals.load(Relaxed)
    }

    /// Set every count to zero.
    pub fn reset(&self) {
        self.0.checks.store(0, Relaxed);
        self.0.list_ops.store(0, Relaxed);
        self.0.removals.store(0, Relaxed);
    }

    pub(crate) fn add(&self, checks: u64, list_ops: u64, removals: u64) {
        if checks > 0 {
            self.0.checks.fetch_add(checks, Relaxed);
        }
        if list_ops > 0 {
            self.0.list_ops.fetch_add(list_ops, Relaxed);
        }
        if removals > 0 {
            self.0.removals.fetch_add(removals, Relaxed);
        }
    }
}

/// Why [`BinaryAc::try_new`] refused a constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinaryAcError {
    /// The hull product `|hull(x)| · |hull(y)|` exceeds
    /// [`BinaryAc::MAX_PAIRS`].
    TooLarge {
        /// `|hull(x)| · |hull(y)|`.
        pairs: u128,
        /// The limit, [`BinaryAc::MAX_PAIRS`].
        max: u64,
    },
    /// `x == y`: a binary relation needs two distinct variables.
    SameVariable(VarId),
    /// A variable has an empty domain.
    EmptyDomain(VarId),
}

impl fmt::Display for BinaryAcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BinaryAcError::TooLarge { pairs, max } => write!(
                f,
                "binary constraint over {pairs} hull pairs exceeds the limit of {max}"
            ),
            BinaryAcError::SameVariable(v) => {
                write!(f, "binary constraint over the same variable {v:?} twice")
            }
            BinaryAcError::EmptyDomain(v) => write!(f, "variable {v:?} has an empty domain"),
        }
    }
}

impl std::error::Error for BinaryAcError {}

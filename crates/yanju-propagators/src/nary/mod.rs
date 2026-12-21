// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Textbook generalised arc consistency for n-ary constraints: GAC-3,
//! GAC-2001, GAC-schema and STR2 (STR-N for forbidden tables), chosen per
//! constraint with a [`GacAlgo`]. The n-ary counterpart of
//! [`crate::binary`]. See specs.md § Feature 2 ("n-ary generalised arc
//! consistency", issue #48).
//!
//! * GAC-3: A. K. Mackworth, "On reading sketch maps", IJCAI 1977, and
//!   "Consistency in networks of relations", Artificial Intelligence
//!   8(1):99–118, 1977, <https://doi.org/10.1016/0004-3702(77)90007-8>.
//! * GAC-2001: C. Bessière, J.-C. Régin, R. H. C. Yap, Y. Zhang, "An optimal
//!   coarse-grained arc consistency algorithm", Artificial Intelligence
//!   165(2):165–185, 2005, <https://doi.org/10.1016/j.artint.2005.02.004>.
//! * GAC-schema: C. Bessière, J.-C. Régin, "Arc consistency for general
//!   constraint networks: preliminary results", IJCAI 1997, 398–404.
//! * STR: J. R. Ullmann, "Partition search for non-binary constraint
//!   satisfaction", Information Sciences 177(18):3639–3678, 2007,
//!   <https://doi.org/10.1016/j.ins.2007.03.007>; STR2: C. Lecoutre,
//!   "STR2: optimized simple tabular reduction for table constraints",
//!   Constraints 16(4):341–371, 2011,
//!   <https://doi.org/10.1007/s10601-011-9107-6>.
//! * STR-N: H. Li, Y. Liang, J. Guo, Z. Li, "Making simple tabular reduction
//!   works on negative table constraints", AAAI 2013.
//!
//! Unit tests: `nary/tests.rs`; integration tests: `tests/nary_ac.rs`.

mod algos;
mod propagator;
mod relation;
#[cfg(test)]
mod tests;

pub use propagator::NaryAc;
pub use relation::{NaryExtension, NaryIntension};

use std::fmt;
use std::str::FromStr;
use yanju_core::variables::VarId;

/// The tuples of a relation given in extension, as seen by [`NaryAc`]:
/// flattened (`arity` values per tuple, `t[j]` = value of `vars()[j]`),
/// sorted lexicographically, without duplicates.
#[derive(Clone, Copy, Debug)]
pub enum NaryTable<'a> {
    /// The allowed tuples.
    Allowed(&'a [i64]),
    /// The forbidden tuples.
    Forbidden(&'a [i64]),
}

/// An n-ary relation over `vars()`, the input of [`NaryAc`].
pub trait NaryRelation: Send + Sync {
    /// The scope: arity >= 2, distinct variables.
    fn vars(&self) -> &[VarId];
    /// Is the tuple `t` (`t[j]` = value of `vars()[j]`) allowed? Pure: same
    /// answer for the same tuple, no side effects.
    fn check(&self, t: &[i64]) -> bool;
    /// Called by [`NaryAc`] when it lays the constraint out (cold path, may
    /// allocate) with the hull `[lo[j], hi[j]]` of each variable; later
    /// checks are on values of these hulls. Must not change the answers of
    /// `check` on them. Called again with wider hulls after a backtrack
    /// above the first call, so it must not discard what those need (keep
    /// the full relation, rebuild any filtered copy). Default: nothing.
    fn on_hulls(&mut self, lo: &[i64], hi: &[i64]) {
        let _ = (lo, hi);
    }
    /// The relation as a table, if it is one (`GacSchema` and `Str2` need
    /// it). Must agree with `check`. Default: `None` (an intension).
    fn table(&self) -> Option<NaryTable<'_>> {
        None
    }
}

/// The generalised arc-consistency algorithm of one [`NaryAc`] constraint.
/// All four give the same domains after every call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GacAlgo {
    /// GAC-3: search the valid tuples in lexicographic order.
    Gac3,
    /// GAC-2001: GAC-3 resumed after a reversible `Last` tuple.
    Gac2001,
    /// GAC-schema (extension only): one current supporting tuple per value.
    /// Over a forbidden table it first builds the allowed complement over
    /// the domains at each layout (the first call, and again after a
    /// backtrack above it): `Π |D(x_i)|` checks and up to
    /// [`NaryAc::MAX_TUPLES`] tuples of `arity` `u32` ranks plus the
    /// per-value lists, i.e. seconds and hundreds of MiB near the cap.
    GacSchema,
    /// STR2 (extension only): simple tabular reduction; STR-N for a
    /// forbidden table. The default.
    #[default]
    Str2,
}

impl GacAlgo {
    /// The four algorithms, in the order of the `CpModel` codes 1 to 4.
    pub const ALL: [GacAlgo; 4] = [
        GacAlgo::Gac3,
        GacAlgo::Gac2001,
        GacAlgo::GacSchema,
        GacAlgo::Str2,
    ];

    /// `"GAC3"`, `"GAC2001"`, `"GACSCHEMA"` or `"STR2"`.
    pub fn as_str(self) -> &'static str {
        match self {
            GacAlgo::Gac3 => "GAC3",
            GacAlgo::Gac2001 => "GAC2001",
            GacAlgo::GacSchema => "GACSCHEMA",
            GacAlgo::Str2 => "STR2",
        }
    }

    /// Does it need a relation given in extension?
    pub fn needs_extension(self) -> bool {
        matches!(self, GacAlgo::GacSchema | GacAlgo::Str2)
    }
}

impl fmt::Display for GacAlgo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An unknown [`GacAlgo`] name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseGacAlgoError(pub String);

impl fmt::Display for ParseGacAlgoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown generalised arc-consistency algorithm {:?} \
             (expected GAC3, GAC2001, GACSCHEMA or STR2)",
            self.0
        )
    }
}

impl std::error::Error for ParseGacAlgoError {}

impl FromStr for GacAlgo {
    type Err = ParseGacAlgoError;

    /// Case-insensitive, `-` and `_` ignored: `"GAC-2001"`, `"gac_schema"`,
    /// `"Str2"`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm: String = s
            .chars()
            .filter(|&c| c != '-' && c != '_')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        GacAlgo::ALL
            .into_iter()
            .find(|a| a.as_str() == norm)
            .ok_or_else(|| ParseGacAlgoError(s.to_string()))
    }
}

/// Why [`NaryAc::try_new`] refused a constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NaryAcError {
    /// Too large: more than [`NaryAc::MAX_TUPLES`] tuples (an extension,
    /// or the allowed complement a `GacSchema` builds from a forbidden
    /// table), a hull product above [`NaryAc::MAX_SEARCH`] for `Gac3` /
    /// `Gac2001` (either form), or a `Gac2001` `Last` storage above
    /// [`NaryAc::MAX_LAST_WORDS`] words.
    TooLarge {
        /// The tuple count or the hull product.
        size: u128,
        /// The limit it exceeds.
        max: u64,
    },
    /// `GacSchema` or `Str2` over a relation that is not a table.
    NeedsExtension {
        /// The algorithm.
        algo: GacAlgo,
    },
    /// Arity below 2.
    BadArity(usize),
    /// A variable appears twice in the scope.
    RepeatedVariable(VarId),
    /// A variable has an empty domain.
    EmptyDomain(VarId),
}

impl fmt::Display for NaryAcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NaryAcError::TooLarge { size, max } => {
                write!(
                    f,
                    "n-ary constraint of size {size} exceeds the limit of {max}"
                )
            }
            NaryAcError::NeedsExtension { algo } => {
                write!(f, "{algo} needs a relation given in extension (a table)")
            }
            NaryAcError::BadArity(n) => write!(f, "n-ary constraint of arity {n} (needs >= 2)"),
            NaryAcError::RepeatedVariable(v) => {
                write!(f, "variable {v:?} appears twice in the scope")
            }
            NaryAcError::EmptyDomain(v) => write!(f, "variable {v:?} has an empty domain"),
        }
    }
}

impl std::error::Error for NaryAcError {}

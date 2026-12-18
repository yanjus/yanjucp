// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Decomposed ("STD") mining models built from generic constraints only:
//! the declarative baselines of the PatternVar study (level STD, §10.2 of
//! J. O. R. Aoga, "Pattern Variables: A Constraint Programming
//! Computational Domain for Constrained Pattern Mining", research report,
//! 2026), next to the native-variable globals ([`crate::fim`],
//! [`crate::spm`]) and the pattern variables ([`crate::pattern`]).
//!
//! * [`itemset`]: CP4IM (Guns, Nijssen, De Raedt 2011) — item and
//!   transaction variables, reified coverage / frequency / closedness sums.
//! * [`sequence`]: CPSM decomposition (Negrevergne, Guns 2015) — pattern
//!   positions, one reified exists-embedding per sequence, a frequency sum.
//! * [`concept`]: the k-pattern set model (Guns, Nijssen, De Raedt 2013) —
//!   `k` CP4IM copies, lexicographic symmetry breaking, a linear error.
//!
//! The models are those of the cited papers; their encoding with this
//! workspace's generic constraints is the author's (PatternVar report).
//!
//! Solutions are the same as those of the corresponding native-variable
//! models (tests: `tests/decomp_parity.rs`).

pub mod concept;
pub mod itemset;
pub mod sequence;

pub use concept::{post_std_concept_learning, StdConceptModel};
pub use itemset::{post_std_itemset, std_itemset_entries, StdItemsetModel, StdItemsetOptions};
pub use sequence::{
    post_std_sequence, std_sequence_entries, EmbedReif, NonEmptyPattern, StdSequenceModel,
};

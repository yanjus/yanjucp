// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! yanju-mining: constraint-based pattern mining and optimal decision trees,
//! a Rust port of OscaR-ML. See specs.md § Feature 10 and `NOTICE`
//! (this crate is LGPL-2.1-or-later).
//!
//! Layout (one module per mining task):
//! - [`data`]: typed databases, vocabulary, file formats, preprocessing.
//! - [`fim`]: frequent itemset mining globals (FIM, ClosedFIM, CoverSize,
//!   CoverClosure, ZDC + discriminative score functions).
//! - [`spm`]: sequential pattern mining globals (PPIC, PPDC, PPmixed, PPICt).
//! - [`fem`]: frequent episode mining globals (EpisodeSupport, EpisodeSupportT).
//! - [`pattern`]: pattern variables — an itemset as one first-class solver
//!   variable with a shared cover ([`pattern::ItemsetPatternVar`]), generic
//!   pattern constraints and refinement branching; added beside the
//!   native-variable globals above (`docs/dev/design/patternvar.md`; from
//!   J. O. R. Aoga, "Pattern Variables: A Constraint Programming
//!   Computational Domain for Constrained Pattern Mining", research report,
//!   2026).
//! - [`tree`]: optimal classification trees (CoverSizeSR, split constraints,
//!   AND/OR search).
//! - [`decomp`]: decomposed (STD) models from generic reified constraints,
//!   the declarative baselines of the PatternVar study.
//! - [`api`]: one-call miners built on the modules above.
//!
//! Conventions inherited from OscaR: item `0` is epsilon (the "no item"
//! padding value of sequence patterns); real items are `1..n_items`.

#![forbid(unsafe_code)]

pub mod api;
pub mod data;
pub mod decomp;
pub mod error;
pub mod fem;
pub mod fim;
pub mod pattern;
pub mod spm;
pub mod tree;
mod util;

pub use error::MiningError;

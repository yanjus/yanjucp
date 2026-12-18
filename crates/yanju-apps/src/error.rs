// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared error type of the `solve*` helpers.

use thiserror::Error;

/// Why a solve helper produced no solution. `V` is the model's violation type.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SolveError<V: std::fmt::Debug> {
    /// The model failed `check_properties()` (all violations listed).
    #[error("invalid model: {0:?}")]
    Invalid(Vec<V>),
    /// The model is valid and provably has no solution.
    #[error("model is infeasible")]
    Infeasible,
    /// A needed domain (or the instance) exceeds the yanju-core domain-width cap
    /// (`MAX_DOMAIN_WIDTH`) or overflows `i64`; feasibility is undecided.
    #[error("instance too large for the domain cap")]
    TooLarge,
    /// The search ended without a verdict (limit/cancellation).
    #[error("search ended without a verdict")]
    Unknown,
}

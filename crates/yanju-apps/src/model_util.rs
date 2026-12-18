// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Helpers shared by the model builders and `solve*` functions of this crate.

use crate::error::SolveError;
use crate::vrp::PropertyViolation;
use yanju_core::domain::Domain;
use yanju_core::solver::{SolveResult, SolveStatus};

/// Time window of a node without one (also the builders' padding value).
pub(crate) const NO_WINDOW: (i64, i64) = (0, i64::MAX);

/// Domain `[lo, hi]`: `Infeasible` if empty, `TooLarge` beyond `i64` or the
/// yanju-core width cap.
pub(crate) fn dom(lo: i128, hi: i128) -> Result<Domain, SolveError<PropertyViolation>> {
    if lo > hi {
        return Err(SolveError::Infeasible);
    }
    let lo = i64::try_from(lo).map_err(|_| SolveError::TooLarge)?;
    let hi = i64::try_from(hi).map_err(|_| SolveError::TooLarge)?;
    Domain::try_from_range(lo, hi).ok_or(SolveError::TooLarge)
}

/// `v[i] = x`, growing `v` with `pad` first if it is too short.
pub(crate) fn set_padded<T: Clone>(v: &mut Vec<T>, i: usize, x: T, pad: T) {
    if v.len() <= i {
        v.resize(i + 1, pad);
    }
    v[i] = x;
}

/// `None` for a `Sat` result, `Infeasible` for `Unsat`, `Unknown` otherwise.
pub(crate) fn status_error<V: std::fmt::Debug>(res: &SolveResult) -> Option<SolveError<V>> {
    match res.status {
        SolveStatus::Sat => None,
        SolveStatus::Unsat => Some(SolveError::Infeasible),
        _ => Some(SolveError::Unknown),
    }
}

/// The search stopped below both limits (so a `Sat` minimisation is optimal).
pub(crate) fn within_limits(
    res: &SolveResult,
    node_limit: Option<u64>,
    time_limit_ms: Option<u64>,
) -> bool {
    node_limit.is_none_or(|x| res.stats.nodes < x)
        && time_limit_ms.is_none_or(|x| res.stats.wall_time_ms < x)
}

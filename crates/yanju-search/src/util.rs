// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small time and limit helpers shared by the search strategies.

use std::time::Instant;

/// Milliseconds elapsed since `start`, saturating at `u64::MAX`.
pub(crate) fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Milliseconds left of a total wall-clock `limit` (`None` = unlimited).
pub(crate) fn time_left(start: Instant, limit: Option<u64>) -> Option<u64> {
    limit.map(|l| l.saturating_sub(elapsed_ms(start)))
}

/// The tighter of two optional limits (`None` = unlimited).
pub(crate) fn min_limit<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_min_limit_keeps_the_tighter_bound() {
        assert_eq!(min_limit(Some(3), Some(5)), Some(3));
        assert_eq!(min_limit(Some(7), None), Some(7));
        assert_eq!(min_limit(None, Some(2)), Some(2));
        assert_eq!(min_limit::<u64>(None, None), None);
    }

    #[test]
    fn test_time_left_saturates_at_zero() {
        let start = Instant::now();
        assert_eq!(time_left(start, None), None);
        assert_eq!(time_left(start, Some(0)), Some(0));
        assert!(time_left(start, Some(u64::MAX)).is_some_and(|l| l > 0));
    }
}

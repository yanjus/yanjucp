// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Sequential pattern mining globals (OscaR-ML `Constraints/spm`): [`Ppic`],
//! [`Ppdc`], [`PpMixed`] (frequent sequential patterns, three support
//! counting strategies, identical solutions) and [`PpicT`] (with
//! [`TimeOptions`]).
//!
//! Prefix projection as a global constraint is due to A. Kemmar, S. Loudni,
//! Y. Lebbah, P. Boizumault, T. Charnois, "PREFIX-PROJECTION global
//! constraint for sequential pattern mining", CP 2015,
//! <https://doi.org/10.1007/978-3-319-23219-5_17>, built on the
//! pseudo-projection of PrefixSpan (J. Pei et al., "Mining sequential
//! patterns by pattern-growth: the PrefixSpan approach", IEEE TKDE 2004,
//! <https://doi.org/10.1109/TKDE.2004.77>). The four globals here are from
//! the author's papers: J. O. R. Aoga, T. Guns, P. Schaus, "An efficient
//! algorithm for mining frequent sequence with constraint programming",
//! ECML PKDD 2016, <https://doi.org/10.1007/978-3-319-46227-1_20> (PPIC),
//! and "Mining time-constrained sequential patterns with constraint
//! programming", Constraints 22(4), 2017,
//! <https://doi.org/10.1007/s10601-017-9272-3> (PPDC, PPmixed, PPICt); see
//! also J. O. R. Aoga, "Global constraints for mining sets and sequences",
//! PhD thesis, UCLouvain, 2019, <http://hdl.handle.net/2078.1/218062>.
//! Ported from OscaR-ML (<https://bitbucket.org/oscarlib/oscar>; original
//! Scala code by J. Aoga and P. Schaus, see `NOTICE`).
//!
//! # Model
//!
//! A pattern of at most `L` items is an array `P[0..L)` of integer variables
//! over `{0} ∪ items`; `0` is epsilon, the padding after the last item. A
//! solution `[a, b, 0, 0]` is the pattern `<a b>` ([`decode`]). The globals
//! enforce the epsilon-tail form themselves: `P[0] != 0` (the empty pattern
//! is never a solution, OscaR models post `P(0) > epsilon`), an epsilon at
//! `j >= 1` forces epsilon on `j+1..`, and negative values are removed.
//! Values `>= db.n_items()` are items of support 0.
//!
//! The `post_*` helpers create `P` (`P[0]` over the items of support
//! `>= minsup`, the others over these items plus epsilon, as in OscaR's
//! examples) and post the global.
//!
//! # Support
//!
//! [`Ppic`], [`Ppdc`], [`PpMixed`]: the number of sequences of which the
//! pattern is a subsequence ([`support`]). [`PpicT`]: the number of sequences
//! with an occurrence satisfying the time constraints
//! ([`support_with_time`]).
//!
//! # Differences from OscaR (documented choices)
//!
//! * Position 0 is pruned at the root with the item supports (OscaR only
//!   checks it once bound) and the epsilon-tail form is enforced in both
//!   directions; OscaR indexes `P(v - 1)` out of bounds when `P(0)` is
//!   epsilon.
//! * `PpicT`: `min_span` is enforced (OscaR ignores it) on patterns of at
//!   least two items; `min_gap = 0` means "any later position" (OscaR maps
//!   0 to 1, which differs only for equal timestamps); the next position is
//!   pruned with exact extension supports (OscaR's `PPICt` never prunes) and
//!   no embedding is dropped by OscaR's early `break`s.
//! * Per-sequence first/last-position tables are sparse (binary search)
//!   instead of dense `[sid][item]`.

pub(crate) mod driver;
mod ppdc;
mod ppic;
pub(crate) mod ppict;
mod ppmixed;
pub(crate) mod tables;
pub(crate) mod window;

pub use ppdc::Ppdc;
pub use ppic::{Ppic, PpicSup};
pub use ppict::PpicT;
pub use ppmixed::PpMixed;

use crate::data::SequenceDb;
use crate::MiningError;
use yanju_core::{
    variables::{VarId, VariableStore},
    Domain, Solver, StateManager,
};

/// Time constraints of [`PpicT`] and [`crate::fem::EpisodeSupportT`]
/// (OscaR `TimeOption`), in the time unit of the database (positions
/// `1..=len` when it is untimed). For an occurrence at positions
/// `i_1 < .. < i_k` with times `t`:
/// `min_gap <= t[i_{j+1}] - t[i_j] <= max_gap` and
/// `min_span <= t[i_k] - t[i_1] <= max_span` (`min_span` only when `k >= 2`).
///
/// [`TimeOptions::default`] (`0, u64::MAX, 0, u64::MAX`) constrains nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeOptions {
    pub min_span: u64,
    pub max_span: u64,
    pub min_gap: u64,
    pub max_gap: u64,
}

impl TimeOptions {
    /// OscaR's argument order: `TimeOption(minspan, maxspan, mingap, maxgap)`.
    pub fn new(min_span: u64, max_span: u64, min_gap: u64, max_gap: u64) -> Self {
        TimeOptions {
            min_span,
            max_span,
            min_gap,
            max_gap,
        }
    }
}

impl Default for TimeOptions {
    fn default() -> Self {
        TimeOptions::new(0, u64::MAX, 0, u64::MAX)
    }
}

/// Create the pattern variables `P[0..max_len)`: `P[0]` over `items`, the
/// others over `{0} ∪ items`. With no item, `P[0] = {0}` (the globals then
/// fail at the root: no solution). Panics if `max_len == 0`.
pub fn pattern_vars<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    items: &[u32],
) -> Vec<VarId> {
    pattern_vars_with(solver, max_len, items, items)
}

/// Like [`pattern_vars`] with different item sets for `P[0]` (`first`) and
/// for the other positions (`rest`, plus epsilon).
pub fn pattern_vars_with<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    first: &[u32],
    rest: &[u32],
) -> Vec<VarId> {
    assert!(max_len > 0, "a pattern needs at least one position");
    let first: Vec<i64> = if first.is_empty() {
        vec![0]
    } else {
        first.iter().map(|&i| i as i64).collect()
    };
    let rest: Vec<i64> = std::iter::once(0)
        .chain(rest.iter().map(|&i| i as i64))
        .collect();
    let mut vars = vec![solver.add_int_var(Domain::from_values(&first))];
    for _ in 1..max_len {
        vars.push(solver.add_int_var(Domain::from_values(&rest)));
    }
    vars
}

/// The pattern of a solution: the values of `vars` up to the first epsilon.
/// Unfixed variables are read at their minimum.
pub fn decode<S: StateManager>(store: &VariableStore<S>, vars: &[VarId]) -> Vec<u32> {
    vars.iter()
        .map(|&x| store.get_int_var(x).min())
        .take_while(|&v| v > 0)
        .map(driver::item_of)
        .collect()
}

macro_rules! post_fn {
    ($(#[$doc:meta])* $name:ident, $ty:ident) => {
        $(#[$doc])*
        ///
        /// Creates `P[0..max_len)` with [`pattern_vars`] over the items of
        /// support `>= minsup` and returns them. Panics if `max_len == 0`.
        /// Call `add_property` (if any) before, like for any constraint.
        pub fn $name<S: StateManager>(
            solver: &mut Solver<S>,
            max_len: usize,
            minsup: usize,
            db: &SequenceDb,
        ) -> Vec<VarId> {
            let vars = pattern_vars(solver, max_len, &db.frequent_items(minsup.max(1)));
            let id = solver.next_prop_id();
            let c = $ty::new(id, vars.clone(), minsup, db, solver.state_manager_mut());
            solver.add_constraint(c);
            vars
        }
    };
}

post_fn!(
    /// Post [`Ppic`] (frequent sequential patterns of `db`).
    post_ppic,
    Ppic
);
post_fn!(
    /// Post [`Ppdc`] (frequent sequential patterns of `db`).
    post_ppdc,
    Ppdc
);
post_fn!(
    /// Post [`PpMixed`] (frequent sequential patterns of `db`).
    post_ppmixed,
    PpMixed
);

/// Post [`PpicT`] (frequent time-constrained sequential patterns of `db`).
/// Creates `P[0..max_len)` with [`pattern_vars`] over the items of support
/// `>= minsup` and returns them. Errors if `max_len == 0` or a sequence has
/// decreasing timestamps.
pub fn post_ppict<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    db: &SequenceDb,
    opts: TimeOptions,
) -> Result<Vec<VarId>, MiningError> {
    post_ppict_with(solver, max_len, minsup, db, opts, false)
}

/// [`post_ppict`], with PPICt's minimum-span bound on when `span_bound`
/// ([`PpicT::enable_span_bound`]).
pub fn post_ppict_with<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    db: &SequenceDb,
    opts: TimeOptions,
    span_bound: bool,
) -> Result<Vec<VarId>, MiningError> {
    if max_len == 0 {
        return Err(MiningError::InvalidParameter(
            "a pattern needs at least one position".into(),
        ));
    }
    let vars = pattern_vars(solver, max_len, &db.frequent_items(minsup.max(1)));
    let id = solver.next_prop_id();
    let mut c = PpicT::new(
        id,
        vars.clone(),
        minsup,
        db,
        opts,
        solver.state_manager_mut(),
    )?;
    if span_bound {
        c.enable_span_bound();
    }
    solver.add_constraint(c);
    Ok(vars)
}

/// Reference definition of the support of [`Ppic`] / [`Ppdc`] /
/// [`PpMixed`]: number of sequences of `db` having `pattern` as a
/// subsequence (the empty pattern is in every sequence). Not optimised.
pub fn support(db: &SequenceDb, pattern: &[u32]) -> usize {
    db.sequences()
        .iter()
        .filter(|s| {
            let mut k = 0;
            for &x in s.iter() {
                if k < pattern.len() && x == pattern[k] {
                    k += 1;
                }
            }
            k == pattern.len()
        })
        .count()
}

/// True if `pattern` (non-empty, `items[f] == pattern[0]`) has an occurrence
/// starting at `f` satisfying `opts` (see [`TimeOptions`]). Reference
/// dynamic programme over reachable end positions, O(k * len^2).
pub(crate) fn occurs_from(
    items: &[u32],
    times: &[u64],
    f: usize,
    pattern: &[u32],
    opts: &TimeOptions,
) -> bool {
    let len = items.len();
    let mut reach = vec![false; len];
    reach[f] = true;
    for &p in &pattern[1..] {
        let mut next = vec![false; len];
        for e in (0..len).filter(|&e| reach[e]) {
            for u in e + 1..len {
                let gap = times[u] as i128 - times[e] as i128;
                let span = times[u] as i128 - times[f] as i128;
                if items[u] == p
                    && gap >= opts.min_gap as i128
                    && gap <= opts.max_gap as i128
                    && span <= opts.max_span as i128
                {
                    next[u] = true;
                }
            }
        }
        reach = next;
    }
    if pattern.len() == 1 {
        return true;
    }
    (0..len).any(|u| reach[u] && times[u] as i128 - times[f] as i128 >= opts.min_span as i128)
}

/// Reference definition of the support of [`PpicT`]: number of sequences of
/// `db` in which `pattern` occurs under `opts` (times: the timestamps, or
/// positions `1..=len` when untimed). 0 for the empty pattern. Not
/// optimised.
pub fn support_with_time(db: &SequenceDb, pattern: &[u32], opts: &TimeOptions) -> usize {
    if pattern.is_empty() {
        return 0;
    }
    let times = db.times_or_positions();
    db.sequences()
        .iter()
        .zip(&times)
        .filter(|(s, t)| {
            (0..s.len()).any(|f| s[f] == pattern[0] && occurs_from(s, t, f, pattern, opts))
        })
        .count()
}

/// Number of sequences with an occurrence of `pattern` (at least two
/// symbols) of span `t[last] - t[first] >= min_span`, without gap or
/// maximum-span constraint (the minimum-span post-filter): the largest span in a
/// sequence pairs the earliest occurrence of `pattern[0]` with the latest
/// embedding of `pattern[1..]` (matched greedily from the right), when the
/// latter starts after the former. `times` as
/// [`SequenceDb::times_or_positions`] (non-decreasing; a decreasing pair is
/// read as span 0, the subtraction saturates). O(total length).
pub fn min_span_support_in(
    seqs: &[Box<[u32]>],
    times: &[Vec<u64>],
    pattern: &[u32],
    min_span: u64,
) -> usize {
    assert!(pattern.len() >= 2, "min_span_support: two symbols or more");
    seqs.iter()
        .zip(times)
        .filter(|(s, t)| {
            let Some(f0) = s.iter().position(|&x| x == pattern[0]) else {
                return false;
            };
            // Right-greedy embedding of pattern[1..].
            let mut k = pattern.len() - 1;
            let mut end = None;
            let mut r1 = None;
            for u in (0..s.len()).rev() {
                if s[u] == pattern[k] {
                    if end.is_none() {
                        end = Some(u);
                    }
                    if k == 1 {
                        r1 = Some(u);
                        break;
                    }
                    k -= 1;
                }
            }
            match (r1, end) {
                (Some(r1), Some(e)) if f0 < r1 => t[e].saturating_sub(t[f0]) >= min_span,
                _ => false,
            }
        })
        .count()
}

/// [`min_span_support_in`] on `db` (computes the times on each call).
pub fn min_span_support(db: &SequenceDb, pattern: &[u32], min_span: u64) -> usize {
    min_span_support_in(db.sequences(), &db.times_or_positions(), pattern, min_span)
}

/// Post [`PpicSup`] (the support of the pattern `vars` in `db`, as the
/// integer variable `sup`). `db` must use the item ids of `vars`. Call at
/// depth 0.
pub fn post_ppic_sup<S: StateManager>(
    solver: &mut Solver<S>,
    vars: &[VarId],
    sup: VarId,
    db: &SequenceDb,
) {
    let id = solver.next_prop_id();
    let c = PpicSup::new(id, vars.to_vec(), sup, db, solver.state_manager_mut());
    solver.add_constraint(c);
}

/// Does `pat` occur in the sequence `(seq, times)` as the OscaR PPICt
/// (the jar released with the paper and OscaR-ML `PPICt.projectSDB`) finds
/// it? A replay of its
/// projection, minimum span 0: embeddings are extended within the window
/// `[nextPosGap(end), min(t[end] + max_gap, t[first] + max_span)]`, and the
/// window of embedding `k` is **cut at the end time of embedding `k + 1`**
/// when `t[end_k] - t[first_k] > min_gap` (the truncation that under-counts
/// supports); the support scan
/// stops once it reaches the end of the sequence. Not optimised.
///
/// The empty pattern gives `false`. `t` has one time per symbol of `seq`
/// (panics otherwise); decreasing times are read as gaps of 0 (the
/// subtractions saturate).
pub fn oscar_ppict_occurs(seq: &[u32], t: &[u64], pat: &[u32], o: &TimeOptions) -> bool {
    assert_eq!(
        seq.len(),
        t.len(),
        "oscar_ppict_occurs: one time per symbol"
    );
    if pat.is_empty() {
        return false;
    }
    let l = seq.len();
    let (m, n, y) = (o.min_gap, o.max_gap, o.max_span);
    let next_pos_gap = |p: usize| {
        (p..l)
            .find(|&u| t[u] >= t[p].saturating_add(m))
            .unwrap_or(l + 1)
    };
    let update_support = |first: usize, end: usize, last: usize| {
        let mut u = next_pos_gap(end).max(last);
        let mt = t[end].saturating_add(n).min(t[first].saturating_add(y));
        while u < l && t[u] <= mt {
            u += 1;
        }
        u
    };
    let mut embs: Vec<(usize, usize)> = Vec::new();
    let mut cur = 0;
    for (pos, &sym) in seq.iter().enumerate().take(l) {
        if sym == pat[0] {
            embs.push((pos, pos));
            cur = update_support(pos, pos, cur);
            if cur > l.saturating_sub(1) {
                break;
            }
        }
    }
    for &item in &pat[1..] {
        let (mut new, mut cur, mut stop, mut k) = (Vec::new(), 0, false, 0);
        while !stop && k < embs.len() {
            let (f, e) = embs[k];
            let mut mt = t[e].saturating_add(n).min(t[f].saturating_add(y));
            if t[e].saturating_sub(t[f]) > m && k + 1 < embs.len() {
                mt = mt.min(t[embs[k + 1].1]);
            }
            let mut u = next_pos_gap(e);
            while !stop && u < l && t[u] <= mt {
                if seq[u] == item {
                    new.push((f, u));
                    cur = update_support(f, u, cur);
                    if cur > l.saturating_sub(1) {
                        stop = true;
                    }
                }
                u += 1;
            }
            k += 1;
        }
        embs = new;
        if embs.is_empty() {
            return false;
        }
    }
    !embs.is_empty() || pat.len() == 1
}

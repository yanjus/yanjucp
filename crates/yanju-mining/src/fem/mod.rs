// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Frequent episode mining globals (OscaR-ML `Constraints/fem`):
//! [`EpisodeSupport`] and [`EpisodeSupportT`] over one long
//! [`EventSequence`].
//!
//! Same pattern model as [`crate::spm`] (`P[0..L)` over `{0} ∪ items`,
//! epsilon tail, [`decode`]). The support of an episode counts its
//! occurrences by **start position** in the long sequence: the number of
//! positions `i` holding the first event such that the rest of the episode
//! occurs after `i` (under the [`TimeOptions`] for [`EpisodeSupportT`]).
//! Several starts may share the same later events: in `A B C A A B` the
//! episode `<A B>` has support 3 (starts 0, 3 and 4). See [`support`] and
//! [`support_with_time`].
//!
//! Episodes in a long event sequence are due to H. Mannila, H. Toivonen,
//! A. I. Verkamo, "Discovery of frequent episodes in event sequences", Data
//! Mining and Knowledge Discovery 1(3), 1997,
//! <https://doi.org/10.1023/A:1009748302351>. The two globals are from the
//! author's paper: Q. Cappart, J. O. R. Aoga, P. Schaus, "EpisodeSupport: a
//! global constraint for mining frequent patterns in a long sequence of
//! events", CPAIOR 2018, <https://doi.org/10.1007/978-3-319-93031-2_7>.
//!
//! # Differences from OscaR (documented choices)
//!
//! * As for `spm`: position 0 pruned at the root, epsilon-tail form enforced
//!   both ways, no out-of-bounds read when `P(0)` is epsilon.
//! * `EpisodeSupportT`: consecutive events always use distinct positions
//!   (OscaR's `nextPosGap` lets `min_gap = 0` reuse the current position, so
//!   `<A A>` would match a single `A`); the end positions of one start are
//!   kept sorted and distinct (OscaR may duplicate them), and the next
//!   position is pruned with exact extension supports that also respect the
//!   maximum span (OscaR only uses the maximum gap there). OscaR's
//!   EpisodeSupportT also drops, after each projection, the items that cannot
//!   extend the prefix from a valid-item set shared by all deeper positions,
//!   which loses episodes under a maximum gap (`C A B` in OscaR's own ubilog
//!   test output); the propagators here never do that.
//! * The posting helpers keep every item of the sequence at positions `>= 1`
//!   ([`episode_vars`]); OscaR's examples restrict all positions to the
//!   frequent items, which loses episodes ending with a rare event.

pub(crate) mod episode;
pub(crate) mod episode_t;

pub use crate::spm::{decode, pattern_vars, pattern_vars_with, TimeOptions};
pub use episode::EpisodeSupport;
pub use episode_t::EpisodeSupportT;

use crate::data::EventSequence;
use crate::spm::occurs_from;
use yanju_core::{variables::VarId, Solver, StateManager};

/// Post [`EpisodeSupport`] on new episode variables `P[0..max_len)` and
/// return them: `P[0]` over the items with at least `minsup` occurrences,
/// the other positions over every item of `seq` plus epsilon (see
/// [`episode_vars`]). Panics if `max_len == 0`.
pub fn post_episode_support<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    seq: &EventSequence,
) -> Vec<VarId> {
    let vars = episode_vars(solver, max_len, minsup, seq);
    let id = solver.next_prop_id();
    let c = EpisodeSupport::new(id, vars.clone(), minsup, seq, solver.state_manager_mut());
    solver.add_constraint(c);
    vars
}

/// Post [`EpisodeSupportT`] on new episode variables `P[0..max_len)` (see
/// [`episode_vars`]) and return them. Panics if `max_len == 0`.
pub fn post_episode_support_t<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    seq: &EventSequence,
    opts: TimeOptions,
) -> Vec<VarId> {
    let vars = episode_vars(solver, max_len, minsup, seq);
    let id = solver.next_prop_id();
    let c = EpisodeSupportT::new(
        id,
        vars.clone(),
        minsup,
        seq,
        opts,
        solver.state_manager_mut(),
    );
    solver.add_constraint(c);
    vars
}

/// Episode variables `P[0..max_len)` for `seq`: `P[0]` over the items with
/// at least `minsup` occurrences (an episode's support never exceeds the
/// occurrences of its first event), the other positions over every item of
/// `seq` plus epsilon. OscaR's examples restrict every position to the
/// frequent items, which loses episodes: with support counted by start, a
/// rare event can end a frequent episode (`<A B>` has support 3 in
/// `A A A B`). Panics if `max_len == 0`.
pub fn episode_vars<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    seq: &EventSequence,
) -> Vec<VarId> {
    pattern_vars_with(
        solver,
        max_len,
        &seq.frequent_items(minsup.max(1)),
        &seq.frequent_items(1),
    )
}

/// Reference definition of the support of [`EpisodeSupport`]: number of
/// positions `i` with `seq[i] = episode[0]` such that `episode[1..]` is a
/// subsequence of `seq[i+1..]`. 0 for the empty episode. Not optimised.
pub fn support(seq: &EventSequence, episode: &[u32]) -> usize {
    let Some((&first, rest)) = episode.split_first() else {
        return 0;
    };
    let items = seq.items();
    (0..items.len())
        .filter(|&i| {
            if items[i] != first {
                return false;
            }
            let mut k = 0;
            for &x in &items[i + 1..] {
                if k < rest.len() && x == rest[k] {
                    k += 1;
                }
            }
            k == rest.len()
        })
        .count()
}

/// Reference definition of the support of [`EpisodeSupportT`]: number of
/// start positions with an occurrence satisfying `opts` (times: the
/// timestamps, or positions `1..=len` when untimed). 0 for the empty
/// episode. Not optimised.
pub fn support_with_time(seq: &EventSequence, episode: &[u32], opts: &TimeOptions) -> usize {
    if episode.is_empty() {
        return 0;
    }
    let items = seq.items();
    let times = seq.times_or_positions();
    (0..items.len())
        .filter(|&f| items[f] == episode[0] && occurs_from(items, &times, f, episode, opts))
        .count()
}

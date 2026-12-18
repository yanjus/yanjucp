// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ClosedFim`: closed frequent itemsets (OscaR `ClosedFIM`).

use super::cover::Cover;
use crate::data::TransactionDb;
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::{ReversiblePrimitive, StateManager};
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// The itemset `{i : items[i] = 1}` is frequent (cover of at least `minsup`
/// transactions) **and closed**: no item outside it occurs in every
/// transaction of its cover. Port of OscaR's `ClosedFIM` (with `delta = 0`,
/// the only value OscaR uses).
///
/// `items[i]` is the 0/1 variable of item id `i` (`items.len() ==
/// db.n_items()`).
///
/// Filtering: besides the [`Fim`](super::Fim) rules, an unbound item whose
/// column contains the cover is fixed to 1 (it is in the closure), and the
/// constraint fails if an item fixed to 0 has a column containing the cover.
/// Items fixed to 0 stay under watch until their cover-intersection drops
/// below `minsup` (from then on they can never contain the cover).
///
/// Idempotent (the items it fixes leave the cover unchanged). Not stateless.
///
/// [`ClosedFimOptions`] adds the two per-node shortcuts that [`Fim`](super::Fim)
/// and the pattern-variable `ClosedItemset` use ("ClosedFim+"):
/// they change the work per node, never the filtering (same tree). The
/// shortcuts are an original technique of J. O. R. Aoga (YAnJu), on top of
/// the CoverSize paper below; no published reference.
///
/// From the author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a
/// global constraint for frequency-based itemset mining", CP 2017,
/// <https://doi.org/10.1007/978-3-319-66158-2_34>; the reversible cover
/// follows Compact-Table (J. Demeulenaere et al., CP 2016,
/// <https://doi.org/10.1007/978-3-319-44953-1_14>). Ported from OscaR-ML
/// `ClosedFIM` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and P. Schaus).
/// Closed itemsets: N. Pasquier, Y. Bastide, R. Taouil, L. Lakhal,
/// "Discovering frequent closed itemsets for association rules", ICDT 1999,
/// <https://doi.org/10.1007/3-540-49257-7_25>.
pub struct ClosedFim<S: StateManager> {
    id: PropId,
    minsup: usize,
    cover: Cover<S>,
    opts: ClosedFimOptions,
    /// `skip_refuted`: items fixed to 0 taken out of the counted list
    /// (`zeros[..n_zeros]`, a trailed stack: only pushed within a branch).
    zeros: Vec<u32>,
    n_zeros: S::ReversibleUsize,
    /// `rescan_on_cover_change`: a full scan happened on this branch.
    scanned: S::ReversibleBool,
}

/// The ClosedFim+ shortcuts (both off: OscaR's `ClosedFIM`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosedFimOptions {
    /// Skip refuted items: an item fixed to 0 leaves the counted list at
    /// once and is only checked for `cover ⊆ T_i` (failure) by an
    /// early-exit subset test, never counted (OscaR keeps it in the list and
    /// counts `|cover ∩ T_i|` until it drops below `minsup`).
    pub skip_refuted: bool,
    /// Rescan only when the cover changed: when no item was fixed to 1
    /// since the last scan on this branch (or the new ones left the cover
    /// unchanged), skip the scan. Sound: with the cover unchanged, the items
    /// fixed to 0 since then were unbound at that scan and not in the
    /// closure, and the other counts are unchanged.
    pub rescan_on_cover_change: bool,
}

impl<S: StateManager> ClosedFim<S> {
    /// Errors if `items.len() != db.n_items()`.
    pub fn new(
        id: PropId,
        items: Vec<VarId>,
        minsup: usize,
        db: &TransactionDb,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        Self::with_options(id, items, minsup, db, ClosedFimOptions::default(), sm)
    }

    /// With the ClosedFim+ shortcuts of `opts`.
    pub fn with_options(
        id: PropId,
        items: Vec<VarId>,
        minsup: usize,
        db: &TransactionDb,
        opts: ClosedFimOptions,
        sm: &mut S,
    ) -> Result<Self, MiningError> {
        let cover = Cover::new(items, db, sm)?;
        Ok(ClosedFim {
            id,
            minsup,
            zeros: vec![0; cover.list.len()],
            cover,
            opts,
            n_zeros: sm.make_reversible_usize(0),
            scanned: sm.make_reversible_bool(false),
        })
    }

    /// The minimum support.
    pub fn minsup(&self) -> usize {
        self.minsup
    }
}

impl<S: StateManager> Propagator<S> for ClosedFim<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let skip = self.opts.skip_refuted;
        let c = &mut self.cover;
        let mut changed = false;
        let mut cover_changed = false;
        let mut nu = c.n_unbound();
        let mut nz = self.n_zeros.get();
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            let (lo, hi) = c.bounds(store, idx);
            if lo == 1 {
                cover_changed |= c.coverage.intersect_with(&c.columns[idx as usize], sm);
                nu = c.remove_at(i, nu);
            } else if skip && hi == 0 {
                nu = c.remove_at(i, nu);
                self.zeros[nz] = idx;
                nz += 1;
            }
        }
        if skip {
            self.n_zeros.set(nz, sm);
        }
        if self.opts.rescan_on_cover_change {
            if !cover_changed && self.scanned.get() {
                c.n_u.set(nu, sm);
                return PropagResult::NoChange;
            }
            self.scanned.set(true, sm);
        }
        let card = c.coverage.count();
        if card < self.minsup {
            return PropagResult::Failure;
        }
        if skip
            && self.zeros[..nz]
                .iter()
                .any(|&z| c.coverage.is_subset_of(&c.columns[z as usize]))
        {
            // A refuted item contains the cover: the itemset is not closed.
            return PropagResult::Failure;
        }
        let mut i = nu;
        while i > 0 {
            i -= 1;
            let idx = c.list[i];
            // Exact when >= minsup; when < minsup it is < minsup <= card,
            // so the `== card` tests below are never wrongly true.
            let card_idx = c
                .coverage
                .intersect_count_bounded(&c.columns[idx as usize], self.minsup);
            let (lo, hi) = c.bounds(store, idx);
            if hi == 0 {
                if card_idx == card {
                    // A 0-item contains the cover: the itemset is not closed.
                    return PropagResult::Failure;
                } else if card_idx < self.minsup {
                    nu = c.remove_at(i, nu);
                }
            } else if lo < hi {
                if card_idx < self.minsup {
                    nu = c.remove_at(i, nu);
                    try_prop!(c.fix(sm, store, idx, 0), changed);
                } else if card_idx == card {
                    nu = c.remove_at(i, nu);
                    try_prop!(c.fix(sm, store, idx, 1), changed);
                }
            }
        }
        c.n_u.set(nu, sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("ClosedFim", scope: cover.items, idempotent: true);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ClosedItemset`: the itemset is closed (report §6.4; the Java
//! prototype's `ClosedItemset`).

use super::{ItemsetPatternVar, PatternVar};
use crate::util::try_prop;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};
use yanju_propagators::bitset::ReversibleSparseBitSet;

/// Variants of [`ClosedItemset`] for the kernel-sharing experiments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosedOptions {
    /// Keep a private copy of the cover, intersected with the column of
    /// every newly required item at each wake-up, instead of reading the
    /// variable's cover (same rules, same tree; measures not sharing).
    pub unshared: bool,
    /// Also apply the domain-consistency rule of `CoverClosure` /
    /// ClosedPattern (N. Lazaar, Y. Lebbah, S. Loudni, M. Maamar,
    /// V. Lemière, C. Bessiere, P. Boizumault, "A global constraint for
    /// closed frequent pattern mining", CP 2016,
    /// <https://doi.org/10.1007/978-3-319-44953-1_22>) with this support
    /// threshold: a possible item `u` is excluded when some excluded item
    /// `o` has `C_M ∩ T_u ⊆ T_o` (requiring `u` would put `o` in the
    /// closure). Only
    /// excluded items with `|C_M ∩ T_o| >= minsup` can trigger it (a
    /// frequent completion through `u` covers at least `minsup`).
    pub dc_minsup: Option<usize>,
}

/// The itemset of `var` is closed: no item outside it occurs in every
/// transaction of its cover (closed itemsets of N. Pasquier, Y. Bastide,
/// R. Taouil, L. Lakhal, "Discovering frequent closed itemsets for
/// association rules", ICDT 1999,
/// <https://doi.org/10.1007/3-540-49257-7_25>).
///
/// Filtering, on the variable's cover `C_M`: a possible item `j` with
/// `C_M ⊆ T_j` is required (it is in the closure, and requiring it leaves
/// the cover unchanged, so one pass suffices); the constraint fails if an
/// excluded item `j` has `C_M ⊆ T_j` (the itemset could only end non-closed).
/// The excluded items must be checked: a test on the support lower bound
/// alone would accept non-closed itemsets.
/// With [`ClosedOptions::dc_minsup`], also the exclusion rule above.
///
/// Like [`MinSupport`](super::MinSupport), the scan runs only when the
/// kernel grew since the last scan on this branch: with the cover unchanged,
/// the items excluded since then were possible at that scan and not in the
/// closure. (With the DC rule, also when the excluded set grew.) Item 0
/// (epsilon, never in an itemset) is not examined.
///
/// Idempotent without the DC rule (one exclusion can enable another, so the
/// DC variant asks to be re-run). Not stateless. Allocation-free after the
/// first scan.
pub struct ClosedItemset<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    /// `kernel_len` at the end of the last scan on this branch
    /// (`usize::MAX`: never scanned).
    scanned_at: S::ReversibleUsize,
    /// Number of excluded items at the end of the last scan (DC rule only).
    scanned_excl: S::ReversibleUsize,
    buf: Vec<u32>,
    watch: Vec<u32>,
    /// Coarse-events ablation: never skip a wake-up.
    coarse: bool,
    /// Private-cover variant: the cover and the number of required items
    /// applied to it.
    own: Option<(ReversibleSparseBitSet<S>, S::ReversibleUsize)>,
    dc_minsup: Option<usize>,
}

impl<S: StateManager> ClosedItemset<S> {
    /// `var` must be an [`ItemsetPatternVar`] when propagating. Create it at
    /// depth 0.
    pub fn new(id: PropId, var: VarId, sm: &mut S) -> Self {
        Self::with_options(id, var, 0, ClosedOptions::default(), sm)
    }

    /// With the private-cover / DC options; `n_trans` is the number of
    /// transactions of the variable (used by the private cover).
    pub fn with_options(
        id: PropId,
        var: VarId,
        n_trans: usize,
        opts: ClosedOptions,
        sm: &mut S,
    ) -> Self {
        let own = opts.unshared.then(|| {
            (
                ReversibleSparseBitSet::full(n_trans, sm),
                sm.make_reversible_usize(0),
            )
        });
        ClosedItemset {
            id,
            scope: [var],
            scanned_at: sm.make_reversible_usize(usize::MAX),
            scanned_excl: sm.make_reversible_usize(usize::MAX),
            buf: Vec::new(),
            watch: Vec::new(),
            coarse: super::ablation::ablation().coarse_events,
            own,
            dc_minsup: opts.dc_minsup,
        }
    }
}

impl<S: StateManager> Propagator<S> for ClosedItemset<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<ItemsetPatternVar<S>>(self.scope[0])
            .expect("ClosedItemset: not an ItemsetPatternVar");
        let kernel = v.kernel_len();
        let excl = v.excluded().len();
        if !self.coarse
            && kernel == self.scanned_at.get()
            && (self.dc_minsup.is_none() || excl == self.scanned_excl.get())
        {
            return PropagResult::NoChange;
        }
        // Private-cover variant: bring the cover up to the required items.
        if let Some((cov, applied)) = &mut self.own {
            for k in applied.get()..kernel {
                cov.intersect_with(v.column(v.required()[k]), sm);
            }
            applied.set(kernel, sm);
        }
        let mut changed = false;
        match &self.own {
            None => {
                if v.excluded().iter().any(|&j| j != 0 && v.cover_subset_of(j)) {
                    return PropagResult::Failure;
                }
                self.buf.clear();
                self.buf.extend_from_slice(v.possible());
                for &j in &self.buf {
                    if v.cover_subset_of(j) {
                        try_prop!(v.require(j, sm), changed);
                    }
                }
            }
            Some((cov, _)) => {
                if v.excluded()
                    .iter()
                    .any(|&j| j != 0 && cov.is_subset_of(v.column(j)))
                {
                    return PropagResult::Failure;
                }
                self.buf.clear();
                self.buf.extend_from_slice(v.possible());
                for &j in &self.buf {
                    if cov.is_subset_of(v.column(j)) {
                        try_prop!(v.require(j, sm), changed);
                    }
                }
            }
        }
        if let Some(ms) = self.dc_minsup {
            // Requiring closure items left the cover unchanged. The count
            // before this pass is recorded, so that items excluded here
            // trigger one more pass (they may exclude others).
            let excl_before = v.excluded().len();
            self.watch.clear();
            for &o in v.excluded() {
                if o != 0 && v.cover().intersect_count_bounded(v.column(o), ms) >= ms {
                    self.watch.push(o);
                }
            }
            if !self.watch.is_empty() {
                self.buf.clear();
                self.buf.extend_from_slice(v.possible());
                for &u in &self.buf {
                    let col_u = v.column(u);
                    let hit = self
                        .watch
                        .iter()
                        .any(|&o| v.cover().intersection_is_subset_of(col_u, v.column(o)));
                    if hit {
                        try_prop!(v.exclude(u, sm), changed);
                    }
                }
            }
            self.scanned_excl.set(excl_before, sm);
        }
        self.scanned_at.set(v.kernel_len(), sm);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("ClosedItemset", scope: scope);

    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else if self.dc_minsup.is_some() {
            yanju_core::events::KERNEL | yanju_core::events::REMOVAL
        } else {
            yanju_core::events::KERNEL
        }
    }

    fn is_idempotent(&self) -> bool {
        self.dc_minsup.is_none()
    }
}

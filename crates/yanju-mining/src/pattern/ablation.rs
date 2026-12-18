// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Ablation switches of the PatternVar study (report §10.7).
//!
//! Process-wide settings read when a variable or a constraint is **built**
//! (never during propagation), so that an experiment runner can build one
//! model per process under a given setting. The defaults are the normal
//! behaviour; every setting enumerates the same solutions.
//!
//! * [`Ablation::coarse_events`] (coarse vs fine events): the
//!   pattern constraints normally skip a wake-up when the part of the
//!   variable they depend on did not change (the reversible `kernel_len`
//!   markers of [`MinSupport`](super::MinSupport),
//!   [`ClosedItemset`](super::ClosedItemset) and
//!   [`PatternSupport`](super::PatternSupport)); coarse events disable these
//!   skips, so every change of the variable triggers a full re-scan.
//! * [`Ablation::dyn_dispatch`] (generic vs specialised calls):
//!   [`MinSupport`](super::MinSupport) normally calls the variable through
//!   its monomorphised type; with this switch it goes through
//!   `&mut dyn PatternVar` (one virtual call per query).
//! * [`Ablation::support_cache`] (support caches, report §11.4):
//!   how [`ItemsetPatternVar`](super::ItemsetPatternVar) answers extension
//!   support queries — see [`SupportCache`].
//!
//! Dense vs sparse covers are switched in yanju-propagators
//! ([`yanju_propagators::set_dense_mode`]).

use std::sync::atomic::{AtomicU8, Ordering};

/// Strategies for the extension supports `|C_M ∩ T_i|` of an itemset
/// variable (report §11.4). Original technique of J. O. R. Aoga (YAnJu),
/// from the author's report (PatternVar).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SupportCache {
    /// 1. Computed on demand (bitset intersection count). Default.
    #[default]
    OnDemand,
    /// 2. Cached per item and cover state; an entry is valid while the cover
    ///    is the one it was computed for (a cover version number, restored
    ///    on backtrack, tags every entry).
    Cached,
    /// 3. Maintained incrementally: a trailed count per item, decremented
    ///    for every transaction that leaves the cover (needs the horizontal
    ///    rows; costs `Σ |t|` over the removed transactions per require).
    Incremental,
}

/// The ablation settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ablation {
    pub coarse_events: bool,
    pub dyn_dispatch: bool,
    pub support_cache: SupportCache,
    /// [`MinSupport`](super::MinSupport) handles the candidates as
    /// heap-allocated refinement objects (`Box<dyn Refinement>`, one per
    /// candidate and scan, queried and refuted through virtual calls)
    /// instead of `u32` codes.
    pub refinement_objects: bool,
}

static FLAGS: AtomicU8 = AtomicU8::new(0);

/// Set the ablation used by the variables and constraints built afterwards.
///
/// Process-wide (every solver and thread of the process): meant for
/// experiment binaries that build one configuration at a time, not for
/// libraries or concurrent solvers.
pub fn set_ablation(a: Ablation) {
    let cache = match a.support_cache {
        SupportCache::OnDemand => 0,
        SupportCache::Cached => 1,
        SupportCache::Incremental => 2,
    };
    let v = u8::from(a.coarse_events)
        | u8::from(a.dyn_dispatch) << 1
        | cache << 2
        | u8::from(a.refinement_objects) << 4;
    FLAGS.store(v, Ordering::Relaxed);
}

/// The current ablation settings.
pub fn ablation() -> Ablation {
    let v = FLAGS.load(Ordering::Relaxed);
    Ablation {
        coarse_events: v & 1 != 0,
        dyn_dispatch: v & 2 != 0,
        refinement_objects: v & 16 != 0,
        support_cache: match v >> 2 & 3 {
            1 => SupportCache::Cached,
            2 => SupportCache::Incremental,
            _ => SupportCache::OnDemand,
        },
    }
}

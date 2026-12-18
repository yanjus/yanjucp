// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `ClassSupport`: the support of an itemset variable in one class of the
//! transactions (Java `ItemsetSupportIn`), read off the variable's cover;
//! `ClassSupports`: the same for several classes with one cover scan.

use super::{ItemsetPatternVar, PatternVar};
use crate::util::try_prop;
use std::sync::Arc;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};
use yanju_propagators::bitset::BitSet;

/// `sup = |C_X ∩ K|`: the number of transactions of the class `K` (a set of
/// transaction ids of the variable's database, e.g. the positive ones)
/// containing the itemset of `var`.
///
/// The Java `ItemsetSupportIn` keeps a second reversible cover over a
/// separate class database. Here the class support is read off the
/// variable's own cover with static class columns `T_i ∩ K`, so the
/// variable's kernel is shared (same filtering, same results).
///
/// Filtering (the `CoverSize` rules of the author's paper, Schaus, Aoga &
/// Guns, CP 2017, <https://doi.org/10.1007/978-3-319-66158-2_34>,
/// restricted to `K`): refute every
/// possible item `i` with `|C_M ∩ T_i ∩ K| < min(sup)`;
/// `max(sup) <= |C_M ∩ K|`, `min(sup) >= |∩_{M∪O} T_i ∩ K|`. The rule
/// "at `|C_M ∩ K| == min(sup)` refute every item reducing it" of the Java
/// constraint is implied by the first one (see
/// [`PatternSupport`](super::PatternSupport)). The item scan is skipped
/// when the kernel and `min(sup)` are those of the last scan on the branch
/// (the counts only depend on the cover), as in `PatternSupport`.
///
/// Not idempotent. Not stateless.
pub struct ClassSupport<S: StateManager> {
    id: PropId,
    /// `[var, sup]`.
    scope: [VarId; 2],
    /// `K`, over the variable's transactions.
    mask: BitSet,
    /// `T_i ∩ K`, indexed by item id.
    columns: Vec<BitSet>,
    /// `kernel_len` and `min(sup)` of the last item scan on this branch.
    scanned_at: S::ReversibleUsize,
    scanned_theta: S::ReversibleUsize,
    /// Coarse-events ablation: never skip the item scan.
    coarse: bool,
    buf: Vec<u32>,
}

impl<S: StateManager> ClassSupport<S> {
    /// `columns` are the variable's item columns
    /// ([`ItemsetPatternVar::columns`]); `mask` has their universe. Create
    /// it at depth 0.
    pub fn new(
        id: PropId,
        var: VarId,
        sup: VarId,
        columns: &[BitSet],
        mask: BitSet,
        sm: &mut S,
    ) -> Self {
        let columns = columns
            .iter()
            .map(|c| {
                let mut c = c.clone();
                c.and_assign(&mask);
                c
            })
            .collect();
        ClassSupport {
            id,
            scope: [var, sup],
            mask,
            columns,
            scanned_at: sm.make_reversible_usize(usize::MAX),
            scanned_theta: sm.make_reversible_usize(usize::MAX),
            coarse: super::ablation::ablation().coarse_events,
            buf: Vec::new(),
        }
    }

    /// The class support variable.
    pub fn sup(&self) -> VarId {
        self.scope[1]
    }
}

impl<S: StateManager> Propagator<S> for ClassSupport<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [var, sup] = self.scope;
        let mut changed = false;
        let sup_min = store.get_int_var(sup).min().max(0);
        let v = store
            .struct_var::<ItemsetPatternVar<S>>(var)
            .expect("ClassSupport: not an ItemsetPatternVar");
        let cover = v.cover();
        let cls = cover.intersect_count(&self.mask);
        if (cls as i64) < sup_min {
            return PropagResult::Failure;
        }
        let theta = sup_min as usize;
        let kernel = v.kernel_len();
        let fresh =
            self.coarse || kernel != self.scanned_at.get() || theta != self.scanned_theta.get();
        self.buf.clear();
        if theta > 0 && fresh {
            let cols = &self.columns;
            self.buf.extend(
                v.possible()
                    .iter()
                    .copied()
                    .filter(|&i| cover.intersect_count_bounded(&cols[i as usize], theta) < theta),
            );
        }
        if fresh {
            self.scanned_at.set(kernel, sm);
            self.scanned_theta.set(theta, sm);
        }
        let vm = store
            .struct_var_mut::<ItemsetPatternVar<S>>(var)
            .expect("ClassSupport: not an ItemsetPatternVar");
        for &i in &self.buf {
            try_prop!(vm.exclude(i, sm), changed);
        }
        // With no possible item left the intersection is the cover itself.
        let lb = if vm.possible().is_empty() {
            cls
        } else {
            vm.cover().intersect_count_all(&self.columns, vm.possible())
        };
        let x = store.get_int_var_mut(sup);
        try_prop!(x.update_max(cls as i64, sm), changed);
        try_prop!(x.update_min(lb as i64, sm), changed);
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("ClassSupport", scope: scope, idempotent: false);

    /// The counts read the cover (kernel); the lower bounds also the
    /// possible items (support-bound events).
    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else {
            yanju_core::events::KERNEL | yanju_core::events::SUPPORT
        }
    }
}

/// `sup_k = |C_X ∩ K_k|` for several classes `K_k` of the variable's
/// transactions at once: the [`ClassSupport`] rules of every class, with
/// one scan of the cover per possible item for all the classes that need
/// it (instead of one scan per class), over the variable's unmasked columns
/// and the class masks. A class needs the item scan when the kernel or its
/// `min(sup_k)` changed since its last scan on the branch. Filters exactly
/// as one [`ClassSupport`] per class (same fix-point).
///
/// Not idempotent. Not stateless.
pub struct ClassSupports<S: StateManager> {
    id: PropId,
    /// `[var, sup_0, sup_1, ...]`.
    scope: Vec<VarId>,
    /// `K_k`, over the variable's transactions.
    classes: Vec<BitSet>,
    /// `T_i`, indexed by item id (the variable's columns).
    columns: Arc<[BitSet]>,
    /// Per class: `kernel_len` and `min(sup_k)` of its last item scan on
    /// this branch.
    scanned_at: Vec<S::ReversibleUsize>,
    scanned_theta: Vec<S::ReversibleUsize>,
    /// Coarse-events ablation: never skip the item scan.
    coarse: bool,
    theta: Vec<usize>,
    /// The thresholds of this scan (0 for the classes that skip it).
    scan: Vec<usize>,
    need: Vec<usize>,
    cls: Vec<usize>,
    lb: Vec<usize>,
    buf: Vec<u32>,
}

impl<S: StateManager> ClassSupports<S> {
    /// `columns` are the variable's item columns
    /// ([`ItemsetPatternVar::columns`]); `classes` (at least one) have their
    /// universe; `sups[k]` is the support in `classes[k]`. Create it at
    /// depth 0.
    pub fn new(
        id: PropId,
        var: VarId,
        sups: &[VarId],
        columns: Arc<[BitSet]>,
        classes: Vec<BitSet>,
        sm: &mut S,
    ) -> Self {
        assert!(!classes.is_empty() && classes.len() == sups.len());
        let k = classes.len();
        ClassSupports {
            id,
            scope: std::iter::once(var).chain(sups.iter().copied()).collect(),
            classes,
            columns,
            scanned_at: (0..k)
                .map(|_| sm.make_reversible_usize(usize::MAX))
                .collect(),
            scanned_theta: (0..k)
                .map(|_| sm.make_reversible_usize(usize::MAX))
                .collect(),
            coarse: super::ablation::ablation().coarse_events,
            theta: vec![0; k],
            scan: vec![0; k],
            need: vec![0; k],
            cls: vec![0; k],
            lb: vec![0; k],
            buf: Vec::new(),
        }
    }

    /// The class support variables.
    pub fn sups(&self) -> &[VarId] {
        &self.scope[1..]
    }
}

impl<S: StateManager> Propagator<S> for ClassSupports<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let var = self.scope[0];
        let mut changed = false;
        for (t, &x) in self.theta.iter_mut().zip(&self.scope[1..]) {
            *t = store.get_int_var(x).min().max(0) as usize;
        }
        let v = store
            .struct_var::<ItemsetPatternVar<S>>(var)
            .expect("ClassSupports: not an ItemsetPatternVar");
        let cover = v.cover();
        cover.class_counts(&self.classes, &self.columns, &[], &mut self.cls);
        if self.cls.iter().zip(&self.theta).any(|(&c, &t)| c < t) {
            return PropagResult::Failure;
        }
        let kernel = v.kernel_len();
        let mut any = false;
        for k in 0..self.theta.len() {
            let t = self.theta[k];
            let fresh = self.coarse
                || kernel != self.scanned_at[k].get()
                || t != self.scanned_theta[k].get();
            if fresh {
                self.scanned_at[k].set(kernel, sm);
                self.scanned_theta[k].set(t, sm);
            }
            self.scan[k] = if fresh { t } else { 0 };
            any |= self.scan[k] > 0;
        }
        self.buf.clear();
        if any && self.classes.len() == 2 {
            let (a, b) = (&self.classes[0], &self.classes[1]);
            let (na, nb) = (self.scan[0], self.scan[1]);
            for &i in v.possible() {
                if !cover.reaches_two_class_counts(&self.columns[i as usize], a, b, na, nb) {
                    self.buf.push(i);
                }
            }
        } else if any {
            for &i in v.possible() {
                self.need.copy_from_slice(&self.scan);
                if !cover.reaches_class_counts(
                    &self.columns[i as usize],
                    &self.classes,
                    &mut self.need,
                ) {
                    self.buf.push(i);
                }
            }
        }
        let vm = store
            .struct_var_mut::<ItemsetPatternVar<S>>(var)
            .expect("ClassSupports: not an ItemsetPatternVar");
        for &i in &self.buf {
            try_prop!(vm.exclude(i, sm), changed);
        }
        // With no possible item left the intersection is the cover itself.
        if vm.possible().is_empty() {
            self.lb.copy_from_slice(&self.cls);
        } else {
            vm.cover()
                .class_counts(&self.classes, &self.columns, vm.possible(), &mut self.lb);
        }
        for (k, &x) in self.scope[1..].iter().enumerate() {
            let x = store.get_int_var_mut(x);
            try_prop!(x.update_max(self.cls[k] as i64, sm), changed);
            try_prop!(x.update_min(self.lb[k] as i64, sm), changed);
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("ClassSupports", scope: scope, idempotent: false);

    /// The counts read the cover (kernel); the lower bounds also the
    /// possible items (support-bound events).
    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else {
            yanju_core::events::KERNEL | yanju_core::events::SUPPORT
        }
    }
}

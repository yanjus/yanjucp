// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Association rules `X → Y` with two itemset pattern variables over the
//! same columns: `Disjoint`, `JointMinSupport`, `MinConfidence` and
//! `NonEmpty`. Each is a generic constraint between the kernels of the two
//! variables; no rule-specific global constraint. The CP model of
//! association rules (two itemsets, disjointness, joint support,
//! confidence) is that of M.-B. Belaid, C. Bessiere, N. Lazaar, "Constraint
//! programming for association rules", SDM 2019,
//! <https://doi.org/10.1137/1.9781611975673.15>.
//!
//! Notation: `C_X`, `C_Y` the covers of the required items of `X` and `Y`
//! (the kernels), `T_e` the column of item `e`, `J = C_X ∩ C_Y` the cover of
//! `X ∪ Y`, and `L_X` the cover of `M_X ∪ O_X` (required and possible
//! items of `X`): every completion of `X` has a cover between `L_X` and
//! `C_X`.

use super::{ItemsetPatternVar, PatternVar};
use crate::util::try_prop;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};
use yanju_propagators::bitset::BitSet;

type Iv<S> = ItemsetPatternVar<S>;

fn var<S: StateManager>(store: &VariableStore<S>, v: VarId) -> &Iv<S> {
    store
        .struct_var::<Iv<S>>(v)
        .expect("rules: not an ItemsetPatternVar")
}

fn var_mut<S: StateManager>(store: &mut VariableStore<S>, v: VarId) -> &mut Iv<S> {
    store
        .struct_var_mut::<Iv<S>>(v)
        .expect("rules: not an ItemsetPatternVar")
}

fn result(changed: bool) -> PropagResult {
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

/// `|J| >= t` with `J = C_X ∩ C_Y` (`scope = [x, y]`): fail when `|J| < t`;
/// refute an item `e` of either variable when `|J ∩ T_e| < t`. `other` and
/// `buf` are scratch.
fn joint_prune<S: StateManager>(
    scope: [VarId; 2],
    t: usize,
    other: &mut BitSet,
    buf: &mut Vec<u32>,
    sm: &mut S,
    store: &mut VariableStore<S>,
) -> PropagResult {
    let mut changed = false;
    for k in 0..2 {
        let (a, b) = (scope[k], scope[1 - k]);
        var(store, b).cover().copy_into(other);
        let va = var_mut(store, a);
        if k == 0 && va.cover().intersect_count_bounded(other, t) < t {
            return PropagResult::Failure;
        }
        buf.clear();
        buf.extend_from_slice(va.possible());
        for &e in buf.iter() {
            let c = va.cover().intersect_count2_bounded(other, va.column(e), t);
            if c < t {
                try_prop!(va.exclude(e, sm), changed);
            }
        }
    }
    result(changed)
}

/// `X ∩ Y = ∅`: an item required in one is excluded from the other.
/// Idempotent; runs when a kernel grew.
pub struct Disjoint<S: StateManager> {
    id: PropId,
    scope: [VarId; 2],
    seen: [S::ReversibleUsize; 2],
    buf: Vec<u32>,
}

impl<S: StateManager> Disjoint<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, sm: &mut S) -> Self {
        Disjoint {
            id,
            scope: [x, y],
            seen: [sm.make_reversible_usize(0), sm.make_reversible_usize(0)],
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for Disjoint<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        for k in 0..2 {
            let (a, b) = (self.scope[k], self.scope[1 - k]);
            let va = var(store, a);
            let n = va.kernel_len();
            let from = self.seen[k].get();
            if n == from {
                continue;
            }
            self.buf.clear();
            self.buf.extend_from_slice(&va.required()[from..n]);
            let vb = var_mut(store, b);
            for &i in &self.buf {
                try_prop!(vb.exclude(i, sm), changed);
            }
            self.seen[k].set(n, sm);
        }
        // Excluding never grows a kernel: one pass reaches the fixpoint.
        result(changed)
    }
    crate::util::prop_common!("Disjoint", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL
    }
}

/// The itemset is not empty: fail when nothing is required or possible;
/// require the last possible item when nothing is required.
pub struct NonEmpty {
    id: PropId,
    scope: [VarId; 1],
}

impl NonEmpty {
    pub fn new(id: PropId, x: VarId) -> Self {
        NonEmpty { id, scope: [x] }
    }
}

impl<S: StateManager> Propagator<S> for NonEmpty {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = var_mut(store, self.scope[0]);
        if !v.required().is_empty() {
            return PropagResult::NoChange;
        }
        match v.possible() {
            [] => PropagResult::Failure,
            [only] => {
                let i = *only;
                v.require(i, sm)
            }
            _ => PropagResult::NoChange,
        }
    }
    crate::util::prop_common!("NonEmpty", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

/// `|C_X ∩ C_Y| >= θ` (support of `X ∪ Y`), anti-monotone in both
/// variables: fail when `|J| < θ`; refute an item `e` of `X` (of `Y`) when
/// `|J ∩ T_e| < θ`, which is extension consistency for each variable.
/// Runs when a kernel grew (a refutation changes no cover). Idempotent.
pub struct JointMinSupport<S: StateManager> {
    id: PropId,
    scope: [VarId; 2],
    theta: usize,
    seen: [S::ReversibleUsize; 2],
    other: BitSet,
    buf: Vec<u32>,
}

impl<S: StateManager> JointMinSupport<S> {
    /// `n_trans`: the universe of the covers.
    pub fn new(id: PropId, x: VarId, y: VarId, theta: usize, n_trans: usize, sm: &mut S) -> Self {
        JointMinSupport {
            id,
            scope: [x, y],
            theta,
            seen: [
                sm.make_reversible_usize(usize::MAX),
                sm.make_reversible_usize(usize::MAX),
            ],
            other: BitSet::new(n_trans),
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for JointMinSupport<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (x, y) = (self.scope[0], self.scope[1]);
        let (nx, ny) = (var(store, x).kernel_len(), var(store, y).kernel_len());
        if nx == self.seen[0].get() && ny == self.seen[1].get() {
            return PropagResult::NoChange;
        }
        let (other, buf) = (&mut self.other, &mut self.buf);
        let r = joint_prune(self.scope, self.theta, other, buf, sm, store);
        if r == PropagResult::Failure {
            return r;
        }
        self.seen[0].set(nx, sm);
        self.seen[1].set(ny, sm);
        r
    }
    crate::util::prop_common!("JointMinSupport", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL
    }
}

/// `den · |C_X ∩ C_Y| >= num · |C_X|` once both are fixed (confidence of
/// `X → Y` at least `num / den`). Neither monotone nor anti-monotone in
/// `X`; bounded through `L_X`: every completion has `|J_final| <= |J ∩ T_e|`
/// after refining by `e` and `|C_X final| >= |L_X|`, so with
/// `t = ceil(num · |L_X| / den)`: fail when `|J| < t`; refute an item `e`
/// of either variable when `|J ∩ T_e| < t` (bounded extension consistency,
/// report Def. 7.2, with this bound).
/// Exact once `X` is fixed (`L_X = C_X`) and `Y` is fixed.
///
/// Runs when a kernel grew or `X` lost a possible item (`L_X` may grow).
/// Not idempotent (its refutations of `X` change `L_X`).
pub struct MinConfidence<S: StateManager> {
    id: PropId,
    scope: [VarId; 2],
    num: u64,
    den: u64,
    seen: [S::ReversibleUsize; 3],
    other: BitSet,
    buf: Vec<u32>,
}

impl<S: StateManager> MinConfidence<S> {
    /// Confidence `>= num / den` (`den > 0`).
    pub fn new(
        id: PropId,
        x: VarId,
        y: VarId,
        num: u64,
        den: u64,
        n_trans: usize,
        sm: &mut S,
    ) -> Self {
        assert!(den > 0, "MinConfidence: den must be positive");
        MinConfidence {
            id,
            scope: [x, y],
            num,
            den,
            seen: [
                sm.make_reversible_usize(usize::MAX),
                sm.make_reversible_usize(usize::MAX),
                sm.make_reversible_usize(usize::MAX),
            ],
            other: BitSet::new(n_trans),
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for MinConfidence<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (x, y) = (self.scope[0], self.scope[1]);
        let vx = var(store, x);
        let (nx, ox) = (vx.kernel_len(), vx.possible().len());
        let ny = var(store, y).kernel_len();
        if nx == self.seen[0].get() && ny == self.seen[1].get() && ox == self.seen[2].get() {
            return PropagResult::NoChange;
        }
        // `num · |L_X|` fits in u128; a bound beyond usize exceeds every
        // cover, so it saturates (and fails below when `|L_X| > 0`).
        let lx = vx.support_lower_bound() as u128;
        let t = usize::try_from((u128::from(self.num) * lx).div_ceil(u128::from(self.den)))
            .unwrap_or(usize::MAX);
        let mut changed = false;
        if t > 0 {
            let (other, buf) = (&mut self.other, &mut self.buf);
            try_prop!(joint_prune(self.scope, t, other, buf, sm, store), changed);
        }
        let vx = var(store, x);
        // Record the state this scan saw; own refutations of X shrink O_X,
        // so a re-run (not idempotent) recomputes L_X.
        self.seen[0].set(nx, sm);
        self.seen[1].set(ny, sm);
        self.seen[2].set(
            if changed {
                usize::MAX
            } else {
                vx.possible().len()
            },
            sm,
        );
        result(changed)
    }
    crate::util::prop_common!("MinConfidence", scope: scope, idempotent: false);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

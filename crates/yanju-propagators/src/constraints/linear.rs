// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Linear equalities `Σ w·x == total`: `Sum` and `WeightedSum`, with the
//! stateless exact filtering and its incremental form.

use crate::util::{
    ceil_div_i64, checked_ceil_div, checked_floor_div, floor_div_i64, next, op, prop_common, sat,
};
use yanju_core::{
    domain::PropagResult,
    state::{ReversiblePrimitive, StateManager},
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// Exact running sum of `i128` terms, stored as `carry·2^128 + wrapped`.
/// No allocation; `carry` cannot overflow for fewer than 2^63 terms.
#[derive(Default, Clone, Copy)]
struct WideSum {
    wrapped: i128,
    carry: i64,
}

impl WideSum {
    #[inline]
    fn add(&mut self, t: i128) {
        let (s, o) = self.wrapped.overflowing_add(t);
        self.wrapped = s;
        if o {
            self.carry += if t > 0 { 1 } else { -1 };
        }
    }

    /// The sum, if it fits in `i128`.
    #[inline]
    fn exact(self) -> Option<i128> {
        (self.carry == 0).then_some(self.wrapped)
    }

    /// `sum > v` for any `v` in `i128` (a non-zero carry puts the sum
    /// outside the `i128` range on that side).
    #[inline]
    fn gt(self, v: i128) -> bool {
        self.carry > 0 || (self.carry == 0 && self.wrapped > v)
    }

    /// `sum < v` for any `v` in `i128`.
    #[inline]
    fn lt(self, v: i128) -> bool {
        self.carry < 0 || (self.carry == 0 && self.wrapped < v)
    }
}

/// True if `x`'s domain has no hole (`size == max − min + 1`).
fn is_interval<S: StateManager>(store: &VariableStore<S>, x: VarId) -> bool {
    let d = store.get_int_var(x).domain();
    !d.is_empty() && (i128::from(d.max()) - i128::from(d.min()) + 1) == d.size() as i128
}

/// `w·x == total` with `w != 0`, in exact `i128` arithmetic: assign `x` or
/// fail (no integer solution, or the solution is outside `i64`).
fn unary_eq<S: StateManager>(
    sm: &mut S,
    store: &mut VariableStore<S>,
    x: VarId,
    w: i128,
    total: i128,
) -> PropagResult {
    match (total.checked_rem(w), total.checked_div(w)) {
        (Some(0), Some(q)) => match i64::try_from(q) {
            Ok(v) => store.get_int_var_mut(x).assign(v, sm),
            Err(_) => PropagResult::Failure,
        },
        _ => PropagResult::Failure,
    }
}

/// Linear equality `Σ w(i)·x_i == total` (`w(i)` = weight of `vars[i]`).
///
/// Strength: domain consistency when exactly two terms have a non-zero
/// weight (the binary case is a bijection, e.g. offset channelling
/// `y = x + c`), bounds consistency otherwise. Iterated to its own fix-point,
/// hence idempotent.
///
/// All support and bound arithmetic is exact `i128` (each product `w·x` needs
/// at most 127 bits), so an intermediate `i64` overflow never causes a
/// spurious failure or pruning; derived bounds are clamped to `i64` before
/// being applied. Failure is reported only when the `i128` bounds exclude
/// `total` or a derived bound empties a domain. In the extreme corner where
/// even an `i128` sum overflows (several terms near `2^126`), the failure
/// check stays exact (via [`WideSum`]) but bound pruning is skipped (sound,
/// possibly weaker).
fn linear_eq<S: StateManager>(
    sm: &mut S,
    store: &mut VariableStore<S>,
    vars: &[VarId],
    w: impl Fn(usize) -> i64,
    total: i64,
) -> PropagResult {
    let total = i128::from(total);
    let mut res = PropagResult::NoChange;
    let mut nz = 0usize;
    let (mut a, mut b) = (usize::MAX, usize::MAX);
    for (i, &x) in vars.iter().enumerate() {
        if store.get_int_var(x).domain().is_empty() {
            return PropagResult::Failure;
        }
        if w(i) != 0 {
            nz += 1;
            if a == usize::MAX {
                a = i;
            } else if b == usize::MAX {
                b = i;
            }
        }
    }
    match nz {
        0 => {
            if total == 0 {
                PropagResult::NoChange
            } else {
                PropagResult::Failure
            }
        }
        1 => unary_eq(sm, store, vars[a], i128::from(w(a)), total),
        2 => {
            let (xa, xb) = (vars[a], vars[b]);
            let (wa, wb) = (i128::from(w(a)), i128::from(w(b)));
            if xa == xb {
                // (wa + wb)·x == total: unary (|wa + wb| ≤ 2^64, exact).
                let ws = wa + wb;
                return if ws == 0 {
                    if total == 0 {
                        PropagResult::NoChange
                    } else {
                        PropagResult::Failure
                    }
                } else {
                    unary_eq(sm, store, xa, ws, total)
                };
            }
            // Unit weights over two hole-free domains: the image of an
            // interval under v ↦ wx·(total − wy·v) is an interval, so two
            // bound revisions reach the domain-consistent fix-point in O(1)
            // (the value walk below is O(|D|): an objective channel over a
            // wide score domain would pay it at every call).
            if wa.abs() == 1 && wb.abs() == 1 && is_interval(store, xa) && is_interval(store, xb) {
                for (x, wx, y, wy) in [(xa, wa, xb, wb), (xb, wb, xa, wa)] {
                    let (ymin, ymax) = {
                        let d = store.get_int_var(y).domain();
                        (i128::from(d.min()), i128::from(d.max()))
                    };
                    // x = wx·(total − wy·y) since wx = ±1 = 1/wx.
                    let (p, q) = (wx * (total - wy * ymin), wx * (total - wy * ymax));
                    let (lo, hi) = (p.min(q), p.max(q));
                    if lo > i128::from(i64::MAX) || hi < i128::from(i64::MIN) {
                        return PropagResult::Failure;
                    }
                    let xv = store.get_int_var_mut(x);
                    let (rmin, rmax) = (xv.update_min(sat(lo), sm), xv.update_max(sat(hi), sm));
                    op!(res, rmin);
                    op!(res, rmax);
                }
                return res;
            }
            // wa, wb ≠ 0 make the relation a partial bijection: a value of x
            // that keeps its (unique) support after y is filtered keeps it, so
            // one x→y and one y→x revision reach the fix-point.
            for (x, wx, y, wy) in [(xa, wa, xb, wb), (xb, wb, xa, wa)] {
                // Keep v ∈ D(x) iff (total - wx·v) / wy ∈ D(y) exactly.
                // Walks the present values only; removing `v` leaves the
                // values above it untouched, so the walk stays valid.
                let mut cur = next(store, x, None);
                while let Some(v) = cur {
                    // |wx·v| ≤ 2^126 and |total| ≤ 2^63: no i128 overflow.
                    let rest = total - wx * i128::from(v);
                    let supported = rest % wy == 0
                        && i64::try_from(rest / wy).is_ok_and(|u| store.get_int_var(y).contains(u));
                    if !supported {
                        op!(res, store.get_int_var_mut(x).remove(v, sm));
                    }
                    cur = next(store, x, Some(v));
                }
            }
            res
        }
        _ => loop {
            // Bounds of Σ w·x over the current domains.
            // Exact sums as `carry·2^128 + wrapped` (see `WideSum`), so the
            // failure check stays exact even when i128 overflows.
            let (mut smin, mut smax) = (WideSum::default(), WideSum::default());
            for (i, &x) in vars.iter().enumerate() {
                let wi = i128::from(w(i));
                if wi == 0 {
                    continue;
                }
                let d = store.get_int_var(x).domain();
                let (p, q) = (wi * i128::from(d.min()), wi * i128::from(d.max()));
                let (tmin, tmax) = if wi > 0 { (p, q) } else { (q, p) };
                smin.add(tmin);
                smax.add(tmax);
            }
            if smin.gt(total) || smax.lt(total) {
                return PropagResult::Failure;
            }
            // Not representable in i128: skip pruning (sound, weaker). The
            // exact check above still rejects every fully fixed non-solution.
            let (Some(smin), Some(smax)) = (smin.exact(), smax.exact()) else {
                return res;
            };
            let mut changed = false;
            for (i, &x) in vars.iter().enumerate() {
                let wi = i128::from(w(i));
                if wi == 0 {
                    continue;
                }
                // Bounds computed before this pass's earlier updates are
                // looser, hence still sound.
                let (xmin, xmax) = {
                    let d = store.get_int_var(x).domain();
                    (d.min(), d.max())
                };
                let (p, q) = (wi * i128::from(xmin), wi * i128::from(xmax));
                let (tmin, tmax) = if wi > 0 { (p, q) } else { (q, p) };
                // lo ≤ wi·x ≤ hi
                let lo = smax.checked_sub(tmax).and_then(|o| total.checked_sub(o));
                let hi = smin.checked_sub(tmin).and_then(|o| total.checked_sub(o));
                let (Some(lo), Some(hi)) = (lo, hi) else {
                    continue;
                };
                let bounds = if wi > 0 {
                    (checked_ceil_div(lo, wi), checked_floor_div(hi, wi))
                } else {
                    (checked_ceil_div(hi, wi), checked_floor_div(lo, wi))
                };
                let (Some(new_min), Some(new_max)) = bounds else {
                    continue;
                };
                // No i64 value satisfies a bound beyond the i64 range.
                if new_min > i128::from(i64::MAX) || new_max < i128::from(i64::MIN) {
                    return PropagResult::Failure;
                }
                let xv = store.get_int_var_mut(x);
                let (rmin, rmax) = (
                    xv.update_min(sat(new_min), sm),
                    xv.update_max(sat(new_max), sm),
                );
                op!(res, changed, rmin);
                op!(res, changed, rmax);
            }
            if !changed {
                return res;
            }
        },
    }
}

// ---- Incremental linear equality ----------------------------------------

/// Largest `Σ |w|·max(|min|, |max|)` and `|total|` for which the incremental
/// linear equality runs in `i64` (every partial sum and bound below stays
/// within `±2^62`).
const INC_I64_LIMIT: i128 = 1 << 59;

/// Incremental state of a linear equality with at least three non-zero
/// weights, as MiniCP's `Sum` (L. Michel, P. Schaus, P. Van Hentenryck,
/// "MiniCP: a lightweight solver for constraint programming", Mathematical
/// Programming Computation 13(1):133–184, 2021,
/// <https://doi.org/10.1007/s12532-020-00190-7>): the term indices in
/// `order`, the first `n_free`
/// unfixed, the others fixed with their contribution in `fixed`. Swapping
/// inside the free prefix keeps the set of the first `n` entries for every
/// `n >= n_free`, so `order` needs no trail: restoring `n_free` and `fixed`
/// restores the partition.
struct LinearInc<S: StateManager> {
    order: Vec<u32>,
    n_free: S::ReversibleUsize,
    fixed: S::ReversibleInt,
}

enum LinMode<S: StateManager> {
    /// Not decided yet (decided by the first call at depth 0).
    Unknown,
    /// Fewer than three non-zero weights (exact unary / binary filtering),
    /// a range too wide for `i64`, a constraint first propagated below the
    /// root, or the reference implementation: the stateless [`linear_eq`].
    Stateless,
    Incremental(LinearInc<S>),
    /// Unsatisfiable whatever the domains (`vars` and `weights` of
    /// different lengths), decided at construction.
    Infeasible,
}

impl<S: StateManager> LinMode<S> {
    fn propagate(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        vars: &[VarId],
        w: impl Fn(usize) -> i64,
        total: i64,
    ) -> PropagResult {
        if let LinMode::Unknown = self {
            if sm.level() == 0 {
                *self = match LinearInc::try_new(sm, store, vars, &w, total) {
                    Some(inc) => LinMode::Incremental(inc),
                    None => LinMode::Stateless,
                };
            }
        }
        match self {
            LinMode::Incremental(inc) => inc.propagate(sm, store, vars, &w, total),
            LinMode::Infeasible => PropagResult::Failure,
            _ => linear_eq(sm, store, vars, w, total),
        }
    }
}

impl<S: StateManager> LinearInc<S> {
    /// `None` if fewer than three weights are non-zero or the ranges are too
    /// wide for `i64` arithmetic. Domains only shrink, so a range that fits
    /// at the root fits at every node.
    fn try_new(
        sm: &mut S,
        store: &VariableStore<S>,
        vars: &[VarId],
        w: &impl Fn(usize) -> i64,
        total: i64,
    ) -> Option<Self> {
        let order: Vec<u32> = (0..vars.len())
            .filter(|&i| w(i) != 0)
            .map(|i| u32::try_from(i).ok())
            .collect::<Option<_>>()?;
        if order.len() < 3 || i128::from(total).abs() > INC_I64_LIMIT {
            return None;
        }
        let mut b: i128 = 0;
        for &k in &order {
            let d = store.get_int_var(vars[k as usize]).domain();
            if d.is_empty() {
                return None;
            }
            let m = i128::from(d.min()).abs().max(i128::from(d.max()).abs());
            b += i128::from(w(k as usize)).abs() * m;
            if b > INC_I64_LIMIT {
                return None;
            }
        }
        Some(LinearInc {
            n_free: sm.make_reversible_usize(order.len()),
            fixed: sm.make_reversible_int(0),
            order,
        })
    }

    /// Bounds consistency to the fix-point, over the free terms only (the
    /// same fix-point as [`linear_eq`]: the greatest bounds-consistent box is
    /// unique).
    fn propagate(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        vars: &[VarId],
        w: &impl Fn(usize) -> i64,
        total: i64,
    ) -> PropagResult {
        let mut nf = self.n_free.get();
        let mut fixed = self.fixed.get();
        let mut res = PropagResult::NoChange;
        loop {
            // Move the newly fixed terms out of the free prefix.
            let mut i = 0;
            while i < nf {
                let k = self.order[i] as usize;
                let d = store.get_int_var(vars[k]).domain();
                if d.is_empty() {
                    return PropagResult::Failure;
                }
                if d.is_fixed() {
                    fixed += w(k) * d.min();
                    nf -= 1;
                    self.order.swap(i, nf);
                } else {
                    i += 1;
                }
            }
            let (mut smin, mut smax) = (fixed, fixed);
            for &k in &self.order[..nf] {
                let wk = w(k as usize);
                let d = store.get_int_var(vars[k as usize]).domain();
                let (p, q) = (wk * d.min(), wk * d.max());
                if wk > 0 {
                    smin += p;
                    smax += q;
                } else {
                    smin += q;
                    smax += p;
                }
            }
            if smin > total || smax < total {
                return PropagResult::Failure;
            }
            let mut changed = false;
            for &k in &self.order[..nf] {
                let wk = w(k as usize);
                let x = vars[k as usize];
                // Bounds read now (after this pass's earlier updates) are
                // tighter than the ones in smin / smax: sound.
                let (xmin, xmax) = {
                    let d = store.get_int_var(x).domain();
                    (d.min(), d.max())
                };
                let (tmin, tmax) = if wk > 0 {
                    (wk * xmin, wk * xmax)
                } else {
                    (wk * xmax, wk * xmin)
                };
                // lo <= wk·x <= hi
                let lo = total - (smax - tmax);
                let hi = total - (smin - tmin);
                let (new_min, new_max) = match wk {
                    1 => (lo, hi),
                    -1 => (-hi, -lo),
                    _ if wk > 0 => (ceil_div_i64(lo, wk), floor_div_i64(hi, wk)),
                    _ => (ceil_div_i64(hi, wk), floor_div_i64(lo, wk)),
                };
                let xv = store.get_int_var_mut(x);
                if new_min > xmin {
                    op!(res, changed, xv.update_min(new_min, sm));
                }
                if new_max < xmax {
                    op!(res, changed, xv.update_max(new_max, sm));
                }
            }
            if !changed {
                break;
            }
        }
        self.n_free.set(nf, sm);
        self.fixed.set(fixed, sm);
        res
    }
}

// ---- Sum ----------------------------------------------------------------

/// sum(vars) == total  (or bounds version)
///
/// Strength: bounds consistency (domain consistency with two variables),
/// iterated to its own fix-point — idempotent; incremental as
/// [`WeightedSum`] with three or more variables.
pub struct Sum<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    total: i64,
    mode: LinMode<S>,
}

impl<S: StateManager> Sum<S> {
    pub fn new(id: PropId, vars: Vec<VarId>, total: i64) -> Self {
        Sum {
            id,
            vars,
            total,
            mode: LinMode::Unknown,
        }
    }
}

impl<S: StateManager> Propagator<S> for Sum<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.mode
            .propagate(sm, store, &self.vars, |_| 1, self.total)
    }
    // Stateless: the incremental mode's reversible state (fixed terms and
    // their sum) only caches the domains of the scope: a call skipped
    // because no scope variable changed would have found nothing new to fix.
    prop_common!("Sum", scope: vars, idempotent: true, stateless: true);
}

// ---- WeightedSum --------------------------------------------------------

/// `sum(weights[i] * vars[i]) == total`.
///
/// Strength: domain consistency when exactly two weights are non-zero
/// (offset/scale channelling), bounds consistency otherwise; iterated to its
/// own fix-point — idempotent. `vars` and `weights` of different lengths make
/// the constraint unsatisfiable (`Failure`).
///
/// With three or more non-zero weights the bounds filtering is incremental
/// (a reversible sum of the fixed terms; each call scans the unfixed terms
/// only), decided at the first propagation at depth 0 when every partial sum
/// fits in `i64`; otherwise, and for [`WeightedSum::stateless`], every call
/// recomputes the sums over all terms in exact `i128`. Same fix-point either
/// way.
pub struct WeightedSum<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    weights: Vec<i64>,
    total: i64,
    mode: LinMode<S>,
}

impl<S: StateManager> WeightedSum<S> {
    pub fn new(id: PropId, vars: Vec<VarId>, weights: Vec<i64>, total: i64) -> Self {
        let mode = if vars.len() == weights.len() {
            LinMode::Unknown
        } else {
            LinMode::Infeasible
        };
        WeightedSum {
            id,
            vars,
            weights,
            total,
            mode,
        }
    }

    /// The stateless reference implementation (every call recomputes the
    /// sums over all terms); same filtering as [`WeightedSum::new`].
    pub fn stateless(id: PropId, vars: Vec<VarId>, weights: Vec<i64>, total: i64) -> Self {
        let mut c = Self::new(id, vars, weights, total);
        if let LinMode::Unknown = c.mode {
            c.mode = LinMode::Stateless;
        }
        c
    }
}

impl<S: StateManager> Propagator<S> for WeightedSum<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let weights = &self.weights;
        self.mode
            .propagate(sm, store, &self.vars, |i| weights[i], self.total)
    }
    // Stateless: as for `Sum`.
    prop_common!("WeightedSum", scope: vars, idempotent: true, stateless: true);
}

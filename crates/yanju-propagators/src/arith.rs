// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Relations and arithmetic on integer variables: `x <= y + c`,
//! `x = y + c`, `x != y + c`, `y = |x|`, `z = x * y`, `y = max(xs)` and
//! `y = min(xs)`, modelled on MaxiCP's `LessOrEqual`, `Equal`, `NotEqual`,
//! `Absolute`, `MulVar`, `Maximum`
//! (<https://github.com/aia-uclouvain/maxicp>) and OscaR's `LeEq`, `Eq`,
//! `DiffVar`, `Abs`, `MulVar`, `Maximum`, `Minimum`
//! (<https://bitbucket.org/oscarlib/oscar>).
//!
//! All of them accept the same variable at several places (`x = x + c`,
//! `z = x * x`); they stay sound then, and the strength stated for each is
//! for distinct variables.

use crate::util::{ceil_div, floor_div, op, prop_common, retain, sat};
use std::marker::PhantomData;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

fn bounds<S: StateManager>(store: &VariableStore<S>, x: VarId) -> (i128, i128) {
    let v = store.get_int_var(x);
    (i128::from(v.min()), i128::from(v.max()))
}

// ---- x <= y + c ----------------------------------------------------------

/// `x <= y + c`.
///
/// Strength: domain consistency (bounds suffice for an inequality); one
/// pass, idempotent.
pub struct LessOrEqual<S: StateManager> {
    id: PropId,
    x: VarId,
    y: VarId,
    c: i64,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> LessOrEqual<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, c: i64) -> Self {
        LessOrEqual {
            id,
            x,
            y,
            c,
            scope: vec![x, y],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for LessOrEqual<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.x == self.y {
            return if self.c >= 0 {
                PropagResult::NoChange
            } else {
                PropagResult::Failure
            };
        }
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        let c = i128::from(self.c);
        let ymax = bounds(store, self.y).1;
        op!(
            res,
            ch,
            store.get_int_var_mut(self.x).update_max(sat(ymax + c), sm)
        );
        let xmin = bounds(store, self.x).0;
        op!(
            res,
            ch,
            store.get_int_var_mut(self.y).update_min(sat(xmin - c), sm)
        );
        let _ = ch;
        res
    }
    prop_common!("LessOrEqual", idempotent: true, stateless: true);
}

// ---- x = y + c -----------------------------------------------------------

/// `x = y + c`.
///
/// Strength: domain consistency; one pass, idempotent. Cost
/// `O(|D(x)| + |D(y)|)` domain lookups.
pub struct Equal<S: StateManager> {
    id: PropId,
    x: VarId,
    y: VarId,
    c: i64,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> Equal<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, c: i64) -> Self {
        Equal {
            id,
            x,
            y,
            c,
            scope: vec![x, y],
            _m: PhantomData,
        }
    }
}

/// Domain consistency of `x = y + c`: one pass over each domain.
pub(crate) fn equal_dc<S: StateManager>(
    store: &mut VariableStore<S>,
    sm: &mut S,
    x: VarId,
    y: VarId,
    c: i64,
) -> PropagResult {
    if x == y {
        return if c == 0 {
            PropagResult::NoChange
        } else {
            PropagResult::Failure
        };
    }
    let (mut res, mut ch) = (PropagResult::NoChange, false);
    let c128 = i128::from(c);
    let (yl, yh) = bounds(store, y);
    let xv = store.get_int_var_mut(x);
    op!(res, ch, xv.update_min(sat(yl + c128), sm));
    op!(res, ch, xv.update_max(sat(yh + c128), sm));
    op!(
        res,
        ch,
        retain(store, sm, x, |st, v| v
            .checked_sub(c)
            .is_some_and(|w| st.get_int_var(y).contains(w)))
    );
    op!(
        res,
        ch,
        retain(store, sm, y, |st, w| w
            .checked_add(c)
            .is_some_and(|v| st.get_int_var(x).contains(v)))
    );
    let _ = ch;
    res
}

impl<S: StateManager> Propagator<S> for Equal<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        equal_dc(store, sm, self.x, self.y, self.c)
    }
    prop_common!("Equal", idempotent: true, stateless: true);
}

// ---- x != y + c ----------------------------------------------------------

/// `x != y + c`.
///
/// Strength: domain consistency (prunes once one side is fixed);
/// idempotent.
pub struct NotEqual<S: StateManager> {
    id: PropId,
    x: VarId,
    y: VarId,
    c: i64,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> NotEqual<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, c: i64) -> Self {
        NotEqual {
            id,
            x,
            y,
            c,
            scope: vec![x, y],
            _m: PhantomData,
        }
    }
}

/// Domain consistency of `x != y + c`.
pub(crate) fn not_equal_dc<S: StateManager>(
    store: &mut VariableStore<S>,
    sm: &mut S,
    x: VarId,
    y: VarId,
    c: i64,
) -> PropagResult {
    if x == y {
        return if c == 0 {
            PropagResult::Failure
        } else {
            PropagResult::NoChange
        };
    }
    let (mut res, mut ch) = (PropagResult::NoChange, false);
    // One pass: a side fixed by the other's removal already differs from
    // the other side's value, so no second removal is ever needed.
    if store.get_int_var(x).is_fixed() {
        if let Some(w) = store.get_int_var(x).min().checked_sub(c) {
            op!(res, ch, store.get_int_var_mut(y).remove(w, sm));
        }
    }
    if store.get_int_var(y).is_fixed() {
        if let Some(v) = store.get_int_var(y).min().checked_add(c) {
            op!(res, ch, store.get_int_var_mut(x).remove(v, sm));
        }
    }
    let _ = ch;
    res
}

impl<S: StateManager> Propagator<S> for NotEqual<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        not_equal_dc(store, sm, self.x, self.y, self.c)
    }
    prop_common!("NotEqual", idempotent: true, stateless: true);
}

// ---- y = |x| -------------------------------------------------------------

/// `y = |x|`.
///
/// Strength: domain consistency; one pass, idempotent. `|i64::MIN|` does
/// not exist, so `i64::MIN` is removed from `x`.
pub struct Absolute<S: StateManager> {
    id: PropId,
    x: VarId,
    y: VarId,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> Absolute<S> {
    pub fn new(id: PropId, x: VarId, y: VarId) -> Self {
        Absolute {
            id,
            x,
            y,
            scope: vec![x, y],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for Absolute<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (x, y) = (self.x, self.y);
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        op!(res, ch, store.get_int_var_mut(y).update_min(0, sm));
        if x == y {
            return res;
        }
        let (xl, xh) = bounds(store, x);
        op!(
            res,
            ch,
            store
                .get_int_var_mut(y)
                .update_max(sat(xl.abs().max(xh.abs())), sm)
        );
        op!(
            res,
            ch,
            retain(store, sm, x, |st, v| v
                .checked_abs()
                .is_some_and(|a| st.get_int_var(y).contains(a)))
        );
        op!(
            res,
            ch,
            retain(store, sm, y, |st, w| {
                let d = st.get_int_var(x);
                d.contains(w) || w.checked_neg().is_some_and(|n| d.contains(n))
            })
        );
        let _ = ch;
        res
    }
    prop_common!("Absolute", idempotent: true, stateless: true);
}

// ---- z = x * y -----------------------------------------------------------

/// `z = x * y`.
///
/// Strength: interval reasoning (bounds(R) consistency, as in MaxiCP and
/// OscaR): `z` is kept within the extreme products of the bounds of `x`
/// and `y`, and `x` and `y` within the interval quotient `z / y` (resp.
/// `z / x`), split at 0; 0 is removed from `x` and `y` when `z` cannot be
/// 0. A bound of `z` inside that range may still have no integer
/// factorisation (`z = 5` with `x, y ∈ [-3, 3]`). Iterated to its own
/// fix-point: idempotent.
pub struct Mul<S: StateManager> {
    id: PropId,
    x: VarId,
    y: VarId,
    z: VarId,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> Mul<S> {
    pub fn new(id: PropId, x: VarId, y: VarId, z: VarId) -> Self {
        Mul {
            id,
            x,
            y,
            z,
            scope: vec![x, y, z],
            _m: PhantomData,
        }
    }
}

/// Bounds of the integers `q` with `q * d ∈ [zl, zh]` for some `d` of
/// `D(div)`, when `0 ∉ D(div)` or `0 ∉ [zl, zh]`. `None`: no such `q`;
/// `Some(None)`: no restriction.
fn quotient<S: StateManager>(
    store: &VariableStore<S>,
    zl: i128,
    zh: i128,
    div: VarId,
) -> Option<Option<(i128, i128)>> {
    let d = store.get_int_var(div).domain();
    if d.contains(0) && zl <= 0 && 0 <= zh {
        return Some(None);
    }
    let (dl, dh) = (i128::from(d.min()), i128::from(d.max()));
    let mut parts = [None, None];
    if dl < 0 {
        // The largest negative value of the domain.
        let top = d.prev_value(-1).map_or(dh, i128::from).min(-1);
        parts[0] = Some((dl, top));
    }
    if dh > 0 {
        let bottom = d.next_value(1).map_or(dl, i128::from).max(1);
        parts[1] = Some((bottom, dh));
    }
    let mut out: Option<(i128, i128)> = None;
    for (a, b) in parts.into_iter().flatten() {
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        for zc in [zl, zh] {
            for dc in [a, b] {
                lo = lo.min(ceil_div(zc, dc));
                hi = hi.max(floor_div(zc, dc));
            }
        }
        if lo <= hi {
            out = Some(match out {
                None => (lo, hi),
                Some((l, h)) => (l.min(lo), h.max(hi)),
            });
        }
    }
    out.map(Some)
}

impl<S: StateManager> Propagator<S> for Mul<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (x, y, z) = (self.x, self.y, self.z);
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            let (xl, xh) = bounds(store, x);
            let (yl, yh) = bounds(store, y);
            let p = [xl * yl, xl * yh, xh * yl, xh * yh];
            let (lo, hi) = (*p.iter().min().unwrap(), *p.iter().max().unwrap());
            let zv = store.get_int_var_mut(z);
            op!(res, ch, zv.update_min(sat(lo), sm));
            op!(res, ch, zv.update_max(sat(hi), sm));
            if !store.get_int_var(z).contains(0) {
                op!(res, ch, store.get_int_var_mut(x).remove(0, sm));
                op!(res, ch, store.get_int_var_mut(y).remove(0, sm));
            }
            for (target, div) in [(x, y), (y, x)] {
                let (zl, zh) = bounds(store, z);
                match quotient(store, zl, zh, div) {
                    None => return PropagResult::Failure,
                    Some(None) => {}
                    Some(Some((l, h))) => {
                        let t = store.get_int_var_mut(target);
                        op!(res, ch, t.update_min(sat(l), sm));
                        op!(res, ch, t.update_max(sat(h), sm));
                    }
                }
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("Mul", idempotent: true, stateless: true);
}

// ---- y = max(xs), y = min(xs) ---------------------------------------------

/// `y = max(xs)`.
///
/// Strength: bounds consistency (every bound has a support with the other
/// variables ranging over their intervals); iterated to its own fix-point,
/// idempotent. An empty `xs` fails.
pub struct Maximum<S: StateManager> {
    id: PropId,
    xs: Vec<VarId>,
    y: VarId,
    /// `true`: `y = min(xs)`, handled as `-y = max(-xs)`.
    neg: bool,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

/// `y = min(xs)`; the same propagator as [`Maximum`] on negated values.
pub struct Minimum<S: StateManager>(Maximum<S>);

impl<S: StateManager> Maximum<S> {
    pub fn new(id: PropId, xs: Vec<VarId>, y: VarId) -> Self {
        Self::build(id, xs, y, false)
    }
    fn build(id: PropId, xs: Vec<VarId>, y: VarId, neg: bool) -> Self {
        let mut scope = xs.clone();
        scope.push(y);
        Maximum {
            id,
            xs,
            y,
            neg,
            scope,
            _m: PhantomData,
        }
    }
    /// `(lo, hi)` of `x` in the maximisation space.
    fn lh(&self, store: &VariableStore<S>, x: VarId) -> (i128, i128) {
        let (l, h) = bounds(store, x);
        if self.neg {
            (-h, -l)
        } else {
            (l, h)
        }
    }
    fn set_lo(&self, store: &mut VariableStore<S>, sm: &mut S, x: VarId, v: i128) -> PropagResult {
        let var = store.get_int_var_mut(x);
        if self.neg {
            var.update_max(sat(-v), sm)
        } else {
            var.update_min(sat(v), sm)
        }
    }
    fn set_hi(&self, store: &mut VariableStore<S>, sm: &mut S, x: VarId, v: i128) -> PropagResult {
        let var = store.get_int_var_mut(x);
        if self.neg {
            var.update_min(sat(-v), sm)
        } else {
            var.update_max(sat(v), sm)
        }
    }
}

impl<S: StateManager> Minimum<S> {
    pub fn new(id: PropId, xs: Vec<VarId>, y: VarId) -> Self {
        Minimum(Maximum::build(id, xs, y, true))
    }
}

impl<S: StateManager> Propagator<S> for Maximum<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.xs.is_empty() {
            return PropagResult::Failure;
        }
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            let (mut maxlo, mut maxhi) = (i128::MIN, i128::MIN);
            for &x in &self.xs {
                let (l, h) = self.lh(store, x);
                maxlo = maxlo.max(l);
                maxhi = maxhi.max(h);
            }
            op!(res, ch, self.set_lo(store, sm, self.y, maxlo));
            op!(res, ch, self.set_hi(store, sm, self.y, maxhi));
            let (ylo, yhi) = self.lh(store, self.y);
            let mut reach = None;
            let mut n_reach = 0;
            for &x in &self.xs {
                op!(res, ch, self.set_hi(store, sm, x, yhi));
                if self.lh(store, x).1 >= ylo {
                    n_reach += 1;
                    reach = Some(x);
                }
            }
            match (n_reach, reach) {
                (0, _) => return PropagResult::Failure,
                (1, Some(x)) => op!(res, ch, self.set_lo(store, sm, x, ylo)),
                _ => {}
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("Maximum", idempotent: true, stateless: true);
}

impl<S: StateManager> Propagator<S> for Minimum<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.0.propagate(sm, store)
    }
    fn name(&self) -> &'static str {
        "Minimum"
    }
    fn id(&self) -> PropId {
        self.0.id
    }
    fn scope(&self) -> &[VarId] {
        &self.0.scope
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn is_stateless(&self) -> bool {
        true
    }
}

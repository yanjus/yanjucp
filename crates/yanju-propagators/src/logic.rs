// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reified relations and Boolean clauses: `b ⇔ x = c`, `b ⇔ x <= c`,
//! `b ⇔ x = y`, `b ⇔ x <= y`, `OR(bs)` and `b ⇔ OR(bs)`, modelled on
//! MaxiCP's `IsEqual`, `IsLessOrEqual`, `IsEqualVar`, `IsLessOrEqualVar`,
//! `Or`, `IsOr` (<https://github.com/aia-uclouvain/maxicp>) and OscaR's
//! `EqReif`, `LeEqReif`-style constraints, `Or`, `OrReif`
//! (<https://bitbucket.org/oscarlib/oscar>).
//!
//! Boolean variables are integer variables restricted to `{0, 1}` by the
//! propagators themselves. Every propagator here is domain consistent,
//! stateless and idempotent.

use crate::arith::{equal_dc, not_equal_dc};
use crate::util::{boolean, intersects, op, prop_common};
use std::marker::PhantomData;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// `Some(true)` / `Some(false)` when `b` is fixed to 1 / 0.
fn fixed_bool<S: StateManager>(store: &VariableStore<S>, b: VarId) -> Option<bool> {
    let v = store.get_int_var(b);
    v.is_fixed().then(|| v.min() == 1)
}

fn set_bool<S: StateManager>(
    store: &mut VariableStore<S>,
    sm: &mut S,
    b: VarId,
    t: bool,
) -> PropagResult {
    store.get_int_var_mut(b).assign(i64::from(t), sm)
}

// ---- b ⇔ x = c, b ⇔ x <= c ------------------------------------------------

/// `b ⇔ (x = c)`.
pub struct IsEqual<S: StateManager> {
    id: PropId,
    b: VarId,
    x: VarId,
    c: i64,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> IsEqual<S> {
    pub fn new(id: PropId, b: VarId, x: VarId, c: i64) -> Self {
        IsEqual {
            id,
            b,
            x,
            c,
            scope: vec![b, x],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for IsEqual<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (b, x, c) = (self.b, self.x, self.c);
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        op!(res, ch, boolean(store, sm, b));
        if b == x {
            // b ⇔ (b = c): c = 1 holds for both values; c = 0 for none.
            return match c {
                1 => res,
                0 => PropagResult::Failure,
                _ => res.combine(store.get_int_var_mut(b).assign(0, sm)),
            };
        }
        if fixed_bool(store, b).is_none() {
            let xv = store.get_int_var(x);
            if !xv.contains(c) {
                op!(res, ch, set_bool(store, sm, b, false));
            } else if xv.is_fixed() {
                op!(res, ch, set_bool(store, sm, b, true));
            }
        }
        match fixed_bool(store, b) {
            Some(true) => op!(res, ch, store.get_int_var_mut(x).assign(c, sm)),
            Some(false) => op!(res, ch, store.get_int_var_mut(x).remove(c, sm)),
            None => {}
        }
        let _ = ch;
        res
    }
    prop_common!("IsEqual", idempotent: true, stateless: true);
}

/// `b ⇔ (x <= c)`.
pub struct IsLessOrEqual<S: StateManager> {
    id: PropId,
    b: VarId,
    x: VarId,
    c: i64,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> IsLessOrEqual<S> {
    pub fn new(id: PropId, b: VarId, x: VarId, c: i64) -> Self {
        IsLessOrEqual {
            id,
            b,
            x,
            c,
            scope: vec![b, x],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for IsLessOrEqual<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (b, x, c) = (self.b, self.x, self.c);
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        op!(res, ch, boolean(store, sm, b));
        if b == x {
            // b ⇔ (b <= c), b ∈ {0, 1}.
            return match c {
                c if c >= 1 => res.combine(store.get_int_var_mut(b).assign(1, sm)),
                0 => PropagResult::Failure, // b = 1 ⇔ b <= 0 has no solution
                _ => res.combine(store.get_int_var_mut(b).assign(0, sm)),
            };
        }
        if fixed_bool(store, b).is_none() {
            let xv = store.get_int_var(x);
            if xv.max() <= c {
                op!(res, ch, set_bool(store, sm, b, true));
            } else if xv.min() > c {
                op!(res, ch, set_bool(store, sm, b, false));
            }
        }
        match fixed_bool(store, b) {
            Some(true) => op!(res, ch, store.get_int_var_mut(x).update_max(c, sm)),
            Some(false) => match c.checked_add(1) {
                Some(c1) => op!(res, ch, store.get_int_var_mut(x).update_min(c1, sm)),
                None => return PropagResult::Failure,
            },
            None => {}
        }
        let _ = ch;
        res
    }
    prop_common!("IsLessOrEqual", idempotent: true, stateless: true);
}

// ---- b ⇔ x = y, b ⇔ x <= y ------------------------------------------------

/// `b ⇔ (x = y)`.
pub struct IsEqualVar<S: StateManager> {
    id: PropId,
    b: VarId,
    x: VarId,
    y: VarId,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> IsEqualVar<S> {
    pub fn new(id: PropId, b: VarId, x: VarId, y: VarId) -> Self {
        IsEqualVar {
            id,
            b,
            x,
            y,
            scope: vec![b, x, y],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for IsEqualVar<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (b, x, y) = (self.b, self.x, self.y);
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        op!(res, ch, boolean(store, sm, b));
        if x == y {
            return res.combine(set_bool(store, sm, b, true));
        }
        if fixed_bool(store, b).is_none() {
            let (xv, yv) = (store.get_int_var(x), store.get_int_var(y));
            if xv.is_fixed() && yv.is_fixed() && xv.min() == yv.min() {
                op!(res, ch, set_bool(store, sm, b, true));
            } else if !intersects(store, x, y) {
                op!(res, ch, set_bool(store, sm, b, false));
            }
        }
        match fixed_bool(store, b) {
            Some(true) => op!(res, ch, equal_dc(store, sm, x, y, 0)),
            Some(false) => op!(res, ch, not_equal_dc(store, sm, x, y, 0)),
            None => {}
        }
        let _ = ch;
        res
    }
    prop_common!("IsEqualVar", idempotent: true, stateless: true);
}

/// `b ⇔ (x <= y)`.
pub struct IsLessOrEqualVar<S: StateManager> {
    id: PropId,
    b: VarId,
    x: VarId,
    y: VarId,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> IsLessOrEqualVar<S> {
    pub fn new(id: PropId, b: VarId, x: VarId, y: VarId) -> Self {
        IsLessOrEqualVar {
            id,
            b,
            x,
            y,
            scope: vec![b, x, y],
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for IsLessOrEqualVar<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (b, x, y) = (self.b, self.x, self.y);
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        op!(res, ch, boolean(store, sm, b));
        if x == y {
            return res.combine(set_bool(store, sm, b, true));
        }
        if fixed_bool(store, b).is_none() {
            let (xv, yv) = (store.get_int_var(x), store.get_int_var(y));
            if xv.max() <= yv.min() {
                op!(res, ch, set_bool(store, sm, b, true));
            } else if xv.min() > yv.max() {
                op!(res, ch, set_bool(store, sm, b, false));
            }
        }
        // b: x <= y; !b: y + 1 <= x. Bounds, one pass each (as LessOrEqual).
        let (lo, hi, c) = match fixed_bool(store, b) {
            Some(true) => (x, y, 0i128),
            Some(false) => (y, x, -1),
            None => return res,
        };
        let hmax = i128::from(store.get_int_var(hi).max());
        op!(
            res,
            ch,
            store
                .get_int_var_mut(lo)
                .update_max(crate::util::sat(hmax + c), sm)
        );
        let lmin = i128::from(store.get_int_var(lo).min());
        op!(
            res,
            ch,
            store
                .get_int_var_mut(hi)
                .update_min(crate::util::sat(lmin - c), sm)
        );
        let _ = ch;
        res
    }
    prop_common!("IsLessOrEqualVar", idempotent: true, stateless: true);
}

// ---- OR(bs), b ⇔ OR(bs) ----------------------------------------------------

/// At least one of `bs` is 1 (a clause). An empty clause fails.
pub struct Or<S: StateManager> {
    id: PropId,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> Or<S> {
    pub fn new(id: PropId, bs: Vec<VarId>) -> Self {
        Or {
            id,
            scope: bs,
            _m: PhantomData,
        }
    }
}

/// Clause propagation over `bs`, already restricted to `{0, 1}`.
fn clause<S: StateManager>(store: &mut VariableStore<S>, sm: &mut S, bs: &[VarId]) -> PropagResult {
    let mut open = None;
    let mut n_open = 0;
    for &b in bs {
        match fixed_bool(store, b) {
            Some(true) => return PropagResult::NoChange,
            Some(false) => {}
            None => {
                if open != Some(b) {
                    n_open += 1;
                }
                open = Some(b);
            }
        }
    }
    match (n_open, open) {
        (0, _) => PropagResult::Failure,
        (1, Some(b)) => set_bool(store, sm, b, true),
        _ => PropagResult::NoChange,
    }
}

impl<S: StateManager> Propagator<S> for Or<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        for &b in &self.scope {
            op!(res, ch, boolean(store, sm, b));
        }
        let _ = ch;
        res.combine(clause(store, sm, &self.scope))
    }
    prop_common!("Or", idempotent: true, stateless: true);
}

/// `b ⇔ OR(bs)`. With an empty `bs`, `b = 0`.
pub struct IsOr<S: StateManager> {
    id: PropId,
    b: VarId,
    bs: Vec<VarId>,
    scope: Vec<VarId>,
    _m: PhantomData<S>,
}

impl<S: StateManager> IsOr<S> {
    pub fn new(id: PropId, b: VarId, bs: Vec<VarId>) -> Self {
        let mut scope = bs.clone();
        scope.push(b);
        IsOr {
            id,
            b,
            bs,
            scope,
            _m: PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for IsOr<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            for &v in &self.scope {
                op!(res, ch, boolean(store, sm, v));
            }
            let any_true = self.bs.iter().any(|&v| fixed_bool(store, v) == Some(true));
            let all_false = self.bs.iter().all(|&v| fixed_bool(store, v) == Some(false));
            if any_true {
                op!(res, ch, set_bool(store, sm, self.b, true));
            } else if all_false {
                op!(res, ch, set_bool(store, sm, self.b, false));
            }
            match fixed_bool(store, self.b) {
                Some(false) => {
                    for &v in &self.bs {
                        op!(res, ch, set_bool(store, sm, v, false));
                    }
                }
                Some(true) => op!(res, ch, clause(store, sm, &self.bs)),
                None => {}
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("IsOr", idempotent: true, stateless: true);
}

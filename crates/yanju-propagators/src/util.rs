// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small helpers shared by the propagators of this crate.

use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{VarId, VariableStore},
};

/// Apply one domain operation inside a propagator: return `Failure` from
/// the enclosing function on failure, record a change in `$res` and set
/// `$changed` when the domain shrank. `op!(res, e)` only records the change
/// in `res`; `op!(@changed changed, e)` only sets `changed`.
macro_rules! op {
    ($res:ident, $changed:ident, $e:expr) => {{
        let r = $e;
        if r == yanju_core::domain::PropagResult::Failure {
            return yanju_core::domain::PropagResult::Failure;
        }
        if r == yanju_core::domain::PropagResult::Changed {
            $res = yanju_core::domain::PropagResult::Changed;
            $changed = true;
        }
    }};
    ($res:ident, $e:expr) => {{
        let r = $e;
        if r == yanju_core::domain::PropagResult::Failure {
            return yanju_core::domain::PropagResult::Failure;
        }
        if r == yanju_core::domain::PropagResult::Changed {
            $res = yanju_core::domain::PropagResult::Changed;
        }
    }};
    (@changed $changed:ident, $e:expr) => {{
        let r = $e;
        if r == yanju_core::domain::PropagResult::Failure {
            return yanju_core::domain::PropagResult::Failure;
        }
        if r == yanju_core::domain::PropagResult::Changed {
            $changed = true;
        }
    }};
}
pub(crate) use op;

/// `Changed` if `changed`, else `NoChange`.
#[inline]
pub(crate) fn from_changed(changed: bool) -> PropagResult {
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

/// The `Propagator` methods other than `propagate`. The scope is the field
/// `scope` unless another field is named with `scope: <field>`.
macro_rules! prop_common {
    ($name:literal, idempotent: $idem:expr, stateless: $sl:expr) => {
        $crate::util::prop_common!($name, scope: scope, idempotent: $idem, stateless: $sl);
    };
    ($name:literal, scope: $field:ident, idempotent: $idem:expr, stateless: $sl:expr) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn id(&self) -> yanju_core::variables::PropId {
            self.id
        }
        fn scope(&self) -> &[yanju_core::variables::VarId] {
            &self.$field
        }
        fn is_idempotent(&self) -> bool {
            $idem
        }
        fn is_stateless(&self) -> bool {
            $sl
        }
    };
}
pub(crate) use prop_common;

/// Saturate an `i128` to the `i64` range.
#[inline]
pub(crate) fn sat(v: i128) -> i64 {
    v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// `floor(a / b)` in `i128` (`b != 0`); `None` only for `i128::MIN / -1`.
#[inline]
pub(crate) fn checked_floor_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// `ceil(a / b)` in `i128` (`b != 0`); `None` only for `i128::MIN / -1`.
#[inline]
pub(crate) fn checked_ceil_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((r < 0) == (b < 0)) {
        q.checked_add(1)
    } else {
        Some(q)
    }
}

/// `floor(a / b)`, `b != 0`, for `i64` operands that cannot overflow
/// (`a / b` with `(a, b) != (i64::MIN, -1)`).
#[inline]
pub(crate) fn floor_div_i64(a: i64, b: i64) -> i64 {
    let q = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// `ceil(a / b)`, `b != 0`, same range as [`floor_div_i64`].
#[inline]
pub(crate) fn ceil_div_i64(a: i64, b: i64) -> i64 {
    let q = a / b;
    if a % b != 0 && ((a < 0) == (b < 0)) {
        q + 1
    } else {
        q
    }
}

/// `floor(a / b)` for `b != 0`, on `i128` values built from `i64` (no
/// overflow: `|a| < 2^127`).
#[inline]
pub(crate) fn floor_div(a: i128, b: i128) -> i128 {
    let (q, r) = (a / b, a % b);
    if r != 0 && ((r < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// `ceil(a / b)` for `b != 0` (same range as [`floor_div`]).
#[inline]
pub(crate) fn ceil_div(a: i128, b: i128) -> i128 {
    let (q, r) = (a / b, a % b);
    if r != 0 && ((r < 0) == (b < 0)) {
        q + 1
    } else {
        q
    }
}

/// Smallest value of `x` strictly above `v`, or the first value for
/// `v = None`. Stays valid when values `<= v` are removed during a walk.
#[inline]
pub(crate) fn next<S: StateManager>(
    store: &VariableStore<S>,
    x: VarId,
    v: Option<i64>,
) -> Option<i64> {
    let d = store.get_int_var(x).domain();
    match v {
        None => d.next_value(i64::MIN),
        Some(v) => v.checked_add(1).and_then(|w| d.next_value(w)),
    }
}

/// True if the domains of `a` and `b` share a value (iterates the smaller one).
pub(crate) fn intersects<S: StateManager>(store: &VariableStore<S>, a: VarId, b: VarId) -> bool {
    let (da, db) = (store.get_int_var(a).domain(), store.get_int_var(b).domain());
    let (small, big) = if da.size() <= db.size() {
        (da, db)
    } else {
        (db, da)
    };
    if small.max() < big.min() || big.max() < small.min() {
        return false;
    }
    small.iter().any(|v| big.contains(v))
}

/// Remove from `x` every value `v` with `!keep(v)`. Returns the combined
/// result (`Failure` if `x` becomes empty).
pub(crate) fn retain<S: StateManager>(
    store: &mut VariableStore<S>,
    sm: &mut S,
    x: VarId,
    mut keep: impl FnMut(&VariableStore<S>, i64) -> bool,
) -> PropagResult {
    let mut res = PropagResult::NoChange;
    let mut cur = next(store, x, None);
    while let Some(v) = cur {
        if !keep(store, v) {
            let r = store.get_int_var_mut(x).remove(v, sm);
            if r == PropagResult::Failure {
                return r;
            }
            res = res.combine(r);
        }
        cur = next(store, x, Some(v));
    }
    res
}

/// Restrict a Boolean variable to `{0, 1}`.
pub(crate) fn boolean<S: StateManager>(
    store: &mut VariableStore<S>,
    sm: &mut S,
    b: VarId,
) -> PropagResult {
    let v = store.get_int_var_mut(b);
    let r = v.update_min(0, sm);
    if r == PropagResult::Failure {
        return r;
    }
    r.combine(v.update_max(1, sm))
}

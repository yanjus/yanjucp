// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The n-ary relation forms: [`NaryExtension`] (allowed or forbidden
//! tuples) and [`NaryIntension`] (a closure).

use super::{NaryRelation, NaryTable};
use std::cmp::Ordering;
use std::fmt;
use yanju_core::variables::VarId;

/// A relation given by its allowed or its forbidden tuples. The tuples are
/// kept sorted lexicographically, without duplicates, flattened; `check`
/// is a binary search. [`NaryRelation::on_hulls`] builds a copy without the
/// tuples with a value outside the hulls (they can never be valid), which
/// [`NaryRelation::table`] then returns; the full table is kept, so a later
/// call with wider hulls (after a backtrack) rebuilds the copy from it.
#[derive(Clone)]
pub struct NaryExtension {
    vars: Vec<VarId>,
    /// `arity` values per tuple, sorted, no duplicates. Never filtered.
    flat: Vec<i64>,
    /// The tuples of `flat` inside the hulls of the last `on_hulls` (same
    /// order), when some tuple is outside them; `None` = all of `flat`.
    hulled: Option<Vec<i64>>,
    allowed: bool,
}

impl NaryExtension {
    /// The relation whose allowed tuples are `tuples` (`t[j]` = value of
    /// `vars[j]`). Panics if a tuple's length is not `vars.len()`.
    pub fn allowed(vars: &[VarId], tuples: &[Vec<i64>]) -> Self {
        Self::build(vars, tuples, true)
    }

    /// The relation whose forbidden tuples are `tuples`. Panics if a
    /// tuple's length is not `vars.len()`.
    pub fn forbidden(vars: &[VarId], tuples: &[Vec<i64>]) -> Self {
        Self::build(vars, tuples, false)
    }

    fn build(vars: &[VarId], tuples: &[Vec<i64>], allowed: bool) -> Self {
        let r = vars.len();
        let mut rows: Vec<&[i64]> = tuples
            .iter()
            .map(|t| {
                assert_eq!(
                    t.len(),
                    r,
                    "NaryExtension: a tuple of length {} for arity {r}",
                    t.len()
                );
                t.as_slice()
            })
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let mut flat = Vec::with_capacity(rows.len().saturating_mul(r));
        for t in rows {
            flat.extend_from_slice(t);
        }
        NaryExtension {
            vars: vars.to_vec(),
            flat,
            hulled: None,
            allowed,
        }
    }

    /// Number of distinct tuples inside the hulls of the last
    /// [`NaryRelation::on_hulls`] (all of them before the first call).
    pub fn num_tuples(&self) -> usize {
        if self.vars.is_empty() {
            0
        } else {
            self.active().len() / self.vars.len()
        }
    }

    /// The tuples [`NaryRelation::table`] returns.
    fn active(&self) -> &[i64] {
        self.hulled.as_deref().unwrap_or(&self.flat)
    }

    /// True for allowed tuples, false for forbidden ones.
    pub fn is_allowed(&self) -> bool {
        self.allowed
    }

    /// Is `t` one of the tuples?
    fn contains(&self, t: &[i64]) -> bool {
        let r = self.vars.len();
        if r == 0 || t.len() != r {
            return false;
        }
        let (mut lo, mut hi) = (0usize, self.flat.len() / r);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.flat[mid * r..(mid + 1) * r].cmp(t) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return true,
            }
        }
        false
    }
}

impl fmt::Debug for NaryExtension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NaryExtension")
            .field("vars", &self.vars)
            .field("allowed", &self.allowed)
            .field("tuples", &self.num_tuples())
            .finish()
    }
}

impl NaryRelation for NaryExtension {
    fn vars(&self) -> &[VarId] {
        &self.vars
    }

    fn check(&self, t: &[i64]) -> bool {
        self.contains(t) == self.allowed
    }

    fn on_hulls(&mut self, lo: &[i64], hi: &[i64]) {
        let r = self.vars.len();
        if r == 0 || lo.len() != r || hi.len() != r {
            return;
        }
        let inside = |t: &[i64]| (0..r).all(|j| lo[j] <= t[j] && t[j] <= hi[j]);
        if self.flat.chunks_exact(r).all(inside) {
            self.hulled = None;
            return;
        }
        let mut copy = self.hulled.take().unwrap_or_default();
        copy.clear();
        for t in self.flat.chunks_exact(r).filter(|t| inside(t)) {
            copy.extend_from_slice(t);
        }
        copy.shrink_to_fit();
        self.hulled = Some(copy);
    }

    fn table(&self) -> Option<NaryTable<'_>> {
        Some(if self.allowed {
            NaryTable::Allowed(self.active())
        } else {
            NaryTable::Forbidden(self.active())
        })
    }
}

/// A relation given by a closure over the tuple (`t[j]` = value of
/// `vars[j]`). Only `Gac3` and `Gac2001` take it.
pub struct NaryIntension<F> {
    vars: Vec<VarId>,
    f: F,
}

impl<F: Fn(&[i64]) -> bool + Send + Sync> NaryIntension<F> {
    /// The relation `f` over `vars`.
    pub fn new(vars: &[VarId], f: F) -> Self {
        NaryIntension {
            vars: vars.to_vec(),
            f,
        }
    }
}

impl<F: Fn(&[i64]) -> bool + Send + Sync> NaryRelation for NaryIntension<F> {
    fn vars(&self) -> &[VarId] {
        &self.vars
    }

    fn check(&self, t: &[i64]) -> bool {
        (self.f)(t)
    }
}

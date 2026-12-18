// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lexicographic order `x <lex y` (strict) or `x <=lex y` on two 0/1
//! vectors (symmetry breaking for pattern sets: T. Guns, S. Nijssen,
//! L. De Raedt, "k-Pattern set mining under constraints", IEEE TKDE, 2013).
//!
//! [`lex_filter`] is the domain-consistent filtering on domain masks
//! (bit 0: the value 0 is possible, bit 1: the value 1 is possible); it is
//! shared by [`LexLessBool`] (0/1 integer variables) and the pattern-set
//! constraint on itemset variables in `yanju-mining`.

use crate::util::{from_changed, op, prop_common};
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// The value 0 is in the domain.
pub const CAN0: u8 = 1;
/// The value 1 is in the domain.
pub const CAN1: u8 = 2;

/// Can positions `from..` be completed so that the suffix of `x` is smaller
/// than that of `y` (strictly when `strict`)? Also returns the position
/// where the answer was decided (`x.len()` at the end): positions
/// `from..stop` are neither decisive nor, between `from` and `stop`,
/// different for any later start.
fn suffix_feasible(x: &[u8], y: &[u8], from: usize, strict: bool) -> (bool, usize) {
    for i in from..x.len() {
        if x[i] & CAN0 != 0 && y[i] & CAN1 != 0 {
            return (true, i); // x_i = 0 < 1 = y_i
        }
        if x[i] & y[i] == 0 {
            return (false, i); // only x_i = 1 > 0 = y_i is left
        }
    }
    (!strict, x.len()) // equal vectors
}

/// Domain-consistent filtering of `x <lex y` (`strict`) or `x <=lex y`
/// (position 0 most significant)
/// on the domain masks `x`, `y` (same length, every mask non-empty).
/// Returns `false` when the constraint is unsatisfiable; otherwise narrows
/// the masks in place. Linear in the length.
///
/// Let `α` be the first position where `x` and `y` are not fixed to the same
/// value. Positions before `α` are equal; after `α` every value has a
/// support as soon as `x_α < y_α` is possible. At `α`, `x_α = v` is
/// supported by `y_α > v`, or by `y_α = v` with a strictly smaller suffix
/// (`suffix_feasible(α + 1)`, true at the end when not `strict`); symmetrically for `y_α`. When the pruning
/// fixes both to the same value, `α` moves right and the scan resumes.
///
/// Linear: the suffix scan from `α + 1` stops at the first decisive
/// position `k` and only `x_α`, `y_α` are narrowed, so its answer holds for
/// every later `α' < k`; it is rescanned only from past `k`.
///
/// The `α` pointer and the suffix test follow the GAC algorithm of
/// A. M. Frisch, B. Hnich, Z. Kiziltan, I. Miguel, T. Walsh, "Global
/// constraints for lexicographic orderings", CP 2002, LNCS 2470,
/// pp. 93–108, <https://doi.org/10.1007/3-540-46135-3_7>, specialised to
/// 0/1 domain masks.
pub fn lex_filter(x: &mut [u8], y: &mut [u8], strict: bool) -> bool {
    debug_assert_eq!(x.len(), y.len());
    let mut a = 0;
    // Answer of the last suffix scan and where it stopped.
    let mut tail = false;
    let mut stop = 0;
    loop {
        while a < x.len() && x[a] == y[a] && (x[a] == CAN0 || x[a] == CAN1) {
            a += 1;
        }
        if a == x.len() {
            return !strict; // x = y
        }
        if a + 1 > stop {
            (tail, stop) = suffix_feasible(x, y, a + 1, strict);
        }
        let (dx, dy) = (x[a], y[a]);
        let mut nx = 0;
        if dx & CAN0 != 0 && (dy & CAN1 != 0 || (tail && dy & CAN0 != 0)) {
            nx |= CAN0;
        }
        if dx & CAN1 != 0 && tail && dy & CAN1 != 0 {
            nx |= CAN1;
        }
        let mut ny = 0;
        if dy & CAN1 != 0 && (dx & CAN0 != 0 || (tail && dx & CAN1 != 0)) {
            ny |= CAN1;
        }
        if dy & CAN0 != 0 && tail && dx & CAN0 != 0 {
            ny |= CAN0;
        }
        if nx == 0 || ny == 0 {
            return false;
        }
        x[a] = nx;
        y[a] = ny;
        if nx == ny && (nx == CAN0 || nx == CAN1) {
            continue; // fixed and equal: α moves on
        }
        return true;
    }
}

/// `xs <lex ys` (strict) or `xs <=lex ys` over 0/1 integer variables,
/// domain consistent when the `2n` variables are distinct.
///
/// Precondition: every variable has a domain within `{0, 1}` (checked by
/// `debug_assert!`; a larger domain is read as `{0, 1}` by its bounds).
///
/// With a variable repeated (in `xs`, in `ys`, or shared by both; detected
/// at construction) one pass may enable more pruning on the next: the
/// passes are then repeated to their fix-point inside `propagate`, which
/// stays idempotent, but the filtering may be weaker than domain
/// consistency.
pub struct LexLessBool<S: StateManager> {
    id: PropId,
    n: usize,
    strict: bool,
    scope: Vec<VarId>,
    bx: Vec<u8>,
    by: Vec<u8>,
    /// The `2n` variables are pairwise distinct.
    distinct: bool,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> LexLessBool<S> {
    /// `xs` and `ys` of the same length (position 0 most significant).
    pub fn new(id: PropId, xs: Vec<VarId>, ys: Vec<VarId>, strict: bool) -> Self {
        assert_eq!(
            xs.len(),
            ys.len(),
            "LexLessBool: vectors of different lengths"
        );
        let n = xs.len();
        let mut scope = xs;
        scope.extend(ys);
        let mut sorted = scope.clone();
        sorted.sort_unstable_by_key(|v| v.0);
        let distinct = sorted.windows(2).all(|w| w[0] != w[1]);
        LexLessBool {
            id,
            n,
            strict,
            scope,
            bx: vec![0; n],
            by: vec![0; n],
            distinct,
            _marker: std::marker::PhantomData,
        }
    }
}

fn mask<S: StateManager>(store: &VariableStore<S>, v: VarId) -> u8 {
    let x = store.get_int_var(v);
    debug_assert!(
        x.min() >= 0 && x.max() <= 1,
        "LexLessBool: variable {v:?} is not 0/1"
    );
    let mut m = 0;
    if x.min() <= 0 {
        m |= CAN0;
    }
    if x.max() >= 1 {
        m |= CAN1;
    }
    m
}

impl<S: StateManager> LexLessBool<S> {
    /// One read / filter / write pass.
    fn pass(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        for i in 0..self.n {
            self.bx[i] = mask(store, self.scope[i]);
            self.by[i] = mask(store, self.scope[self.n + i]);
        }
        if !lex_filter(&mut self.bx, &mut self.by, self.strict) {
            return PropagResult::Failure;
        }
        // The filtering only fixes positions: assign the variables whose
        // mask became a single value they do not have yet (read again, as a
        // repeated variable may have been assigned at another position).
        let mut res = PropagResult::NoChange;
        for (j, &m) in self.bx.iter().chain(&self.by).enumerate() {
            if (m == CAN0 || m == CAN1) && mask(store, self.scope[j]) != m {
                let v = if m == CAN1 { 1 } else { 0 };
                op!(res, store.get_int_var_mut(self.scope[j]).assign(v, sm));
            }
        }
        res
    }
}

impl<S: StateManager> Propagator<S> for LexLessBool<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        loop {
            match self.pass(sm, store) {
                PropagResult::Failure => return PropagResult::Failure,
                // `lex_filter` reaches its own fix-point on distinct variables.
                PropagResult::Changed if !self.distinct => changed = true,
                PropagResult::Changed => return PropagResult::Changed,
                PropagResult::NoChange => break,
            }
        }
        from_changed(changed)
    }
    // Idempotent: the filtering loops to its own fix-point.
    prop_common!("LexLessBool", idempotent: true, stateless: false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All 0/1 completions of masks.
    fn completions(m: &[u8]) -> Vec<Vec<u8>> {
        let mut out = vec![vec![]];
        for &d in m {
            let mut next = vec![];
            for p in &out {
                for v in 0..2u8 {
                    if d & (1 << v) != 0 {
                        let mut q = p.clone();
                        q.push(v);
                        next.push(q);
                    }
                }
            }
            out = next;
        }
        out
    }

    /// Brute-force supports agree with the filtering, on every pair of mask
    /// vectors of length <= 4.
    #[test]
    fn filter_is_domain_consistent() {
        for (n, strict) in (1..=4usize).flat_map(|n| [(n, true), (n, false)]) {
            let total = 3usize.pow(2 * n as u32);
            for code in 0..total {
                let mut c = code;
                let mut ms = vec![];
                for _ in 0..2 * n {
                    ms.push((c % 3 + 1) as u8);
                    c /= 3;
                }
                let (x0, y0) = (ms[..n].to_vec(), ms[n..].to_vec());
                let sols: Vec<(Vec<u8>, Vec<u8>)> = completions(&x0)
                    .into_iter()
                    .flat_map(|a| completions(&y0).into_iter().map(move |b| (a.clone(), b)))
                    .filter(|(a, b)| if strict { a < b } else { a <= b })
                    .collect();
                let (mut x, mut y) = (x0.clone(), y0.clone());
                let ok = lex_filter(&mut x, &mut y, strict);
                assert_eq!(ok, !sols.is_empty(), "{x0:?} {y0:?}");
                if ok {
                    for i in 0..n {
                        let sx = sols.iter().fold(0, |m, (a, _)| m | 1 << a[i]);
                        let sy = sols.iter().fold(0, |m, (_, b)| m | 1 << b[i]);
                        assert_eq!((x[i], y[i]), (sx, sy), "{x0:?} {y0:?} at {i}");
                    }
                }
            }
        }
    }
}

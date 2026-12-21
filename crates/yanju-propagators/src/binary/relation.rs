// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The three forms of a [`BinaryRelation`]: [`Extension`] (allowed or
//! forbidden pairs), [`Intension`] (a closure) and [`Predicate`] (an
//! arithmetic comparison, serialisable).

use super::BinaryRelation;
use yanju_core::variables::VarId;

/// Largest bit matrix (in bits) an [`Extension`] builds over the variables'
/// hulls: [`super::BinaryAc::MAX_PAIRS`] (2^24 bits = 2 MiB).
const MAX_MATRIX_BITS: u128 = 1 << 24;

/// Bit `(a - lo[0]) * width_b + (b - lo[1])` set iff `(a, b)` is listed, for
/// `(a, b)` in `[lo[0], hi[0]] x [lo[1], hi[1]]`.
#[derive(Clone, Debug)]
struct Matrix {
    lo: [i64; 2],
    hi: [i64; 2],
    width_b: u64,
    bits: Vec<u64>,
}

impl Matrix {
    /// The matrix of the sorted `pairs` over the hulls; `None` if the hull
    /// product exceeds [`MAX_MATRIX_BITS`] (or overflows).
    fn new(pairs: &[(i64, i64)], lo: [i64; 2], hi: [i64; 2]) -> Option<Self> {
        let width = |k: usize| {
            if hi[k] < lo[k] {
                return None;
            }
            hi[k].abs_diff(lo[k]).checked_add(1)
        };
        let (wa, wb) = (width(0)?, width(1)?);
        let bits_needed = u128::from(wa).checked_mul(u128::from(wb))?;
        if bits_needed > MAX_MATRIX_BITS {
            return None;
        }
        let mut bits = vec![0u64; (bits_needed as usize).div_ceil(64)];
        let from = pairs.partition_point(|&(a, _)| a < lo[0]);
        for &(a, b) in pairs[from..].iter().take_while(|&&(a, _)| a <= hi[0]) {
            if b < lo[1] || b > hi[1] {
                continue;
            }
            // In range: `i < wa * wb <= 2^24`.
            let i = a.abs_diff(lo[0]) * wb + b.abs_diff(lo[1]);
            bits[(i / 64) as usize] |= 1 << (i % 64);
        }
        Some(Matrix {
            lo,
            hi,
            width_b: wb,
            bits,
        })
    }

    /// `Some(listed)` for a pair inside the hulls, `None` outside.
    #[inline]
    fn get(&self, a: i64, b: i64) -> Option<bool> {
        let (lo, hi) = (self.lo, self.hi);
        if a < lo[0] || a > hi[0] || b < lo[1] || b > hi[1] {
            return None;
        }
        let i = a.abs_diff(lo[0]) * self.width_b + b.abs_diff(lo[1]);
        Some(self.bits[(i / 64) as usize] >> (i % 64) & 1 == 1)
    }
}

/// A relation in extension: the listed pairs are the allowed ones
/// ([`Extension::allowed`]) or the forbidden ones ([`Extension::forbidden`]).
/// The pairs are kept sorted and deduplicated; when [`super::BinaryAc`] lays
/// the constraint out, it builds a bit matrix over the variables' hulls
/// (pairs outside them are ignored), so its memory is bounded by
/// [`super::BinaryAc::MAX_PAIRS`] bits whatever the pair values. `check` is
/// O(1) inside those hulls, O(log p) (binary search) elsewhere.
#[derive(Clone, Debug)]
pub struct Extension {
    vars: [VarId; 2],
    allowed: bool,
    pairs: Vec<(i64, i64)>,
    matrix: Option<Matrix>,
}

/// `pairs`, sorted and deduplicated.
fn sorted(pairs: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut v = pairs.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

impl Extension {
    /// `(x, y)` is one of `pairs` (`a` is the value of `x`, `b` of `y`).
    /// No pairs: no value is supported.
    pub fn allowed(x: VarId, y: VarId, pairs: &[(i64, i64)]) -> Self {
        Extension {
            vars: [x, y],
            allowed: true,
            pairs: sorted(pairs),
            matrix: None,
        }
    }

    /// `(x, y)` is none of `pairs`. No pairs: no restriction.
    pub fn forbidden(x: VarId, y: VarId, pairs: &[(i64, i64)]) -> Self {
        Extension {
            vars: [x, y],
            allowed: false,
            pairs: sorted(pairs),
            matrix: None,
        }
    }

    /// True for [`Extension::allowed`], false for [`Extension::forbidden`].
    pub fn is_allowed(&self) -> bool {
        self.allowed
    }

    /// Bits of the matrix built by the last layout (0 if none).
    #[cfg(test)]
    pub(super) fn matrix_bits(&self) -> usize {
        self.matrix.as_ref().map_or(0, |m| m.bits.len() * 64)
    }
}

impl BinaryRelation for Extension {
    fn vars(&self) -> [VarId; 2] {
        self.vars
    }
    #[inline]
    fn check(&self, a: i64, b: i64) -> bool {
        let listed = match self.matrix.as_ref().and_then(|m| m.get(a, b)) {
            Some(listed) => listed,
            None => self.pairs.binary_search(&(a, b)).is_ok(),
        };
        listed == self.allowed
    }
    fn on_hulls(&mut self, lo: [i64; 2], hi: [i64; 2]) {
        self.matrix = Matrix::new(&self.pairs, lo, hi);
    }
}

/// A relation given by a closure `f(a, b)`, which must be pure (same answer
/// for the same pair, no side effects). Generic over the closure, so the
/// call is static (no `dyn` dispatch in the propagation loop).
#[derive(Clone)]
pub struct Intension<F> {
    vars: [VarId; 2],
    f: F,
}

impl<F: Fn(i64, i64) -> bool + Send + Sync + 'static> Intension<F> {
    /// `f(x, y)` holds.
    pub fn new(x: VarId, y: VarId, f: F) -> Self {
        Intension { vars: [x, y], f }
    }
}

impl<F> std::fmt::Debug for Intension<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Intension")
            .field("vars", &self.vars)
            .finish_non_exhaustive()
    }
}

impl<F: Fn(i64, i64) -> bool + Send + Sync> BinaryRelation for Intension<F> {
    fn vars(&self) -> [VarId; 2] {
        self.vars
    }
    #[inline]
    fn check(&self, a: i64, b: i64) -> bool {
        (self.f)(a, b)
    }
}

/// The comparison of a [`Predicate`]; the discriminants are the `op` codes
/// of the `BinaryPredicate` kind of `CpModel` (specs.md Feature 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PredOp {
    /// `x = y + k` (code 0).
    Eq = 0,
    /// `x != y + k` (code 1).
    Ne = 1,
    /// `x < y + k` (code 2).
    Lt = 2,
    /// `x <= y + k` (code 3).
    Le = 3,
    /// `|x - y| = k` (code 4).
    AbsEq = 4,
    /// `|x - y| != k` (code 5).
    AbsNe = 5,
}

impl PredOp {
    /// The six operators, in code order.
    pub const ALL: [PredOp; 6] = [
        PredOp::Eq,
        PredOp::Ne,
        PredOp::Lt,
        PredOp::Le,
        PredOp::AbsEq,
        PredOp::AbsNe,
    ];

    /// The `CpModel` code, `0..=5`.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The operator of a `CpModel` code; `None` outside `0..=5`.
    pub fn from_code(code: i64) -> Option<PredOp> {
        usize::try_from(code)
            .ok()
            .and_then(|c| PredOp::ALL.get(c).copied())
    }
}

/// `x op y + k` (or `|x - y| op k`), in exact `i128` arithmetic (no
/// overflow for any `i64` operands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Predicate {
    vars: [VarId; 2],
    op: PredOp,
    k: i64,
}

impl Predicate {
    /// `x op y + k`; for `AbsEq` / `AbsNe`, `|x - y| op k`.
    pub fn new(x: VarId, y: VarId, op: PredOp, k: i64) -> Self {
        Predicate {
            vars: [x, y],
            op,
            k,
        }
    }

    /// The operator.
    pub fn op(&self) -> PredOp {
        self.op
    }

    /// The constant `k`.
    pub fn k(&self) -> i64 {
        self.k
    }
}

impl BinaryRelation for Predicate {
    fn vars(&self) -> [VarId; 2] {
        self.vars
    }
    #[inline]
    fn check(&self, a: i64, b: i64) -> bool {
        let (a, b, k) = (i128::from(a), i128::from(b), i128::from(self.k));
        match self.op {
            PredOp::Eq => a == b + k,
            PredOp::Ne => a != b + k,
            PredOp::Lt => a < b + k,
            PredOp::Le => a <= b + k,
            PredOp::AbsEq => (a - b).abs() == k,
            PredOp::AbsNe => (a - b).abs() != k,
        }
    }
}

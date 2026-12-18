// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `Zdc`: bound a zero-diagonal-convex discriminative score of the
//! positive / negative supports (OscaR `ZDC` + `ZDCFunction`).

use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// A discriminative score `f(p, n, n_pos, n_neg)` of a pattern covering `p`
/// of the `n_pos` positive and `n` of the `n_neg` negative transactions.
///
/// [`Zdc`] requires `f` to be **zero-diagonal convex** (S. Nijssen, T. Guns,
/// L. De Raedt, "Correlated itemset mining in ROC space: a constraint
/// programming approach", KDD 2009,
/// <https://doi.org/10.1145/1557019.1557092>): convex on `[0, n_pos] x [0, n_neg]`, zero on the diagonal
/// `p / n_pos = n / n_neg`, and on each side of the diagonal non-decreasing
/// when moving away from it along `p` or along `n`. Information gain, χ²,
/// Gini gain and Fisher score are ([`InfGain`], [`Chi2`], [`Gini`],
/// [`Fisher`]); [`Scaled`] multiplies a score by a positive constant (the
/// score variable is an integer, so scaling sets the precision).
///
/// `eval` must be a pure function of its arguments ([`Zdc`] is declared
/// stateless). Closures `Fn(i64, i64, i64, i64) -> f64` implement it.
pub trait ZdcFunction: Send + Sync {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64;
}

impl<F: Fn(i64, i64, i64, i64) -> f64 + Send + Sync> ZdcFunction for F {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        self(p, n, n_pos, n_neg)
    }
}

/// `scale * f` (OscaR `ZDCScaled`).
#[derive(Clone, Copy, Debug)]
pub struct Scaled<F> {
    pub f: F,
    pub scale: f64,
}

impl<F: ZdcFunction> ZdcFunction for Scaled<F> {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        self.f.eval(p, n, n_pos, n_neg) * self.scale
    }
}

/// Fisher score (OscaR `Fisher`): `+inf` when the within-class variance is
/// zero and the between-class one is not.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fisher;

impl ZdcFunction for Fisher {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        let (p, n, np, nn) = (p as f64, n as f64, n_pos as f64, n_neg as f64);
        let n_trans = np + nn;
        let mu = (n + p) / n_trans;
        let mu_p = p / np;
        let mu_n = n / nn;
        let numer = p * (mu_p - mu) * (mu_p - mu) + n * (mu_n - mu) * (mu_n - mu);
        let denom = (p - np * mu_p * mu_p) + (n - nn * mu_n * mu_n);
        if denom == 0.0 {
            if numer == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            numer / denom
        }
    }
}

/// `-x ln x` (0 for `x <= 0`), as in OscaR (natural logarithm).
#[inline]
fn nlogn(x: f64) -> f64 {
    if x > 0.0 {
        -x.ln() * x
    } else {
        0.0
    }
}

/// Information gain, natural logarithm (OscaR `InfGain`).
#[derive(Clone, Copy, Debug, Default)]
pub struct InfGain;

impl ZdcFunction for InfGain {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        let (p, n, np, nn) = (p as f64, n as f64, n_pos as f64, n_neg as f64);
        let n_trans = np + nn;
        let covered = n + p;
        let not_covered = n_trans - covered;
        let before = if n_trans != 0.0 {
            nlogn(np / n_trans) + nlogn(nn / n_trans)
        } else {
            0.0
        };
        let mut after = 0.0;
        if covered != 0.0 {
            after += covered * (nlogn(p / covered) + nlogn(n / covered));
        }
        if not_covered != 0.0 {
            after += not_covered * (nlogn((np - p) / not_covered) + nlogn((nn - n) / not_covered));
        }
        before - after / n_trans
    }
}

/// Gini gain (OscaR `Gini`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Gini;

impl ZdcFunction for Gini {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        let (p, n, np, nn) = (p as f64, n as f64, n_pos as f64, n_neg as f64);
        let n_trans = np + nn;
        let covered = n + p;
        let not_covered = n_trans - covered;
        let sq = |x: f64| x * x;
        let before = if n_trans != 0.0 {
            1.0 - sq(np / n_trans) - sq(nn / n_trans)
        } else {
            0.0
        };
        let mut after = 0.0;
        if covered != 0.0 {
            after = covered * (1.0 - sq(p / covered) - sq(n / covered));
        }
        if not_covered != 0.0 {
            after += not_covered * (1.0 - sq((np - p) / not_covered) - sq((nn - n) / not_covered));
        }
        before - after / n_trans
    }
}

/// χ² statistic of the 2x2 contingency table (OscaR `Chi2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Chi2;

impl ZdcFunction for Chi2 {
    fn eval(&self, p: i64, n: i64, n_pos: i64, n_neg: i64) -> f64 {
        let (p, n, np, nn) = (p as f64, n as f64, n_pos as f64, n_neg as f64);
        let n_trans = np + nn;
        let cover = p + n;
        let pp = np - p;
        let nnn = nn - n;
        let a = cover / n_trans;
        let (ap, an) = (a * np, a * nn);
        let b = (n_trans - cover) / n_trans;
        let (bp, bn) = (b * np, b * nn);
        let (mut x1, mut x2, mut x3, mut x4) = (0.0, 0.0, 0.0, 0.0);
        if a != 0.0 {
            x1 = (p - ap) * (p - ap) / ap;
            x2 = (n - an) * (n - an) / an;
        }
        if b != 0.0 {
            x3 = (pp - bp) * (pp - bp) / bp;
            x4 = (nnn - bn) * (nnn - bn) / bn;
        }
        x1 + x2 + x3 + x4
    }
}

/// `floor(x)` as an `i64` bound (saturating at `i64::MIN` / `i64::MAX`);
/// `None` for NaN (no pruning).
#[inline]
fn floor_bound(x: f64) -> Option<i64> {
    if x.is_nan() {
        None
    } else {
        Some(x.floor() as i64)
    }
}

/// `score = floor(f(p, n, n_pos, n_neg))` for a zero-diagonal-convex score
/// `f` ([`ZdcFunction`]), where `p` / `n` are the positive / negative
/// supports of a pattern (typically the support variables of two
/// [`CoverSize`](super::CoverSize) over the positive and negative parts of a
/// labelled database). Port of OscaR's `ZDC`; maximise `score` (or put a
/// lower bound on it) for discriminative pattern mining.
///
/// Filtering, from the bounds of `p`, `n` and `min(score)`: fails if both
/// off-diagonal corners of the `(p, n)` box score below `min(score)`;
/// `max(score) <= floor(max(f(p_max, n_min), f(p_min, n_max)))`; a lower bound
/// on `score` when the box lies strictly on one side of the diagonal (or `p`
/// and `n` are fixed); and the bounds of `p` / `n` are tightened by binary
/// search when both corners of a side of the box score below `min(score)`.
///
/// `p` should range within `0..=n_pos` and `n` within `0..=n_neg`.
/// Not idempotent (one pass over a snapshot of the bounds). Stateless: the
/// result depends only on the domains of `p`, `n`, `score`.
///
/// From the author's thesis: J. O. R. Aoga, "Global constraints for mining
/// sets and sequences", PhD thesis, UCLouvain, 2019, pp. 48–49,
/// <http://hdl.handle.net/2078.1/218062>, on the zero-diagonal-convex scores
/// of Nijssen, Guns and De Raedt (KDD 2009,
/// <https://doi.org/10.1145/1557019.1557092>). Ported from OscaR-ML `ZDC`
/// (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and P. Schaus).
pub struct Zdc<S: StateManager, F: ZdcFunction> {
    id: PropId,
    /// `[p, n, score]`.
    vars: [VarId; 3],
    n_pos: i64,
    n_neg: i64,
    f: F,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager, F: ZdcFunction> Zdc<S, F> {
    /// Errors if `n_pos` or `n_neg` is 0 (the scores are undefined).
    pub fn new(
        id: PropId,
        p: VarId,
        n: VarId,
        n_pos: usize,
        n_neg: usize,
        f: F,
        score: VarId,
    ) -> Result<Self, MiningError> {
        if n_pos == 0 || n_neg == 0 {
            return Err(MiningError::InvalidParameter(format!(
                "Zdc needs positive and negative transactions (n_pos = {n_pos}, n_neg = {n_neg})"
            )));
        }
        let to_i64 = |v: usize| {
            i64::try_from(v)
                .map_err(|_| MiningError::InvalidParameter(format!("Zdc: {v} transactions")))
        };
        Ok(Zdc {
            id,
            vars: [p, n, score],
            n_pos: to_i64(n_pos)?,
            n_neg: to_i64(n_neg)?,
            f,
            _marker: std::marker::PhantomData,
        })
    }

    #[inline]
    fn f(&self, p: i64, n: i64) -> f64 {
        self.f.eval(p, n, self.n_pos, self.n_neg)
    }
}

impl<S: StateManager, F: ZdcFunction> Propagator<S> for Zdc<S, F> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [pv, nv, sv] = self.vars;
        let (pmin, pmax) = {
            let x = store.get_int_var(pv);
            (x.min(), x.max())
        };
        let (nmin, nmax) = {
            let x = store.get_int_var(nv);
            (x.min(), x.max())
        };
        let f_pmin_nmax = self.f(pmin, nmax);
        let f_pmax_nmax = self.f(pmax, nmax);
        let f_pmin_nmin = self.f(pmin, nmin);
        let f_pmax_nmin = self.f(pmax, nmin);
        let smin = store.get_int_var(sv).min() as f64;
        let below = |v: f64| v < smin;

        // Both off-diagonal corners below min(score): the convex maximum is
        // too small everywhere in the box.
        if below(f_pmin_nmax) && below(f_pmax_nmin) {
            return PropagResult::Failure;
        }
        let mut changed = false;
        if let Some(ub) = floor_bound(f_pmax_nmin.max(f_pmin_nmax)) {
            try_prop!(store.get_int_var_mut(sv).update_max(ub, sm), changed);
        }

        // Lower bound when the box is strictly on one side of the diagonal
        // (the minimum is then at one of the two off-diagonal corners).
        let (np, nn) = (self.n_pos as f64, self.n_neg as f64);
        let (n_min_c, n_max_c) = (nmin as f64 / nn, nmax as f64 / nn);
        let (p_min_c, p_max_c) = (pmin as f64 / np, pmax as f64 / np);
        let one_side =
            (n_max_c < p_min_c && n_min_c < p_max_c) || (n_max_c > p_min_c && n_min_c > p_max_c);
        if (one_side && !below(f_pmax_nmin) && !below(f_pmin_nmax))
            || (pmin == pmax && nmin == nmax)
        {
            if let Some(lb) = floor_bound(f_pmax_nmin.min(f_pmin_nmax)) {
                try_prop!(store.get_int_var_mut(sv).update_min(lb, sm), changed);
            }
        }

        // Both bottom corners below: raise min(n) (search along p = pmin).
        if below(f_pmin_nmin) && below(f_pmax_nmin) {
            let (mut a, mut b) = (nmin, nmax);
            while gap(a, b) > 1 {
                let mid = midpoint(a, b);
                if below(self.f(pmin, mid)) {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            try_prop!(store.get_int_var_mut(nv).update_min(b, sm), changed);
        }
        // Both top corners below: lower max(n) (search along p = pmax).
        if below(f_pmin_nmax) && below(f_pmax_nmax) {
            let (mut a, mut b) = (nmax, nmin);
            while gap(b, a) > 1 {
                let mid = midpoint(a, b);
                if below(self.f(pmax, mid)) {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            try_prop!(store.get_int_var_mut(nv).update_max(b, sm), changed);
        }
        // Both left corners below: raise min(p) (search along n = nmin).
        if below(f_pmin_nmin) && below(f_pmin_nmax) {
            let (mut a, mut b) = (pmin, pmax);
            while gap(a, b) > 1 {
                let mid = midpoint(a, b);
                if below(self.f(mid, nmin)) {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            try_prop!(store.get_int_var_mut(pv).update_min(b, sm), changed);
        }
        // Both right corners below: lower max(p) (search along n = nmax).
        if below(f_pmax_nmax) && below(f_pmax_nmin) {
            let (mut a, mut b) = (pmax, pmin);
            while gap(b, a) > 1 {
                let mid = midpoint(a, b);
                if below(self.f(mid, nmax)) {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            try_prop!(store.get_int_var_mut(pv).update_max(b, sm), changed);
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("Zdc", scope: vars, idempotent: false);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// `hi - lo` without overflow (the bounds may span the whole `i64` range).
#[inline]
fn gap(lo: i64, hi: i64) -> i128 {
    hi as i128 - lo as i128
}

/// The point halfway from `from` towards `to`, rounded towards `from`
/// (`from + (to - from) / 2`, computed without overflow).
#[inline]
fn midpoint(from: i64, to: i64) -> i64 {
    (from as i128 + gap(from, to) / 2) as i64
}

#[cfg(test)]
mod tests {
    use super::{gap, midpoint};

    #[test]
    fn bisection_helpers_do_not_overflow() {
        assert_eq!(gap(i64::MIN, i64::MAX), u64::MAX as i128);
        assert_eq!(gap(i64::MAX, i64::MIN), -(u64::MAX as i128));
        assert_eq!(midpoint(i64::MIN, i64::MAX), -1);
        assert_eq!(midpoint(i64::MAX, i64::MIN), 0);
        // Same rounding as `a + (b - a) / 2` / `a - (a - b) / 2`.
        for (a, b) in [(0, 5), (5, 0), (-7, 2), (2, -7), (-3, -1), (4, 4)] {
            let expect = if a <= b {
                a + (b - a) / 2
            } else {
                a - (a - b) / 2
            };
            assert_eq!(midpoint(a, b), expect, "{a} {b}");
        }
    }
}

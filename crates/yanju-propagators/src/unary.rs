// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Unary`: tasks of fixed durations on a resource that runs one task at a
//! time (MaxiCP's `NoOverlap`, <https://github.com/aia-uclouvain/maxicp>;
//! OscaR's `UnaryResource`, <https://bitbucket.org/oscarlib/oscar>;
//! Vilím's rules).

use crate::util::{op, prop_common, sat};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// No two tasks with a positive duration overlap: for `i ≠ j`,
/// `starts[i] + durations[i] ≤ starts[j]` or
/// `starts[j] + durations[j] ≤ starts[i]`. Zero-duration tasks are free.
///
/// Strength: bounds of the starts, with these rules in both time
/// directions, repeated until nothing changes (idempotent):
/// * overload checking: the tasks of a task interval `Ω` (those with
///   `est ≥ a` and `lct ≤ b`) need `ECT(Ω) ≤ b`;
/// * detectable precedences: `j` precedes `i` when `est_i + p_i > lst_j`,
///   and `i` starts after the earliest completion of all those `j`;
/// * edge finding: `i ∉ Ω` ends after all of `Ω` when
///   `min(est_Ω, est_i) + p_Ω + p_i > lct_Ω`, so `est_i ≥ ECT(Ω)`;
/// * not-first (not-last mirrored): when `i` cannot run before all of `Ω`
///   (`est_i + p_i + p_Ω > lct_Ω`), `i` starts after the earliest
///   completion in `Ω`.
///
/// `Ω` ranges over the task intervals (built incrementally, O(n³) per
/// pass) rather than over all subsets, as in the O(n²) algorithms of
/// Baptiste and Le Pape; the Θ-Λ-trees of P. Vilím, "O(n log n) filtering
/// algorithms for unary resource constraint", CPAIOR 2004, LNCS 3011,
/// pp. 335–347, <https://doi.org/10.1007/978-3-540-24664-0_23>, give the
/// same pruning in O(n log n). Time-tabling (a `Cumulative` of capacity 1)
/// never prunes more: its compulsory-part reasoning is covered by
/// detectable precedences. A negative duration, or two tasks with a
/// positive duration on the same start variable, make the constraint
/// unsatisfiable (`Failure`). No allocation.
pub struct Unary<S: StateManager> {
    id: PropId,
    starts: Vec<VarId>,
    durations: Vec<i64>,
    scope: Vec<VarId>,
    /// Indices of the tasks with a positive duration.
    tasks: Vec<usize>,
    est: Vec<i128>,
    lct: Vec<i128>,
    p: Vec<i128>,
    new: Vec<i128>,
    order: Vec<usize>,
    added: Vec<bool>,
    /// Two tasks with a positive duration share their start variable.
    self_overlap: bool,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Unary<S> {
    /// Panics if `durations.len() != starts.len()`.
    pub fn new(id: PropId, starts: Vec<VarId>, durations: Vec<i64>) -> Self {
        assert_eq!(starts.len(), durations.len(), "one duration per task");
        let tasks: Vec<usize> = (0..starts.len()).filter(|&i| durations[i] > 0).collect();
        let k = tasks.len();
        let self_overlap =
            (0..k).any(|a| tasks[..a].iter().any(|&b| starts[b] == starts[tasks[a]]));
        Unary {
            self_overlap,
            id,
            scope: starts.clone(),
            p: tasks.iter().map(|&i| i128::from(durations[i])).collect(),
            starts,
            durations,
            tasks,
            est: vec![0; k],
            lct: vec![0; k],
            new: vec![0; k],
            order: (0..k).collect(),
            added: vec![false; k],
            _marker: std::marker::PhantomData,
        }
    }

    /// Raise `new` (a copy of `est`) by the rules above, for the time
    /// direction of `est` and `lct`. `false` on overload.
    fn forward(&mut self) -> bool {
        let n = self.tasks.len();
        let (est, lct, p) = (&self.est, &self.lct, &self.p);
        self.new.copy_from_slice(est);
        let new = &mut self.new;
        self.order
            .sort_unstable_by_key(|&j| std::cmp::Reverse(est[j]));
        let order = &self.order;
        // Detectable precedences.
        for i in 0..n {
            let (mut sum, mut ect) = (0i128, i128::MIN);
            for &j in order {
                if j != i && est[i] + p[i] > lct[j] - p[j] {
                    sum += p[j];
                    ect = ect.max(est[j] + sum);
                }
            }
            new[i] = new[i].max(ect);
        }
        // Task intervals Ω with lct ≤ lct[b], grown by decreasing est.
        for b in 0..n {
            let end = lct[b];
            self.added.fill(false);
            let (mut sum, mut ect) = (0i128, i128::MIN);
            // The two smallest completion times in Ω, with the task of
            // the smallest.
            let (mut ect1, mut who1, mut ect2) = (i128::MAX, usize::MAX, i128::MAX);
            for &j in order {
                if lct[j] > end {
                    continue;
                }
                self.added[j] = true;
                sum += p[j];
                ect = ect.max(est[j] + sum);
                if ect > end {
                    return false;
                }
                let c = est[j] + p[j];
                if c < ect1 {
                    (ect2, ect1, who1) = (ect1, c, j);
                } else if c < ect2 {
                    ect2 = c;
                }
                for i in 0..n {
                    if !self.added[i] {
                        // Edge finding.
                        if est[j].min(est[i]) + sum + p[i] > end {
                            new[i] = new[i].max(ect);
                        }
                        // Not-first.
                        if est[i] + p[i] + sum > end {
                            new[i] = new[i].max(ect1);
                        }
                    } else if est[i] + sum > end {
                        // Not-first in Ω \ {i}, which is not empty: with
                        // Ω = {i}, est[i] + p[i] > lct[i] fails above.
                        let c = if who1 == i { ect2 } else { ect1 };
                        new[i] = new[i].max(c);
                    }
                }
            }
        }
        true
    }
}

impl<S: StateManager> Propagator<S> for Unary<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.self_overlap || self.durations.iter().any(|&d| d < 0) {
            return PropagResult::Failure;
        }
        let n = self.tasks.len();
        let mut res = PropagResult::NoChange;
        loop {
            let mut changed = false;
            for k in 0..n {
                let v = store.get_int_var(self.starts[self.tasks[k]]);
                self.est[k] = i128::from(v.min());
                self.lct[k] = i128::from(v.max()) + self.p[k];
            }
            if !self.forward() {
                return PropagResult::Failure;
            }
            std::mem::swap(&mut self.est, &mut self.new);
            // Mirror: time t becomes -t, so est and lct swap roles.
            for k in 0..n {
                let (e, l) = (self.est[k], self.lct[k]);
                self.est[k] = -l;
                self.lct[k] = -e;
            }
            if !self.forward() {
                return PropagResult::Failure;
            }
            for k in 0..n {
                let (lo, hi) = (-self.lct[k], -self.new[k] - self.p[k]);
                let x = self.starts[self.tasks[k]];
                op!(
                    res,
                    changed,
                    store.get_int_var_mut(x).update_min(sat(lo), sm)
                );
                op!(
                    res,
                    changed,
                    store.get_int_var_mut(x).update_max(sat(hi), sm)
                );
            }
            if !changed {
                return res;
            }
        }
    }

    prop_common!("Unary", idempotent: true, stateless: true);
}

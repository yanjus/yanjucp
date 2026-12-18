// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Cumulative`: time-tabling on compulsory parts.

use crate::util::{op, prop_common};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// Resource scheduling: sum of running tasks' resources ≤ capacity.
///
/// Strength: time-tabling on compulsory parts `[lst, ect)`: each task's
/// earliest (latest) start is pushed past every point where the other tasks'
/// compulsory parts leave less than its demand, jumping over whole constant
/// profile segments. Iterated to its own fix-point — idempotent. O(n³) per
/// pass, no allocation. Negative durations/resources/capacity or mismatched
/// lengths make the constraint unsatisfiable (`Failure`); zero-duration or
/// zero-demand tasks never conflict.
///
/// This is the classic time-table rule on compulsory parts, in a direct
/// O(n³) form; a scalable version of the same filtering is given by
/// S. Gay, R. Hartert, P. Schaus, "Simple and scalable time-table filtering
/// for the cumulative constraint", CP 2015, LNCS 9255, pp. 149–157,
/// <https://doi.org/10.1007/978-3-319-23219-5_11>.
pub struct Cumulative<S: StateManager> {
    id: PropId,
    starts: Vec<VarId>,
    durations: Vec<i64>,
    resources: Vec<i64>,
    capacity: i64,
    /// Unsatisfiable whatever the start domains (checked once in `new`):
    /// mismatched lengths, a negative duration, demand or capacity, or a
    /// task of positive duration whose demand exceeds the capacity.
    infeasible: bool,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Cumulative<S> {
    pub fn new(
        id: PropId,
        starts: Vec<VarId>,
        durations: Vec<i64>,
        resources: Vec<i64>,
        capacity: i64,
    ) -> Self {
        let n = starts.len();
        let infeasible = durations.len() != n
            || resources.len() != n
            || capacity < 0
            || durations
                .iter()
                .zip(&resources)
                .any(|(&d, &r)| d < 0 || r < 0 || (d > 0 && r > capacity));
        Cumulative {
            id,
            starts,
            durations,
            resources,
            capacity,
            infeasible,
            _marker: std::marker::PhantomData,
        }
    }

    /// Compulsory part `[lst, ect)` of task `j`, if non-empty and relevant.
    fn compulsory(&self, store: &VariableStore<S>, j: usize) -> Option<Option<(i64, i64)>> {
        if self.durations[j] == 0 || self.resources[j] == 0 {
            return Some(None);
        }
        let d = store.get_int_var(self.starts[j]).domain();
        let ect = d.min().checked_add(self.durations[j])?;
        let lst = d.max();
        Some((lst < ect).then_some((lst, ect)))
    }

    /// Height at time `p` of all compulsory parts except task `i`'s, and the
    /// first time after `p` where it changes (`None` = never). `None` on
    /// overflow.
    fn profile_at(
        &self,
        store: &VariableStore<S>,
        i: usize,
        p: i64,
    ) -> Option<(i64, Option<i64>, i64)> {
        let mut h = 0i64;
        let mut next: Option<i64> = None;
        let mut prev = i64::MIN; // last change point ≤ p
        for j in 0..self.starts.len() {
            if j == i {
                continue;
            }
            let Some((lst, ect)) = self.compulsory(store, j)? else {
                continue;
            };
            if lst <= p && p < ect {
                h = h.checked_add(self.resources[j])?;
                next = Some(next.map_or(ect, |q| q.min(ect)));
                prev = prev.max(lst);
            } else if lst > p {
                next = Some(next.map_or(lst, |q| q.min(lst)));
            } else if ect <= p {
                prev = prev.max(ect);
            }
        }
        Some((h, next, prev))
    }

    /// A time in `[s, s + d)` where the others' profile plus `r` exceeds the
    /// capacity: `Some(Some(p))`; `Some(None)` if none; `None` on overflow.
    fn conflict(&self, store: &VariableStore<S>, i: usize, s: i64) -> Option<Option<i64>> {
        let end = s.checked_add(self.durations[i])?;
        let r = self.resources[i];
        let overloaded = |p: i64| -> Option<bool> {
            let (h, _, _) = self.profile_at(store, i, p)?;
            Some(h.checked_add(r)? > self.capacity)
        };
        // The profile's maximum over [s, end) is reached at s or at the
        // start of some compulsory part inside (s, end).
        if overloaded(s)? {
            return Some(Some(s));
        }
        for j in 0..self.starts.len() {
            if j == i {
                continue;
            }
            if let Some((lst, _)) = self.compulsory(store, j)? {
                if s < lst && lst < end && overloaded(lst)? {
                    return Some(Some(lst));
                }
            }
        }
        Some(None)
    }
}

impl<S: StateManager> Propagator<S> for Cumulative<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.infeasible {
            return PropagResult::Failure;
        }
        let n = self.starts.len();
        for &s in &self.starts {
            if store.get_int_var(s).domain().is_empty() {
                return PropagResult::Failure;
            }
        }
        let mut res = PropagResult::NoChange;
        // A task must end at a representable time: start ≤ MAX - d. This also
        // keeps every `start + d` below in range (no spurious overflow).
        for i in 0..n {
            // durations[i] ≥ 0 was checked in `new`, so no overflow.
            op!(
                res,
                store
                    .get_int_var_mut(self.starts[i])
                    .update_max(i64::MAX - self.durations[i], sm)
            );
        }
        loop {
            let mut changed = false;
            for i in 0..n {
                if self.durations[i] == 0 || self.resources[i] == 0 {
                    continue;
                }
                let d = self.durations[i];
                // Earliest start: jump past overloaded constant segments.
                let mut est = store.get_int_var(self.starts[i]).min();
                loop {
                    match self.conflict(store, i, est) {
                        None => return PropagResult::Failure,
                        Some(None) => break,
                        Some(Some(p)) => match self.profile_at(store, i, p) {
                            Some((_, Some(q), _)) => est = q,
                            _ => return PropagResult::Failure,
                        },
                    }
                    if est > store.get_int_var(self.starts[i]).max() {
                        return PropagResult::Failure;
                    }
                }
                op!(
                    res,
                    changed,
                    store.get_int_var_mut(self.starts[i]).update_min(est, sm)
                );
                // Latest start: the task must end before the overloaded segment.
                let mut lst = store.get_int_var(self.starts[i]).max();
                loop {
                    match self.conflict(store, i, lst) {
                        None => return PropagResult::Failure,
                        Some(None) => break,
                        Some(Some(p)) => {
                            let Some((_, _, prev)) = self.profile_at(store, i, p) else {
                                return PropagResult::Failure;
                            };
                            match prev.checked_sub(d) {
                                Some(s) => lst = s,
                                None => return PropagResult::Failure,
                            }
                        }
                    }
                    if lst < store.get_int_var(self.starts[i]).min() {
                        return PropagResult::Failure;
                    }
                }
                op!(
                    res,
                    changed,
                    store.get_int_var_mut(self.starts[i]).update_max(lst, sm)
                );
            }
            if !changed {
                return res;
            }
        }
    }
    prop_common!("Cumulative", scope: starts, idempotent: true, stateless: true);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Regular` (Pesant, CP 2004; full reference on [`Regular`]): the word
//! `x_0 x_1 … x_{n-1}` is accepted by a deterministic finite automaton.
//!
//! Generic over integer variables; it knows nothing about mining. In the
//! author's PatternVar study (J. O. R. Aoga, "Pattern Variables: A
//! Constraint Programming Computational Domain for Constrained Pattern
//! Mining", research report, 2026) it is the "native" way to post a
//! regular-language restriction on sequence patterns: over the positional
//! variables of the native models (`P[0..L)`, epsilon = 0) and over the
//! bounded symbol view of a sequence pattern variable (ablation 7, against
//! the direct `PrefixAutomaton`).

use crate::util::{from_changed, op, prop_common};
use std::sync::Arc;
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, VarId};

/// A DFA over the values `0..n_values` for [`Regular`].
#[derive(Clone, Debug)]
pub struct RegularDfa {
    n_states: usize,
    n_values: usize,
    initial: u32,
    accepting: Vec<bool>,
    /// `trans[state * n_values + value]`, [`RegularDfa::DEAD`] if undefined.
    trans: Vec<u32>,
}

impl RegularDfa {
    /// The missing transition.
    pub const DEAD: u32 = u32::MAX;

    /// States `0..n_states`, values `0..n_values`; `transitions` are
    /// `(from, value, to)`. Errors on out-of-range states or values and on
    /// two different transitions for the same `(from, value)`.
    pub fn new(
        n_states: usize,
        n_values: usize,
        initial: u32,
        accepting: &[u32],
        transitions: &[(u32, u32, u32)],
    ) -> Result<Self, String> {
        if n_states == 0 || n_states >= Self::DEAD as usize || initial as usize >= n_states {
            return Err(format!("RegularDfa: initial state {initial} of {n_states}"));
        }
        let size = n_states.checked_mul(n_values).ok_or_else(|| {
            format!("RegularDfa: {n_states} states x {n_values} values overflows")
        })?;
        let mut acc = vec![false; n_states];
        for &q in accepting {
            *acc.get_mut(q as usize)
                .ok_or_else(|| format!("RegularDfa: accepting state {q} out of range"))? = true;
        }
        let mut trans = vec![Self::DEAD; size];
        for &(f, v, t) in transitions {
            if f as usize >= n_states || t as usize >= n_states || v as usize >= n_values {
                return Err(format!(
                    "RegularDfa: transition ({f}, {v}, {t}) out of range"
                ));
            }
            let slot = &mut trans[f as usize * n_values + v as usize];
            if *slot != Self::DEAD && *slot != t {
                return Err(format!("RegularDfa: two transitions from {f} on {v}"));
            }
            *slot = t;
        }
        Ok(RegularDfa {
            n_states,
            n_values,
            initial,
            accepting: acc,
            trans,
        })
    }

    pub fn n_states(&self) -> usize {
        self.n_states
    }

    pub fn n_values(&self) -> usize {
        self.n_values
    }

    /// Successor of `q` on `v` ([`RegularDfa::DEAD`] if none or `v` is
    /// outside `0..n_values`).
    #[inline]
    pub fn next(&self, q: u32, v: i64) -> u32 {
        if q == Self::DEAD || v < 0 || v as usize >= self.n_values {
            return Self::DEAD;
        }
        self.trans[q as usize * self.n_values + v as usize]
    }

    #[inline]
    pub fn is_accepting(&self, q: u32) -> bool {
        q != Self::DEAD && self.accepting[q as usize]
    }

    /// True if the automaton accepts `word`.
    pub fn accepts(&self, word: &[i64]) -> bool {
        self.is_accepting(word.iter().fold(self.initial, |q, &v| self.next(q, v)))
    }
}

/// `x_0 x_1 … x_{n-1}` is accepted by a [`RegularDfa`].
///
/// Filtering: domain consistency, by a forward pass (states reachable after
/// each prefix) and a backward pass (states from which an accepting state
/// is reachable over the remaining domains) of the layered graph; a value
/// is kept iff it labels an edge between a reachable and a co-reachable
/// state. Recomputed from scratch on every call: `O(n · |Q| · d)` with `d`
/// the largest domain (Pesant's incremental variant keeps the layered
/// graph in reversible state; the stateless form is enough for the short
/// pattern arrays of the study and keeps the propagator trivially correct
/// under both state managers).
///
/// Domain consistent when the variables of `xs` are distinct. A repeated
/// variable (detected at construction) makes one pass weaker than domain
/// consistency and may enable more pruning on the next: the passes are then
/// repeated to their fix-point inside `propagate`. Idempotent either way.
/// Stateless.
///
/// Layered-graph filtering of G. Pesant, "A regular language membership
/// constraint for finite sequences of variables", CP 2004, LNCS 3258,
/// pp. 482–495, <https://doi.org/10.1007/978-3-540-30201-8_36>.
pub struct Regular<S: StateManager> {
    id: PropId,
    xs: Vec<VarId>,
    /// The variables of `xs` are pairwise distinct.
    distinct: bool,
    dfa: Arc<RegularDfa>,
    /// `reach[i * Q + q]`: forward (bit 0) and backward (bit 1) marks.
    reach: Vec<u8>,
    /// Domain of each variable, flattened, with `start[i]..start[i+1]`.
    vals: Vec<i64>,
    start: Vec<usize>,
    supported: Vec<bool>,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Regular<S> {
    pub fn new(id: PropId, xs: Vec<VarId>, dfa: Arc<RegularDfa>) -> Self {
        let mut sorted: Vec<u32> = xs.iter().map(|v| v.0).collect();
        sorted.sort_unstable();
        let distinct = sorted.windows(2).all(|w| w[0] != w[1]);
        Regular {
            id,
            distinct,
            reach: vec![0; (xs.len() + 1) * dfa.n_states()],
            start: vec![0; xs.len() + 1],
            xs,
            dfa,
            vals: Vec::new(),
            supported: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: StateManager> Regular<S> {
    /// One forward/backward pass.
    fn pass(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.xs.len();
        let nq = self.dfa.n_states();
        let dfa = &*self.dfa;
        self.vals.clear();
        for (i, &x) in self.xs.iter().enumerate() {
            self.start[i] = self.vals.len();
            self.vals.extend(store.get_int_var(x).domain().iter());
        }
        self.start[n] = self.vals.len();
        self.reach.iter_mut().for_each(|r| *r = 0);
        self.reach[dfa.initial as usize] = 1;
        for i in 0..n {
            let (lo, hi) = (self.start[i], self.start[i + 1]);
            for q in 0..nq {
                if self.reach[i * nq + q] & 1 == 0 {
                    continue;
                }
                for &v in &self.vals[lo..hi] {
                    let t = dfa.next(q as u32, v);
                    if t != RegularDfa::DEAD {
                        self.reach[(i + 1) * nq + t as usize] |= 1;
                    }
                }
            }
        }
        for q in 0..nq {
            if self.reach[n * nq + q] & 1 != 0 && dfa.accepting[q] {
                self.reach[n * nq + q] |= 2;
            }
        }
        self.supported.clear();
        self.supported.resize(self.vals.len(), false);
        for i in (0..n).rev() {
            let (lo, hi) = (self.start[i], self.start[i + 1]);
            for q in 0..nq {
                if self.reach[i * nq + q] & 1 == 0 {
                    continue;
                }
                for k in lo..hi {
                    let t = dfa.next(q as u32, self.vals[k]);
                    if t != RegularDfa::DEAD && self.reach[(i + 1) * nq + t as usize] & 2 != 0 {
                        self.reach[i * nq + q] |= 2;
                        self.supported[k] = true;
                    }
                }
            }
        }
        if self.reach[dfa.initial as usize] & 2 == 0 {
            return PropagResult::Failure;
        }
        let mut changed = false;
        for (i, &x) in self.xs.iter().enumerate() {
            for k in self.start[i]..self.start[i + 1] {
                if !self.supported[k] {
                    op!(@changed changed, store.get_int_var_mut(x).remove(self.vals[k], sm));
                }
            }
        }
        from_changed(changed)
    }
}

impl<S: StateManager> Propagator<S> for Regular<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        loop {
            match self.pass(sm, store) {
                PropagResult::Failure => return PropagResult::Failure,
                // One pass is domain consistent on distinct variables.
                PropagResult::Changed if !self.distinct => changed = true,
                PropagResult::Changed => return PropagResult::Changed,
                PropagResult::NoChange => break,
            }
        }
        from_changed(changed)
    }

    prop_common!("Regular", scope: xs, idempotent: true, stateless: true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use yanju_core::{Domain, SearchControl, Solver, TrailingStateManager};

    type SM = TrailingStateManager;

    fn words(doms: &[Vec<i64>]) -> Vec<Vec<i64>> {
        let mut out = vec![vec![]];
        for d in doms {
            out = out
                .into_iter()
                .flat_map(|w| {
                    d.iter().map(move |&v| {
                        let mut w = w.clone();
                        w.push(v);
                        w
                    })
                })
                .collect();
        }
        out
    }

    fn check(dfa: RegularDfa, doms: Vec<Vec<i64>>) {
        let dfa = Arc::new(dfa);
        let mut want: Vec<Vec<i64>> = words(&doms)
            .into_iter()
            .filter(|w| dfa.accepts(w))
            .collect();
        want.sort();
        // Root filtering is domain consistent: every remaining value is used
        // by some accepted word.
        let mut s = Solver::<SM>::new();
        let xs: Vec<VarId> = doms
            .iter()
            .map(|d| s.add_int_var(Domain::from_values(d)))
            .collect();
        s.add_constraint(Regular::<SM>::new(PropId(0), xs.clone(), dfa.clone()));
        let mut got = Vec::new();
        s.solve_all_with(|st| {
            got.push(
                xs.iter()
                    .map(|&x| st.get_int_var(x).min())
                    .collect::<Vec<_>>(),
            );
            SearchControl::Continue
        });
        got.sort();
        assert_eq!(got, want);

        let mut store = VariableStore::<SM>::new();
        let mut sm = SM::default();
        let xs: Vec<VarId> = doms
            .iter()
            .map(|d| store.add_int_var(Domain::from_values(d)))
            .collect();
        let mut p = Regular::<SM>::new(PropId(0), xs.clone(), dfa);
        let r = p.propagate(&mut sm, &mut store);
        if want.is_empty() {
            assert_eq!(r, PropagResult::Failure);
            return;
        }
        assert_ne!(r, PropagResult::Failure);
        for (i, &x) in xs.iter().enumerate() {
            let mut used: Vec<i64> = want.iter().map(|w| w[i]).collect();
            used.sort();
            used.dedup();
            let dom: Vec<i64> = store.get_int_var(x).domain().iter().collect();
            assert_eq!(dom, used, "position {i}");
        }
        assert_eq!(p.propagate(&mut sm, &mut store), PropagResult::NoChange);
    }

    #[test]
    fn contains_a_then_b() {
        // Σ* 1 Σ* 2 Σ* over {0,1,2,3}
        let mut t = Vec::new();
        for v in 0..4 {
            t.push((0, v, if v == 1 { 1 } else { 0 }));
            t.push((1, v, if v == 2 { 2 } else { 1 }));
            t.push((2, v, 2));
        }
        let dfa = RegularDfa::new(3, 4, 0, &[2], &t).unwrap();
        check(dfa.clone(), vec![vec![0, 1, 2, 3]; 4]);
        check(dfa.clone(), vec![vec![1, 3], vec![0, 3], vec![2]]);
        check(dfa, vec![vec![2], vec![1]]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]
        #[test]
        fn random_dfa(
            nq in 1usize..5,
            trans in prop::collection::vec((0u32..5, 0u32..4, 0u32..5), 0..25),
            acc in prop::collection::vec(0u32..5, 0..3),
            doms in prop::collection::vec(prop::collection::btree_set(0i64..5, 1..4), 1..5),
        ) {
            let mut seen = std::collections::HashSet::new();
            let t: Vec<(u32, u32, u32)> = trans
                .into_iter()
                .map(|(f, v, to)| (f % nq as u32, v, to % nq as u32))
                .filter(|&(f, v, _)| seen.insert((f, v)))
                .collect();
            let acc: Vec<u32> = acc.into_iter().map(|q| q % nq as u32).collect();
            let dfa = RegularDfa::new(nq, 4, 0, &acc, &t).unwrap();
            check(dfa, doms.into_iter().map(|d| d.into_iter().collect()).collect());
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Regular`: a sequence of variables spells a word of a finite automaton
//! (as OscaR's `Regular`, <https://bitbucket.org/oscarlib/oscar>).

use crate::util::{op, prop_common, retain};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// A finite automaton over integer symbols. It may be non-deterministic:
/// several transitions may leave a state with the same symbol.
#[derive(Clone, Debug)]
pub struct Automaton {
    /// Number of states, `0..n_states`.
    pub n_states: usize,
    pub initial: usize,
    pub accepting: Vec<usize>,
    /// `(from, symbol, to)`.
    pub transitions: Vec<(usize, i64, usize)>,
}

impl Automaton {
    /// Does the automaton accept `word`?
    pub fn accepts(&self, word: &[i64]) -> bool {
        let mut cur = vec![false; self.n_states];
        cur[self.initial] = true;
        for &v in word {
            let mut nxt = vec![false; self.n_states];
            for &(q, s, r) in &self.transitions {
                if s == v && cur[q] {
                    nxt[r] = true;
                }
            }
            cur = nxt;
        }
        self.accepting.iter().any(|&q| cur[q])
    }
}

/// `xs` spells a word accepted by an [`Automaton`].
///
/// Strength: domain consistency when no variable is repeated (a value is
/// kept iff it labels an edge on a path from the initial state to an
/// accepting state of the layered graph). With a repeated
/// variable the pruning stays sound and is repeated until nothing changes,
/// so a fully fixed sequence is checked exactly. One pass rebuilds the
/// layered graph: O(n · |transitions|), no allocation. Stateless and
/// idempotent.
///
/// Layered-graph filtering of G. Pesant, "A regular language membership
/// constraint for finite sequences of variables", CP 2004, LNCS 3258,
/// pp. 482–495, <https://doi.org/10.1007/978-3-540-30201-8_36>.
pub struct Regular<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    scope: Vec<VarId>,
    n_states: usize,
    initial: usize,
    accepting: Vec<bool>,
    /// Transitions sorted by `(from, symbol)`; `out[q]..out[q + 1]` leave `q`.
    trans: Vec<(i64, usize)>,
    out: Vec<usize>,
    /// Layer `i` (0..=n): states reachable from the initial state, then
    /// those that also reach an accepting state.
    fwd: Vec<bool>,
    bwd: Vec<bool>,
    /// Supported symbols of the current variable (sorted, deduplicated).
    sup: Vec<i64>,
    /// A variable occurs twice in `vars`.
    repeats: bool,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Regular<S> {
    /// Panics if a state index is out of range.
    pub fn new(id: PropId, vars: Vec<VarId>, a: &Automaton) -> Self {
        let q = a.n_states;
        assert!(a.initial < q, "initial state out of range");
        let mut accepting = vec![false; q];
        for &f in &a.accepting {
            assert!(f < q, "accepting state out of range");
            accepting[f] = true;
        }
        let mut ts = a.transitions.clone();
        for &(f, _, t) in &ts {
            assert!(f < q && t < q, "transition state out of range");
        }
        ts.sort_unstable();
        ts.dedup();
        let mut out = vec![0; q + 1];
        for &(f, _, _) in &ts {
            out[f + 1] += 1;
        }
        for i in 0..q {
            out[i + 1] += out[i];
        }
        let n = vars.len();
        let repeats = (0..n).any(|i| vars[..i].contains(&vars[i]));
        Regular {
            repeats,
            id,
            scope: vars.clone(),
            vars,
            n_states: q,
            initial: a.initial,
            accepting,
            trans: ts.iter().map(|&(_, s, t)| (s, t)).collect(),
            out,
            fwd: vec![false; (n + 1) * q],
            bwd: vec![false; (n + 1) * q],
            sup: Vec::with_capacity(ts.len()),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: StateManager> Regular<S> {
    fn pass(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (n, q) = (self.vars.len(), self.n_states);
        self.fwd.fill(false);
        self.bwd.fill(false);
        self.fwd[self.initial] = true;
        for i in 0..n {
            let d = store.get_int_var(self.vars[i]).domain();
            let (cur, nxt) = self.fwd.split_at_mut((i + 1) * q);
            let cur = &cur[i * q..];
            for (s, _) in cur.iter().enumerate().filter(|(_, &on)| on) {
                for &(v, t) in &self.trans[self.out[s]..self.out[s + 1]] {
                    if d.contains(v) {
                        nxt[t] = true;
                    }
                }
            }
        }
        for s in 0..q {
            self.bwd[n * q + s] = self.fwd[n * q + s] && self.accepting[s];
        }
        for i in (0..n).rev() {
            let d = store.get_int_var(self.vars[i]).domain();
            let (cur, nxt) = self.bwd.split_at_mut((i + 1) * q);
            let cur = &mut cur[i * q..];
            for (s, b) in cur.iter_mut().enumerate() {
                if !self.fwd[i * q + s] {
                    continue;
                }
                *b = self.trans[self.out[s]..self.out[s + 1]]
                    .iter()
                    .any(|&(v, t)| nxt[t] && d.contains(v));
            }
        }
        if !self.bwd[self.initial] {
            return PropagResult::Failure;
        }
        let mut res = PropagResult::NoChange;
        let mut changed = false;
        for i in 0..n {
            self.sup.clear();
            for s in 0..q {
                if !self.bwd[i * q + s] {
                    continue;
                }
                for &(v, t) in &self.trans[self.out[s]..self.out[s + 1]] {
                    if self.bwd[(i + 1) * q + t] {
                        self.sup.push(v);
                    }
                }
            }
            self.sup.sort_unstable();
            self.sup.dedup();
            let sup = &self.sup;
            op!(
                res,
                changed,
                retain(store, sm, self.vars[i], |_, v| sup
                    .binary_search(&v)
                    .is_ok())
            );
        }
        let _ = changed;
        res
    }
}

impl<S: StateManager> Propagator<S> for Regular<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        loop {
            let r = self.pass(sm, store);
            if r == PropagResult::Failure {
                return r;
            }
            res = res.combine(r);
            if r == PropagResult::NoChange || !self.repeats {
                return res;
            }
        }
    }

    prop_common!("Regular", idempotent: true, stateless: true);
}

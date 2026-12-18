// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `PrefixAutomaton`: the pattern of a sequence variable is a word of a
//! regular language given by a DFA (report §6.4; the Java prototype's
//! `PrefixAutomaton`). The automaton state is kept over the prefix instead
//! of posting the `Regular` constraint of G. Pesant, "A regular language
//! membership constraint for finite sequences of variables", CP 2004,
//! <https://doi.org/10.1007/978-3-540-30201-8_36>, on positional variables.

use super::{PatternVar, SequencePatternVar};
use crate::util::try_prop;
use crate::MiningError;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// A deterministic finite automaton over the symbols `0..n_symbols`, with
/// the number of steps from each state to an accepting one precomputed.
#[derive(Clone, Debug)]
pub struct Dfa {
    n_symbols: usize,
    initial: u32,
    accepting: Vec<bool>,
    /// `trans[state * n_symbols + symbol]`, [`Dfa::DEAD`] if undefined.
    trans: Vec<u32>,
    /// Fewest transitions to an accepting state (`u32::MAX`: none).
    min_steps: Vec<u32>,
}

impl Dfa {
    /// The missing transition / dead state.
    pub const DEAD: u32 = u32::MAX;

    /// States `0..n_states`; `transitions` are `(from, symbol, to)`. Errors
    /// on an out-of-range state or symbol, or two transitions for the same
    /// `(from, symbol)`.
    pub fn new(
        n_states: usize,
        n_symbols: usize,
        initial: u32,
        accepting: &[u32],
        transitions: &[(u32, u32, u32)],
    ) -> Result<Self, MiningError> {
        let bad = |m: String| Err(MiningError::InvalidParameter(format!("Dfa: {m}")));
        if n_states == 0 || n_states >= Self::DEAD as usize || initial as usize >= n_states {
            return bad(format!("initial state {initial} of {n_states} states"));
        }
        let mut acc = vec![false; n_states];
        for &s in accepting {
            if s as usize >= n_states {
                return bad(format!("accepting state {s} out of range"));
            }
            acc[s as usize] = true;
        }
        let mut trans = vec![Self::DEAD; n_states * n_symbols];
        for &(f, a, t) in transitions {
            if f as usize >= n_states || t as usize >= n_states || a as usize >= n_symbols {
                return bad(format!("transition ({f}, {a}, {t}) out of range"));
            }
            let slot = &mut trans[f as usize * n_symbols + a as usize];
            if *slot != Self::DEAD && *slot != t {
                return bad(format!("two transitions from {f} on {a}"));
            }
            *slot = t;
        }
        // Backward BFS from the accepting states.
        let mut min_steps = vec![u32::MAX; n_states];
        let mut queue: std::collections::VecDeque<usize> = (0..n_states)
            .filter(|&s| acc[s])
            .inspect(|&s| min_steps[s] = 0)
            .collect();
        while let Some(t) = queue.pop_front() {
            for f in 0..n_states {
                if min_steps[f] == u32::MAX
                    && trans[f * n_symbols..(f + 1) * n_symbols].contains(&(t as u32))
                {
                    min_steps[f] = min_steps[t] + 1;
                    queue.push_back(f);
                }
            }
        }
        Ok(Dfa {
            n_symbols,
            initial,
            accepting: acc,
            trans,
            min_steps,
        })
    }

    /// The initial state.
    pub fn initial(&self) -> u32 {
        self.initial
    }

    /// Successor of `state` on `symbol` ([`Dfa::DEAD`] if none).
    #[inline]
    pub fn next(&self, state: u32, symbol: u32) -> u32 {
        if state == Self::DEAD || symbol as usize >= self.n_symbols {
            return Self::DEAD;
        }
        self.trans[state as usize * self.n_symbols + symbol as usize]
    }

    /// True if `state` is accepting.
    #[inline]
    pub fn is_accepting(&self, state: u32) -> bool {
        state != Self::DEAD && self.accepting[state as usize]
    }

    /// Fewest symbols leading from `state` to an accepting state
    /// (`usize::MAX` if none).
    #[inline]
    pub fn min_steps_to_accepting(&self, state: u32) -> usize {
        if state == Self::DEAD {
            return usize::MAX;
        }
        match self.min_steps[state as usize] {
            u32::MAX => usize::MAX,
            k => k as usize,
        }
    }

    /// True if the automaton accepts `word`.
    pub fn accepts(&self, word: &[u32]) -> bool {
        let s = word.iter().fold(self.initial, |s, &a| self.next(s, a));
        self.is_accepting(s)
    }

    /// Number of symbols (`0..n_symbols`).
    pub fn n_symbols(&self) -> usize {
        self.n_symbols
    }

    /// The same language over epsilon-padded position arrays (symbol 0 is
    /// epsilon, as in the native sequence models and the symbol view): every
    /// accepting state moves on 0 to a new accepting sink that only loops
    /// on 0, so `w 0^k` is accepted iff `w` is. Transitions on symbol 0 of
    /// this automaton are dropped (0 is never a pattern symbol).
    pub fn padded(&self) -> yanju_propagators::RegularDfa {
        let nq = self.accepting.len();
        let end = nq as u32;
        let mut t = Vec::new();
        for q in 0..nq {
            for a in 1..self.n_symbols {
                let to = self.trans[q * self.n_symbols + a];
                if to != Self::DEAD {
                    t.push((q as u32, a as u32, to));
                }
            }
            if self.accepting[q] {
                t.push((q as u32, 0, end));
            }
        }
        t.push((end, 0, end));
        let mut acc: Vec<u32> = (0..nq as u32)
            .filter(|&q| self.accepting[q as usize])
            .collect();
        acc.push(end);
        yanju_propagators::RegularDfa::new(nq + 1, self.n_symbols.max(1), self.initial, &acc, &t)
            .expect("Dfa::padded: valid by construction")
    }

    /// `Σ* a_1 Σ* a_2 … Σ* a_k Σ*` over `0..n_symbols` (the pattern
    /// contains `a_1, …, a_k` as a subsequence).
    pub fn contains_subsequence(n_symbols: usize, word: &[u32]) -> Result<Self, MiningError> {
        let k = word.len();
        let mut t = Vec::new();
        for q in 0..=k {
            let want = word.get(q).copied();
            for a in 0..n_symbols as u32 {
                let to = if want == Some(a) { q + 1 } else { q };
                t.push((q as u32, a, to as u32));
            }
        }
        Dfa::new(k + 1, n_symbols, 0, &[k as u32], &t)
    }
}

/// The pattern of the sequence variable `var` is accepted by `dfa`.
///
/// Keeps the automaton state reached by the prefix (advanced incrementally,
/// reversible); forbids termination while it is not accepting; refutes every
/// candidate whose successor cannot reach an accepting state within the
/// remaining length (the longest sequence bounds every pattern). Extension
/// consistency for the automaton.
///
/// Idempotent. Not stateless.
pub struct PrefixAutomaton<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    dfa: Dfa,
    state: S::ReversibleUsize,
    processed: S::ReversibleUsize,
    buf: Vec<u32>,
}

impl<S: StateManager> PrefixAutomaton<S> {
    /// `var` must be a [`SequencePatternVar`] when propagating. Create it
    /// at depth 0.
    pub fn new(id: PropId, var: VarId, dfa: Dfa, sm: &mut S) -> Self {
        PrefixAutomaton {
            id,
            scope: [var],
            state: sm.make_reversible_usize(dfa.initial() as usize),
            processed: sm.make_reversible_usize(0),
            dfa,
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for PrefixAutomaton<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let v = store
            .struct_var_mut::<SequencePatternVar<S>>(self.scope[0])
            .expect("PrefixAutomaton: not a SequencePatternVar");
        let mut cur = self.state.get() as u32;
        let len = v.prefix().len();
        for &a in &v.prefix()[self.processed.get()..] {
            cur = self.dfa.next(cur, a);
            if cur == Dfa::DEAD {
                return PropagResult::Failure;
            }
        }
        self.state.set(cur as usize, sm);
        self.processed.set(len, sm);
        let remaining = v.max_len() - len;
        if self.dfa.min_steps_to_accepting(cur) > remaining {
            return PropagResult::Failure;
        }
        if v.is_terminated() {
            return if self.dfa.is_accepting(cur) {
                PropagResult::NoChange
            } else {
                PropagResult::Failure
            };
        }
        let mut changed = false;
        if !self.dfa.is_accepting(cur) {
            try_prop!(v.forbid_terminate(sm), changed);
        }
        self.buf.clear();
        let dfa = &self.dfa;
        self.buf.extend(v.frontier().iter().copied().filter(|&a| {
            let nx = dfa.next(cur, a);
            // A candidate exists only if some sequence is longer than the
            // prefix, so `remaining >= 1` here.
            nx == Dfa::DEAD || dfa.min_steps_to_accepting(nx) > remaining.saturating_sub(1)
        }));
        for &a in &self.buf {
            try_prop!(v.refute(a, sm), changed);
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    crate::util::prop_common!("PrefixAutomaton", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::FIX
    }
}

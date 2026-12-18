// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Decomposed (STD) sequential pattern models: the CPSM decomposition of
//! B. Negrevergne, T. Guns, "Constraint-based sequence mining using
//! constraint programming", CPAIOR 2015, with one reified exists-embedding
//! constraint per sequence and a generic frequency sum.
//!
//! Variables: the pattern `P[0..L)` over `{0} ∪ items` exactly as in the
//! native-variable models ([`crate::spm::pattern_vars`]: `P[0]` over the
//! frequent items, 0 = epsilon padding), and one 0/1 variable `B_s` per
//! sequence.
//!
//! * epsilon tail: `P[j] = 0 ⇒ P[j+1] = 0` ([`ImplyEq`]);
//! * embedding: `B_s ⇔ P ⊑ s` ([`EmbedReif`]), optionally under
//!   [`TimeOptions`] (gap / span, the support definition of
//!   [`crate::spm::support_with_time`]);
//! * frequency: `Σ_s B_s ≥ θ` ([`BoolSumReif`] with a constant truth);
//! * non-empty pattern: `P[0] ≠ 0` ([`NonEmptyPattern`]), so the empty
//!   pattern is never a solution, as in the native models (also with no
//!   sequence, where no [`EmbedReif`] rejects it).
//!
//! [`EmbedReif`] recomputes the embedding of the fixed prefix of `P` from
//! scratch at every call (no projected database is kept): that is the point
//! of the decomposed baseline.

use crate::data::SequenceDb;
use crate::spm::{pattern_vars, TimeOptions};
use crate::MiningError;
use std::sync::Arc;
use yanju_core::state::StateManager;
use yanju_core::variables::VariableStore;
use yanju_core::{Domain, PropId, PropagResult, Propagator, Solver, VarId};
use yanju_propagators::{BoolSumReif, ImplyEq, Reif};

/// Shared read-only copy of the sequences (and times for the timed model).
struct SeqData {
    seqs: Vec<Box<[u32]>>,
    times: Vec<Vec<u64>>,
}

/// `B_s ⇔ P ⊑ s` (with time constraints when `opts` is set).
///
/// Let `P[0..k)` be the longest fixed prefix without epsilon; the pattern
/// is complete when `k == L` or `P[k] = 0`.
/// * if `P[0..k)` has no occurrence in `s`: `B_s := 0`;
/// * if `P[k]` cannot be epsilon and no value of `P[k]` occurs after the
///   earliest occurrence of the prefix (untimed): `B_s := 0`;
/// * if the pattern is complete and occurs: `B_s := 1`;
/// * if `B_s = 1` (untimed, incomplete): the values of `P[k]` that do not
///   occur after the earliest occurrence of the prefix are removed.
///
/// Stateless; the cost is one scan of `s` (untimed) or a dynamic programme
/// over the occurrences of the prefix (timed).
pub struct EmbedReif<S: StateManager> {
    id: PropId,
    b: VarId,
    pattern: Vec<VarId>,
    data: Arc<SeqData>,
    sid: usize,
    opts: Option<TimeOptions>,
    scope: Vec<VarId>,
    prefix: Vec<u32>,
    /// Scratch of the timed embedding, one flag per position of the
    /// sequence.
    reach: Vec<bool>,
    next: Vec<bool>,
    _marker: std::marker::PhantomData<S>,
}

/// Earliest end (exclusive) of an occurrence of `pattern` in `s`.
fn greedy_end(s: &[u32], pattern: &[u32]) -> Option<usize> {
    let mut pos = 0;
    for &p in pattern {
        pos += s[pos..].iter().position(|&x| x == p)? + 1;
    }
    Some(pos)
}

/// True if `pattern` (non-empty) occurs in `s` with times `t` under `opts`;
/// `min_span` is only checked when `complete` (a prefix can still grow).
/// Times are non-decreasing, so the scans stop at the gap / span windows.
/// `reach` and `next` are scratch of length `s.len()`.
fn occurs_timed(
    s: &[u32],
    t: &[u64],
    pattern: &[u32],
    opts: &TimeOptions,
    complete: bool,
    reach: &mut Vec<bool>,
    next: &mut Vec<bool>,
) -> bool {
    let len = s.len();
    debug_assert!(reach.len() == len && next.len() == len);
    for f in (0..len).filter(|&f| s[f] == pattern[0]) {
        reach.iter_mut().for_each(|r| *r = false);
        reach[f] = true;
        let mut any = true;
        for &p in &pattern[1..] {
            next.iter_mut().for_each(|r| *r = false);
            any = false;
            for e in (f..len).filter(|&e| reach[e]) {
                for u in e + 1..len {
                    let gap = t[u] - t[e];
                    if gap > opts.max_gap || t[u] - t[f] > opts.max_span {
                        break;
                    }
                    if s[u] == p && gap >= opts.min_gap {
                        next[u] = true;
                        any = true;
                    }
                }
            }
            std::mem::swap(reach, next);
            if !any {
                break;
            }
        }
        if !any {
            continue;
        }
        if !complete || pattern.len() == 1 {
            return true;
        }
        if (f..len).any(|u| reach[u] && t[u] - t[f] >= opts.min_span) {
            return true;
        }
    }
    false
}

/// True if the pattern value `v` is an item of `rest`.
#[inline]
fn occurs_in(rest: &[u32], v: i64) -> bool {
    u32::try_from(v).is_ok_and(|x| rest.contains(&x))
}

impl<S: StateManager> EmbedReif<S> {
    fn set_b(&self, v: i64, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        store.get_int_var_mut(self.b).assign(v, sm)
    }
}

impl<S: StateManager> Propagator<S> for EmbedReif<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        self.prefix.clear();
        let l = self.pattern.len();
        let mut k = 0;
        while k < l {
            let v = store.get_int_var(self.pattern[k]);
            if v.min() != v.max() || v.min() == 0 {
                break;
            }
            self.prefix.push(v.min() as u32);
            k += 1;
        }
        let complete = k == l || store.get_int_var(self.pattern[k]).max() == 0;
        if k == 0 && complete {
            // P[0] = epsilon: the empty pattern is not a solution (OscaR's
            // models post P(0) > epsilon; P[0] is {0} only when no item is
            // frequent).
            return PropagResult::Failure;
        }
        let s = &self.data.seqs[self.sid];
        let bv = store.get_int_var(self.b);
        let b_fixed = (bv.min() == bv.max()).then_some(bv.min());

        let Some(opts) = self.opts else {
            // untimed
            let Some(end) = greedy_end(s, &self.prefix) else {
                return self.set_b(0, sm, store);
            };
            if complete {
                return self.set_b(1, sm, store);
            }
            let next = store.get_int_var(self.pattern[k]);
            let rest = &s[end..];
            if !next.contains(0) && !next.domain().iter().any(|v| occurs_in(rest, v)) {
                return self.set_b(0, sm, store);
            }
            if b_fixed == Some(1) {
                // Remove the item values that do not occur in `rest`, walking
                // the domain with `next_value` (no allocation).
                let mut res = PropagResult::NoChange;
                let var = store.get_int_var_mut(self.pattern[k]);
                let mut v = var.min();
                loop {
                    let after = v.checked_add(1).and_then(|n| var.domain().next_value(n));
                    if v > 0 && !occurs_in(rest, v) {
                        match var.remove(v, sm) {
                            PropagResult::Failure => return PropagResult::Failure,
                            PropagResult::Changed => res = PropagResult::Changed,
                            PropagResult::NoChange => {}
                        }
                    }
                    match after {
                        Some(n) => v = n,
                        None => return res,
                    }
                }
            }
            return PropagResult::NoChange;
        };
        // timed
        if k == 0 {
            return PropagResult::NoChange; // P[0] is never epsilon
        }
        let t = &self.data.times[self.sid];
        if !occurs_timed(
            s,
            t,
            &self.prefix,
            &opts,
            complete,
            &mut self.reach,
            &mut self.next,
        ) {
            return self.set_b(0, sm, store);
        }
        if complete {
            return self.set_b(1, sm, store);
        }
        PropagResult::NoChange
    }
    crate::util::prop_common!("EmbedReif", scope: scope, idempotent: false);
    fn is_stateless(&self) -> bool {
        true // `prefix`, `reach` and `next` are scratch buffers
    }
}

/// `P[0] ≠ 0`: the pattern is not empty (fails when `P[0]` can only be
/// epsilon). Stateless, idempotent.
pub struct NonEmptyPattern<S: StateManager> {
    id: PropId,
    scope: [VarId; 1],
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> NonEmptyPattern<S> {
    pub fn new(id: PropId, p0: VarId) -> Self {
        NonEmptyPattern {
            id,
            scope: [p0],
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for NonEmptyPattern<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        store.get_int_var_mut(self.scope[0]).remove(0, sm)
    }
    crate::util::prop_common!("NonEmptyPattern", scope: scope, idempotent: true);
    fn is_stateless(&self) -> bool {
        true
    }
}

/// A posted CPSM-style model.
#[derive(Clone, Debug)]
pub struct StdSequenceModel {
    /// `P[0..L)`, decoded with [`crate::spm::decode`].
    pub pattern: Vec<VarId>,
    /// `B_s` per sequence.
    pub embedded: Vec<VarId>,
}

/// Number of variable occurrences in the constraints of the model (proxy
/// for its memory): `n_seqs · (L + 1)` for the embeddings, `n_seqs + 1` for
/// the frequency sum, `2 · (L − 2)` for the epsilon-tail implications and 1
/// for `P[0] ≠ 0`.
pub fn std_sequence_entries(db: &SequenceDb, max_len: usize) -> u64 {
    let (n, l) = (db.n_seqs() as u64, max_len as u64);
    n * (l + 1) + (n + 1) + 2 * l.saturating_sub(2) + 1
}

/// Post a CPSM-style decomposed model of frequent sequential patterns of
/// length `1..=max_len` with support `>= minsup` (under `opts` when given:
/// times from the database or positions `1..=len`). Must be called at
/// depth 0.
pub fn post_std_sequence<S: StateManager>(
    solver: &mut Solver<S>,
    max_len: usize,
    minsup: usize,
    db: &SequenceDb,
    opts: Option<TimeOptions>,
) -> Result<StdSequenceModel, MiningError> {
    if max_len == 0 {
        return Err(MiningError::InvalidParameter(
            "a pattern needs at least one position".into(),
        ));
    }
    let times = if opts.is_some() {
        let t = db.times_or_positions();
        if t.iter().any(|ts| ts.windows(2).any(|w| w[0] > w[1])) {
            return Err(MiningError::InvalidParameter(
                "decreasing timestamps in a sequence".into(),
            ));
        }
        t
    } else {
        Vec::new()
    };
    let data = Arc::new(SeqData {
        seqs: db.sequences().to_vec(),
        times,
    });
    let pattern = pattern_vars(solver, max_len, &db.frequent_items(minsup.max(1)));
    let id = solver.next_prop_id();
    solver.add_constraint(NonEmptyPattern::<S>::new(id, pattern[0]));
    for j in 1..max_len.saturating_sub(1) {
        let id = solver.next_prop_id();
        solver.add_constraint(ImplyEq::new(id, pattern[j], 0, pattern[j + 1], 0));
    }
    let embedded: Vec<VarId> = (0..db.n_seqs()).map(|_| solver.add_bool_var()).collect();
    for (sid, &b) in embedded.iter().enumerate() {
        let mut scope = pattern.clone();
        scope.push(b);
        let id = solver.next_prop_id();
        solver.add_constraint(EmbedReif::<S> {
            id,
            b,
            pattern: pattern.clone(),
            data: Arc::clone(&data),
            sid,
            opts,
            scope,
            prefix: Vec::with_capacity(max_len),
            reach: vec![
                false;
                if opts.is_some() {
                    data.seqs[sid].len()
                } else {
                    0
                }
            ],
            next: vec![
                false;
                if opts.is_some() {
                    data.seqs[sid].len()
                } else {
                    0
                }
            ],
            _marker: std::marker::PhantomData,
        });
    }
    let one = solver.add_int_var(Domain::from_range(1, 1));
    let id = solver.next_prop_id();
    solver.add_constraint(
        BoolSumReif::new(
            id,
            one,
            false,
            embedded.clone(),
            minsup as i64,
            Reif::Implies,
        )
        .checked(solver.store()),
    );
    Ok(StdSequenceModel { pattern, embedded })
}

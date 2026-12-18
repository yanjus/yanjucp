// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `Ppic`: prefix projection with incremental (recomputed) support counting.

use super::driver::{self, PrefixEngine};
use super::tables::SeqTables;
use crate::data::SequenceDb;
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, ReversiblePrimitive, StateManager,
};

/// PPIC: `P` is a frequent sequential pattern of `db`, i.e.
/// `P[0] P[1] .. P[k-1]` (epsilon tail removed) is a subsequence of at least
/// `minsup` sequences.
///
/// From the author's paper: J. O. R. Aoga, T. Guns, P. Schaus, "An efficient
/// algorithm for mining frequent sequence with constraint programming",
/// ECML PKDD 2016, <https://doi.org/10.1007/978-3-319-46227-1_20>. Ported
/// from OscaR-ML `PPIC` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and
/// P. Schaus).
///
/// Pattern conventions (all `spm`/`fem` globals): `P[0] != 0` (enforced),
/// an epsilon at position `j >= 1` forces epsilon on `j+1..`, negative values
/// are removed, ids `>= db.n_items()` are items of support 0.
///
/// Propagation: the pseudo-projected database `{(sid, pos)}` of the bound
/// prefix lives in a flat inner trail with reversible start/size (no
/// allocation after construction: capacity `n_seqs * (L + 1)`); after each
/// projection the supports of every item in the projected suffixes are
/// recomputed from scratch and the next position is pruned with them.
pub struct Ppic<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: PpicEngine<S>,
}

pub(crate) struct PpicEngine<S: StateManager> {
    minsup: usize,
    t: SeqTables,
    /// Inner trail: sequence id and next search position of each entry.
    ps_sid: Vec<u32>,
    ps_pos: Vec<u32>,
    start: S::ReversibleUsize,
    size: S::ReversibleUsize,
    /// Supports of the items in the last projected database (scratch).
    counts: Vec<u32>,
}

impl<S: StateManager> Ppic<S> {
    /// `vars` is the pattern `P[0..L)` (non-empty). Reversible state is
    /// created through `sm` (`Solver::state_manager_mut`).
    pub fn new(id: PropId, vars: Vec<VarId>, minsup: usize, db: &SequenceDb, sm: &mut S) -> Self {
        assert!(
            !vars.is_empty(),
            "Ppic: the pattern needs at least one variable"
        );
        let t = SeqTables::new(db);
        let n = t.n_seqs();
        let cap = n * (vars.len() + 1);
        let mut ps_sid = vec![0; cap];
        for (i, s) in ps_sid.iter_mut().enumerate().take(n) {
            *s = i as u32;
        }
        let engine = PpicEngine {
            minsup,
            counts: vec![0; t.n_items],
            t,
            ps_sid,
            ps_pos: vec![0; cap],
            start: sm.make_reversible_usize(0),
            size: sm.make_reversible_usize(n),
        };
        Ppic {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine,
        }
    }
}

impl<S: StateManager> PpicEngine<S> {
    /// Recompute the extension supports (`counts`) of the current projected
    /// database (they are scratch of the last projection, which may belong
    /// to another branch). Same cost as one projection scan.
    fn recount(&mut self) {
        let st = self.start.get();
        let end = st + self.size.get();
        self.counts.fill(0);
        for i in st..end {
            let counts = &mut self.counts;
            self.t
                .for_each_item_from(self.ps_sid[i] as usize, self.ps_pos[i], |x| {
                    counts[x as usize] += 1;
                });
        }
    }
}

impl<S: StateManager> PrefixEngine<S> for PpicEngine<S> {
    fn minsup(&self) -> usize {
        self.minsup
    }

    fn project(&mut self, sm: &mut S, _depth: usize, item: u32) -> usize {
        let st = self.start.get();
        let sz = self.size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        let end = st + sz;
        // Only sequences containing `item` can be added: stop once all are.
        let target = self.t.support_of(item);
        self.counts.fill(0);
        let (t, counts) = (&self.t, &mut self.counts[..]);
        let n = t.ppic_project(
            &mut self.ps_sid,
            &mut self.ps_pos,
            st..end,
            item,
            target,
            |sid, next| t.for_each_item_from(sid, next, |x| counts[x as usize] += 1),
        );
        self.start.set(end, sm);
        self.size.set(n, sm);
        n
    }

    fn ext_support(&self, depth: usize, item: u32) -> usize {
        if depth == 0 {
            self.t.support_of(item)
        } else {
            self.counts.get(item as usize).map_or(0, |&c| c as usize)
        }
    }
}

impl<S: StateManager> Propagator<S> for Ppic<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("Ppic", scope: vars, idempotent: true);
}

/// PPIC with the support as an integer variable (e.g. one per class of a
/// labelled database): `sup = |{s ∈ db : P ⊑ s}|` for the pattern `P[0..L)`.
///
/// Filtering: the PPIC rules with the threshold `min(sup)` (the next
/// position keeps the items whose extension support reaches it; a prefix
/// below it fails), `max(sup) <=` the support of the bound prefix, and
/// `min(sup) >=` it once the pattern is complete (an epsilon at the next
/// position, or `L` items). When `min(sup)` rises with the prefix
/// unchanged (an objective bound), the next position is pruned again with
/// the new threshold: the extension supports of the current projection are
/// recounted first (PPIC keeps them only as scratch of its last
/// projection).
///
/// Original technique of J. O. R. Aoga (YAnJu): an extension of PPIC, from
/// the author's paper J. O. R. Aoga, T. Guns, P. Schaus, "An efficient
/// algorithm for mining frequent sequence with constraint programming",
/// ECML PKDD 2016, <https://doi.org/10.1007/978-3-319-46227-1_20>, to a
/// support variable; not in the paper nor in OscaR-ML.
pub struct PpicSup<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    /// `vars` followed by `sup`.
    scope: Vec<VarId>,
    sup: VarId,
    cur: S::ReversibleUsize,
    engine: PpicEngine<S>,
    /// Threshold and prefix length of the last pruning of the next position.
    pruned: S::ReversibleUsize,
    pruned_at: S::ReversibleUsize,
}

impl<S: StateManager> PpicSup<S> {
    /// `vars` is the pattern `P[0..L)` (non-empty), `sup` its support in
    /// `db` (whose item ids must be those of the pattern variables).
    pub fn new(id: PropId, vars: Vec<VarId>, sup: VarId, db: &SequenceDb, sm: &mut S) -> Self {
        let p = Ppic::new(id, vars.clone(), 0, db, sm);
        let mut scope = vars.clone();
        scope.push(sup);
        PpicSup {
            id,
            vars,
            scope,
            sup,
            cur: p.cur,
            engine: p.engine,
            pruned: sm.make_reversible_usize(0),
            pruned_at: sm.make_reversible_usize(usize::MAX),
        }
    }
}

impl<S: StateManager> Propagator<S> for PpicSup<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        loop {
            let theta = store.get_int_var(self.sup).min().max(0) as usize;
            self.engine.minsup = theta;
            match driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
            let c = self.cur.get();
            // Threshold raised since the next position was last pruned (the
            // driver prunes it only right after projecting): prune again.
            if c > 0 && c < self.vars.len() {
                if self.pruned_at.get() != c {
                    // The driver just projected this prefix with `theta`.
                    self.pruned_at.set(c, sm);
                    self.pruned.set(theta, sm);
                } else if theta > self.pruned.get() {
                    self.engine.recount();
                    let eng = &self.engine;
                    let r = driver::retain_values(sm, store, self.vars[c], |v| {
                        v == 0 || eng.ext_support(c, driver::item_of(v)) >= theta
                    });
                    self.pruned.set(theta, sm);
                    match r {
                        PropagResult::Failure => return PropagResult::Failure,
                        // `P[c]` may now be bound (or epsilon): the driver
                        // must project it before the support is read.
                        PropagResult::Changed => {
                            changed = true;
                            continue;
                        }
                        PropagResult::NoChange => {}
                    }
                }
            }
            let support = if c == 0 {
                self.engine.t.n_seqs()
            } else {
                self.engine.size.get()
            };
            let complete = c == self.vars.len() || {
                let d = store.get_int_var(self.vars[c]).domain();
                c > 0 && d.is_fixed() && d.min() == 0
            };
            let x = store.get_int_var_mut(self.sup);
            let mut round = false;
            match x.update_max(support as i64, sm) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => round = true,
                PropagResult::NoChange => {}
            }
            if complete {
                match x.update_min(support as i64, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => round = true,
                    PropagResult::NoChange => {}
                }
            }
            if !round || store.get_int_var(self.sup).min().max(0) as usize == theta {
                return if changed || round {
                    PropagResult::Changed
                } else {
                    PropagResult::NoChange
                };
            }
            changed = true; // the threshold rose: prune again
        }
    }
    crate::util::prop_common!("PpicSup", scope: scope, idempotent: true);
}

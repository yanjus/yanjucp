// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `Ppdc`: prefix projection with decremental (reversible) support counting.

use super::driver::{self, PrefixEngine};
use super::tables::SeqTables;
use crate::data::SequenceDb;
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, RevWords, ReversiblePrimitive, StateManager,
};

/// PPDC: same constraint (and same solutions) as [`super::Ppic`]; only the
/// support counting differs. The support of
/// every item in the projected database is a reversible counter
/// ([`RevWords`], one word per item) that each projection *decrements* for
/// the items left behind (skipped prefix of a kept sequence, whole suffix of
/// a dropped one) instead of recounting everything. Every projection scans
/// the whole projected database (no early stop as in PPIC).
///
/// From the author's work: J. O. R. Aoga, T. Guns, P. Schaus, "Mining
/// time-constrained sequential patterns with constraint programming",
/// Constraints 22(4), 2017, <https://doi.org/10.1007/s10601-017-9272-3>, and
/// J. O. R. Aoga, "Global constraints for mining sets and sequences", PhD
/// thesis, UCLouvain, 2019, p. 102, <http://hdl.handle.net/2078.1/218062>.
/// Ported from OscaR-ML `PPDC` (<https://bitbucket.org/oscarlib/oscar>;
/// J. Aoga and P. Schaus).
pub struct Ppdc<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: PpdcEngine<S>,
}

pub(crate) struct PpdcEngine<S: StateManager> {
    pub(crate) minsup: usize,
    pub(crate) t: SeqTables,
    pub(crate) ps_sid: Vec<u32>,
    pub(crate) ps_pos: Vec<u32>,
    pub(crate) start: S::ReversibleUsize,
    pub(crate) size: S::ReversibleUsize,
    /// `counts[item]` = number of projected suffixes containing `item`.
    pub(crate) counts: RevWords,
}

impl<S: StateManager> PpdcEngine<S> {
    pub(crate) fn new(n_vars: usize, minsup: usize, db: &SequenceDb, sm: &mut S) -> Self {
        let t = SeqTables::new(db);
        let n = t.n_seqs();
        let cap = n * (n_vars + 1);
        let mut ps_sid = vec![0; cap];
        for (i, s) in ps_sid.iter_mut().enumerate().take(n) {
            *s = i as u32;
        }
        PpdcEngine {
            minsup,
            counts: RevWords::from_words(t.support.iter().map(|&s| s as u64).collect()),
            t,
            ps_sid,
            ps_pos: vec![0; cap],
            start: sm.make_reversible_usize(0),
            size: sm.make_reversible_usize(n),
        }
    }

    #[inline]
    fn decr(&mut self, item: u32, sm: &mut S) {
        let i = item as usize;
        let c = self.counts.get(i);
        self.counts.set(i, c.saturating_sub(1), sm);
    }

    /// Decremental projection of the entries `[st, st + sz)` on `item`
    /// (shared with `PpMixed`). Writes the new entries after them and
    /// returns their number; does not touch `start`/`size`.
    pub(crate) fn project_dc(&mut self, sm: &mut S, st: usize, sz: usize, item: u32) -> usize {
        let end = st + sz;
        let mut j = end;
        for i in st..end {
            let sid = self.ps_sid[i] as usize;
            let pos = self.ps_pos[i];
            let base = self.t.seq_off[sid];
            match self.t.lookup(sid, item) {
                Some((_, last)) if last >= pos => {
                    let mut p = pos;
                    loop {
                        let x = self.t.items[base + p as usize];
                        // Leaving position p: x is gone from the suffix if
                        // this was its last occurrence (also for `item`).
                        if self.t.is_last[base + p as usize] {
                            self.decr(x, sm);
                        }
                        if x == item {
                            break;
                        }
                        p += 1;
                    }
                    self.ps_sid[j] = sid as u32;
                    self.ps_pos[j] = p + 1;
                    j += 1;
                }
                _ => {
                    // Dropped: every item of the suffix `pos..` disappears.
                    let lpl = self.t.dist_off[sid]..self.t.dist_off[sid + 1];
                    for k in lpl {
                        let lp = self.t.lpl[k];
                        if lp < pos {
                            break;
                        }
                        let x = self.t.items[base + lp as usize];
                        self.decr(x, sm);
                    }
                }
            }
        }
        j - end
    }
}

impl<S: StateManager> Ppdc<S> {
    /// `vars` is the pattern `P[0..L)` (non-empty). Reversible state is
    /// created through `sm` (`Solver::state_manager_mut`).
    pub fn new(id: PropId, vars: Vec<VarId>, minsup: usize, db: &SequenceDb, sm: &mut S) -> Self {
        assert!(
            !vars.is_empty(),
            "Ppdc: the pattern needs at least one variable"
        );
        let engine = PpdcEngine::new(vars.len(), minsup, db, sm);
        Ppdc {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine,
        }
    }
}

impl<S: StateManager> PrefixEngine<S> for PpdcEngine<S> {
    fn minsup(&self) -> usize {
        self.minsup
    }

    fn project(&mut self, sm: &mut S, _depth: usize, item: u32) -> usize {
        let st = self.start.get();
        let sz = self.size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        let n = self.project_dc(sm, st, sz, item);
        self.start.set(st + sz, sm);
        self.size.set(n, sm);
        n
    }

    fn ext_support(&self, _depth: usize, item: u32) -> usize {
        if (item as usize) < self.counts.len() {
            self.counts.get(item as usize) as usize
        } else {
            0
        }
    }
}

impl<S: StateManager> Propagator<S> for Ppdc<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("Ppdc", scope: vars, idempotent: true);
}

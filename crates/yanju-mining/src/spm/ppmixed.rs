// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `PpMixed`: PPIC or PPDC counting, chosen per projection.

use super::driver::{self, PrefixEngine};
use super::ppdc::PpdcEngine;
use crate::data::SequenceDb;
use yanju_core::counters::{bump, Counter};
use yanju_core::{
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator, ReversiblePrimitive, StateManager,
};

/// PPmixed: same constraint (and same solutions) as [`super::Ppic`]. Keeps
/// PPDC's reversible per-item counters; a projection whose result is known
/// (from those counters) to keep fewer than half of the projected sequences
/// recounts from scratch PPIC-style and overwrites the counters, otherwise it
/// decrements them PPDC-style.
///
/// From the author's work: J. O. R. Aoga, T. Guns, P. Schaus, "Mining
/// time-constrained sequential patterns with constraint programming",
/// Constraints 22(4), 2017, <https://doi.org/10.1007/s10601-017-9272-3>, and
/// J. O. R. Aoga, "Global constraints for mining sets and sequences", PhD
/// thesis, UCLouvain, 2019, <http://hdl.handle.net/2078.1/218062>. Ported
/// from OscaR-ML `PPmixed` (<https://bitbucket.org/oscarlib/oscar>; J. Aoga
/// and P. Schaus).
pub struct PpMixed<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    cur: S::ReversibleUsize,
    engine: PpMixedEngine<S>,
}

pub(crate) struct PpMixedEngine<S: StateManager> {
    dc: PpdcEngine<S>,
    scratch: Vec<u32>,
}

impl<S: StateManager> PpMixed<S> {
    /// `vars` is the pattern `P[0..L)` (non-empty). Reversible state is
    /// created through `sm` (`Solver::state_manager_mut`).
    pub fn new(id: PropId, vars: Vec<VarId>, minsup: usize, db: &SequenceDb, sm: &mut S) -> Self {
        assert!(
            !vars.is_empty(),
            "PpMixed: the pattern needs at least one variable"
        );
        let dc = PpdcEngine::new(vars.len(), minsup, db, sm);
        let scratch = vec![0; dc.t.n_items];
        PpMixed {
            id,
            vars,
            cur: sm.make_reversible_usize(0),
            engine: PpMixedEngine { dc, scratch },
        }
    }
}

impl<S: StateManager> PpMixedEngine<S> {
    /// PPIC-style projection of `[st, st + sz)` on `item`, knowing that
    /// exactly `target` entries will be kept; recounts `scratch`.
    fn project_ic(&mut self, st: usize, sz: usize, item: u32, target: usize) -> usize {
        let dc = &mut self.dc;
        self.scratch.fill(0);
        let (t, scratch) = (&dc.t, &mut self.scratch[..]);
        t.ppic_project(
            &mut dc.ps_sid,
            &mut dc.ps_pos,
            st..st + sz,
            item,
            target,
            |sid, next| t.for_each_item_from(sid, next, |x| scratch[x as usize] += 1),
        )
    }
}

impl<S: StateManager> PrefixEngine<S> for PpMixedEngine<S> {
    fn minsup(&self) -> usize {
        self.dc.minsup
    }

    fn project(&mut self, sm: &mut S, depth: usize, item: u32) -> usize {
        let st = self.dc.start.get();
        let sz = self.dc.size.get();
        bump(Counter::Projections, 1);
        bump(Counter::ProjectedEntries, sz as u64);
        // Exact number of projected sequences that will be kept.
        let kept = PrefixEngine::<S>::ext_support(&self.dc, depth, item);
        let n = if kept < sz / 2 {
            let n = self.project_ic(st, sz, item, kept);
            for (k, &c) in self.scratch.iter().enumerate() {
                self.dc.counts.set(k, c as u64, sm);
            }
            n
        } else {
            self.dc.project_dc(sm, st, sz, item)
        };
        self.dc.start.set(st + sz, sm);
        self.dc.size.set(n, sm);
        n
    }

    fn ext_support(&self, depth: usize, item: u32) -> usize {
        PrefixEngine::<S>::ext_support(&self.dc, depth, item)
    }
}

impl<S: StateManager> Propagator<S> for PpMixed<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        driver::propagate(&mut self.engine, &mut self.cur, &self.vars, sm, store)
    }
    // Runs its own fix-point (see `driver::propagate`).
    crate::util::prop_common!("PpMixed", scope: vars, idempotent: true);
}

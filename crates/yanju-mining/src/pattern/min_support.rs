// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! `MinSupport`: `support >= θ` on any pattern variable (report §6.4; the
//! Java prototype's `MinSupportItemset`, generic over the pattern language).

use super::ablation::ablation;
use super::PatternVar;
use std::marker::PhantomData;
use yanju_core::state::ReversiblePrimitive;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, VarId};

/// `support(P) >= theta` for the pattern variable `var` of type `P`.
///
/// Filtering (extension consistency for the support threshold, report
/// Def. 7.1): fail when [`support`](PatternVar::support) `< θ` (it bounds
/// every pattern of the domain from above); refute every candidate `e` with
/// [`support_after`](PatternVar::support_after)`(e, θ) < θ` — exact for the
/// immediate refinements by anti-monotonicity.
///
/// The scan only runs when the kernel grew since the last scan on this
/// branch ([`kernel_len`](PatternVar::kernel_len) differs from a reversible
/// marker, as `Fim` re-prunes only when its cover shrank): a refutation
/// changes neither the support nor any extension support, so the candidates
/// that survived the last scan still pass it.
///
/// Idempotent. Not stateless (it reads a structured variable).
/// Allocation-free after the first scan (the candidate buffer then has the
/// capacity of the largest frontier).
pub struct MinSupport<S: StateManager, P> {
    id: PropId,
    scope: [VarId; 1],
    theta: usize,
    /// `kernel_len` at the end of the last scan on this branch
    /// (`usize::MAX`: never scanned).
    scanned_at: S::ReversibleUsize,
    buf: Vec<u32>,
    /// Coarse-events ablation: never skip a wake-up (see
    /// [`super::ablation`]).
    coarse: bool,
    /// Dynamic-dispatch ablation: query the variable through
    /// `dyn PatternVar`.
    dyn_dispatch: bool,
    /// Refinement-objects ablation: candidates as heap-allocated
    /// refinement objects.
    objects: bool,
    _p: PhantomData<fn() -> P>,
}

impl<S: StateManager, P> MinSupport<S, P> {
    /// `var` must be a structured variable of type `P` when propagating.
    /// Create it at depth 0.
    pub fn new(id: PropId, var: VarId, theta: usize, sm: &mut S) -> Self {
        let a = ablation();
        MinSupport {
            id,
            scope: [var],
            theta,
            scanned_at: sm.make_reversible_usize(usize::MAX),
            buf: Vec::new(),
            coarse: a.coarse_events,
            dyn_dispatch: a.dyn_dispatch,
            objects: a.refinement_objects,
            _p: PhantomData,
        }
    }

    /// The threshold `θ`.
    pub fn theta(&self) -> usize {
        self.theta
    }
}

impl<S: StateManager, P: PatternVar<S>> Propagator<S> for MinSupport<S, P> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let theta = self.theta;
        let v = store
            .struct_var_mut::<P>(self.scope[0])
            .expect("MinSupport: the variable has another type");
        if !self.coarse && v.kernel_len() == self.scanned_at.get() {
            return PropagResult::NoChange;
        }
        let r = if self.objects {
            scan_objects::<S>(v, theta, sm)
        } else if self.dyn_dispatch {
            scan_dyn::<S>(v, theta, &mut self.buf, sm)
        } else {
            scan::<S, P>(v, theta, &mut self.buf, sm)
        };
        if r != PropagResult::Failure {
            // Refuting never commits, so the kernel is the one just scanned.
            self.scanned_at.set(v.kernel_len(), sm);
        }
        r
    }

    crate::util::prop_common!("PatternMinSupport", scope: scope, idempotent: true);

    fn subscriptions(&self) -> u32 {
        if self.coarse {
            yanju_core::events::ALL
        } else {
            yanju_core::events::KERNEL
        }
    }
}

/// Refinement-objects ablation: a refinement as an object (the report's
/// `Refinement` interface, §11.2): what it refines and how, behind virtual
/// calls.
trait Refinement<S: StateManager> {
    fn support_after(&self, v: &dyn PatternVar<S>, cap: usize) -> usize;
    fn refute(&self, v: &mut dyn PatternVar<S>, sm: &mut S) -> PropagResult;
    fn forbid_everywhere(&self, v: &mut dyn PatternVar<S>, sm: &mut S) -> PropagResult;
}

/// A refinement by one item / symbol code.
struct CodeRefinement(u32);

impl<S: StateManager> Refinement<S> for CodeRefinement {
    fn support_after(&self, v: &dyn PatternVar<S>, cap: usize) -> usize {
        v.support_after(self.0, cap)
    }
    fn refute(&self, v: &mut dyn PatternVar<S>, sm: &mut S) -> PropagResult {
        v.refute(self.0, sm)
    }
    fn forbid_everywhere(&self, v: &mut dyn PatternVar<S>, sm: &mut S) -> PropagResult {
        v.forbid_everywhere(self.0, sm)
    }
}

/// Refinement-objects ablation: the scan of [`scan`] with the candidates
/// materialised as boxed refinement objects (one allocation per candidate
/// and scan) and every query and refutation a virtual call through them.
#[inline(never)]
fn scan_objects<S: StateManager>(
    v: &mut dyn PatternVar<S>,
    theta: usize,
    sm: &mut S,
) -> PropagResult {
    if v.support() < theta {
        return PropagResult::Failure;
    }
    let mut changed = false;
    if v.complete_support() < theta {
        if v.is_fixed() {
            return PropagResult::Failure;
        }
        match v.forbid_terminate(sm) {
            PropagResult::Failure => return PropagResult::Failure,
            PropagResult::Changed => changed = true,
            PropagResult::NoChange => {}
        }
    }
    let cands: Vec<Box<dyn Refinement<S>>> = v
        .candidates()
        .iter()
        .map(|&e| Box::new(CodeRefinement(e)) as Box<dyn Refinement<S>>)
        .collect();
    let root = v.kernel_len() == 0 && v.subpattern_anti_monotone();
    for r in &cands {
        if r.support_after(&*v, theta) < theta {
            let res = if root {
                r.forbid_everywhere(&mut *v, sm)
            } else {
                r.refute(&mut *v, sm)
            };
            match res {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
        }
    }
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

/// The scan through a trait object (dynamic-dispatch ablation); not
/// inlined, so the queries stay virtual calls.
#[inline(never)]
fn scan_dyn<S: StateManager>(
    v: &mut dyn PatternVar<S>,
    theta: usize,
    buf: &mut Vec<u32>,
    sm: &mut S,
) -> PropagResult {
    scan::<S, dyn PatternVar<S>>(v, theta, buf, sm)
}

/// Fail below θ, forbid termination when the complete support is below θ,
/// refute (or forbid everywhere at the root) the candidates below θ.
#[inline]
fn scan<S: StateManager, P: PatternVar<S> + ?Sized>(
    v: &mut P,
    theta: usize,
    buf: &mut Vec<u32>,
    sm: &mut S,
) -> PropagResult {
    {
        if v.support() < theta {
            return PropagResult::Failure;
        }
        let mut changed = false;
        // The complete support (minimum span) only decides whether the
        // pattern may end at the current kernel; it changes with the kernel.
        if v.complete_support() < theta {
            if v.is_fixed() {
                return PropagResult::Failure;
            }
            match v.forbid_terminate(sm) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
        }
        // Copy the candidates: refuting reorders them.
        buf.clear();
        buf.extend_from_slice(v.candidates());
        // With the empty kernel, `support_after(e)` is the support of the
        // one-element pattern, which bounds the support of every pattern
        // containing `e` when the support is anti-monotone under
        // sub-patterns: `e` is then forbidden everywhere.
        let root = v.kernel_len() == 0 && v.subpattern_anti_monotone();
        for &e in buf.iter() {
            if v.support_after(e, theta) < theta {
                let r = if root {
                    v.forbid_everywhere(e, sm)
                } else {
                    v.refute(e, sm)
                };
                match r {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => changed = true,
                    PropagResult::NoChange => {}
                }
            }
        }
        // A refutation that terminates the variable cannot end it below θ:
        // termination was forbidden above in that case.
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
}

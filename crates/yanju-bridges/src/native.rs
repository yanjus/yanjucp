// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `NativeBackend`: runs a [`CpModel`] on this platform's own solver
//! (`yanju-core` `Solver<TrailingStateManager>` + `yanju-propagators` + `yanju-search`).
//!
//! Always compiled (no feature flag). Translation:
//!
//! | model kind        | native constraint                                              |
//! |-------------------|----------------------------------------------------------------|
//! | `AllDifferent`    | `AllDifferent` (`params` `[1]`: Régin domain consistency)      |
//! | `Sum`             | `Sum` (`params` empty means rhs 0)                             |
//! | `Linear`          | `WeightedSum` (`params` = coefficients then rhs)               |
//! | `Element`         | `Element` over constant variables created for the array        |
//! | `Table`           | `Table` (Compact-Table, domain consistent)                     |
//! | `Circuit`         | `Circuit`                                                      |
//! | `Cumulative`      | `Cumulative`                                                   |
//! | `Disjunctive`     | `Unary` (edge finding, not-first/not-last, precedences)        |
//! | `SlidingSequence` | one `Among` per window of `q` vars, count in `[min, max]`      |
//! | `LessOrEqual`, `Equal`, `NotEqual` | the propagators of the same name (`x op y + c`) |
//! | `Absolute`, `Mul`, `Maximum`, `Minimum` | the propagators of the same name      |
//! | `IsEqual`, `IsLessOrEqual`, `IsEqualVar`, `IsLessOrEqualVar` | same name        |
//! | `Or`, `IsOr`      | `Or`, `IsOr`                                                   |
//! | `NegativeTable`   | `NegativeTable`                                                |
//! | `Element2D`       | `element_2d` (a `Table` over `(i, j, z)`)                      |
//! | `LexLeq`, `Inverse` | `LexLeq`, `Inverse`                                          |
//! | `Regular`         | `Regular` over an `Automaton`                                  |
//! | `BinPacking`      | `BinPacking`                                                   |
//! | `GacTable`, `GacNegativeTable` | code 0: `Table` / `NegativeTable`; 1 to 4: `NaryAc` (`Gac3`, `Gac2001`, `GacSchema`, `Str2`) |
//! | `BinaryTable`, `BinaryNegativeTable`, `BinaryPredicate` | `BinaryAc` over `Extension` / `Predicate` (algo code 0 = `SearchSpec::consistency`) |
//!
//! `SequenceVar` has no native translation (`UnsupportedFeature`).
//! Model variable `i` becomes `VarId(i)`, so `SolveResult::solution` is keyed
//! by model variable index; helper variables (constants, negated objective,
//! window counts) have larger ids and are filtered out of results.
//!
//! Search: `SearchSpec::heuristic` maps to the yanju-search heuristics (`None` and
//! `InputOrder` = first unfixed variable, min value; `RandomVar`/`RandomVal`
//! use a fixed seed). `SearchSpec::branching` is ignored (all variables are
//! branched on). `SearchSpec::engine` selects the propagation engine (`Queue`
//! by default); `SearchSpec::consistency` is the default textbook `AcAlgo`
//! (AC-2001 when absent) of the binary relation kinds. Limits come from the `SolveConfig` given to `solve`.
//!
//! References for the algorithms named above (implemented in
//! `yanju-propagators` / `yanju-core`): Régin's matching-based AllDifferent
//! (J.-C. Régin, AAAI-94, <https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf>);
//! Compact-Table (J. Demeulenaere et al., CP 2016,
//! <https://doi.org/10.1007/978-3-319-44953-1_14>); `Unary` edge finding and
//! not-first/not-last (P. Vilím, CPAIOR 2004,
//! <https://doi.org/10.1007/978-3-540-24664-0_23>); `Regular` (G. Pesant,
//! CP 2004, <https://doi.org/10.1007/978-3-540-30201-8_36>); AC-3 (A. K.
//! Mackworth, 1977, <https://doi.org/10.1016/0004-3702(77)90007-8>), AC-4
//! (R. Mohr, T. C. Henderson, 1986, <https://doi.org/10.1016/0004-3702(86)90083-4>),
//! AC-6 (C. Bessière, 1994, <https://doi.org/10.1016/0004-3702(94)90041-8>)
//! and AC-2001 (C. Bessière, J.-C. Régin, R. H. C. Yap, Y. Zhang, 2005,
//! <https://doi.org/10.1016/j.artint.2005.02.004>).
//!
//! Tracing: [`NativeBackend::with_tracer`] installs a `yanju_trace::TraceObserver`
//! (writing into the given `SharedTracer`) on every `solve` / `solve_all`.
//! `stream_trace` then yields the events recorded by the last solve, read back
//! from the tracer ring buffer (only its most recent ~1000 events survive a long
//! search; [`NativeBackend::last_trace_range`] still gives the full step range).
//! Trace events carry `VarId`s: model variable `i` is `VarId(i)`; helper
//! variables created by the translation have ids >= the model variable count
//! and should be ignored by consumers. Without a tracer `stream_trace` is empty.

use crate::backend::{Backend, SolverBackend};
use crate::error::BridgeError;
use crate::model::{domain_width, engine_name, CpModel, ModelLimits};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use yanju_core::events::EventFixPoint;
use yanju_core::{
    variables::{PropId, VarId, Variable, VariableStore},
    BranchingHeuristic, Decision, DecisionKind, Domain, SimpleFixPoint, SolveConfig, SolveResult,
    SolveStatus, Solver, StateManager, TrailingStateManager,
};
use yanju_propagators::binary::{
    AcAlgo, BinaryAc, BinaryAcError, BinaryRelation, Extension, PredOp, Predicate,
};
use yanju_propagators::nary::{GacAlgo, NaryAc, NaryAcError, NaryExtension};
use yanju_propagators::{
    element_2d, Absolute, AllDiffLevel, AllDifferent, Among, ArcNetwork, Automaton, BinPacking,
    Circuit, Cumulative, Element, Equal, Inverse, IsEqual, IsEqualVar, IsLessOrEqual,
    IsLessOrEqualVar, IsOr, LessOrEqual, LexLeq, Maximum, Minimum, Mul, NegativeTable, NotEqual,
    Or, PropCounterLifo, PropCyclicSweep, PropFifo, Regular, Sum, Table, Unary, VarFifoStamped,
    WeightedSum,
};
use yanju_search::{DomDeg, DomWDeg, FirstFail, ImpactBased, RandomVal, RandomVar};
use yanju_trace::{SharedTracer, TraceEvent, TraceObserver};

type SM = TrailingStateManager;

const SEED: u64 = 0x5EED;

/// First unfixed variable (lowest id), smallest value.
struct InputOrder;

impl<S: StateManager> BranchingHeuristic<S> for InputOrder {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        vars.int_vars()
            .find(|v| !v.is_fixed() && !v.domain().is_empty())
            .map(|v| Decision {
                var_id: v.id(),
                value: v.min(),
                kind: DecisionKind::Assign,
            })
    }
}

struct Loaded {
    solver: Solver<SM>,
    n_vars: usize,
    /// Objective variable to minimize and whether its value must be negated back.
    objective: Option<(VarId, bool)>,
}

/// Backend running models on the native solver. See the module docs.
#[derive(Default)]
pub struct NativeBackend {
    loaded: Option<Loaded>,
    tracer: Option<TraceCfg>,
    limits: ModelLimits,
    /// Caller-owned stop flag installed on the solver for every solve.
    cancel: Option<Arc<AtomicBool>>,
    /// Events of the last traced solve and their `(first_step, last_step)`.
    last_events: Vec<TraceEvent>,
    last_range: Option<(u64, u64)>,
}

struct TraceCfg {
    tracer: SharedTracer,
    domain_events: bool,
    snapshot_interval: Option<u64>,
}

impl NativeBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the default [`ModelLimits`] applied by `load_model`.
    pub fn with_limits(mut self, limits: ModelLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Use `flag` as the solver's cancel flag for every solve: raising it
    /// (e.g. from a watchdog timer at the time limit) stops the search within
    /// one propagator revision, even inside a long fix-point. The status is
    /// then `Unknown` (or `Sat` if a solution was already found).
    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    /// Record every subsequent solve into `tracer`. `domain_events` adds
    /// per-value pruning/assignment events (needed for replay and snapshots);
    /// `snapshot_interval` takes a replay snapshot every that many nodes.
    pub fn with_tracer(
        mut self,
        tracer: SharedTracer,
        domain_events: bool,
        snapshot_interval: Option<u64>,
    ) -> Self {
        self.tracer = Some(TraceCfg {
            tracer,
            domain_events,
            snapshot_interval,
        });
        self
    }

    /// Steps `(first, last)` (inclusive) the last traced solve occupied in the
    /// tracer, or `None` if it was untraced or emitted nothing.
    pub fn last_trace_range(&self) -> Option<(u64, u64)> {
        self.last_range
    }

    /// Install the observer (if tracing) and return the tracer's next step.
    fn trace_begin(&mut self) -> Option<u64> {
        self.last_events.clear();
        self.last_range = None;
        let cfg = self.tracer.as_ref()?;
        let obs = TraceObserver::new(cfg.tracer.clone())
            .with_domain_events(cfg.domain_events)
            .with_snapshot_interval(cfg.snapshot_interval.unwrap_or(0));
        let start = cfg.tracer.lock().unwrap_or_else(|e| e.into_inner()).step();
        self.loaded.as_mut()?.solver.set_observer(Box::new(obs));
        Some(start)
    }

    /// Collect the events recorded since `start`.
    fn trace_end(&mut self, start: Option<u64>) {
        let (Some(start), Some(cfg)) = (start, self.tracer.as_ref()) else {
            return;
        };
        if let Some(l) = self.loaded.as_mut() {
            l.solver.clear_observer(); // dropping it flushes the tail
        }
        let t = cfg.tracer.lock().unwrap_or_else(|e| e.into_inner());
        let end = t.step();
        self.last_events = t
            .buffer()
            .events()
            .into_iter()
            .filter(|e| e.step() >= start)
            .cloned()
            .collect();
        if end > start {
            self.last_range = Some((start, end - 1));
        }
    }

    fn loaded(&mut self) -> Result<&mut Loaded, BridgeError> {
        self.loaded
            .as_mut()
            .ok_or_else(|| BridgeError::NotReady("no model loaded".into()))
    }

    /// Enumerate every solution (model-variable order). Only for models without
    /// an objective. The returned `SolveResult` carries the statistics/status
    /// (`solution` = the last solution found).
    pub fn solve_all(
        &mut self,
        config: &SolveConfig,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        self.solve_all_limited(config, None)
    }

    /// Like [`solve_all`](Self::solve_all) but stops the search once more than
    /// `max` solutions are found (at most `max + 1` are returned, so callers
    /// can tell the enumeration was cut short). The early stop uses the
    /// solver's cancel flag; the status is then `Sat`.
    pub fn solve_all_limited(
        &mut self,
        config: &SolveConfig,
        max: Option<usize>,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        let l = self.loaded()?;
        if l.objective.is_some() {
            return Err(BridgeError::InvalidModel(
                "solve_all does not support an objective".into(),
            ));
        }
        l.solver.set_config(config.clone());
        // The caller's flag (if any) doubles as the early-stop flag.
        let external = self.cancel.clone();
        let l = self.loaded()?;
        let stop = external
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        if max.is_some() || external.is_some() {
            l.solver.set_cancel_flag(stop.clone());
        }
        let start = self.trace_begin();
        let l = self.loaded()?;
        let n = l.n_vars;
        let mut all = Vec::new();
        let mut res = l.solver.solve_all(|a| {
            if max.is_some_and(|m| all.len() > m) {
                return;
            }
            all.push((0..n).map(|i| a[&VarId(i as u32)]).collect());
            if max.is_some_and(|m| all.len() > m) {
                stop.store(true, Ordering::Relaxed);
            }
        });
        if max.is_some() || external.is_some() {
            l.solver.clear_cancel_flag();
        }
        res.solution = res.solution.map(|s| filter(s, n));
        self.trace_end(start);
        Ok((all, res))
    }
}

/// The automaton of a validated `Regular` (see `CpModel::validate`).
pub(crate) fn automaton(p: &[i64]) -> Automaton {
    let k = p[2] as usize;
    Automaton {
        n_states: p[0] as usize,
        initial: p[1] as usize,
        accepting: p[3..3 + k].iter().map(|&a| a as usize).collect(),
        transitions: p[3 + k..]
            .chunks(3)
            .map(|t| (t[0] as usize, t[1], t[2] as usize))
            .collect(),
    }
}

fn filter(s: HashMap<VarId, i64>, n: usize) -> HashMap<VarId, i64> {
    s.into_iter().filter(|(v, _)| (v.0 as usize) < n).collect()
}

struct Builder {
    solver: Solver<SM>,
    next_prop: u32,
    /// Domain bits allocated so far (model and helper variables) and the cap.
    bits: u128,
    max_bits: u128,
}

impl Builder {
    fn pid(&mut self) -> PropId {
        self.next_prop += 1;
        PropId(self.next_prop - 1)
    }
    /// Post `BinaryAc`; a hull product above `BinaryAc::MAX_PAIRS` is a `ResourceLimit`.
    fn post_binary<R: BinaryRelation + 'static>(
        &mut self,
        id: PropId,
        rel: R,
        algo: AcAlgo,
    ) -> Result<(), BridgeError> {
        let (sm, store) = self.solver.parts_mut();
        let c = BinaryAc::try_new(id, rel, algo, store, sm).map_err(|e| match e {
            BinaryAcError::TooLarge { .. } => BridgeError::ResourceLimit(e.to_string()),
            _ => BridgeError::InvalidModel(e.to_string()),
        })?;
        self.solver.add_constraint(c);
        Ok(())
    }
    fn var(&mut self, lo: i64, hi: i64) -> Result<VarId, BridgeError> {
        self.bits = self.bits.saturating_add(domain_width(lo, hi));
        if self.bits > self.max_bits {
            return Err(BridgeError::ResourceLimit(format!(
                "total domain width exceeds {} (including helper variables)",
                self.max_bits
            )));
        }
        let d = Domain::try_from_range(lo, hi).ok_or_else(|| {
            BridgeError::InvalidModel(format!(
                "domain [{lo}, {hi}] is too wide for the native solver"
            ))
        })?;
        Ok(self.solver.add_int_var(d))
    }
}

fn load(model: &CpModel, limits: &ModelLimits) -> Result<Loaded, BridgeError> {
    model.check_limits(limits)?;
    Backend::Native.validate_model(model)?;
    let mut b = Builder {
        solver: Solver::new(),
        next_prop: 0,
        bits: 0,
        max_bits: limits.max_total_domain_bits,
    };
    match model.search.engine.as_deref().map(engine_name) {
        None | Some(Some("Queue")) => {}
        Some(Some("Simple")) => b.solver.add_property(SimpleFixPoint::new()),
        Some(Some("Event")) => b.solver.add_property(EventFixPoint::new()),
        Some(Some("PropFifo")) => b.solver.add_property(PropFifo::new()),
        Some(Some("VarFifoStamped")) => b.solver.add_property(VarFifoStamped::new()),
        Some(Some("PropCounterLifo")) => b.solver.add_property(PropCounterLifo::new()),
        Some(Some("PropCyclicSweep")) => b.solver.add_property(PropCyclicSweep::new()),
        Some(Some("ArcNetwork")) => b.solver.add_property(ArcNetwork::new()),
        Some(_) => unreachable!("validated"),
    }
    let default_algo = match model.search.consistency.as_deref() {
        None => AcAlgo::Ac2001,
        Some(c) => c.parse().expect("validated"),
    };
    for v in &model.vars {
        b.var(v.min, v.max)?;
    }
    for c in &model.constraints {
        let xs: Vec<VarId> = c.vars.iter().map(|&i| VarId(i)).collect();
        let p = &c.params;
        let id = b.pid();
        match c.kind.as_str() {
            "AllDifferent" => {
                let level = match p.first() {
                    Some(1) => AllDiffLevel::Domain,
                    _ => AllDiffLevel::ValueElim,
                };
                b.solver
                    .add_constraint(AllDifferent::with_level(id, xs, level))
            }
            "Sum" => b
                .solver
                .add_constraint(Sum::new(id, xs, p.first().copied().unwrap_or(0))),
            "Linear" => {
                let n = xs.len();
                b.solver
                    .add_constraint(WeightedSum::new(id, xs, p[..n].to_vec(), p[n]));
            }
            "Element" => {
                let mut arr = Vec::with_capacity(p.len());
                for &k in p {
                    arr.push(b.var(k, k)?);
                }
                b.solver.add_constraint(Element::new(id, arr, xs[0], xs[1]));
            }
            "Table" => {
                let tuples: Vec<Vec<i64>> = p.chunks(xs.len()).map(<[i64]>::to_vec).collect();
                let t = Table::new(id, xs, &tuples, b.solver.state_manager_mut());
                b.solver.add_constraint(t);
            }
            "Circuit" => b.solver.add_constraint(Circuit::new(id, xs)),
            "Cumulative" => {
                let n = xs.len();
                b.solver.add_constraint(Cumulative::new(
                    id,
                    xs,
                    p[1..=n].to_vec(),
                    p[n + 1..].to_vec(),
                    p[0],
                ));
            }
            "Disjunctive" => b.solver.add_constraint(Unary::new(id, xs, p.clone())),
            "SlidingSequence" => {
                let q = p[0] as usize;
                // A window holds at most q values: clamp the count bounds to [0, q].
                let (lo, hi) = (p[1].max(0), p[2].min(q as i64));
                if lo > hi {
                    // No window count is feasible: force failure at the root.
                    let v = b.var(0, 0)?;
                    let id = b.pid();
                    b.solver.add_constraint(Sum::new(id, vec![v], 1));
                }
                for w in xs.windows(q) {
                    let count = b.var(lo, hi)?;
                    let id = b.pid();
                    b.solver
                        .add_constraint(Among::new(id, w.to_vec(), p[3..].to_vec(), count));
                }
            }
            kind @ ("LessOrEqual" | "Equal" | "NotEqual") => {
                let off = p.first().copied().unwrap_or(0);
                let (x, y) = (xs[0], xs[1]);
                match kind {
                    "LessOrEqual" => b.solver.add_constraint(LessOrEqual::new(id, x, y, off)),
                    "Equal" => b.solver.add_constraint(Equal::new(id, x, y, off)),
                    _ => b.solver.add_constraint(NotEqual::new(id, x, y, off)),
                }
            }
            "Absolute" => b.solver.add_constraint(Absolute::new(id, xs[0], xs[1])),
            "Mul" => b.solver.add_constraint(Mul::new(id, xs[0], xs[1], xs[2])),
            "Maximum" | "Minimum" => {
                let n = xs.len() - 1;
                let (ys, y) = (xs[..n].to_vec(), xs[n]);
                if c.kind == "Maximum" {
                    b.solver.add_constraint(Maximum::new(id, ys, y));
                } else {
                    b.solver.add_constraint(Minimum::new(id, ys, y));
                }
            }
            "IsEqual" => b
                .solver
                .add_constraint(IsEqual::new(id, xs[0], xs[1], p[0])),
            "IsLessOrEqual" => b
                .solver
                .add_constraint(IsLessOrEqual::new(id, xs[0], xs[1], p[0])),
            "IsEqualVar" => b
                .solver
                .add_constraint(IsEqualVar::new(id, xs[0], xs[1], xs[2])),
            "IsLessOrEqualVar" => b
                .solver
                .add_constraint(IsLessOrEqualVar::new(id, xs[0], xs[1], xs[2])),
            "Or" => b.solver.add_constraint(Or::new(id, xs)),
            "IsOr" => b
                .solver
                .add_constraint(IsOr::new(id, xs[0], xs[1..].to_vec())),
            "NegativeTable" => {
                let tuples: Vec<Vec<i64>> = p.chunks(xs.len()).map(<[i64]>::to_vec).collect();
                b.solver.add_constraint(NegativeTable::new(id, xs, &tuples));
            }
            kind @ ("GacTable" | "GacNegativeTable") => {
                let tuples: Vec<Vec<i64>> = p[1..].chunks(xs.len()).map(<[i64]>::to_vec).collect();
                let neg = kind == "GacNegativeTable";
                match p[0] {
                    0 if neg => {
                        b.solver.add_constraint(NegativeTable::new(id, xs, &tuples));
                    }
                    0 => {
                        let t = Table::new(id, xs, &tuples, b.solver.state_manager_mut());
                        b.solver.add_constraint(t);
                    }
                    k => {
                        let rel = if neg {
                            NaryExtension::forbidden(&xs, &tuples)
                        } else {
                            NaryExtension::allowed(&xs, &tuples)
                        };
                        let (sm, store) = b.solver.parts_mut();
                        let c = NaryAc::try_new(id, rel, GacAlgo::ALL[k as usize - 1], store, sm)
                            .map_err(|e| match e {
                            NaryAcError::TooLarge { .. } => {
                                BridgeError::ResourceLimit(e.to_string())
                            }
                            _ => BridgeError::InvalidModel(e.to_string()),
                        })?;
                        b.solver.add_constraint(c);
                    }
                }
            }
            kind @ ("BinaryTable" | "BinaryNegativeTable" | "BinaryPredicate") => {
                let algo = match p[0] {
                    0 => default_algo,
                    k => AcAlgo::ALL[k as usize - 1],
                };
                let (x, y) = (xs[0], xs[1]);
                let pairs: Vec<(i64, i64)> = p[1..].chunks(2).map(|c| (c[0], c[1])).collect();
                match kind {
                    "BinaryTable" => b.post_binary(id, Extension::allowed(x, y, &pairs), algo)?,
                    "BinaryNegativeTable" => {
                        b.post_binary(id, Extension::forbidden(x, y, &pairs), algo)?
                    }
                    _ => {
                        let op = PredOp::from_code(p[1]).expect("validated");
                        b.post_binary(id, Predicate::new(x, y, op, p[2]), algo)?
                    }
                }
            }
            "Element2D" => {
                let cols = p[1] as usize;
                let m: Vec<Vec<i64>> = p[2..].chunks(cols).map(<[i64]>::to_vec).collect();
                let t = element_2d(id, &m, xs[0], xs[1], xs[2], b.solver.state_manager_mut());
                b.solver.add_constraint(t);
            }
            "LexLeq" | "Inverse" => {
                let n = xs.len() / 2;
                let (l, r) = (xs[..n].to_vec(), xs[n..].to_vec());
                if c.kind == "LexLeq" {
                    b.solver.add_constraint(LexLeq::new(id, l, r));
                } else {
                    b.solver.add_constraint(Inverse::new(id, l, r));
                }
            }
            "Regular" => {
                b.solver.add_constraint(Regular::new(id, xs, &automaton(p)));
            }
            "BinPacking" => {
                let n = p.len();
                let (items, loads) = (xs[..n].to_vec(), xs[n..].to_vec());
                b.solver
                    .add_constraint(BinPacking::new(id, items, p.clone(), loads));
            }
            k => {
                return Err(BridgeError::UnsupportedFeature {
                    constraint: k.into(),
                    backend: Backend::Native.name().into(),
                })
            }
        }
    }
    let objective = match &model.objective {
        None => None,
        Some(o) if o.minimize => Some((VarId(o.var), false)),
        Some(o) => {
            // maximize x == minimize !x (= -x-1, which never overflows).
            let v = &model.vars[o.var as usize];
            let neg = b.var(!v.max, !v.min)?;
            let id = b.pid();
            b.solver.add_constraint(WeightedSum::new(
                id,
                vec![VarId(o.var), neg],
                vec![1, 1],
                -1,
            ));
            Some((neg, true))
        }
    };
    match model.search.heuristic.as_deref() {
        None | Some("InputOrder") => b.solver.set_branching(InputOrder),
        Some("FirstFail") => b.solver.set_branching(FirstFail),
        Some("DomDeg") => {
            let mut deg: HashMap<VarId, usize> = HashMap::new();
            for (_, scope) in b.solver.constraint_scopes() {
                for &v in scope {
                    *deg.entry(v).or_default() += 1;
                }
            }
            b.solver.set_branching(DomDeg::new(deg));
        }
        Some("DomWDeg") => {
            let h = DomWDeg::from_scopes(b.solver.constraint_scopes());
            b.solver.set_branching(h);
        }
        Some("RandomVar") => b.solver.set_branching(RandomVar::new(SEED)),
        Some("RandomVal") => b.solver.set_branching(RandomVal::new(InputOrder, SEED)),
        Some("ImpactBased") => b.solver.set_branching(ImpactBased::new()),
        Some(_) => unreachable!("validated"),
    }
    Ok(Loaded {
        solver: b.solver,
        n_vars: model.vars.len(),
        objective,
    })
}

impl SolverBackend for NativeBackend {
    fn load_model(&mut self, model: &CpModel) -> Result<(), BridgeError> {
        self.loaded = Some(load(model, &self.limits)?);
        Ok(())
    }

    fn solve(&mut self, config: &SolveConfig) -> Result<SolveResult, BridgeError> {
        let cancel = self.cancel.clone();
        let l = self.loaded()?;
        l.solver.set_config(config.clone());
        match cancel {
            Some(f) => l.solver.set_cancel_flag(f),
            None => l.solver.clear_cancel_flag(),
        }
        let start = self.trace_begin();
        let l = self.loaded()?;
        let mut res = match l.objective {
            None => l.solver.solve(),
            Some((v, _)) => l.solver.minimize(v),
        };
        if let Some((_, true)) = l.objective {
            res.objective_value = res.objective_value.map(|v| !v);
        }
        res.solution = res.solution.map(|s| filter(s, l.n_vars));
        if res.status != SolveStatus::Sat {
            res.objective_value = None;
        }
        self.trace_end(start);
        Ok(res)
    }

    /// Events of the last solve recorded through [`NativeBackend::with_tracer`]
    /// (empty without a tracer); taking them empties the backend's copy.
    fn stream_trace(&mut self) -> Box<dyn Iterator<Item = TraceEvent> + Send> {
        Box::new(std::mem::take(&mut self.last_events).into_iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ConstraintSpec, ObjectiveSpec, SearchSpec, VarSpec};
    use crate::testkit::holds;

    fn vars(n: usize, lo: i64, hi: i64) -> Vec<VarSpec> {
        (0..n)
            .map(|i| VarSpec {
                name: format!("x{i}"),
                min: lo,
                max: hi,
            })
            .collect()
    }
    fn con(kind: &str, vs: &[u32], params: &[i64]) -> ConstraintSpec {
        ConstraintSpec {
            kind: kind.into(),
            vars: vs.to_vec(),
            params: params.to_vec(),
        }
    }
    fn model(vars: Vec<VarSpec>, constraints: Vec<ConstraintSpec>) -> CpModel {
        CpModel {
            vars,
            constraints,
            ..Default::default()
        }
    }
    fn run(m: &CpModel) -> SolveResult {
        let mut b = NativeBackend::new();
        b.load_model(m).unwrap();
        b.solve(&SolveConfig::default()).unwrap()
    }
    fn sol(r: &SolveResult, n: usize) -> Vec<i64> {
        assert_eq!(r.status, SolveStatus::Sat);
        let s = r.solution.as_ref().unwrap();
        assert_eq!(s.len(), n, "aux vars must be filtered");
        (0..n).map(|i| s[&VarId(i as u32)]).collect()
    }
    fn solves_and_checks(m: &CpModel) {
        let x = sol(&run(m), m.vars.len());
        for (v, s) in x.iter().zip(&m.vars) {
            assert!(s.min <= *v && *v <= s.max);
        }
        for c in &m.constraints {
            assert!(holds(c, &x), "{} violated by {x:?}", c.kind);
        }
    }

    #[test]
    fn each_supported_kind() {
        let ms = [
            model(vars(4, 1, 4), vec![con("AllDifferent", &[0, 1, 2, 3], &[])]),
            model(vars(3, 0, 5), vec![con("Sum", &[0, 1, 2], &[11])]),
            model(vars(3, 0, 5), vec![con("Sum", &[0, 1, 2], &[])]),
            model(
                vars(3, -3, 5),
                vec![con("Linear", &[0, 1, 2], &[2, -1, 3, 7])],
            ),
            model(vars(2, -2, 9), vec![con("Element", &[0, 1], &[5, 8, 2, 9])]),
            model(
                vars(3, 0, 5),
                vec![con("Table", &[0, 1, 2], &[1, 2, 3, 4, 5, 0, 2, 2, 2])],
            ),
            model(vars(5, 0, 4), vec![con("Circuit", &[0, 1, 2, 3, 4], &[])]),
            model(
                vars(3, 0, 6),
                vec![con("Cumulative", &[0, 1, 2], &[2, 3, 3, 3, 1, 1, 2])],
            ),
            model(
                vars(3, 0, 8),
                vec![con("Disjunctive", &[0, 1, 2], &[3, 2, 3])],
            ),
            model(
                vars(6, 0, 1),
                vec![con("SlidingSequence", &[0, 1, 2, 3, 4, 5], &[3, 1, 1, 1])],
            ),
        ];
        for m in &ms {
            solves_and_checks(m);
        }
        // Table forced to a unique tuple, Element forced.
        let t = model(
            vars(3, 0, 5),
            vec![con("Table", &[0, 1, 2], &[1, 2, 3, 4, 5, 0])],
        );
        assert_eq!(sol(&run(&t), 3).len(), 3);
        let mut e = model(vars(2, -2, 9), vec![con("Element", &[0, 1], &[5, 8, 2, 9])]);
        e.vars[1].min = 9;
        assert_eq!(sol(&run(&e), 2), vec![3, 9]);
    }

    #[test]
    fn every_consistency_and_heuristic() {
        for cons in [
            None,
            Some("AC-3"),
            Some("ac4"),
            Some("AC_6"),
            Some("AC2001"),
        ] {
            for h in crate::model::KNOWN_HEURISTICS {
                let mut m = model(
                    vars(5, 0, 4),
                    vec![con("AllDifferent", &[0, 1, 2, 3, 4], &[])],
                );
                m.search = SearchSpec {
                    heuristic: Some(h.to_string()),
                    consistency: cons.map(String::from),
                    ..Default::default()
                };
                solves_and_checks(&m);
            }
        }
        let mut m = model(vars(1, 0, 1), vec![]);
        m.search.consistency = Some("AC9".into());
        assert!(matches!(
            NativeBackend::new().load_model(&m),
            Err(BridgeError::InvalidModel(_))
        ));
    }

    #[test]
    fn json_without_consistency_is_backward_compatible() {
        let m: CpModel = serde_json::from_str(
            r#"{"vars":[{"name":"x","min":0,"max":2}],"constraints":[],"objective":null,
                "search":{"branching":[],"heuristic":null}}"#,
        )
        .unwrap();
        assert_eq!(m.search.consistency, None);
        assert!(!serde_json::to_string(&m).unwrap().contains("consistency"));
    }

    fn queens_json(n: usize) -> String {
        let vs: Vec<String> = (0..n)
            .map(|i| format!(r#"{{"name":"q{i}","min":0,"max":{}}}"#, n - 1))
            .collect();
        // q_i + i and q_i - i all different via helper vars d_i = q_i + i, e_i = q_i - i + n
        let mut cons = vec![format!(
            r#"{{"kind":"AllDifferent","vars":{:?},"params":[]}}"#,
            (0..n).collect::<Vec<_>>()
        )];
        let mut vs = vs;
        for i in 0..n {
            vs.push(format!(r#"{{"name":"d{i}","min":0,"max":{}}}"#, 2 * n));
            vs.push(format!(r#"{{"name":"e{i}","min":0,"max":{}}}"#, 2 * n));
            cons.push(format!(
                r#"{{"kind":"Linear","vars":[{i},{}],"params":[1,-1,{}]}}"#,
                n + 2 * i,
                -(i as i64)
            ));
            cons.push(format!(
                r#"{{"kind":"Linear","vars":[{i},{}],"params":[1,-1,{}]}}"#,
                n + 2 * i + 1,
                i as i64 - n as i64
            ));
        }
        let d: Vec<usize> = (0..n).map(|i| n + 2 * i).collect();
        let e: Vec<usize> = (0..n).map(|i| n + 2 * i + 1).collect();
        cons.push(format!(
            r#"{{"kind":"AllDifferent","vars":{d:?},"params":[]}}"#
        ));
        cons.push(format!(
            r#"{{"kind":"AllDifferent","vars":{e:?},"params":[]}}"#
        ));
        format!(
            r#"{{"vars":[{}],"constraints":[{}],"objective":null,"search":{{"branching":[],"heuristic":"FirstFail"}}}}"#,
            vs.join(","),
            cons.join(",")
        )
    }

    #[test]
    fn alldifferent_level_1_is_regin_same_solutions_less_search() {
        let all = |m: &CpModel| {
            let mut b = NativeBackend::new();
            b.load_model(m).unwrap();
            b.solve_all(&SolveConfig::default()).unwrap()
        };
        let ve: CpModel = serde_json::from_str(&queens_json(8)).unwrap();
        let mut dc = ve.clone();
        for c in dc
            .constraints
            .iter_mut()
            .filter(|c| c.kind == "AllDifferent")
        {
            c.params = vec![1];
        }
        let (mut s_ve, r_ve) = all(&ve);
        let (mut s_dc, r_dc) = all(&dc);
        s_ve.sort();
        s_dc.sort();
        assert_eq!(s_dc, s_ve);
        assert_eq!(s_dc.len(), 92);
        assert!(r_dc.stats.nodes <= r_ve.stats.nodes, "{r_dc:?} vs {r_ve:?}");
        // `[0]` is the explicit default.
        let mut v0 = ve.clone();
        for c in v0
            .constraints
            .iter_mut()
            .filter(|c| c.kind == "AllDifferent")
        {
            c.params = vec![0];
        }
        assert_eq!(all(&v0).1.stats.nodes, r_ve.stats.nodes);

        // Pigeonhole (4 vars, 3 values): Régin fails at the root; value
        // elimination's bounds check also does, so use a hole: values {0, 2, 4}
        // within span 5 (the bounds check alone cannot see it).
        let mut ph = model(
            vars(4, 0, 4),
            vec![con("AllDifferent", &[0, 1, 2, 3], &[1])],
        );
        for k in 0..4u32 {
            ph.constraints.push(con("Table", &[k], &[0, 2, 4]));
        }
        let r = run_status(&ph);
        assert_eq!(r.status, SolveStatus::Unsat);
        assert_eq!(r.stats.nodes, 1, "root failure, no search: {:?}", r.stats);
        ph.constraints[0].params = vec![];
        let r = run_status(&ph);
        assert_eq!(r.status, SolveStatus::Unsat);
        assert!(
            r.stats.nodes > 1,
            "value elimination needs search: {:?}",
            r.stats
        );
    }

    fn run_status(m: &CpModel) -> SolveResult {
        let mut b = NativeBackend::new();
        b.load_model(m).unwrap();
        b.solve(&SolveConfig::default()).unwrap()
    }

    #[test]
    fn queens_8_has_92_solutions() {
        // d_i = q_i + i  (q_i - d_i = -i);  e_i = q_i - i + n  (q_i - e_i = i - n).
        let m: CpModel = serde_json::from_str(&queens_json(8)).unwrap();
        let mut b = NativeBackend::new();
        b.load_model(&m).unwrap();
        let (all, r) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(r.stats.solutions_found, 92);
        assert_eq!(all.len(), 92);
        for s in &all {
            for i in 0..8 {
                for j in 0..i {
                    let (a, c) = (s[i], s[j]);
                    assert!(a != c && (a - c).abs() != (i - j) as i64, "{s:?}");
                }
            }
        }
    }

    #[test]
    fn infeasible_is_unsat() {
        let m = model(vars(3, 0, 1), vec![con("AllDifferent", &[0, 1, 2], &[])]);
        let r = run(&m);
        assert_eq!(r.status, SolveStatus::Unsat);
        assert!(r.solution.is_none());
        let m = model(vars(2, 0, 3), vec![con("Table", &[0, 1], &[])]);
        assert_eq!(run(&m).status, SolveStatus::Unsat);
    }

    #[test]
    fn unsupported_and_not_ready() {
        let m = model(vars(2, 0, 3), vec![con("SequenceVar", &[0], &[])]);
        assert_eq!(
            NativeBackend::new().load_model(&m),
            Err(BridgeError::UnsupportedFeature {
                constraint: "SequenceVar".into(),
                backend: "native".into()
            })
        );
        assert!(matches!(
            NativeBackend::new().solve(&SolveConfig::default()),
            Err(BridgeError::NotReady(_))
        ));
        let m = model(vars(1, 0, 3), vec![con("Bogus", &[0], &[])]);
        assert!(matches!(
            NativeBackend::new().load_model(&m),
            Err(BridgeError::UnsupportedFeature { .. })
        ));
        let m = model(vars(1, i64::MIN, i64::MAX), vec![]);
        assert!(matches!(
            NativeBackend::new().load_model(&m),
            Err(BridgeError::ResourceLimit(_))
        ));
        assert!(NativeBackend::new().stream_trace().next().is_none());
    }

    #[test]
    fn objective_matches_brute_force() {
        // x,y,z in 0..=4, x+2y+z <= ... via Linear with slack s: x+2y+z+s = 9, x != y, z != y.
        let base = model(
            vars(4, 0, 4),
            vec![
                con("Linear", &[0, 1, 2, 3], &[1, 2, 1, 1, 9]),
                con("AllDifferent", &[0, 1], &[]),
                con("AllDifferent", &[1, 2], &[]),
            ],
        );
        let feasible: Vec<[i64; 4]> = (0..5i64)
            .flat_map(|x| {
                (0..5)
                    .flat_map(move |y| (0..5).flat_map(move |z| (0..5).map(move |s| [x, y, z, s])))
            })
            .filter(|a| a[0] + 2 * a[1] + a[2] + a[3] == 9 && a[0] != a[1] && a[1] != a[2])
            .collect();
        // objective f = x*? use variable index 1 (y) and index 0 (x), both senses
        for var in [0u32, 1, 2] {
            for minimize in [true, false] {
                let mut m = base.clone();
                m.objective = Some(ObjectiveSpec { var, minimize });
                let r = run(&m);
                let vals = feasible.iter().map(|a| a[var as usize]);
                let best = if minimize { vals.min() } else { vals.max() }.unwrap();
                assert_eq!(r.status, SolveStatus::Sat);
                assert_eq!(r.objective_value, Some(best), "var {var} min {minimize}");
                let x = sol(&r, 4);
                assert_eq!(x[var as usize], best);
                for c in &m.constraints {
                    assert!(holds(c, &x));
                }
            }
        }
        // infeasible optimisation
        let mut m = model(vars(3, 0, 1), vec![con("AllDifferent", &[0, 1, 2], &[])]);
        m.objective = Some(ObjectiveSpec {
            var: 0,
            minimize: false,
        });
        let r = run(&m);
        assert_eq!(r.status, SolveStatus::Unsat);
        assert_eq!(r.objective_value, None);
    }

    #[test]
    fn maximize_negative_domain() {
        let mut m = model(vars(1, -7, -2), vec![]);
        m.objective = Some(ObjectiveSpec {
            var: 0,
            minimize: false,
        });
        assert_eq!(run(&m).objective_value, Some(-2));
    }

    #[test]
    fn node_limit_and_time_limit_respected() {
        let m: CpModel = serde_json::from_str(&queens_json(8)).unwrap();
        let mut b = NativeBackend::new();
        b.load_model(&m).unwrap();
        let cfg = SolveConfig {
            node_limit: Some(1),
            ..Default::default()
        };
        assert_ne!(b.solve(&cfg).unwrap().status, SolveStatus::Unsat);
        let cfg = SolveConfig {
            time_limit_ms: Some(0),
            ..Default::default()
        };
        let r = b.solve(&cfg).unwrap();
        assert!(matches!(
            r.status,
            SolveStatus::Timeout | SolveStatus::Unknown
        ));
    }

    #[test]
    fn native_in_capability_table() {
        assert_eq!(Backend::Native.name(), "native");
        assert!(Backend::Native.supports("Table"));
        assert!(!Backend::Native.supports("SequenceVar"));
        assert!(!Backend::Native.supports("Among"));
    }

    #[test]
    fn solve_all_limited_stops_the_search_early() {
        // 5 vars over 0..=4 all different: 120 solutions.
        let m = model(
            vars(5, 0, 4),
            vec![con("AllDifferent", &[0, 1, 2, 3, 4], &[])],
        );
        let mut b = NativeBackend::new();
        b.load_model(&m).unwrap();
        let (all, full) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(all.len(), 120);
        let (some, r) = b
            .solve_all_limited(&SolveConfig::default(), Some(3))
            .unwrap();
        assert_eq!(some.len(), 4, "max + 1 solutions signal truncation");
        assert_eq!(r.status, SolveStatus::Sat);
        assert!(r.stats.nodes < full.stats.nodes, "search must stop early");
        // Cancel flag is cleared: a later full enumeration is unaffected.
        let (again, _) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(again.len(), 120);
    }

    #[test]
    fn traced_solve_replays_to_the_solution() {
        use yanju_trace::{new_shared_tracer, ReplayCursor, ReplayState};
        let m = model(
            vars(5, 0, 4),
            vec![con("AllDifferent", &[0, 1, 2, 3, 4], &[])],
        );
        let tracer = new_shared_tracer();
        let mut b = NativeBackend::new().with_tracer(tracer.clone(), true, None);
        b.load_model(&m).unwrap();
        let r = b.solve(&SolveConfig::default()).unwrap();
        let solution = sol(&r, 5);
        let range = b.last_trace_range().unwrap();
        let evs: Vec<TraceEvent> = b.stream_trace().collect();
        assert!(!evs.is_empty());
        assert_eq!(evs.first().unwrap().step(), range.0);
        assert_eq!(evs.last().unwrap().step(), range.1);
        assert!(evs
            .iter()
            .any(|e| matches!(e, TraceEvent::SolutionFound { .. })));
        let mut cur = ReplayCursor::new(ReplayState::default());
        for e in &evs {
            cur.apply(e).unwrap();
        }
        for (i, v) in solution.iter().enumerate() {
            assert_eq!(cur.state.assigned.get(&VarId(i as u32)), Some(v));
        }
        assert!(b.stream_trace().next().is_none(), "events are taken once");

        // A second solve is a fresh range, appended to the same tracer.
        b.solve(&SolveConfig::default()).unwrap();
        assert!(b.last_trace_range().unwrap().0 > range.1);

        // solve_all also traces; untraced backends stay silent.
        let (all, _) = b.solve_all(&SolveConfig::default()).unwrap();
        assert_eq!(all.len(), 120);
        assert!(b.stream_trace().next().is_some());
        let mut plain = NativeBackend::new();
        plain.load_model(&m).unwrap();
        plain.solve(&SolveConfig::default()).unwrap();
        assert!(plain.stream_trace().next().is_none());
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;
    use crate::model::{ConstraintSpec, ObjectiveSpec, SearchSpec, VarSpec};

    fn v(lo: i64, hi: i64) -> VarSpec {
        VarSpec {
            name: String::new(),
            min: lo,
            max: hi,
        }
    }
    fn m(vars: Vec<VarSpec>, cs: Vec<ConstraintSpec>, obj: Option<(u32, bool)>) -> CpModel {
        CpModel {
            vars,
            constraints: cs,
            objective: obj.map(|(var, minimize)| ObjectiveSpec { var, minimize }),
            search: SearchSpec::default(),
        }
    }
    fn solve(m: &CpModel) -> SolveResult {
        let mut b = NativeBackend::new();
        b.load_model(m).unwrap();
        b.solve(&SolveConfig::default()).unwrap()
    }

    #[test]
    fn limits_reject_before_building() {
        // 200 vars of width 2^24 = 3.3e9 bits.
        let big = m(vec![v(0, (1 << 24) - 1); 200], vec![], None);
        assert!(matches!(
            NativeBackend::new().load_model(&big),
            Err(BridgeError::ResourceLimit(_))
        ));
        // 3 such vars (50M bits) fit under 2^26.
        assert!(NativeBackend::new()
            .load_model(&m(vec![v(0, (1 << 24) - 1); 3], vec![], None))
            .is_ok());
        let lim = ModelLimits {
            max_vars: 2,
            ..ModelLimits::default()
        };
        let r =
            NativeBackend::new()
                .with_limits(lim)
                .load_model(&m(vec![v(0, 1); 3], vec![], None));
        assert!(matches!(r, Err(BridgeError::ResourceLimit(_))));
        let lim = ModelLimits {
            max_table_tuples: 2,
            ..ModelLimits::default()
        };
        let t = ConstraintSpec {
            kind: "Table".into(),
            vars: vec![0],
            params: vec![0, 1, 0],
        };
        let r = NativeBackend::new()
            .with_limits(lim)
            .load_model(&m(vec![v(0, 1)], vec![t], None));
        assert!(matches!(r, Err(BridgeError::ResourceLimit(_))));
        // Régin's value graph is budgeted: 4 vars of width 2^22 under one
        // AllDifferent [1] (309 bytes of JSON would otherwise take 2 GB), but [0] is fine.
        let wide = |lvl: i64| {
            let vs = (0..4).map(|k| v(k << 22, ((k + 1) << 22) - 1)).collect();
            let c = ConstraintSpec {
                kind: "AllDifferent".into(),
                vars: vec![0, 1, 2, 3],
                params: vec![lvl],
            };
            NativeBackend::new().load_model(&m(vs, vec![c], None))
        };
        assert!(matches!(wide(1), Err(BridgeError::ResourceLimit(_))));
        assert!(wide(0).is_ok());
        // Several copies add up; a wide span with narrow domains counts the domains.
        let narrow = (0..4)
            .map(|k| v(k << 30, (k << 30) + 9))
            .collect::<Vec<_>>();
        let c = ConstraintSpec {
            kind: "AllDifferent".into(),
            vars: vec![0, 1, 2, 3],
            params: vec![1],
        };
        assert!(NativeBackend::new()
            .load_model(&m(narrow, vec![c.clone(); 1000], None))
            .is_ok());
        let lim = ModelLimits {
            max_gac_alldiff_values: 79,
            ..ModelLimits::default()
        };
        let r = NativeBackend::new().with_limits(lim).load_model(&m(
            (0..4).map(|_| v(0, 9)).collect(),
            vec![c.clone(); 8],
            None,
        ));
        assert!(
            matches!(r, Err(BridgeError::ResourceLimit(_))),
            "8 x 10 > 79"
        );
        // Helper variables count: an Element array of 2^26+ constants.
        let lim = ModelLimits {
            max_total_domain_bits: 10,
            ..ModelLimits::default()
        };
        let e = ConstraintSpec {
            kind: "Element".into(),
            vars: vec![0, 1],
            params: vec![1; 20],
        };
        let r = NativeBackend::new().with_limits(lim).load_model(&m(
            vec![v(0, 1), v(0, 1)],
            vec![e],
            None,
        ));
        assert!(matches!(r, Err(BridgeError::ResourceLimit(_))));
    }

    #[test]
    fn sliding_count_bounds_are_clamped() {
        let s = |lo: i64, hi: i64| ConstraintSpec {
            kind: "SlidingSequence".into(),
            vars: vec![0, 1, 2],
            params: vec![2, lo, hi, 1],
        };
        let vs = vec![v(0, 1); 3];
        // [-5, i64::MAX] clamps to [0, 2]: trivially satisfiable.
        assert_eq!(
            solve(&m(vs.clone(), vec![s(-5, i64::MAX)], None)).status,
            SolveStatus::Sat
        );
        // [-5, 0] -> [0, 0]: no 1 in any window.
        let r = solve(&m(vs.clone(), vec![s(-5, 0)], None));
        let sol = r.solution.unwrap();
        assert!((0..3).all(|i| sol[&VarId(i)] == 0));
        // [3, 9] -> [3, 2]: empty -> Unsat, not an error.
        assert_eq!(
            solve(&m(vs.clone(), vec![s(3, 9)], None)).status,
            SolveStatus::Unsat
        );
        // [-9, -1] -> [0, -1]: empty -> Unsat.
        assert_eq!(
            solve(&m(vs, vec![s(-9, -1)], None)).status,
            SolveStatus::Unsat
        );
    }

    #[test]
    fn maximize_with_min_bound_i64_min() {
        let r = solve(&m(
            vec![v(i64::MIN, i64::MIN + 3)],
            vec![],
            Some((0, false)),
        ));
        assert_eq!(r.status, SolveStatus::Sat);
        assert_eq!(r.objective_value, Some(i64::MIN + 3));
        let r = solve(&m(
            vec![v(i64::MAX - 3, i64::MAX)],
            vec![],
            Some((0, false)),
        ));
        assert_eq!(r.objective_value, Some(i64::MAX));
        let r = solve(&m(vec![v(-3, 5)], vec![], Some((0, false))));
        assert_eq!(r.objective_value, Some(5));
    }

    #[test]
    fn table_propagation_is_ac_with_repeats_and_sparse_domains() {
        let t = ConstraintSpec {
            kind: "Table".into(),
            vars: vec![0, 1],
            params: vec![1, 10, 3, 30, 5, 50, -4, 7],
        };
        let r = solve(&m(vec![v(0, 6), v(0, 60)], vec![t], Some((1, true))));
        assert_eq!(r.objective_value, Some(10));
        let t = ConstraintSpec {
            kind: "Table".into(),
            vars: vec![0, 0],
            params: vec![1, 2, 3, 3],
        };
        let r = solve(&m(vec![v(0, 3)], vec![t], None));
        assert_eq!(r.solution.unwrap()[&VarId(0)], 3);
    }

    /// `ModelLimits` charges width: sound because every model variable (and
    /// helper) is a range, hence a Bitset.
    #[test]
    fn model_variables_are_bitset_ranges() {
        let el = ConstraintSpec {
            kind: "Element".into(),
            vars: vec![0, 1],
            params: vec![-(1 << 40), 1 << 40],
        };
        let loaded = load(
            &m(
                vec![v(0, 1), v(-(1 << 40), 1 << 40)],
                vec![el],
                Some((1, false)),
            ),
            &ModelLimits::UNLIMITED,
        );
        // Width 2^41 + 1 exceeds MAX_DOMAIN_WIDTH: rejected, never Discrete.
        assert!(matches!(loaded, Err(BridgeError::InvalidModel(_))));
        let el = ConstraintSpec {
            kind: "Element".into(),
            vars: vec![0, 1],
            params: vec![-(1 << 40), 1 << 40],
        };
        let loaded = load(
            &m(vec![v(0, 1), v(-5, 1000)], vec![el], Some((1, false))),
            &ModelLimits::default(),
        )
        .unwrap();
        for x in loaded.solver.store().int_vars() {
            assert_eq!(x.domain().storage(), yanju_core::DomainStorage::Bitset);
        }
    }

    /// `Table` on Discrete domains whose values span the whole `i64`
    /// range: GAC result and solutions match the tuples restricted to the
    /// domains (brute force), and equal the same model on Bitset domains
    /// after a monotone relabelling to small values.
    #[test]
    fn table_on_discrete_domains_matches_brute_force() {
        use yanju_core::DomainStorage;
        let big = [i64::MIN, -(1 << 50), -1, 0, 7, 1 << 50, i64::MAX];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        for case in 0..200 {
            let arity = 2 + next(2);
            let doms: Vec<Vec<usize>> = (0..arity)
                .map(|_| {
                    let mut d: Vec<usize> = (0..1 + next(5)).map(|_| next(big.len())).collect();
                    d.sort_unstable();
                    d.dedup();
                    d
                })
                .collect();
            let tuples: Vec<Vec<usize>> = (0..next(8))
                .map(|_| (0..arity).map(|_| next(big.len())).collect())
                .collect();
            // Same model twice: real wide values (Discrete), and the ranks
            // 0..7 (Bitset). Table semantics only depend on value identity.
            let run = |map: &dyn Fn(usize) -> i64, storage: DomainStorage| {
                let mut s = Solver::<SM>::new();
                let xs: Vec<VarId> = doms
                    .iter()
                    .map(|d| {
                        let vals: Vec<i64> = d.iter().map(|&k| map(k)).collect();
                        let dom = Domain::try_from_values_with_storage(&vals, storage).unwrap();
                        s.add_int_var(dom)
                    })
                    .collect();
                let ts: Vec<Vec<i64>> = tuples
                    .iter()
                    .map(|t| t.iter().map(|&k| map(k)).collect())
                    .collect();
                let t = Table::new(PropId(0), xs.clone(), &ts, s.state_manager_mut());
                s.add_constraint(t);
                let mut sols: Vec<Vec<i64>> = Vec::new();
                s.solve_all(|a| sols.push(xs.iter().map(|x| a[x]).collect()));
                sols.sort();
                sols.dedup();
                sols
            };
            let wide = run(&|k| big[k], DomainStorage::Discrete);
            let small = run(&|k| k as i64, DomainStorage::Bitset);
            let mut brute: Vec<Vec<i64>> = tuples
                .iter()
                .filter(|t| t.iter().zip(&doms).all(|(k, d)| d.contains(k)))
                .map(|t| t.iter().map(|&k| big[k]).collect())
                .collect();
            brute.sort();
            brute.dedup();
            assert_eq!(wide, brute, "case {case}");
            let relabelled: Vec<Vec<i64>> = small
                .iter()
                .map(|t| t.iter().map(|&k| big[k as usize]).collect())
                .collect();
            assert_eq!(wide, relabelled, "case {case}");
        }
    }
}

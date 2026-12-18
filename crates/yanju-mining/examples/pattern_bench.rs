// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Pattern-variable models against native-variable ones (the benchmarks of
//! the PatternVar study, modelled on the `MiningBench` of MaxiCP,
//! <https://github.com/aia-uclouvain/maxicp>). Every arm with the
//! static order uses the same item order (ascending support), exclude
//! first, so their node counts coincide when the filtering is the same.
//!
//! ```text
//! cargo run --release -p yanju-mining --example pattern_bench -- FILE FRACTION [RUNS] [frequent|closed|sequence|timed [MINSPAN MAXSPAN MINGAP MAXGAP]|episode L [MINSPAN MAXSPAN MINGAP MAXGAP]]
//! ```
//! `FILE`: one transaction per line, space-separated item ids >= 1; for
//! `sequence`, an SPMF sequence file.
//!
//! * `frequent`: NV `Fim`; NV `CoverSize` + `sup >= θ`; PV support
//!   view + `sup >= θ`; PV `MinSupport`; PV `MinSupport` with the
//!   min-extension-support selector.
//! * `closed`: PV `MinSupport` + `ClosedItemset` (shared kernel);
//!   NV `ClosedFim` (fused); NV `CoverSize` + `Closure` (duplicated kernel).
//! * `sequence`: NV `Ppic`, `Ppdc`, `PpMixed` (positional variables up to
//!   the longest sequence, default branching); PV `SequencePatternVar` +
//!   `MinSupport` with the largest-extension-support and smallest-symbol
//!   selectors. The PV counts include the empty pattern (one more solution).
//! * `episode L [MINSPAN MAXSPAN MINGAP MAXGAP]`: NV `EpisodeSupport(T)`
//!   against the episode PV on a `name time` event file (FRACTION of the
//!   number of events).
//! * `timed`: NV `PpicT` against the time-constrained PV variable, with the
//!   given time options (positions as times for untimed files).

use std::time::Instant;
use yanju_core::variables::Variable;
use yanju_core::{
    BranchingHeuristic, Decision, DecisionKind, Domain, SearchControl, Solver, StateManager,
    TrailingStateManager, VarId,
};
use yanju_mining::data::{Format, SequenceDb, TransactionDb};
use yanju_mining::pattern::{
    add_episode_var, add_itemset_var, add_sequence_var, add_support_var, add_timed_episode_var,
    add_timed_sequence_var, post_closed_itemset, post_min_support, post_sequence_length,
    ItemsetPatternVar, PatternBranching, Selector, SequencePatternVar,
};
use yanju_mining::{fem, fim, spm};

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

/// Static order on 0/1 item variables, value 0 first.
struct Order(Vec<VarId>);

impl<St: StateManager> BranchingHeuristic<St> for Order {
    fn next_decision(
        &mut self,
        vars: &yanju_core::variables::VariableStore<St>,
        _sm: &St,
    ) -> Option<Decision> {
        self.0
            .iter()
            .map(|&v| vars.get_int_var(v))
            .find(|x| !x.is_fixed())
            .map(|x| Decision {
                var_id: x.id(),
                value: x.min(),
                kind: DecisionKind::Assign,
            })
    }
}

#[derive(Clone, Copy)]
enum Arm {
    NvFim,
    NvCoverSize,
    PvSupportView,
    PvMinSupport,
    PvMinExt,
    PvClosed,
    NvClosedFused,
    NvClosedDup,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::NvFim => "nv Fim",
            Arm::NvCoverSize => "nv CoverSize",
            Arm::PvSupportView => "pv support view",
            Arm::PvMinSupport => "pv MinSupport",
            Arm::PvMinExt => "pv min-ext-sup",
            Arm::PvClosed => "pv closed (shared)",
            Arm::NvClosedFused => "nv ClosedFim (fused)",
            Arm::NvClosedDup => "nv CoverSize+Closure (dup)",
        }
    }
}

fn run(arm: Arm, db: &TransactionDb, minsup: usize) -> (u64, u64) {
    let mut s = Solver::<S>::new();
    let nv = |s: &mut Solver<S>| -> Vec<VarId> { fim::add_item_vars(s, db) };
    match arm {
        Arm::NvFim | Arm::NvCoverSize | Arm::NvClosedFused | Arm::NvClosedDup => {
            let items = nv(&mut s);
            match arm {
                Arm::NvFim => {
                    fim::post_fim(&mut s, &items, minsup, db).unwrap();
                }
                Arm::NvClosedFused => {
                    fim::post_closed_fim(&mut s, &items, minsup, db).unwrap();
                }
                _ => {
                    let hi = db.n_trans().max(minsup) as i64;
                    let sup = s.add_int_var(Domain::from_range(minsup as i64, hi));
                    fim::post_cover_size(&mut s, &items, sup, db).unwrap();
                    if let Arm::NvClosedDup = arm {
                        fim::post_closure(&mut s, &items, db).unwrap();
                    }
                }
            }
            // Epsilon's variable is fixed: the order may list it.
            s.set_branching(Order(fim::support_order_vars(&items, db)));
        }
        _ => {
            let x = add_itemset_var(&mut s, db);
            match arm {
                Arm::PvSupportView => {
                    let sup = add_support_var::<S, P>(&mut s, x);
                    let (sm, store) = s.parts_mut();
                    let _ = store.get_int_var_mut(sup).update_min(minsup as i64, sm);
                }
                Arm::PvClosed => {
                    post_min_support::<S, P>(&mut s, x, minsup);
                    post_closed_itemset(&mut s, x);
                }
                _ => post_min_support::<S, P>(&mut s, x, minsup),
            }
            let sel = match arm {
                Arm::PvMinExt => Selector::MinExtensionSupport,
                _ => Selector::Static(fim::support_order(db)),
            };
            s.set_branching(PatternBranching::<P>::new(x, sel).refute_first());
        }
    }
    let r = s.solve_all_with(|_| SearchControl::Continue);
    (r.stats.solutions_found, r.stats.nodes)
}

#[derive(Clone, Copy)]
enum SeqArm {
    NvPpic,
    NvPpdc,
    NvPpMixed,
    PvMaxExt,
    PvSmallest,
    NvPpicT,
    PvTimed,
}

impl SeqArm {
    fn name(self) -> &'static str {
        match self {
            SeqArm::NvPpic => "nv Ppic",
            SeqArm::NvPpdc => "nv Ppdc",
            SeqArm::NvPpMixed => "nv PpMixed",
            SeqArm::PvMaxExt => "pv max-ext-sup",
            SeqArm::PvSmallest => "pv smallest",
            SeqArm::NvPpicT => "nv PpicT",
            SeqArm::PvTimed => "pv timed max-ext-sup",
        }
    }
}

fn run_seq(arm: SeqArm, db: &SequenceDb, minsup: usize, o: spm::TimeOptions) -> (u64, u64) {
    let mut s = Solver::<S>::new();
    let l = db.len_seq_max().max(1);
    match arm {
        SeqArm::NvPpic => drop(spm::post_ppic(&mut s, l, minsup, db)),
        SeqArm::NvPpdc => drop(spm::post_ppdc(&mut s, l, minsup, db)),
        SeqArm::NvPpMixed => drop(spm::post_ppmixed(&mut s, l, minsup, db)),
        SeqArm::NvPpicT => drop(spm::post_ppict(&mut s, l, minsup, db, o).unwrap()),
        SeqArm::PvTimed => {
            type Q = SequencePatternVar<S>;
            let x = add_timed_sequence_var(&mut s, db, o).unwrap();
            post_min_support::<S, Q>(&mut s, x, minsup);
            s.set_branching(PatternBranching::<Q>::new(x, Selector::MaxExtensionSupport));
        }
        SeqArm::PvMaxExt | SeqArm::PvSmallest => {
            type Q = SequencePatternVar<S>;
            let x = add_sequence_var(&mut s, db);
            post_min_support::<S, Q>(&mut s, x, minsup);
            let sel = match arm {
                SeqArm::PvMaxExt => Selector::MaxExtensionSupport,
                _ => Selector::Smallest,
            };
            s.set_branching(PatternBranching::<Q>::new(x, sel));
        }
    }
    let r = s.solve_all_with(|_| SearchControl::Continue);
    (r.stats.solutions_found, r.stats.nodes)
}

fn median_ms(runs: usize, mut f: impl FnMut() -> (u64, u64)) -> (f64, (u64, u64)) {
    let _ = f(); // warm-up
    let mut times = Vec::new();
    let mut out = (0, 0);
    for _ in 0..runs {
        let t = Instant::now();
        out = f();
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], out)
}

/// `episode L [MINSPAN MAXSPAN MINGAP MAXGAP]`: NV `EpisodeSupport(T)`
/// against the episode PV (length at most `L`, time-constrained when the
/// options are given) on a `name time` event file; the minimum support is
/// `FRACTION` of the number of events.
fn bench_episodes(args: &[String], frac: f64, runs: usize) {
    let seq = Format::LongSequenceTime
        .read_path(&args[1])
        .and_then(|d| d.into_events())
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        });
    let l: usize = args.get(5).map_or(5, |v| v.parse().expect("L"));
    let o = (args.len() > 9).then(|| {
        let num = |k: usize| args[k].parse::<u64>().expect("time option");
        spm::TimeOptions::new(num(6), num(7), num(8), num(9))
    });
    let minsup = ((frac * seq.len() as f64).ceil() as usize).max(1);
    println!(
        "{} events, {} symbols, minsup {minsup}, L {l}, {o:?}",
        seq.len(),
        seq.n_items() - 1
    );
    for pv in [false, true] {
        let (t, (sols, nodes)) = median_ms(runs, || {
            let mut s = Solver::<S>::new();
            if pv {
                type Q = SequencePatternVar<S>;
                let x = match o {
                    Some(o) => add_timed_episode_var(&mut s, &seq, o),
                    None => add_episode_var(&mut s, &seq),
                };
                post_min_support::<S, Q>(&mut s, x, minsup);
                post_sequence_length(&mut s, x, 0, l);
                s.set_branching(PatternBranching::<Q>::new(x, Selector::MaxExtensionSupport));
            } else {
                match o {
                    Some(o) => drop(fem::post_episode_support_t(&mut s, l, minsup, &seq, o)),
                    None => drop(fem::post_episode_support(&mut s, l, minsup, &seq)),
                }
            }
            let r = s.solve_all_with(|_| SearchControl::Continue);
            (r.stats.solutions_found, r.stats.nodes)
        });
        let name = if pv {
            "pv episode max-ext-sup"
        } else {
            "nv EpisodeSupport(T)"
        };
        println!("{name:<28} {t:>9.1} ms  solutions {sols:>9}  nodes {nodes:>9}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: pattern_bench FILE FRACTION [RUNS] [frequent|closed]");
        std::process::exit(2);
    }
    let frac: f64 = args[2].parse().expect("FRACTION");
    let runs: usize = args.get(3).map_or(3, |r| r.parse().expect("RUNS"));
    let mode = args.get(4).map_or("frequent", String::as_str);
    if mode == "episode" {
        return bench_episodes(&args, frac, runs);
    }
    if mode == "sequence" || mode == "timed" {
        let db = Format::Spmf
            .read_path(&args[1])
            .and_then(|d| d.into_sequences())
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
        let minsup = ((frac * db.n_seqs() as f64).ceil() as usize).max(1);
        println!(
            "{} sequences, {} symbols, longest {}, minsup {minsup}",
            db.n_seqs(),
            db.n_items() - 1,
            db.len_seq_max()
        );
        // timed: MINSPAN MAXSPAN MINGAP MAXGAP after the mode (times are
        // the positions when the file has none).
        let num = |k: usize, d: u64| args.get(k).map_or(d, |v| v.parse().expect("time option"));
        let o = spm::TimeOptions::new(num(5, 0), num(6, u64::MAX), num(7, 0), num(8, u64::MAX));
        if mode == "timed" {
            println!("{o:?}");
        }
        let arms: &[SeqArm] = if mode == "timed" {
            &[SeqArm::NvPpicT, SeqArm::PvTimed]
        } else {
            &[
                SeqArm::NvPpic,
                SeqArm::NvPpdc,
                SeqArm::NvPpMixed,
                SeqArm::PvMaxExt,
                SeqArm::PvSmallest,
            ]
        };
        for &arm in arms {
            let (t, (sols, nodes)) = median_ms(runs, || run_seq(arm, &db, minsup, o));
            println!(
                "{:<28} {t:>9.1} ms  solutions {sols:>9}  nodes {nodes:>9}",
                arm.name()
            );
        }
        return;
    }
    let db = Format::Tdb
        .read_path(&args[1])
        .and_then(|d| d.into_transactions())
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        });
    let arms: &[Arm] = match mode {
        "frequent" => &[
            Arm::NvFim,
            Arm::NvCoverSize,
            Arm::PvSupportView,
            Arm::PvMinSupport,
            Arm::PvMinExt,
        ],
        "closed" => &[Arm::PvClosed, Arm::NvClosedFused, Arm::NvClosedDup],
        m => {
            eprintln!("unknown mode {m}");
            std::process::exit(2)
        }
    };
    let minsup = ((frac * db.n_trans() as f64).ceil() as usize).max(1);
    println!(
        "{} transactions, {} items, minsup {minsup}",
        db.n_trans(),
        db.n_items() - 1
    );
    for &arm in arms {
        let (t, (sols, nodes)) = median_ms(runs, || run(arm, &db, minsup));
        println!(
            "{:<28} {t:>9.1} ms  solutions {sols:>9}  nodes {nodes:>9}",
            arm.name()
        );
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! One-call miners built on the constraint modules: [`FimMiner`]
//! (frequent / closed itemsets), [`DiscriminativeMiner`] (top-1 itemset by a
//! discriminative score), [`SpmMiner`] (sequential patterns), [`EpisodeMiner`]
//! (frequent episodes) and [`mine_file`].
//!
//! Every miner builds a model, enumerates its solutions with
//! [`Solver::solve_all_with`] (no per-solution allocation besides the
//! pattern), honours a time limit and a pattern limit, and reports what
//! happened in [`MiningStats`]. The `mine` methods use the
//! [`TrailingStateManager`]; `mine_with::<S>` takes any state manager.
//!
//! ```
//! use yanju_mining::api::{FimConfig, FimMiner, Support};
//! use yanju_mining::data::TransactionDb;
//!
//! let db = TransactionDb::new(vec![vec![1, 2], vec![1, 3], vec![1, 2, 3]]).unwrap();
//! let cfg = FimConfig { minsup: Support::Absolute(2), ..FimConfig::default() };
//! let r = FimMiner::new(cfg).mine(&db).unwrap();
//! assert_eq!(r.patterns.len(), 5); // 1, 2, 3, 1 2, 1 3
//! ```

use crate::data::{EventSequence, Format, SequenceDb, TransactionDb, Vocabulary};
use crate::fem::{self, support as episode_support, support_with_time as episode_support_t};
use crate::fim::{self, Chi2, Fisher, Gini, InfGain, ItemsetModel, Scaled, ZdcFunction};
use crate::spm::{self, support as seq_support, support_with_time as seq_support_t};
use crate::MiningError;
use std::path::Path;
use std::time::{Duration, Instant};
use yanju_core::variables::VariableStore;
use yanju_core::{
    Domain, SearchControl, SolveConfig, SolveStatus, Solver, StateManager, TrailingStateManager,
    VarId,
};
use yanju_propagators::WeightedSum;
use yanju_search::{StaticOrder, ValueOrder};

pub use crate::spm::TimeOptions;

/// Minimum support: a count or a fraction of the transactions / sequences /
/// events (rounded up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Support {
    Absolute(usize),
    Relative(f64),
}

impl Support {
    /// The absolute threshold for a database of `total` units.
    pub fn resolve(self, total: usize) -> usize {
        match self {
            Support::Absolute(n) => n,
            Support::Relative(f) if f.is_nan() || f <= 0.0 => 0,
            Support::Relative(f) => (f * total as f64).ceil() as usize,
        }
    }
}

/// A mined pattern: item ids (of the database mined) and its support.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pattern {
    pub items: Vec<u32>,
    pub support: usize,
}

impl Pattern {
    /// `name name ... #SUP: n` with item names from `vocab`.
    pub fn display(&self, vocab: &Vocabulary) -> String {
        format!(
            "{} #SUP: {}",
            vocab.pattern_to_string(&self.items, " "),
            self.support
        )
    }
}

/// What a run did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MiningStats {
    pub nodes: u64,
    pub failures: u64,
    pub time: Duration,
    /// The time limit was reached: the pattern set may be incomplete.
    /// Conservative: a run that finished exhaustively just after the limit
    /// is flagged too.
    pub timed_out: bool,
    /// More than `max_patterns` patterns exist: the set was cut.
    pub truncated: bool,
}

/// Patterns (in discovery order) and statistics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MiningResult {
    pub patterns: Vec<Pattern>,
    pub stats: MiningStats,
}

impl MiningResult {
    /// True when the pattern set is exhaustive (no time-out, no truncation).
    pub fn complete(&self) -> bool {
        !self.stats.timed_out && !self.stats.truncated
    }
}

/// Limits shared by every miner.
#[derive(Clone, Copy)]
struct Limits {
    max_patterns: Option<usize>,
    time_limit: Option<Duration>,
}

fn solve_config(time_limit: Option<Duration>) -> SolveConfig {
    SolveConfig {
        time_limit_ms: time_limit.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
        ..SolveConfig::default()
    }
}

/// Branch on `order` and collect `decode(store)` for each solution, up to
/// `max_patterns + 1` of them (the extra one only flags truncation).
fn run<S: StateManager + Default, T>(
    mut solver: Solver<S>,
    order: Vec<VarId>,
    lim: Limits,
    decode: impl Fn(&VariableStore<S>) -> T,
) -> (Vec<T>, MiningStats) {
    solver.set_config(solve_config(lim.time_limit));
    solver.set_branching(StaticOrder::new(order, ValueOrder::Min));
    let cap = lim.max_patterns.map_or(usize::MAX, |m| m.saturating_add(1));
    let mut out = Vec::new();
    let start = Instant::now();
    let r = solver.solve_all_with(|store| {
        out.push(decode(store));
        if out.len() >= cap {
            SearchControl::Stop
        } else {
            SearchControl::Continue
        }
    });
    let time = start.elapsed();
    let truncated = out.len() >= cap;
    if truncated {
        out.truncate(cap - 1);
    }
    // `solve_all*` reports `Sat` once a solution is found, even when the time
    // limit stopped it: also count reaching the limit (conservative — an
    // exhaustive run ending just after the limit is flagged too).
    let timed_out = !truncated
        && (r.status == SolveStatus::Timeout || lim.time_limit.is_some_and(|d| time >= d));
    let stats = MiningStats {
        nodes: r.stats.nodes,
        failures: r.stats.backtracks,
        time,
        timed_out,
        truncated,
    };
    (out, stats)
}

// ---- frequent / closed itemsets ----

/// Configuration of [`FimMiner`].
#[derive(Clone, Debug)]
pub struct FimConfig {
    pub minsup: Support,
    /// Closed itemsets only (`CoverClosure` instead of `CoverSize`).
    pub closed: bool,
    pub min_len: Option<usize>,
    pub max_len: Option<usize>,
    pub max_patterns: Option<usize>,
    pub time_limit: Option<Duration>,
    /// Items are tried absent first, so with many items the first pattern
    /// is found deep in the search: `max_patterns` bounds the output, not the
    /// time to the first pattern (use `time_limit` for that). With minsup 0
    /// every item id is kept (itemsets of absent items qualify), so memory
    /// and time then follow the largest id.
    ///
    /// Mine on the `filter_infrequent` + reindexed database and translate
    /// the patterns back (same result, smaller model).
    pub filter_infrequent: bool,
    /// Report the empty itemset (when it qualifies).
    pub include_empty: bool,
}

impl Default for FimConfig {
    fn default() -> Self {
        FimConfig {
            minsup: Support::Relative(0.5),
            closed: false,
            min_len: None,
            max_len: None,
            max_patterns: None,
            time_limit: None,
            filter_infrequent: true,
            include_empty: false,
        }
    }
}

/// Frequent (or closed frequent) itemset miner.
#[derive(Clone, Debug, Default)]
pub struct FimMiner {
    pub config: FimConfig,
}

impl FimMiner {
    pub fn new(config: FimConfig) -> Self {
        FimMiner { config }
    }

    pub fn mine(&self, db: &TransactionDb) -> Result<MiningResult, MiningError> {
        self.mine_with::<TrailingStateManager>(db)
    }

    pub fn mine_with<S: StateManager + Default>(
        &self,
        db: &TransactionDb,
    ) -> Result<MiningResult, MiningError> {
        let c = &self.config;
        let minsup = c.minsup.resolve(db.n_trans());
        if minsup > db.n_trans() {
            return Ok(MiningResult::default());
        }
        // Always renumber densely (filtering out the infrequent items, or
        // only the absent ones), so the model scales with the items used.
        // With minsup 0, itemsets of absent items qualify: keep every id.
        let (work, reindex) = if c.filter_infrequent {
            let (d, r) = db.filter_infrequent(minsup);
            (d, Some(r))
        } else if minsup >= 1 {
            let (d, r) = db.compact(false);
            (d, Some(r))
        } else {
            (db.clone(), None)
        };
        let n_real = work.n_items().saturating_sub(1);
        let lo = c.min_len.unwrap_or(0).max(usize::from(!c.include_empty));
        let hi = c.max_len.unwrap_or(n_real).min(n_real);
        if lo > hi {
            return Ok(MiningResult::default());
        }
        let mut solver = Solver::<S>::new();
        let model = if c.closed {
            ItemsetModel::cover_closure(&mut solver, &work, minsup, work.n_trans())?
        } else {
            ItemsetModel::cover_size(&mut solver, &work, minsup, work.n_trans())?
        };
        let mut order = model.branching_order(&work);
        order.extend(model.support());
        if lo > 0 || hi < n_real {
            // len = number of selected items, bounded to lo..=hi.
            let len = solver.add_int_var(Domain::from_range(lo as i64, hi as i64));
            let mut vars: Vec<VarId> = model.items()[1..].to_vec();
            let mut w = vec![1; vars.len()];
            vars.push(len);
            w.push(-1);
            let id = solver.next_prop_id();
            solver.add_constraint(WeightedSum::new(id, vars, w, 0));
            order.push(len);
        }
        let lim = Limits {
            max_patterns: c.max_patterns,
            time_limit: c.time_limit,
        };
        let (mut patterns, stats) = run(solver, order, lim, |store| Pattern {
            items: model.itemset(store),
            support: model.support_value(store).unwrap_or(0),
        });
        if let Some(re) = reindex {
            for p in &mut patterns {
                p.items = re.translate_back(&p.items).expect("valid reindexed item");
            }
        }
        Ok(MiningResult { patterns, stats })
    }
}

// ---- discriminative top-1 ----

/// Discriminative score of [`DiscriminativeMiner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZdcKind {
    Chi2,
    InfGain,
    Gini,
    Fisher,
}

impl ZdcFunction for ZdcKind {
    fn eval(&self, p: i64, n: i64, np: i64, nn: i64) -> f64 {
        match self {
            ZdcKind::Chi2 => Chi2.eval(p, n, np, nn),
            ZdcKind::InfGain => InfGain.eval(p, n, np, nn),
            ZdcKind::Gini => Gini.eval(p, n, np, nn),
            ZdcKind::Fisher => Fisher.eval(p, n, np, nn),
        }
    }
}

/// Configuration of [`DiscriminativeMiner`].
#[derive(Clone, Debug)]
pub struct DiscriminativeConfig {
    pub score: ZdcKind,
    /// The score is optimised as `floor(scale * score)`: sets the precision.
    pub scale: f64,
    pub time_limit: Option<Duration>,
}

impl Default for DiscriminativeConfig {
    fn default() -> Self {
        DiscriminativeConfig {
            score: ZdcKind::Chi2,
            scale: 1000.0,
            time_limit: None,
        }
    }
}

/// Best itemset: `p` positive and `n` negative transactions covered, and its
/// (unscaled) score.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscriminativePattern {
    pub items: Vec<u32>,
    pub p: usize,
    pub n: usize,
    pub score: f64,
}

/// Result of [`DiscriminativeMiner::mine`].
#[derive(Clone, Debug, PartialEq)]
pub struct DiscriminativeResult {
    /// `None` when no itemset has a positive score.
    pub best: Option<DiscriminativePattern>,
    pub stats: MiningStats,
}

/// Top-1 itemset by discriminative score between the transactions labelled 1
/// (positive) and 0 (negative). Perfect separation has an infinite Fisher
/// score, which is outside the score domain: such itemsets are not reported
/// with [`ZdcKind::Fisher`].
#[derive(Clone, Debug, Default)]
pub struct DiscriminativeMiner {
    pub config: DiscriminativeConfig,
}

impl DiscriminativeMiner {
    pub fn new(config: DiscriminativeConfig) -> Self {
        DiscriminativeMiner { config }
    }

    pub fn mine(&self, db: &TransactionDb) -> Result<DiscriminativeResult, MiningError> {
        self.mine_with::<TrailingStateManager>(db)
    }

    pub fn mine_with<S: StateManager + Default>(
        &self,
        db: &TransactionDb,
    ) -> Result<DiscriminativeResult, MiningError> {
        let c = &self.config;
        // Dense ids (one absent item kept: itemsets with p = n = 0 stay possible).
        let (db, reindex) = db.compact(true);
        let db = &db;
        let (pos, neg) = db.split_by_label()?;
        let (np, nn) = (pos.n_trans(), neg.n_trans());
        let f = Scaled {
            f: c.score,
            scale: c.scale,
        };
        let top = score_upper_bound(&f, np, nn);
        let mut s = Solver::<S>::new();
        let items = fim::add_item_vars(&mut s, db);
        let p = s.add_int_var(Domain::from_range(0, np as i64));
        let n = s.add_int_var(Domain::from_range(0, nn as i64));
        let score = s.add_int_var(Domain::from_range(0, top));
        let neg_score = s.add_int_var(Domain::from_range(-top, 0));
        fim::post_cover_size(&mut s, &items, p, &pos)?;
        fim::post_cover_size(&mut s, &items, n, &neg)?;
        fim::post_zdc(&mut s, p, n, np, nn, f, score)?;
        let id = s.next_prop_id();
        s.add_constraint(WeightedSum::new(id, vec![score, neg_score], vec![1, 1], 0));
        let mut order = fim::support_order_vars(&items, db);
        order.extend([p, n, score, neg_score]);
        s.set_branching(StaticOrder::new(order, ValueOrder::Min));
        s.set_config(solve_config(c.time_limit));
        let start = Instant::now();
        let r = s.minimize(neg_score);
        let time = start.elapsed();
        let stats = MiningStats {
            nodes: r.stats.nodes,
            failures: r.stats.backtracks,
            time,
            timed_out: r.status == SolveStatus::Timeout || c.time_limit.is_some_and(|d| time >= d),
            truncated: false,
        };
        let best = match (&r.solution, r.objective_value) {
            (Some(a), Some(obj)) if obj < 0 => {
                let found: Vec<u32> = (1..items.len())
                    .filter(|&i| a.get(&items[i]) == Some(&1))
                    .map(|i| reindex.to_old(i as u32).expect("valid reindexed item"))
                    .collect();
                let (pv, nv) = (a[&p] as usize, a[&n] as usize);
                Some(DiscriminativePattern {
                    items: found,
                    p: pv,
                    n: nv,
                    score: c.score.eval(pv as i64, nv as i64, np as i64, nn as i64),
                })
            }
            _ => None,
        };
        Ok(DiscriminativeResult { best, stats })
    }
}

/// Largest finite `floor(f(p, n))` over `0..=np × 0..=nn`, at least 0. The
/// score is zero-diagonal convex, so the maximum lies on the border of the
/// box: scanned in O(np + nn) (non-finite values, e.g. Fisher's, skipped).
fn score_upper_bound(f: &impl ZdcFunction, np: usize, nn: usize) -> i64 {
    let border = (0..=np)
        .flat_map(|p| [(p, 0), (p, nn)])
        .chain((0..=nn).flat_map(|n| [(0, n), (np, n)]));
    border
        .map(|(p, n)| f.eval(p as i64, n as i64, np as i64, nn as i64))
        .filter(|v| v.is_finite())
        .map(|v| v.floor() as i64)
        .max()
        .unwrap_or(0)
        .max(0)
}

// ---- sequential patterns ----

/// Support counting strategy of [`SpmMiner`] (identical results).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SpmAlgorithm {
    #[default]
    Ppic,
    Ppdc,
    PpMixed,
}

/// Configuration of [`SpmMiner`].
#[derive(Clone, Debug)]
pub struct SpmConfig {
    pub minsup: Support,
    /// Longest pattern; `None` = the longest sequence of the database.
    pub max_len: Option<usize>,
    pub algorithm: SpmAlgorithm,
    /// Time constraints (uses `PpicT`; `algorithm` is then ignored).
    pub time: Option<TimeOptions>,
    pub max_patterns: Option<usize>,
    pub time_limit: Option<Duration>,
}

impl Default for SpmConfig {
    fn default() -> Self {
        SpmConfig {
            minsup: Support::Relative(0.5),
            max_len: None,
            algorithm: SpmAlgorithm::Ppic,
            time: None,
            max_patterns: None,
            time_limit: None,
        }
    }
}

/// Frequent sequential pattern miner.
#[derive(Clone, Debug, Default)]
pub struct SpmMiner {
    pub config: SpmConfig,
}

impl SpmMiner {
    pub fn new(config: SpmConfig) -> Self {
        SpmMiner { config }
    }

    pub fn mine(&self, db: &SequenceDb) -> Result<MiningResult, MiningError> {
        self.mine_with::<TrailingStateManager>(db)
    }

    pub fn mine_with<S: StateManager + Default>(
        &self,
        db: &SequenceDb,
    ) -> Result<MiningResult, MiningError> {
        let c = &self.config;
        let minsup = c.minsup.resolve(db.n_seqs()).max(1);
        let max_len = c.max_len.unwrap_or_else(|| db.len_seq_max());
        if max_len == 0 || db.n_seqs() == 0 {
            return Ok(MiningResult::default());
        }
        // Dense ids: the SPM tables scale with the items used.
        let orig = db;
        let (dense, reindex) = db.compact();
        let db = &dense;
        let mut solver = Solver::<S>::new();
        let vars = match (c.time, c.algorithm) {
            (Some(t), _) => spm::post_ppict(&mut solver, max_len, minsup, db, t)?,
            (None, SpmAlgorithm::Ppic) => spm::post_ppic(&mut solver, max_len, minsup, db),
            (None, SpmAlgorithm::Ppdc) => spm::post_ppdc(&mut solver, max_len, minsup, db),
            (None, SpmAlgorithm::PpMixed) => spm::post_ppmixed(&mut solver, max_len, minsup, db),
        };
        let lim = Limits {
            max_patterns: c.max_patterns,
            time_limit: c.time_limit,
        };
        let (found, stats) = run(solver, vars.clone(), lim, |st| spm::decode(st, &vars));
        let patterns = found
            .into_iter()
            .map(|items| {
                let items = reindex
                    .translate_back(&items)
                    .expect("valid reindexed item");
                let support = match &c.time {
                    Some(t) => seq_support_t(orig, &items, t),
                    None => seq_support(orig, &items),
                };
                Pattern { items, support }
            })
            .collect();
        Ok(MiningResult { patterns, stats })
    }
}

// ---- episodes ----

/// Configuration of [`EpisodeMiner`].
#[derive(Clone, Debug)]
pub struct EpisodeConfig {
    /// A fraction is relative to the number of events.
    pub minsup: Support,
    pub max_len: usize,
    /// Time constraints (uses `EpisodeSupportT`).
    pub time: Option<TimeOptions>,
    pub max_patterns: Option<usize>,
    pub time_limit: Option<Duration>,
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        EpisodeConfig {
            minsup: Support::Relative(0.1),
            max_len: 5,
            time: None,
            max_patterns: None,
            time_limit: None,
        }
    }
}

/// Frequent episode miner over one long event sequence.
#[derive(Clone, Debug, Default)]
pub struct EpisodeMiner {
    pub config: EpisodeConfig,
}

impl EpisodeMiner {
    pub fn new(config: EpisodeConfig) -> Self {
        EpisodeMiner { config }
    }

    pub fn mine(&self, seq: &EventSequence) -> Result<MiningResult, MiningError> {
        self.mine_with::<TrailingStateManager>(seq)
    }

    pub fn mine_with<S: StateManager + Default>(
        &self,
        seq: &EventSequence,
    ) -> Result<MiningResult, MiningError> {
        let c = &self.config;
        let minsup = c.minsup.resolve(seq.len()).max(1);
        if c.max_len == 0 || seq.is_empty() {
            return Ok(MiningResult::default());
        }
        let orig = seq;
        let (dense, reindex) = seq.compact();
        let seq = &dense;
        let mut solver = Solver::<S>::new();
        let vars = match c.time {
            Some(t) => fem::post_episode_support_t(&mut solver, c.max_len, minsup, seq, t),
            None => fem::post_episode_support(&mut solver, c.max_len, minsup, seq),
        };
        let lim = Limits {
            max_patterns: c.max_patterns,
            time_limit: c.time_limit,
        };
        let (found, stats) = run(solver, vars.clone(), lim, |st| fem::decode(st, &vars));
        let patterns = found
            .into_iter()
            .map(|items| {
                let items = reindex
                    .translate_back(&items)
                    .expect("valid reindexed item");
                let support = match &c.time {
                    Some(t) => episode_support_t(orig, &items, t),
                    None => episode_support(orig, &items),
                };
                Pattern { items, support }
            })
            .collect();
        Ok(MiningResult { patterns, stats })
    }
}

// ---- files ----

/// What [`mine_file`] should do, with its configuration. The file must hold
/// the matching kind of data (transactions, sequences, events).
#[derive(Clone, Debug)]
pub enum Task {
    Fim(FimConfig),
    Spm(SpmConfig),
    Fem(EpisodeConfig),
}

/// Read `path` (format detected with [`Format::detect_path`]) and mine it.
/// Returns the result and the vocabulary to display the patterns.
pub fn mine_file(
    path: impl AsRef<Path>,
    task: Task,
) -> Result<(MiningResult, Vocabulary), MiningError> {
    mine_file_as(path, None, task)
}

/// [`mine_file`] with an explicit `format` (`None`: detect).
pub fn mine_file_as(
    path: impl AsRef<Path>,
    format: Option<Format>,
    task: Task,
) -> Result<(MiningResult, Vocabulary), MiningError> {
    let path = path.as_ref();
    let format = match format {
        Some(f) => f,
        None => Format::detect_path(path)?,
    };
    let ds = format.read_path(path)?;
    match task {
        Task::Fim(c) => {
            let db = ds.into_transactions()?;
            Ok((FimMiner::new(c).mine(&db)?, db.vocabulary().clone()))
        }
        Task::Spm(c) => {
            let db = ds.into_sequences()?;
            Ok((SpmMiner::new(c).mine(&db)?, db.vocabulary().clone()))
        }
        Task::Fem(c) => {
            let db = ds.into_events()?;
            Ok((EpisodeMiner::new(c).mine(&db)?, db.vocabulary().clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The border scan finds the same bound as the full grid.
    #[test]
    fn score_upper_bound_matches_full_grid() {
        for kind in [
            ZdcKind::Chi2,
            ZdcKind::InfGain,
            ZdcKind::Gini,
            ZdcKind::Fisher,
        ] {
            for scale in [1.0, 1000.0] {
                let f = Scaled { f: kind, scale };
                for np in 0..14 {
                    for nn in 0..14 {
                        let grid = (0..=np)
                            .flat_map(|p| (0..=nn).map(move |n| (p, n)))
                            .map(|(p, n)| f.eval(p as i64, n as i64, np as i64, nn as i64))
                            .filter(|v| v.is_finite())
                            .map(|v| v.floor() as i64)
                            .max()
                            .unwrap_or(0)
                            .max(0);
                        assert_eq!(score_upper_bound(&f, np, nn), grid, "{kind:?} {np} {nn}");
                    }
                }
            }
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! The one-call API against brute force on the fixtures.

use std::collections::BTreeSet;
use std::path::PathBuf;
use yanju_core::CopyingStateManager;
use yanju_mining::api::*;
use yanju_mining::data::{EventSequence, Format, SequenceDb, TransactionDb};
use yanju_mining::fem;
use yanju_mining::fim::{Chi2, Fisher, Gini, InfGain, Scaled, ZdcFunction};
use yanju_mining::spm;
mod common;
use common::oracle::sup;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn pasquier() -> TransactionDb {
    Format::Tdb
        .read_path(fixture_path("contextPasquier99.txt"))
        .unwrap()
        .into_transactions()
        .unwrap()
}

/// All non-empty itemsets with support >= minsup (and closed ones).
fn brute(db: &TransactionDb, minsup: usize, closed: bool) -> BTreeSet<Pattern> {
    let n = db.n_items() as u32 - 1;
    (1u32..1 << n)
        .map(|m| {
            (1..=n)
                .filter(|i| m >> (i - 1) & 1 == 1)
                .collect::<Vec<u32>>()
        })
        .map(|items| Pattern {
            support: sup(db, &items),
            items,
        })
        .filter(|p| p.support >= minsup)
        .filter(|p| {
            !closed
                || (1..db.n_items() as u32)
                    .filter(|i| !p.items.contains(i))
                    .all(|i| {
                        let mut e = p.items.clone();
                        e.push(i);
                        sup(db, &e) < p.support
                    })
        })
        .collect()
}

fn set(r: &MiningResult) -> BTreeSet<Pattern> {
    let s: BTreeSet<_> = r.patterns.iter().cloned().collect();
    assert_eq!(s.len(), r.patterns.len(), "duplicate pattern");
    s
}

fn fim(minsup: Support, closed: bool) -> FimConfig {
    FimConfig {
        minsup,
        closed,
        ..FimConfig::default()
    }
}

#[test]
fn fim_matches_brute_force() {
    let db = pasquier();
    let r = FimMiner::new(fim(Support::Relative(0.4), false))
        .mine(&db)
        .unwrap();
    assert_eq!(r.patterns.len(), 15);
    assert_eq!(set(&r), brute(&db, 2, false));
    assert!(r.complete());
    let c = FimMiner::new(fim(Support::Relative(0.4), true))
        .mine(&db)
        .unwrap();
    assert_eq!(c.patterns.len(), 5); // {3} {1,3} {2,5} {2,3,5} {1,2,3,5}
    assert_eq!(set(&c), brute(&db, 2, true));
    for ms in 1..=5 {
        for closed in [false, true] {
            let r = FimMiner::new(fim(Support::Absolute(ms), closed))
                .mine(&db)
                .unwrap();
            assert_eq!(set(&r), brute(&db, ms, closed), "{ms} {closed}");
        }
    }
}

#[test]
fn fim_include_empty() {
    let db = pasquier();
    let mut cfg = fim(Support::Relative(0.4), false);
    cfg.include_empty = true;
    let r = FimMiner::new(cfg).mine(&db).unwrap();
    assert_eq!(r.patterns.len(), 16);
    assert!(r.patterns.contains(&Pattern {
        items: vec![],
        support: 5
    }));
    // With the empty itemset included: the 5 non-empty closed sets above
    // plus the empty one, which is closed (no item occurs in every
    // transaction).
    let mut cfg = fim(Support::Relative(0.4), true);
    cfg.include_empty = true;
    let n = FimMiner::new(cfg).mine(&db).unwrap().patterns.len();
    assert_eq!(n, 6);
}

#[test]
fn filter_infrequent_is_transparent() {
    let db = pasquier();
    let sparse =
        TransactionDb::new(vec![vec![1, 7], vec![1, 7, 9], vec![2, 9], vec![1, 2]]).unwrap();
    for db in [&db, &sparse] {
        for closed in [false, true] {
            for ms in [1, 2, 3] {
                let mut a = fim(Support::Absolute(ms), closed);
                let mut b = a.clone();
                a.filter_infrequent = true;
                b.filter_infrequent = false;
                let ra = FimMiner::new(a).mine(db).unwrap();
                let rb = FimMiner::new(b).mine(db).unwrap();
                assert_eq!(set(&ra), set(&rb), "{ms} {closed}");
            }
        }
    }
    let r = FimMiner::new(fim(Support::Absolute(2), false))
        .mine(&sparse)
        .unwrap();
    assert_eq!(set(&r), brute(&sparse, 2, false));
}

#[test]
fn copying_state_manager_agrees() {
    let db = pasquier();
    let m = FimMiner::new(fim(Support::Relative(0.4), true));
    assert_eq!(
        set(&m.mine(&db).unwrap()),
        set(&m.mine_with::<CopyingStateManager>(&db).unwrap())
    );
}

#[test]
fn relative_minsup_rounds_up() {
    assert_eq!(Support::Relative(0.4).resolve(5), 2);
    assert_eq!(Support::Relative(0.41).resolve(5), 3);
    assert_eq!(Support::Relative(1.0).resolve(5), 5);
    assert_eq!(Support::Absolute(3).resolve(5), 3);
    let db = pasquier();
    let a = FimMiner::new(fim(Support::Relative(0.41), false))
        .mine(&db)
        .unwrap();
    let b = FimMiner::new(fim(Support::Absolute(3), false))
        .mine(&db)
        .unwrap();
    assert_eq!(set(&a), set(&b));
    // Above the number of transactions: nothing.
    let none = FimMiner::new(fim(Support::Absolute(6), false))
        .mine(&db)
        .unwrap();
    assert!(none.patterns.is_empty());
}

#[test]
fn length_bounds() {
    let db = pasquier();
    let all = brute(&db, 2, false);
    for (lo, hi) in [
        (None, Some(1)),
        (Some(2), Some(3)),
        (Some(2), None),
        (Some(5), Some(9)),
    ] {
        let mut cfg = fim(Support::Absolute(2), false);
        cfg.min_len = lo;
        cfg.max_len = hi;
        let r = FimMiner::new(cfg).mine(&db).unwrap();
        let expected: BTreeSet<_> = all
            .iter()
            .filter(|p| p.items.len() >= lo.unwrap_or(0) && p.items.len() <= hi.unwrap_or(99))
            .cloned()
            .collect();
        assert_eq!(set(&r), expected, "{lo:?} {hi:?}");
    }
    let mut cfg = fim(Support::Absolute(2), false);
    cfg.min_len = Some(4);
    cfg.max_len = Some(2);
    assert!(FimMiner::new(cfg).mine(&db).unwrap().patterns.is_empty());
}

#[test]
fn max_patterns_truncates() {
    let db = pasquier();
    let mut cfg = fim(Support::Absolute(2), false);
    cfg.max_patterns = Some(4);
    let r = FimMiner::new(cfg.clone()).mine(&db).unwrap();
    assert_eq!(r.patterns.len(), 4);
    assert!(r.stats.truncated && !r.complete());
    assert!(set(&r).is_subset(&brute(&db, 2, false)));
    // Exactly as many as exist: not truncated.
    cfg.max_patterns = Some(15);
    let r = FimMiner::new(cfg.clone()).mine(&db).unwrap();
    assert_eq!(r.patterns.len(), 15);
    assert!(!r.stats.truncated);
    cfg.max_patterns = Some(0);
    let r = FimMiner::new(cfg).mine(&db).unwrap();
    assert!(r.patterns.is_empty() && r.stats.truncated);
}

#[test]
fn time_limit_flags_timeout() {
    // A dense database with many frequent itemsets and a zero time limit.
    let rows: Vec<Vec<u32>> = (0..40).map(|_| (1..=22).collect()).collect();
    let db = TransactionDb::new(rows).unwrap();
    let mut cfg = fim(Support::Absolute(1), false);
    cfg.time_limit = Some(std::time::Duration::from_millis(1));
    let r = FimMiner::new(cfg).mine(&db).unwrap();
    assert!(r.stats.timed_out && !r.complete());
    assert!(r.patterns.len() < (1 << 22) - 1);
}

#[test]
fn pattern_display_uses_vocabulary() {
    let (db, vocab) =
        TransactionDb::read_tokens("milk bread\nmilk eggs\nmilk bread eggs\n".as_bytes()).unwrap();
    let r = FimMiner::new(fim(Support::Absolute(3), false))
        .mine(&db)
        .unwrap();
    assert_eq!(r.patterns.len(), 1);
    assert_eq!(r.patterns[0].display(&vocab), "milk #SUP: 3");
}

// ---- SPM / FEM ----

fn small_spm() -> SequenceDb {
    SequenceDb::new(
        vec![vec![1, 2, 3], vec![1, 3], vec![2, 3], vec![1, 2]],
        None,
    )
    .unwrap()
}

fn all_seqs(n_items: u32, max_len: usize) -> Vec<Vec<u32>> {
    let mut out = vec![];
    let mut cur: Vec<Vec<u32>> = vec![vec![]];
    for _ in 0..max_len {
        cur = cur
            .iter()
            .flat_map(|p| {
                (1..n_items).map(move |i| {
                    let mut q = p.clone();
                    q.push(i);
                    q
                })
            })
            .collect();
        out.extend(cur.clone());
    }
    out
}

#[test]
fn spm_matches_brute_force() {
    let db = small_spm();
    for ms in 1..=4 {
        let expected: BTreeSet<Pattern> = all_seqs(4, 3)
            .into_iter()
            .map(|items| Pattern {
                support: spm::support(&db, &items),
                items,
            })
            .filter(|p| p.support >= ms)
            .collect();
        for algorithm in [
            SpmAlgorithm::Ppic,
            SpmAlgorithm::Ppdc,
            SpmAlgorithm::PpMixed,
        ] {
            let cfg = SpmConfig {
                minsup: Support::Absolute(ms),
                max_len: Some(3),
                algorithm,
                ..SpmConfig::default()
            };
            let r = SpmMiner::new(cfg).mine(&db).unwrap();
            assert_eq!(set(&r), expected, "{ms} {algorithm:?}");
        }
    }
    // Relative support, default max_len, limit.
    let r = SpmMiner::new(SpmConfig {
        minsup: Support::Relative(0.5),
        max_patterns: Some(2),
        ..SpmConfig::default()
    })
    .mine(&db)
    .unwrap();
    assert_eq!(r.patterns.len(), 2);
    assert!(r.stats.truncated);
}

#[test]
fn spm_with_time_options() {
    let db = SequenceDb::new(
        vec![vec![1, 2, 3], vec![1, 3, 2], vec![2, 1, 3]],
        Some(vec![vec![1, 2, 9], vec![1, 5, 6], vec![1, 2, 3]]),
    )
    .unwrap();
    let t = TimeOptions::new(0, u64::MAX, 0, 3);
    let r = SpmMiner::new(SpmConfig {
        minsup: Support::Absolute(2),
        max_len: Some(3),
        time: Some(t),
        ..SpmConfig::default()
    })
    .mine(&db)
    .unwrap();
    let expected: BTreeSet<Pattern> = all_seqs(4, 3)
        .into_iter()
        .map(|items| Pattern {
            support: spm::support_with_time(&db, &items, &t),
            items,
        })
        .filter(|p| p.support >= 2)
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(set(&r), expected);
}

#[test]
fn episodes_match_brute_force() {
    let seq = EventSequence::new(vec![1, 2, 3, 1, 2, 1, 3, 2, 1], None).unwrap();
    for ms in 1..=4 {
        let expected: BTreeSet<Pattern> = all_seqs(4, 3)
            .into_iter()
            .map(|items| Pattern {
                support: fem::support(&seq, &items),
                items,
            })
            .filter(|p| p.support >= ms)
            .collect();
        let r = EpisodeMiner::new(EpisodeConfig {
            minsup: Support::Absolute(ms),
            max_len: 3,
            ..EpisodeConfig::default()
        })
        .mine(&seq)
        .unwrap();
        assert_eq!(set(&r), expected, "{ms}");
    }
    let t = TimeOptions::new(0, 4, 0, 2);
    let r = EpisodeMiner::new(EpisodeConfig {
        minsup: Support::Absolute(2),
        max_len: 3,
        time: Some(t),
        ..EpisodeConfig::default()
    })
    .mine(&seq)
    .unwrap();
    let expected: BTreeSet<Pattern> = all_seqs(4, 3)
        .into_iter()
        .map(|items| Pattern {
            support: fem::support_with_time(&seq, &items, &t),
            items,
        })
        .filter(|p| p.support >= 2)
        .collect();
    assert_eq!(set(&r), expected);
}

// ---- discriminative ----

fn labelled() -> TransactionDb {
    Format::TdbWithLabel
        .read_str("1 2 4 1\n2 3 4 0\n1 2 4 1\n1 2 3 4 1\n2 3 0\n1 3 0\n2 4 1\n")
        .unwrap()
        .into_transactions()
        .unwrap()
}

#[test]
fn discriminative_matches_brute_force() {
    let db = labelled();
    let (pos, neg) = db.split_by_label().unwrap();
    let (np, nn) = (pos.n_trans() as i64, neg.n_trans() as i64);
    for kind in [
        ZdcKind::Chi2,
        ZdcKind::InfGain,
        ZdcKind::Gini,
        ZdcKind::Fisher,
    ] {
        for scale in [1.0, 100.0, 1000.0] {
            let f = Scaled { f: kind, scale };
            let best = (0u32..1 << 4)
                .map(|m| {
                    let items: Vec<u32> = (1..=4).filter(|i| m >> (i - 1) & 1 == 1).collect();
                    f.eval(sup(&pos, &items) as i64, sup(&neg, &items) as i64, np, nn)
                })
                .filter(|v| v.is_finite())
                .map(|v| v.floor() as i64)
                .max()
                .unwrap();
            let r = DiscriminativeMiner::new(DiscriminativeConfig {
                score: kind,
                scale,
                time_limit: None,
            })
            .mine(&db)
            .unwrap();
            match r.best {
                Some(b) => {
                    assert_eq!(b.p, sup(&pos, &b.items), "{kind:?}");
                    assert_eq!(b.n, sup(&neg, &b.items));
                    let got = f.eval(b.p as i64, b.n as i64, np, nn).floor() as i64;
                    assert_eq!(got, best, "{kind:?} {scale}");
                    assert!(!b.items.is_empty());
                }
                None => assert_eq!(best, 0, "{kind:?} {scale}"),
            }
        }
    }
    // Unlabelled input is an error.
    assert!(DiscriminativeMiner::default().mine(&pasquier()).is_err());
    let _ = (Chi2, Fisher, Gini, InfGain);
}

// ---- files ----

#[test]
fn mine_file_detects_and_mines() {
    let (r, vocab) = mine_file(
        fixture_path("contextPasquier99.txt"),
        Task::Fim(fim(Support::Relative(0.4), false)),
    )
    .unwrap();
    assert_eq!(r.patterns.len(), 15);
    assert_eq!(vocab.name(3), "3");

    // An SPMF file is detected and mined as sequences.
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("api_small.spmf");
    std::fs::write(
        &path,
        "1 -1 2 -1 3 -1 -2\n1 -1 3 -1 -2\n2 -1 3 -1 -2\n1 -1 2 -1 -2\n",
    )
    .unwrap();
    let (r, _) = mine_file(
        &path,
        Task::Spm(SpmConfig {
            minsup: Support::Absolute(2),
            max_len: Some(3),
            ..SpmConfig::default()
        }),
    )
    .unwrap();
    let db = small_spm();
    let expected: BTreeSet<Pattern> = all_seqs(4, 3)
        .into_iter()
        .map(|items| Pattern {
            support: spm::support(&db, &items),
            items,
        })
        .filter(|p| p.support >= 2)
        .collect();
    assert_eq!(set(&r), expected);

    // A long sequence needs an explicit format (it looks like a Tdb).
    let (r, _) = mine_file_as(
        fixture_path("small_fem.txt"),
        Some(Format::LongSequence),
        Task::Fem(EpisodeConfig {
            minsup: Support::Absolute(3),
            max_len: 2,
            ..EpisodeConfig::default()
        }),
    )
    .unwrap();
    let seq = EventSequence::new(vec![1, 2, 3, 1, 2, 1, 3, 2, 1], None).unwrap();
    assert!(r
        .patterns
        .iter()
        .all(|p| p.support == fem::support(&seq, &p.items) && p.support >= 3));
    assert!(!r.patterns.is_empty());

    // Kind mismatch and missing files are errors.
    assert!(mine_file(
        fixture_path("contextPasquier99.txt"),
        Task::Spm(SpmConfig::default())
    )
    .is_err());
    assert!(mine_file(fixture_path("nope.txt"), Task::Fim(FimConfig::default())).is_err());
}

// ---- huge item ids ----

/// Item ids near `MAX_ITEM_ID` in a tiny input: the miners renumber densely,
/// so they stay fast and report the original ids.
const BIG: u32 = 9_999_990;

#[test]
fn huge_item_ids_fim() {
    let db = TransactionDb::new(vec![vec![1, BIG], vec![BIG], vec![1, BIG]]).unwrap();
    for filter in [false, true] {
        let mut cfg = fim(Support::Absolute(2), false);
        cfg.filter_infrequent = filter;
        let r = FimMiner::new(cfg).mine(&db).unwrap();
        let got: BTreeSet<_> = r
            .patterns
            .iter()
            .map(|p| (p.items.clone(), p.support))
            .collect();
        let want: BTreeSet<_> = [(vec![1], 2), (vec![BIG], 3), (vec![1, BIG], 2)].into();
        assert_eq!(got, want, "filter_infrequent = {filter}");
    }
}

#[test]
fn huge_item_ids_spm_and_fem() {
    let db = SequenceDb::new(vec![vec![BIG, 1, BIG], vec![1, BIG]], None).unwrap();
    let r = SpmMiner::new(SpmConfig {
        minsup: Support::Absolute(2),
        ..SpmConfig::default()
    })
    .mine(&db)
    .unwrap();
    let got: BTreeSet<_> = r
        .patterns
        .iter()
        .map(|p| (p.items.clone(), p.support))
        .collect();
    let want: BTreeSet<_> = [(vec![1], 2), (vec![BIG], 2), (vec![1, BIG], 2)].into();
    assert_eq!(got, want);

    let seq = EventSequence::new(vec![BIG, 1, BIG, 1], None).unwrap();
    let r = EpisodeMiner::new(EpisodeConfig {
        minsup: Support::Absolute(2),
        max_len: 1,
        ..EpisodeConfig::default()
    })
    .mine(&seq)
    .unwrap();
    let got: BTreeSet<_> = r.patterns.iter().map(|p| p.items.clone()).collect();
    assert_eq!(got, [vec![1], vec![BIG]].into());
}

#[test]
fn huge_item_ids_discriminative_same_score() {
    let db = labelled();
    let big = TransactionDb::new(
        db.transactions()
            .iter()
            .map(|t| t.iter().map(|&i| i * 2_000_000).collect())
            .collect(),
    )
    .unwrap()
    .with_labels(db.labels().unwrap().to_vec())
    .unwrap();
    for kind in [ZdcKind::Chi2, ZdcKind::Gini] {
        let cfg = DiscriminativeConfig {
            score: kind,
            ..DiscriminativeConfig::default()
        };
        let a = DiscriminativeMiner::new(cfg.clone())
            .mine(&db)
            .unwrap()
            .best
            .unwrap();
        let b = DiscriminativeMiner::new(cfg)
            .mine(&big)
            .unwrap()
            .best
            .unwrap();
        assert_eq!((a.p, a.n), (b.p, b.n), "{kind:?}");
        assert!(b.items.iter().all(|i| i % 2_000_000 == 0 && *i > 0));
    }
}

#[test]
fn spmf_header_names_beyond_the_data_are_ignored() {
    let db = Format::SpmfWithHeader
        .read_str("@ITEM=1=a\n@ITEM=10000000=far\n1 -1 -2\n")
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(db.vocabulary().len(), db.n_items());
    assert_eq!(db.vocabulary().name(1), "a");
}

/// A huge time limit saturates instead of wrapping to an immediate timeout.
#[test]
fn huge_time_limit_does_not_wrap() {
    let mut cfg = fim(Support::Relative(0.4), true);
    cfg.time_limit = Some(std::time::Duration::from_secs(1 << 62));
    let r = FimMiner::new(cfg).mine(&pasquier()).unwrap();
    assert!(r.complete());
    assert_eq!(r.patterns.len(), 5);
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Round-trip tests (write then read) for every format, plus proptests.

use proptest::prelude::*;
use yanju_mining::data::*;

fn rt(f: Format, ds: &Dataset) -> Dataset {
    let s = f.write_string(ds).unwrap();
    f.read_str(&s).unwrap_or_else(|e| panic!("{e}\n{s}"))
}

#[test]
fn every_format_roundtrips_small_examples() {
    let tdb = TransactionDb::new(vec![vec![1, 3], vec![2], vec![1, 2, 5]]).unwrap();
    let ds = Dataset::Transactions(tdb.clone());
    assert_eq!(rt(Format::Tdb, &ds), ds);
    let lab = Dataset::Transactions(tdb.with_labels(vec![1, 0, 1]).unwrap());
    assert_eq!(rt(Format::TdbWithLabel, &lab), lab);

    let times = vec![vec![2, 5, 6], vec![1, 2]];
    let timed = SequenceDb::new(vec![vec![1, 2, 4], vec![3, 2]], Some(times)).unwrap();
    let plain = SequenceDb::new(vec![vec![1, 2, 4, 2], vec![3, 3]], None).unwrap();
    for f in [Format::Spade, Format::SpmfWithTime, Format::SpmfWithHeader] {
        let ds = Dataset::Sequences(timed.clone());
        let back = rt(f, &ds).into_sequences().unwrap();
        assert_eq!(back.sequences(), timed.sequences(), "{f:?}");
        assert_eq!(back.time(0), timed.time(0), "{f:?}");
    }
    for f in [Format::Spmf, Format::SpmfWithHeader, Format::SpmfWithTime] {
        let back = rt(f, &Dataset::Sequences(plain.clone()))
            .into_sequences()
            .unwrap();
        assert_eq!(back.sequences(), plain.sequences(), "{f:?}");
        assert!(!back.has_times());
    }
    // BSpade keeps names
    let named = plain.clone().with_vocabulary(Vocabulary::from_names(
        ["eps.", "A", "B", "C", "D"].map(String::from).to_vec(),
    ));
    let back = rt(Format::BSpade, &Dataset::Sequences(named.clone()))
        .into_sequences()
        .unwrap();
    assert_eq!(back.sequences(), named.sequences());
    assert_eq!(back.vocabulary(), named.vocabulary());
    let back = rt(Format::SpmfWithHeader, &Dataset::Sequences(named.clone()))
        .into_sequences()
        .unwrap();
    assert_eq!(back.vocabulary().name(4), "D");

    let ev = EventSequence::new(vec![1, 2, 3, 1, 26, 2], Some(vec![1, 3, 3, 8, 9, 20])).unwrap();
    let back = rt(Format::LongSequenceTime, &Dataset::Events(ev.clone()))
        .into_events()
        .unwrap();
    assert_eq!((back.items(), back.times()), (ev.items(), ev.times()));
    let back = rt(Format::LongSequence, &Dataset::Events(ev.clone()))
        .into_events()
        .unwrap();
    assert_eq!(back.items(), ev.items());
    let long: Vec<u32> = (0..200).map(|i| i % 26 + 1).collect();
    let pr = EventSequence::new(long.clone(), None).unwrap();
    let back = rt(Format::ProteinLongSequence, &Dataset::Events(pr))
        .into_events()
        .unwrap();
    assert_eq!(back.items(), &long[..]);
    assert!(Format::ProteinLongSequence
        .write_string(&Dataset::Events(
            EventSequence::new(vec![27], None).unwrap()
        ))
        .is_err());

    let lb =
        LabeledBinaryDb::new(vec![vec![1, 3], vec![], vec![2]], vec![1, 0, 1], Some(5)).unwrap();
    for f in [Format::Sparse, Format::BinaryPre, Format::BinaryPost] {
        let back = rt(f, &Dataset::Labeled(lb.clone())).into_labeled().unwrap();
        assert_eq!(back.rows(), lb.rows(), "{f:?}");
        assert_eq!(back.labels(), lb.labels(), "{f:?}");
    }
    // binary formats preserve n_items; Sparse cannot (Scala parity)
    for f in [Format::BinaryPre, Format::BinaryPost] {
        let back = rt(f, &Dataset::Labeled(lb.clone())).into_labeled().unwrap();
        assert_eq!(back.n_items(), 5);
    }
}

fn tdb_strategy() -> impl Strategy<Value = Vec<Vec<u32>>> {
    prop::collection::vec(prop::collection::vec(1u32..30, 1..8), 0..12)
}

fn sdb_strategy() -> impl Strategy<Value = (Vec<Vec<u32>>, Vec<Vec<u64>>)> {
    prop::collection::vec(
        prop::collection::vec((1u32..20, 0u64..5), 1..8).prop_map(|v| {
            let mut t = 0;
            v.into_iter()
                .map(|(i, d)| {
                    t += d;
                    (i, t)
                })
                .unzip::<u32, u64, Vec<u32>, Vec<u64>>()
        }),
        1..8,
    )
    .prop_map(|v| v.into_iter().unzip())
}

proptest! {
    #[test]
    fn prop_tdb_roundtrip(raw in tdb_strategy(), labels in prop::collection::vec(0i32..2, 12)) {
        let db = TransactionDb::new(raw.clone()).unwrap();
        let ds = Dataset::Transactions(db.clone());
        prop_assert_eq!(rt(Format::Tdb, &ds), ds);
        let lab = db.with_labels(labels[..raw.len()].to_vec()).unwrap();
        let ds = Dataset::Transactions(lab);
        prop_assert_eq!(rt(Format::TdbWithLabel, &ds), ds);
    }

    #[test]
    fn prop_sdb_roundtrip((seqs, times) in sdb_strategy()) {
        let timed = SequenceDb::new(seqs.clone(), Some(times)).unwrap();
        let plain = SequenceDb::new(seqs, None).unwrap();
        for f in [Format::Spade, Format::SpmfWithTime, Format::SpmfWithHeader, Format::BSpade] {
            let back = rt(f, &Dataset::Sequences(timed.clone())).into_sequences().unwrap();
            prop_assert_eq!(back.sequences(), timed.sequences());
            prop_assert_eq!(back.times_or_positions(), timed.times_or_positions());
        }
        for f in [Format::Spmf, Format::SpmfWithHeader, Format::SpmfWithTime] {
            let back = rt(f, &Dataset::Sequences(plain.clone())).into_sequences().unwrap();
            prop_assert_eq!(back.sequences(), plain.sequences());
        }
    }

    #[test]
    fn prop_events_roundtrip(items in prop::collection::vec(1u32..=26, 1..100), d in prop::collection::vec(0u64..4, 100)) {
        let mut t = 0;
        let times: Vec<u64> = items.iter().zip(&d).map(|(_, x)| { t += x; t }).collect();
        let ev = EventSequence::new(items.clone(), Some(times)).unwrap();
        let back = rt(Format::LongSequenceTime, &Dataset::Events(ev.clone())).into_events().unwrap();
        prop_assert_eq!(back.items(), ev.items());
        prop_assert_eq!(back.times(), ev.times());
        for f in [Format::LongSequence, Format::ProteinLongSequence] {
            let back = rt(f, &Dataset::Events(ev.clone())).into_events().unwrap();
            prop_assert_eq!(back.items(), &items[..]);
        }
    }

    #[test]
    fn prop_labeled_roundtrip(rows in prop::collection::vec(prop::collection::vec(1u32..9, 0..6), 1..10), lab in prop::collection::vec(0u8..2, 10)) {
        let n = rows.len();
        let db = LabeledBinaryDb::new(rows, lab[..n].to_vec(), Some(9)).unwrap();
        for f in [Format::BinaryPre, Format::BinaryPost] {
            prop_assert_eq!(rt(f, &Dataset::Labeled(db.clone())).into_labeled().unwrap(), db.clone());
        }
        let sp = rt(Format::Sparse, &Dataset::Labeled(db.clone())).into_labeled().unwrap();
        prop_assert_eq!(sp.rows(), db.rows());
    }

    #[test]
    fn prop_filter_infrequent(raw in tdb_strategy(), minsup in 0usize..5) {
        let db = TransactionDb::new(raw).unwrap();
        let (f, re) = db.filter_infrequent(minsup);
        prop_assert_eq!(f.n_trans(), db.n_trans());
        for tid in 0..db.n_trans() {
            let kept: Vec<u32> = db.transaction(tid).unwrap().iter().copied()
                .filter(|&i| db.item_support(i) >= minsup).collect();
            prop_assert_eq!(re.translate_back(f.transaction(tid).unwrap()).unwrap(), kept);
        }
        for new in 1..f.n_items() as u32 {
            prop_assert_eq!(f.item_support(new), db.item_support(re.to_old(new).unwrap()));
        }
    }

    #[test]
    fn prop_parsers_never_panic(s in "[0-9a-zA-Z<>@=;,. \\-\\r\\n]{0,80}") {
        for f in Format::ALL {
            let _ = f.read_str(&s);
        }
    }
}

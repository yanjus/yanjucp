// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Format tests ported from OscaR / the Python port (`test_data_formats.py`),
//! plus error reporting and DatasetUtils helper tables.

use std::path::Path;
use yanju_mining::data::*;
use yanju_mining::MiningError;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn tdb(name: &str) -> TransactionDb {
    Format::Tdb
        .read_path(fixture(name))
        .unwrap()
        .into_transactions()
        .unwrap()
}

fn parse_err(r: Result<Dataset, MiningError>) -> (&'static str, usize) {
    match r {
        Err(MiningError::Parse { format, line, .. }) => (format, line),
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn load_test_txt() {
    let db = tdb("test.txt");
    assert_eq!(db.n_trans(), 5);
    assert_eq!(db.n_items(), 5);
    assert_eq!(db.transaction(0).unwrap(), &[1, 2, 4]);
    assert_eq!(db.transaction(1).unwrap(), &[2, 3, 4]);
    assert_eq!(db.transaction(4).unwrap(), &[2, 3]);
    assert!((db.density() - 0.75).abs() < 1e-9);
}

#[test]
fn load_context_pasquier() {
    let db = tdb("contextPasquier99.txt");
    assert_eq!((db.n_trans(), db.n_items()), (5, 6));
}

#[test]
fn vertical_representation() {
    let db = tdb("test.txt");
    let v = db.vertical();
    assert!(v[0].is_empty());
    assert_eq!(v[1], [0, 2, 3]);
    assert_eq!(v[2], [0, 1, 2, 3, 4]);
    assert_eq!(v[3], [1, 3, 4]);
    assert_eq!(v[4], [0, 1, 2, 3]);
    let b = db.vertical_bitsets();
    assert_eq!(b[1], vec![0b01101]);
    assert_eq!(db.item_support(2), 5);
    assert_eq!(db.item_support(99), 0);
}

#[test]
fn from_transactions_and_n_items() {
    let db = TransactionDb::new(vec![vec![1, 2, 3], vec![2, 3], vec![1, 3]]).unwrap();
    assert_eq!((db.n_trans(), db.n_items()), (3, 4));
    let db = TransactionDb::new(vec![vec![3, 1, 3]]).unwrap();
    assert_eq!(db.transaction(0).unwrap(), &[1, 3]);
    assert!(TransactionDb::new(vec![vec![0]]).is_err());
    assert!(TransactionDb::with_n_items(vec![vec![5]], Some(3)).is_err());
}

#[test]
fn tdb_tolerates_blank_lines_crlf_trailing_space() {
    let ds = Format::Tdb.read_str("1 2  \r\n\r\n   \n3 4\t\r\n").unwrap();
    let db = ds.into_transactions().unwrap();
    assert_eq!(db.n_trans(), 2);
    assert_eq!(db.transaction(1).unwrap(), &[3, 4]);
}

#[test]
fn tdb_with_label_and_split() {
    let db = Format::TdbWithLabel
        .read_str("3 1 1\n2 0\n1 1\n\n4 2 0\n")
        .unwrap()
        .into_transactions()
        .unwrap();
    assert_eq!(db.labels().unwrap(), &[1, 0, 1, 0]);
    assert_eq!(db.transaction(0).unwrap(), &[1, 3]);
    let (p, n) = db.split_by_label().unwrap();
    assert_eq!((p.n_trans(), n.n_trans()), (2, 2));
    assert_eq!(p.n_items(), db.n_items());
    assert_eq!(n.transaction(1).unwrap(), &[2, 4]);
    // unlabeled DB cannot be split
    assert!(tdb("test.txt").split_by_label().is_err());
}

#[test]
fn token_mode() {
    let (db, v) = TransactionDb::read_tokens("a b\nb c\n\na".as_bytes()).unwrap();
    assert_eq!(db.n_trans(), 3);
    assert_eq!(db.n_items(), 4);
    assert_eq!(v.id("b"), Some(2));
    assert_eq!(v.name(3), "c");
    assert_eq!(v.name(0), "eps.");
    assert_eq!(db.vocabulary().pattern_to_string(&[1, 3], " "), "a c");
}

#[test]
fn spade_and_bspade() {
    // (1,2)(2,5)(4,6)(3,10)(2,11) / (3,1)(2,2)
    let sp = "1 2 1 1\n1 5 1 2\n1 6 1 4\n1 10 1 3\n1 11 1 2\n2 1 1 3\n2 2 1 2\n";
    let db = Format::Spade
        .read_str(sp)
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(db.n_seqs(), 2);
    assert_eq!(db.sequence(0).unwrap(), &[1, 2, 4, 3, 2]);
    assert_eq!(db.time(0).unwrap(), &[2, 5, 6, 10, 11]);
    assert_eq!(db.sequence(1).unwrap(), &[3, 2]);
    assert_eq!(db.n_items(), 5);

    let b = "2 5 4\n[0, A, B, C, D]\n1 2 1 1 1\n1 5 1 2 2\n1 6 1 4 1\n1 10 1 3 2\n1 11 1 2 2\n2 1 1 3 2\n2 2 1 2 2\n";
    let db2 = Format::BSpade
        .read_str(b)
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(db2.sequences(), db.sequences());
    assert_eq!(db2.time(1).unwrap(), &[1, 2]);
    assert_eq!(db2.vocabulary().name(3), "C");
    assert_eq!(db2.vocabulary().id("D"), Some(4));
    assert!(Format::BSpade.read_str("only one line").is_err());
}

#[test]
fn spade_sid_gaps_give_empty_sequences() {
    let db = Format::Spade
        .read_str("1 1 1 1\n3 1 1 2\n")
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(db.n_seqs(), 3);
    assert!(db.sequence(1).unwrap().is_empty());
}

#[test]
fn spmf_family() {
    let db = Format::Spmf
        .read_str("1 -1 2 -1 4 -1 3 -1 2 -1 -2\n3 -1 2 -1 -2\r\n\n")
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(db.sequence(0).unwrap(), &[1, 2, 4, 3, 2]);
    assert_eq!(db.sequence(1).unwrap(), &[3, 2]);
    assert!(!db.has_times());

    let t = Format::SpmfWithTime
        .read_str("<2> 1 -1 <5> 2 -1 <6> 4 -1 <10> 3 -1 <11> 2 -1 -2\n<1> 3 -1 <2> 2 -1 -2\n")
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(t.sequence(0).unwrap(), &[1, 2, 4, 3, 2]);
    assert_eq!(t.time(0).unwrap(), &[2, 5, 6, 10, 11]);
    assert_eq!(t.time(1).unwrap(), &[1, 2]);

    let h = "@CONVERTED_FROM_TEXT\n@ITEM=1=A\n@ITEM=2=B\n@ITEM=3=C\n@ITEM=4=D\n@ITEM=-1=|\n1 -1 2 -1 4 -1 3 -1 2 -1 -2\n3 -1 2 -1 -2\n";
    let h = Format::SpmfWithHeader
        .read_str(h)
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(h.sequence(0).unwrap(), &[1, 2, 4, 3, 2]);
    assert_eq!(h.vocabulary().name(2), "B");
    assert_eq!(h.vocabulary().name(0), "eps.");
    // spaced `@ ITEM` variant
    let h2 = Format::SpmfWithHeader
        .read_str("@ ITEM=1=X\n1 -1 -2\n")
        .unwrap()
        .into_sequences()
        .unwrap();
    assert_eq!(h2.vocabulary().name(1), "X");
}

#[test]
fn spmf_rejects_itemsets_and_mixed_times() {
    assert_eq!(
        parse_err(Format::Spmf.read_str("1 -1 -2\n1 2 -1 -2\n")),
        ("Spmf", 2)
    );
    assert_eq!(
        parse_err(Format::SpmfWithTime.read_str("<1> 1 -1 2 -1 -2\n")),
        ("SpmfWithTime", 1)
    );
    assert_eq!(
        parse_err(Format::SpmfWithTime.read_str("<1> 1 -1 -2\n2 -1 -2\n")),
        ("SpmfWithTime", 2)
    );
}

#[test]
fn long_sequences() {
    let ev = Format::LongSequence
        .read_path(fixture("small_fem.txt"))
        .unwrap()
        .into_events()
        .unwrap();
    assert_eq!(ev.items(), &[1, 2, 3, 1, 2, 1, 3, 2, 1]);
    assert_eq!(ev.n_items(), 4);
    assert_eq!(ev.item_supports(), vec![0, 4, 3, 2]);
    assert_eq!(ev.frequent_items(3), vec![1, 2]);
    // split across lines
    let ev2 = Format::LongSequence
        .read_str("1 2 2\n\n2 1\n")
        .unwrap()
        .into_events()
        .unwrap();
    assert_eq!(ev2.items(), &[1, 2, 2, 2, 1]);

    let t = Format::LongSequenceTime
        .read_str("1 1\n2 3\n1 5\n3 6\n2 7\n1 8\n2 14\n")
        .unwrap()
        .into_events()
        .unwrap();
    assert_eq!(t.items(), &[1, 2, 1, 3, 2, 1, 2]);
    assert_eq!(t.times().unwrap(), &[1, 3, 5, 6, 7, 8, 14]);
    assert_eq!(
        parse_err(Format::LongSequenceTime.read_str("1 1\n2\n")),
        ("LongSequenceTime", 2)
    );
    assert_eq!(
        parse_err(Format::LongSequenceTime.read_str("1 5\n2 3\n")),
        ("LongSequenceTime", 2)
    );
}

#[test]
fn protein() {
    let p = Format::ProteinLongSequence
        .read_str(">header\nABCDEA\nABC\r\n")
        .unwrap()
        .into_events()
        .unwrap();
    assert_eq!(p.items(), &[1, 2, 3, 4, 5, 1, 1, 2, 3]);
    assert_eq!(p.vocabulary().name(1), "A");
    assert_eq!(p.vocabulary().name(0), "eps.");
    assert_eq!(
        parse_err(Format::ProteinLongSequence.read_str("AB\nA1\n")),
        ("ProteinLongSequence", 2)
    );
}

#[test]
fn tree_formats() {
    // feature ids are 0-based in the file, items are 1-based
    let s = Format::Sparse
        .read_str("0 2 1\n1 0\n\n1\r\n")
        .unwrap()
        .into_labeled()
        .unwrap();
    assert_eq!(s.rows()[0].as_ref(), &[1, 3]);
    assert_eq!(s.rows()[1].as_ref(), &[2]);
    assert!(s.rows()[2].is_empty());
    assert_eq!(s.labels(), &[1, 0, 1]);
    assert_eq!(
        (s.n_items(), s.n_trans(), s.n_pos(), s.n_neg(), s.error_ub()),
        (4, 3, 2, 1, 1)
    );
    assert_eq!(
        parse_err(Format::Sparse.read_str("0 1\n0 2\n")),
        ("Sparse", 2)
    );

    // BinaryPre: class then features
    let p = Format::BinaryPre
        .read_str("1 0 1 0\n0 1 1 0\n")
        .unwrap()
        .into_labeled()
        .unwrap();
    assert_eq!(p.rows()[0].as_ref(), &[2]);
    assert_eq!(p.rows()[1].as_ref(), &[1, 2]);
    assert_eq!(p.labels(), &[1, 0]);
    assert_eq!(p.n_items(), 4); // declared width wins over max item + 1 = 3
    assert_eq!(
        parse_err(Format::BinaryPre.read_str("1 0 1\n0 1\n")),
        ("BinaryPre", 2)
    );
    assert_eq!(
        parse_err(Format::BinaryPre.read_str("1 0 2\n")),
        ("BinaryPre", 1)
    );

    // BinaryPost: header, features, class
    let q = Format::BinaryPost
        .read_str("Feat_0;Feat_1;Feat_2;target\n0;1;0;1\n1;1;0;0\n")
        .unwrap()
        .into_labeled()
        .unwrap();
    assert_eq!(q.rows()[0].as_ref(), &[2]);
    assert_eq!(q.labels(), &[1, 0]);
    assert_eq!(q.n_items(), 4);
    assert_eq!(
        parse_err(Format::BinaryPost.read_str("a;b;target\n0;1;1\n1;0\n")),
        ("BinaryPost", 3)
    );
}

#[test]
fn class_cover_bitsets() {
    let d = Format::Sparse
        .read_str("0 1\n1 0\n0 1 1\n0 0\n")
        .unwrap()
        .into_labeled()
        .unwrap();
    let pos = d.class_cover_bitsets(1);
    let neg = d.class_cover_bitsets(0);
    assert_eq!(pos.len(), 3);
    assert_eq!(pos[1], vec![0b11]); // item 1 in both positives (rows 0, 2)
    assert_eq!(pos[2], vec![0b10]);
    assert_eq!(neg[1], vec![0b10]); // negatives are rows 1, 3
    assert_eq!(neg[2], vec![0b01]);
    let t = d.to_transaction_db().unwrap();
    assert_eq!(t.labels().unwrap(), &[1, 0, 1, 0]);
}

#[test]
fn error_line_numbers() {
    assert_eq!(parse_err(Format::Tdb.read_str("1 2\n\n3 x\n")), ("Tdb", 3));
    assert_eq!(parse_err(Format::Tdb.read_str("1 0\n")), ("Tdb", 1));
    assert_eq!(parse_err(Format::Tdb.read_str("1 -3\n")), ("Tdb", 1));
    assert_eq!(
        parse_err(Format::Tdb.read_str("1 99999999999\n")),
        ("Tdb", 1)
    );
    assert_eq!(parse_err(Format::Tdb.read_str("1 20000000\n")), ("Tdb", 1));
    assert_eq!(
        parse_err(Format::TdbWithLabel.read_str("1 2 1\n1 2 q\n")),
        ("TdbWithLabel", 2)
    );
    assert_eq!(
        parse_err(Format::Spade.read_str("1 1 1 1\n\n1 2 1\n")),
        ("Spade", 3)
    );
    assert_eq!(parse_err(Format::Spade.read_str("0 1 1 1\n")), ("Spade", 1));
    assert_eq!(
        parse_err(Format::Spade.read_str("4000000000 1 1 1\n")),
        ("Spade", 1)
    );
    assert_eq!(
        parse_err(Format::LongSequence.read_str("1 2\n\n3 a\n")),
        ("LongSequence", 3)
    );
    assert_eq!(
        parse_err(Format::SpmfWithHeader.read_str("@ITEM=x=A\n")),
        ("SpmfWithHeader", 1)
    );
    let msg = Format::Tdb.read_str("1\nfoo\n").unwrap_err().to_string();
    assert!(msg.contains("Tdb") && msg.contains("line 2"), "{msg}");
}

#[test]
fn spmf_helper_tables() {
    // sequences: 1 2 1 3 / 2 3 / 1
    let db = SequenceDb::new(vec![vec![1, 2, 1, 3], vec![2, 3], vec![1]], None).unwrap();
    assert_eq!(db.n_items(), 4);
    assert_eq!(db.item_supports(), vec![0, 2, 2, 2]);
    assert_eq!(db.frequent_items(2), vec![1, 2, 3]);
    assert_eq!(db.len_seq_max(), 4);
    assert_eq!(db.n_item_max_per_seq(), 3);
    assert_eq!(db.item_first_pos()[0], vec![0, 1, 2, 4]);
    assert_eq!(db.item_last_pos()[0], vec![0, 3, 2, 4]);
    assert_eq!(db.item_first_pos()[1], vec![0, 0, 1, 2]);
    let t = db.spm_tables();
    // seq 0 reversed distinct: 3, 1, 2 -> last positions 4, 3, 2
    assert_eq!(t.last_pos_list[0], vec![4, 3, 2]);
    assert_eq!(t.last_pos_list[1], vec![2, 1]);
    assert_eq!(t.support, db.item_supports());
    assert_eq!(db.times_or_positions()[1], vec![1, 2]);
    assert_eq!(db.max_time(), 4);
    assert!(db.next_pos_gap(1).is_err());
}

#[test]
fn next_pos_gap_tables() {
    let db = SequenceDb::new(vec![vec![1, 2, 3, 1]], Some(vec![vec![1, 2, 6, 7]])).unwrap();
    // gap 2: j=0 needs >=3 -> idx 2; j=1 needs >=4 -> 2; j=2 needs >=8 -> none -> len+1; j=3 -> 5
    assert_eq!(db.next_pos_gap(2).unwrap(), vec![vec![2, 2, 5, 5]]);
    assert_eq!(db.next_pos_gap(0).unwrap(), vec![vec![0, 1, 2, 3]]);

    let ev = EventSequence::new(vec![1, 2, 1, 3], Some(vec![1, 2, 4, 9])).unwrap();
    // span 2: pos 0 window times<=3 -> idx 0..2 ; item1 last=0, item2 last=1
    let g = ev.next_pos_gap(2).unwrap();
    assert_eq!(g[0], vec![-1, 0, 1, -1]);
    assert_eq!(g[1], vec![-1, 2, 1, -1]);
    assert_eq!(g[2], vec![-1, 2, -1, -1]);
    assert_eq!(g[3], vec![-1, -1, -1, 3]);
    assert!(EventSequence::new(vec![1], None)
        .unwrap()
        .next_pos_gap(1)
        .is_err());
    assert!(EventSequence::new(vec![1, 1], Some(vec![3, 1])).is_err());
}

#[test]
fn sequence_clean() {
    let db = SequenceDb::new(
        vec![vec![1, 2, 3], vec![1, 3], vec![3]],
        Some(vec![vec![1, 2, 3], vec![5, 6], vec![7]]),
    )
    .unwrap();
    // supports: 1:2, 2:1, 3:3
    let c = db.clean(2, 2);
    assert_eq!(c.n_seqs(), 2);
    assert_eq!(c.sequence(0).unwrap(), &[1, 3]);
    assert_eq!(c.time(0).unwrap(), &[1, 3]);
    assert_eq!(c.n_items(), 4);
    assert_eq!(db.clean(2, 1).n_seqs(), 3);
}

#[test]
fn minsup_rule() {
    assert_eq!(absolute_minsup(0.5, 5), 3);
    assert_eq!(absolute_minsup(2.0, 5), 2);
    assert_eq!(absolute_minsup(0.0, 5), 0);
    assert_eq!(absolute_minsup(f64::NAN, 5), 0);
}

#[test]
fn filter_infrequent_and_reorder() {
    let db = tdb("test.txt"); // supports: 1:3 2:5 3:3 4:4
    assert_eq!(db.frequent_items(4), vec![2, 4]);
    let (f, re) = db.filter_infrequent(4);
    assert_eq!((f.n_trans(), f.n_items()), (5, 3));
    assert_eq!(f.transaction(0).unwrap(), &[1, 2]); // old {1,2,4} -> {2,4} -> new {1,2}
    assert_eq!(f.transaction(4).unwrap(), &[1]);
    assert_eq!(re.to_new(4), Some(2));
    assert_eq!(re.to_new(1), None);
    assert_eq!(re.to_old(2), Some(4));
    assert_eq!(re.translate_back(&[1, 2]), Some(vec![2, 4]));
    assert_eq!(re.translate_back(&[3]), None);
    assert_eq!(re.translate_forward(&[2, 4]), Some(vec![1, 2]));
    assert_eq!(f.vocabulary().name(2), "4");
    assert_eq!(f.item_support(1), 5);

    assert_eq!(db.item_order(ItemOrder::SupportAscending), vec![1, 3, 4, 2]);
    assert_eq!(
        db.item_order(ItemOrder::SupportDescending),
        vec![2, 4, 1, 3]
    );
    let (r, re) = db.reorder_items(ItemOrder::SupportDescending);
    assert_eq!(r.n_items(), db.n_items());
    assert_eq!(re.to_new(2), Some(1));
    for (t, o) in r.transactions().iter().zip(db.transactions()) {
        assert!(t.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(re.translate_back(t).unwrap().len(), o.len());
    }
    assert_eq!(r.item_support(1), 5);
}

#[test]
fn detect_formats() {
    let d = |p: &str, l: &[&str]| Format::detect(Path::new(p), l);
    assert_eq!(d("x.sp", &[]).unwrap(), Format::Spade);
    assert_eq!(d("x.b", &[]).unwrap(), Format::BSpade);
    assert_eq!(d("x.fasta", &[]).unwrap(), Format::ProteinLongSequence);
    assert_eq!(d("x.spmf", &["1 -1 2 -1 -2"]).unwrap(), Format::Spmf);
    assert_eq!(
        d("x.spmf", &["@ITEM=1=A", "1 -1 -2"]).unwrap(),
        Format::SpmfWithHeader
    );
    assert_eq!(
        d("x.txt", &["<1> 1 -1 <2> 2 -1 -2"]).unwrap(),
        Format::SpmfWithTime
    );
    assert_eq!(d("x.txt", &["1 2 3", "2 3"]).unwrap(), Format::Tdb);
    assert_eq!(
        d("x.txt", &["ABCD", "ABC"]).unwrap(),
        Format::ProteinLongSequence
    );
    assert_eq!(
        d("x.csv", &["a;b;target", "0;1;1"]).unwrap(),
        Format::BinaryPost
    );
    assert_eq!(d("x.fimi", &["1 2", "3 4"]).unwrap(), Format::Tdb);
    for bad in [
        d("x.txt", &["1 2", "3 4"]),
        d("x.txt", &[]),
        d("x.txt", &["1 a b"]),
        d("x.csv", &["1 2"]),
    ] {
        assert!(matches!(bad, Err(MiningError::UnknownFormat(_))), "{bad:?}");
    }
    assert_eq!(
        Format::detect_path(fixture("test.txt")).unwrap(),
        Format::Tdb
    );
    assert_eq!(
        Format::detect_path(fixture("small_spm.txt")).unwrap(),
        Format::Tdb
    );
}

#[test]
fn wrong_dataset_kind() {
    let ds = Format::Tdb.read_str("1 2\n").unwrap();
    assert!(Format::Spmf.write_string(&ds).is_err());
    assert!(ds.clone().into_sequences().is_err());
    assert_eq!(ds.kind(), DatasetKind::Transactions);
    assert_eq!(Format::Tdb.kind(), DatasetKind::Transactions);
    assert!(Format::TdbWithLabel.write_string(&ds).is_err());
    assert!(Format::Tdb.read_path("/nonexistent/file.txt").is_err());
}

#[test]
fn vocabulary_modes() {
    let id = Vocabulary::identity();
    assert!(id.is_identity());
    assert_eq!(id.name(7), "7");
    assert_eq!(id.id("12"), Some(12));
    let mut v = Vocabulary::with_epsilon();
    assert_eq!(v.intern("x"), 1);
    assert_eq!(v.intern("y"), 2);
    assert_eq!(v.intern("x"), 1);
    assert_eq!(v.len(), 3);
    assert_eq!(v.name(9), "9");
}

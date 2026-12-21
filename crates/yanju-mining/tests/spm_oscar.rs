// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! OscaR-ML `Constraints/spm` tests (PPICTest, PPDCTest, PPmixedTest,
//! PPICtTest) ported: same data, same expected solution sets and supports.
//! Every test runs on both state managers and with the default fix-point,
//! AC-3 and AC-2001.

use std::collections::BTreeMap;
use std::path::Path;
use yanju_core::{
    variables::VarId, CopyingStateManager, SearchControl, Solver, StateManager,
    TrailingStateManager,
};
use yanju_mining::data::{absolute_minsup, Format, SequenceDb};
use yanju_mining::spm::{self, TimeOptions};
use yanju_propagators::{PropFifo, VarFifoStamped};

// oscar-ml/src/main/scala/oscar/ml/pm/data/spm/test/input/test.txt.spmf
const TEST_SPMF: &str = "1 -1 2 -1 4 -1 3 -1 2 -1 -2
2 -1 1 -1 1 -1 4 -1 3 -1 1 -1 2 -1 -2
1 -1 2 -1 4 -1 4 -1 2 -1 5 -1 3 -1 -2
1 -1 3 -1 3 -1 2 -1 -2";

// .../input/test.postime.spmf
const TEST_POSTIME: &str = "<0> 1 -1 <1> 2 -1 <2> 4 -1 <3> 3 -1 <4> 2 -1 -2
<0> 2 -1 <1> 1 -1 <2> 1 -1 <3> 4 -1 <4> 3 -1 <5> 1 -1 <6> 2 -1 -2
<0> 1 -1 <1> 2 -1 <2> 4 -1 <3> 4 -1 <4> 2 -1 <5> 5 -1 <6> 3 -1 -2
<0> 1 -1 <1> 3 -1 <2> 3 -1 <3> 2 -1 -2";

// .../input/test.time.spmf
const TEST_TIME: &str = "<2> 1 -1 <5> 2 -1 <6> 4 -1 <10> 3 -1 <11> 2 -1 -2
<1> 2 -1 <2> 1 -1 <9> 1 -1 <12> 4 -1 <15> 3 -1 <18> 1 -1 <24> 2 -1 -2
<2> 1 -1 <4> 2 -1 <6> 4 -1 <8> 4 -1 <10> 2 -1 <12> 5 -1 <14> 3 -1 -2
<1> 1 -1 <2> 3 -1 <3> 3 -1 <4> 2 -1 -2";

// .../output/test_prefixspan_2.txt
const PREFIXSPAN_2: &str = "1 #SUP: 4
1 2 #SUP: 4
1 2 2 #SUP: 2
1 2 3 #SUP: 2
1 2 4 #SUP: 2
1 2 4 2 #SUP: 2
1 2 4 3 #SUP: 2
1 3 #SUP: 4
1 3 2 #SUP: 3
1 4 #SUP: 3
1 4 2 #SUP: 3
1 4 3 #SUP: 3
1 4 3 2 #SUP: 2
2 #SUP: 4
2 2 #SUP: 3
2 3 #SUP: 3
2 3 2 #SUP: 2
2 4 #SUP: 3
2 4 2 #SUP: 3
2 4 3 #SUP: 3
2 4 3 2 #SUP: 2
3 #SUP: 4
3 2 #SUP: 3
4 #SUP: 3
4 2 #SUP: 3
4 3 #SUP: 3
4 3 2 #SUP: 2";

// .../output/test_prefixspan_3.txt
const PREFIXSPAN_3: &str = "1 #SUP: 4
1 2 #SUP: 4
1 3 #SUP: 4
1 3 2 #SUP: 3
1 4 #SUP: 3
1 4 2 #SUP: 3
1 4 3 #SUP: 3
2 #SUP: 4
2 2 #SUP: 3
2 3 #SUP: 3
2 4 #SUP: 3
2 4 2 #SUP: 3
2 4 3 #SUP: 3
3 #SUP: 4
3 2 #SUP: 3
4 #SUP: 3
4 2 #SUP: 3
4 3 #SUP: 3";

// .../output/test_HirateYamana_2_02_02.txt (SPMF HirateYamana, 50%,
// span [0, 2], gap [0, 2]); "3 2" appears twice in the file.
const HIRATE_YAMANA: &str = "1 4 #SUP: 3
1 2 4 #SUP: 2
1 2 #SUP: 3
1 3 #SUP: 2
1 #SUP: 4
2 4 #SUP: 2
2 3 #SUP: 2
2 #SUP: 4
3 2 #SUP: 2
3 2 #SUP: 2
3 #SUP: 4
4 3 #SUP: 2
4 2 #SUP: 2
4 #SUP: 3";

/// OscaR `TestHelpers.readSols`: pattern key -> support (later lines win).
fn read_sols(s: &str) -> BTreeMap<String, usize> {
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (k, v) = l.split_once("#SUP:").unwrap();
            (k.trim().to_string(), v.trim().parse().unwrap())
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Algo {
    Default,
    PropFifo,
    VarFifoStamped,
}
const ALGOS: [Algo; 3] = [Algo::Default, Algo::PropFifo, Algo::VarFifoStamped];

#[derive(Clone, Copy, Debug)]
enum Kind {
    Ppic,
    Ppdc,
    PpMixed,
    PpicT(TimeOptions),
}

/// Mine with `kind` and return `key -> support` of every solution (the key
/// is built with `key_of`). Asserts that no pattern is found twice.
fn mine<S: StateManager + Default>(
    algo: Algo,
    kind: Kind,
    db: &SequenceDb,
    max_len: usize,
    minsup: usize,
    key_of: &dyn Fn(&[u32]) -> String,
) -> BTreeMap<String, usize> {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::<S>::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::<S>::new()),
    }
    let vars: Vec<VarId> = match kind {
        Kind::Ppic => spm::post_ppic(&mut s, max_len, minsup, db),
        Kind::Ppdc => spm::post_ppdc(&mut s, max_len, minsup, db),
        Kind::PpMixed => spm::post_ppmixed(&mut s, max_len, minsup, db),
        Kind::PpicT(o) => spm::post_ppict(&mut s, max_len, minsup, db, o).unwrap(),
    };
    let mut out = BTreeMap::new();
    let r = s.solve_all_with(|st| {
        let p = spm::decode(st, &vars);
        let sup = match kind {
            Kind::PpicT(o) => spm::support_with_time(db, &p, &o),
            _ => spm::support(db, &p),
        };
        assert!(
            out.insert(key_of(&p), sup).is_none(),
            "pattern {p:?} found twice"
        );
        SearchControl::Continue
    });
    assert_eq!(r.stats.solutions_found as usize, out.len());
    out
}

fn numeric_key(p: &[u32]) -> String {
    p.iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn check_all(
    kinds: &[Kind],
    db: &SequenceDb,
    max_len: usize,
    minsup: usize,
    expected: &BTreeMap<String, usize>,
    key_of: &dyn Fn(&[u32]) -> String,
) {
    for &kind in kinds {
        for algo in ALGOS {
            let a = mine::<TrailingStateManager>(algo, kind, db, max_len, minsup, key_of);
            assert_eq!(&a, expected, "{kind:?} {algo:?} trailing");
            let b = mine::<CopyingStateManager>(algo, kind, db, max_len, minsup, key_of);
            assert_eq!(&b, expected, "{kind:?} {algo:?} copying");
        }
    }
}

/// OscaR `prepareForSPM`: absolute minsup, cleaned database, `lenSeqMax`.
fn prepare(text: &str, format: Format, minsup: f64) -> (SequenceDb, usize, usize) {
    let raw = format.read_str(text).unwrap().into_sequences().unwrap();
    let freq = absolute_minsup(minsup, raw.n_seqs());
    let db = raw.clean(freq, 1);
    let l = db.len_seq_max();
    (db, freq, l)
}

const UNTIMED: [Kind; 3] = [Kind::Ppic, Kind::Ppdc, Kind::PpMixed];

#[test]
fn ppic_test_sup2() {
    // PPICTest "SPM check solution (sup = 2)", also for PPDC and PPmixed.
    let (db, freq, l) = prepare(TEST_SPMF, Format::Spmf, 0.5);
    assert_eq!((freq, l), (2, 7));
    let expected = read_sols(PREFIXSPAN_2);
    assert_eq!(expected.len(), 27);
    check_all(&UNTIMED, &db, l, freq, &expected, &numeric_key);
}

#[test]
fn ppic_test_sup3() {
    // PPICTest "SPM check solution (sup = 3)", also for PPDC and PPmixed.
    let (db, freq, l) = prepare(TEST_SPMF, Format::Spmf, 0.75);
    assert_eq!(freq, 3);
    let expected = read_sols(PREFIXSPAN_3);
    assert_eq!(expected.len(), 18);
    check_all(&UNTIMED, &db, l, freq, &expected, &numeric_key);
}

#[test]
fn ppict_hirate_yamana() {
    // PPICtTest "SPM with time check solution (sup = 2)": TimeOption(0, 2, 0, 2).
    let db = Format::SpmfWithTime
        .read_str(TEST_POSTIME)
        .unwrap()
        .into_sequences()
        .unwrap();
    let freq = absolute_minsup(0.5, db.n_seqs());
    let expected = read_sols(HIRATE_YAMANA);
    assert_eq!(expected.len(), 13);
    let kind = Kind::PpicT(TimeOptions::new(0, 2, 0, 2));
    // Same solution set. OscaR asserts `expected <= support` here: SPMF
    // reports `3 2` with support 2, but it occurs within the constraints in
    // sequences 1 (pos 3, 4), 2 (pos 4, 6) and 4 (pos 2, 3).
    let mut exact = expected.clone();
    exact.insert("3 2".to_string(), 3);
    check_all(&[kind], &db, db.len_seq_max(), freq, &exact, &numeric_key);
    assert!(expected.iter().all(|(k, &v)| v <= exact[k]));
}

#[test]
fn ppict_equals_ppic_without_time_constraints() {
    // PPICtTest "PPIC == PPICt": TimeOption(0, maxtime + 1, 1, maxtime + 1).
    let db = Format::SpmfWithTime
        .read_str(TEST_TIME)
        .unwrap()
        .into_sequences()
        .unwrap();
    let freq = absolute_minsup(0.5, db.n_seqs());
    let mt = db.max_time();
    let expected = read_sols(PREFIXSPAN_2);
    let kinds = [
        Kind::PpicT(TimeOptions::new(0, mt + 1, 1, mt + 1)),
        Kind::PpicT(TimeOptions::default()),
        Kind::Ppic,
    ];
    check_all(&kinds, &db, db.len_seq_max(), freq, &expected, &numeric_key);
}

/// OscaR's public repository at a pinned commit; the SPM test data lives
/// under `oscar-ml/src/main/scala/oscar/ml/pm/data/spm/test`.
const OSCAR_SPM_URL: &str = "https://bitbucket.org/oscarlib/oscar/raw/\
     c0315ca2778628262bfb171339e119d61726d8ee/oscar-ml/src/main/scala/oscar/ml/pm/data/spm/test";

/// `rel` under `$OSCAR_SPM_DATA` (a local copy of that directory) if set,
/// else downloaded once from [`OSCAR_SPM_URL`] into cargo's test temp
/// directory. `None` when neither works (offline).
fn oscar_spm_file(rel: &str) -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("OSCAR_SPM_DATA") {
        let p = Path::new(&dir).join(rel);
        return p.exists().then_some(p);
    }
    let p = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("oscar-spm")
        .join(rel);
    if p.exists() {
        return Some(p);
    }
    std::fs::create_dir_all(p.parent()?).ok()?;
    let tmp = p.with_extension("part");
    let ok = std::process::Command::new("curl")
        .args(["-fsSL", "--proto", "=https", "-o"])
        .arg(&tmp)
        .arg(format!("{OSCAR_SPM_URL}/{rel}"))
        .status()
        .is_ok_and(|s| s.success());
    if !ok {
        let _ = std::fs::remove_file(&tmp);
        return None;
    }
    std::fs::rename(&tmp, &p).ok()?;
    Some(p)
}

#[test]
fn leviathan_20p() {
    // PPICTest / PPDCTest / PPmixedTest "SPM Leviathan (sup = 20%)". The
    // 1.6 MB input is not vendored: it is fetched from OscaR's repository,
    // and the test is skipped when that fails.
    let (Some(input), Some(output)) = (
        oscar_spm_file("input/leviathan_with_items.txt.spmf"),
        oscar_spm_file("output/leviathan_prefixspan_20p.txt"),
    ) else {
        eprintln!("leviathan_20p: OscaR data not available (offline?), skipped");
        return;
    };
    let text = std::fs::read_to_string(&input).unwrap();
    let (db, freq, l) = prepare(&text, Format::SpmfWithHeader, 0.20);
    let expected = read_sols(&std::fs::read_to_string(&output).unwrap());
    let vocab = db.vocabulary().clone();
    let key = move |p: &[u32]| vocab.pattern_to_string(p, " ");
    for kind in UNTIMED {
        for algo in [Algo::Default, Algo::VarFifoStamped] {
            let t = std::time::Instant::now();
            let got = mine::<TrailingStateManager>(algo, kind, &db, l, freq, &key);
            eprintln!(
                "leviathan {kind:?} {algo:?}: {} patterns in {:?}",
                got.len(),
                t.elapsed()
            );
            assert_eq!(got, expected, "{kind:?} {algo:?}");
        }
    }
    let got = mine::<CopyingStateManager>(Algo::PropFifo, Kind::Ppic, &db, l, freq, &key);
    assert_eq!(got, expected);
}

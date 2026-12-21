// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! OscaR-ML `Constraints/fem` tests (EpisodeSupportTest,
//! EpisodeSupportTTest) ported: same data, same expected episodes and
//! supports, on both state managers and with the default fix-point, AC-3
//! and AC-2001.

use std::collections::BTreeMap;
use yanju_core::{
    variables::VarId, CopyingStateManager, SearchControl, Solver, StateManager,
    TrailingStateManager,
};
use yanju_mining::data::{EventSequence, Format};
use yanju_mining::fem::{self, TimeOptions};
use yanju_propagators::{PropFifo, VarFifoStamped};

// oscar-ml/src/main/scala/oscar/ml/pm/data/fem/test/input/test.fasta
const TEST_FASTA: &str = "ABCA\nAB\n";

// .../output/test_fasta_sols_2.txt
const FASTA_SOLS_2: &str = "A #SUP: 3
A A #SUP: 2
A A B #SUP: 2
A B #SUP: 3
B #SUP: 2";

// .../input/test.ubilog.name.time.txt (`name time` per line)
const UBILOG: &str = "A 1\nB 3\nA 5\nC 6\nB 7\nA 8\nB 14\n";

// .../output/test_ubilog_sols_1_1_10_2_7.txt
const UBILOG_SOLS: &str = "A #SUP: 3
A A #SUP: 2
A A A #SUP: 1
A A B #SUP: 2
A B #SUP: 3
A B A #SUP: 1
A B A A #SUP: 1
A B A B #SUP: 1
A B B #SUP: 2
A B C #SUP: 1
A B C A #SUP: 1
A C #SUP: 1
A C A #SUP: 1
B #SUP: 3
B A #SUP: 1
B A A #SUP: 1
B A B #SUP: 1
B B #SUP: 2
B C #SUP: 1
B C A #SUP: 1
C #SUP: 1
C A #SUP: 1";

fn read_sols(s: &str) -> BTreeMap<String, usize> {
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (k, v) = l.split_once("#SUP:").unwrap();
            (k.trim().to_string(), v.trim().parse().unwrap())
        })
        .collect()
}

fn letters(p: &[u32]) -> String {
    p.iter()
        .map(|&i| ((b'A' + (i - 1) as u8) as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone, Copy, Debug)]
enum Algo {
    Default,
    PropFifo,
    VarFifoStamped,
}

fn mine<S: StateManager + Default>(
    algo: Algo,
    seq: &EventSequence,
    max_len: usize,
    minsup: usize,
    opts: Option<TimeOptions>,
) -> BTreeMap<String, usize> {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::<S>::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::<S>::new()),
    }
    let vars: Vec<VarId> = match opts {
        None => fem::post_episode_support(&mut s, max_len, minsup, seq),
        Some(o) => fem::post_episode_support_t(&mut s, max_len, minsup, seq, o),
    };
    let mut out = BTreeMap::new();
    let r = s.solve_all_with(|st| {
        let p = fem::decode(st, &vars);
        let sup = match opts {
            None => fem::support(seq, &p),
            Some(o) => fem::support_with_time(seq, &p, &o),
        };
        assert!(out.insert(letters(&p), sup).is_none(), "{p:?} found twice");
        SearchControl::Continue
    });
    assert_eq!(r.stats.solutions_found as usize, out.len());
    out
}

fn check(seq: &EventSequence, max_len: usize, minsup: usize, opts: Option<TimeOptions>, exp: &str) {
    let expected = read_sols(exp);
    for algo in [Algo::Default, Algo::PropFifo, Algo::VarFifoStamped] {
        let a = mine::<TrailingStateManager>(algo, seq, max_len, minsup, opts);
        assert_eq!(a, expected, "{algo:?} trailing");
        let b = mine::<CopyingStateManager>(algo, seq, max_len, minsup, opts);
        assert_eq!(b, expected, "{algo:?} copying");
    }
}

#[test]
fn episode_support_fasta_sup2() {
    // EpisodeSupportTest "FEM check solution (sup = 2)": protein format,
    // the two lines form one long sequence ABCAAB; lenSeqMax = 6.
    let seq = Format::ProteinLongSequence
        .read_str(TEST_FASTA)
        .unwrap()
        .into_events()
        .unwrap();
    assert_eq!(seq.items(), &[1, 2, 3, 1, 1, 2]);
    check(&seq, seq.len(), 2, None, FASTA_SOLS_2);
    // EpisodeSupportT without constraints is EpisodeSupport.
    check(
        &seq,
        seq.len(),
        2,
        Some(TimeOptions::default()),
        FASTA_SOLS_2,
    );
}

#[test]
fn episode_support_t_ubilog() {
    // EpisodeSupportTTest "FEM Time check solution (sup = 1) gap[2, 7]
    // span[1, 10]": TimeOption(minspan 1, maxspan 10, mingap 2, maxgap 7).
    let (mut items, mut times) = (Vec::new(), Vec::new());
    for l in UBILOG.lines() {
        let (n, t) = l.split_once(' ').unwrap();
        items.push((n.as_bytes()[0] - b'A' + 1) as u32);
        times.push(t.parse().unwrap());
    }
    let seq = EventSequence::new(items, Some(times)).unwrap();
    let opts = TimeOptions::new(1, 10, 2, 7);
    assert_eq!(read_sols(UBILOG_SOLS).len(), 22);
    // OscaR's expected file is OscaR's own output and misses `C A B`
    // (C@6, A@8, B@14: gaps 2 and 6, span 8): after projecting `<C>`,
    // OscaR's EpisodeSupportT drops B (no B within gap [2, 7] of C@6) from a
    // valid-item set shared by all *deeper* positions too (verified with a
    // line-by-line transliteration of the Scala). Our result is that set
    // plus `C A B`, every other support unchanged.
    let fixed = format!("{UBILOG_SOLS}\nC A B #SUP: 1");
    check(&seq, seq.len(), 1, Some(opts), &fixed);
    assert_eq!(fem::support_with_time(&seq, &[3, 1, 2], &opts), 1);
}

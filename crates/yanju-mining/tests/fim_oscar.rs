// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Ports of OscaR-ML's own fim tests (`FIMTest`, `ClosedFIMTest`,
//! `CoverSizeTest`, `CoverClosureTest`): contextPasquier99 at minsup 0.4,
//! expected patterns from the eclat (all frequent) and LCM (closed) outputs
//! shipped with OscaR, plus the empty pattern `<>` with support `n_trans`.

mod fim_common;

use fim_common::*;
use yanju_core::{Domain, Solver, StateManager, VarId};
use yanju_mining::data::{absolute_minsup, TransactionDb};
use yanju_mining::fim;

/// OscaR `data/fim/test/output/contextPasquier99-eclat-2.txt`.
const ECLAT: &str = "1 #SUP: 3
2 #SUP: 4
3 #SUP: 4
5 #SUP: 4
1 2 #SUP: 2
1 2 3 #SUP: 2
1 2 5 #SUP: 2
1 2 3 5 #SUP: 2
1 3 #SUP: 3
1 3 5 #SUP: 2
1 5 #SUP: 2
2 3 #SUP: 3
2 5 #SUP: 4
2 3 5 #SUP: 3
3 5 #SUP: 3";

/// OscaR `data/fim/test/output/contextPasquier99-lcm-2.txt`.
const LCM: &str = "3 #SUP: 4
1 2 3 5 #SUP: 2
1 3 #SUP: 3
2 5 #SUP: 4
2 3 5 #SUP: 3";

fn pasquier() -> (TransactionDb, usize) {
    let db = fixture("contextPasquier99.txt");
    let minsup = absolute_minsup(0.40, db.n_trans());
    assert_eq!((db.n_trans(), minsup), (5, 2));
    (db, minsup)
}

/// Expected `(pattern, support)` including `<>`.
fn expected(text: &str, n_trans: usize) -> Vec<Sol> {
    let mut v: Vec<Sol> = parse_solutions(text)
        .into_iter()
        .map(|(k, s)| (k, Some(s as i64)))
        .collect();
    v.push((vec![], Some(n_trans as i64)));
    v.sort();
    v
}

fn without_support(v: &[Sol]) -> Vec<Sol> {
    v.iter().map(|(k, _)| (k.clone(), None)).collect()
}

struct FimB<'a>(&'a TransactionDb, usize);
impl ModelBuilder for FimB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.0);
        fim::post_fim(s, &items, self.1, self.0).unwrap();
        (items, None)
    }
}

struct ClosedB<'a>(&'a TransactionDb, usize);
impl ModelBuilder for ClosedB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.0);
        fim::post_closed_fim(s, &items, self.1, self.0).unwrap();
        (items, None)
    }
}

/// OscaR: `FreqVar = CPIntVar(0 to nTrans)`, `FreqVar >= frequency`.
struct CoverSizeB<'a>(&'a TransactionDb, usize);
impl ModelBuilder for CoverSizeB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.0);
        let sup = s.add_int_var(Domain::from_range(self.1 as i64, self.0.n_trans() as i64));
        fim::post_cover_size(s, &items, sup, self.0).unwrap();
        (items, Some(sup))
    }
}

struct CoverClosureB<'a>(&'a TransactionDb, usize);
impl ModelBuilder for CoverClosureB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.0);
        let sup = s.add_int_var(Domain::from_range(self.1 as i64, self.0.n_trans() as i64));
        fim::post_cover_closure(s, &items, sup, self.0).unwrap();
        (items, Some(sup))
    }
}

/// `FIMTest."FIM check solution"`: 16 patterns.
#[test]
fn oscar_fim_check_solution() {
    let (db, minsup) = pasquier();
    let got = run_everywhere(&db, &FimB(&db, minsup));
    let exp = without_support(&expected(ECLAT, db.n_trans()));
    assert_eq!(got.len(), 16);
    assert_eq!(got, exp);
}

/// `ClosedFIMTest."Closed FIM check solution"`: 6 closed patterns.
#[test]
fn oscar_closed_fim_check_solution() {
    let (db, minsup) = pasquier();
    let got = run_everywhere(&db, &ClosedB(&db, minsup));
    let exp = without_support(&expected(LCM, db.n_trans()));
    assert_eq!(got.len(), 6);
    assert_eq!(got, exp);
}

/// `CoverSizeTest."FIM check solution"`: patterns and their supports.
#[test]
fn oscar_cover_size_check_solution() {
    let (db, minsup) = pasquier();
    let got = run_everywhere(&db, &CoverSizeB(&db, minsup));
    assert_eq!(got, expected(ECLAT, db.n_trans()));
}

/// `CoverClosureTest."Closed FIM check solution"`: closed patterns and
/// their supports.
#[test]
fn oscar_cover_closure_check_solution() {
    let (db, minsup) = pasquier();
    let got = run_everywhere(&db, &CoverClosureB(&db, minsup));
    assert_eq!(got, expected(LCM, db.n_trans()));
}

/// `CoverSizeTest."Coversize vs FIM with pure CP"` and
/// `CoverClosureTest."CoverClosure vs Closed FIM with pure CP"` compare the
/// global against a decomposition on mushroom; here the globals are
/// compared to each other (CoverSize vs Fim, CoverClosure vs ClosedFim, same
/// pattern sets) and to brute force on the small fixtures (mushroom: see the
/// ignored `fim_perf` test).
#[test]
fn oscar_cover_size_vs_fim_and_closure_vs_closed() {
    for (name, minsup) in [
        ("contextPasquier99.txt", 2),
        ("test.txt", 2),
        ("test.txt", 3),
    ] {
        let db = fixture(name);
        let f = run_everywhere(&db, &FimB(&db, minsup));
        let cs = run_everywhere(&db, &CoverSizeB(&db, minsup));
        assert_eq!(set_of(&f), set_of(&cs), "{name} {minsup}");
        assert_eq!(
            cs,
            bf_cover_size(&db, minsup, db.n_trans()),
            "{name} {minsup}"
        );
        let c = run_everywhere(&db, &ClosedB(&db, minsup));
        let cc = run_everywhere(&db, &CoverClosureB(&db, minsup));
        assert_eq!(set_of(&c), set_of(&cc), "{name} {minsup}");
        assert_eq!(
            cc,
            bf_cover_closure(&db, minsup, db.n_trans()),
            "{name} {minsup}"
        );
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Brute-force parity of Fim / ClosedFim / CoverSize / CoverClosure: the
//! exact solution sets (and supports) found by the solver equal a naive
//! enumeration of all itemsets, on the fixtures and on random databases,
//! on both state managers, with the default fix-point, AC-3, AC-2001, AC-4 and AC-6,
//! and with the default and the support-order branchings.

mod fim_common;

use fim_common::*;
use proptest::prelude::*;
use yanju_core::{Domain, Solver, StateManager, VarId};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim;
mod common;
use common::gen::tdb;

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

/// CoverSize / CoverClosure with the support variable's domain given
/// explicitly (`sup_values`, possibly with holes).
struct SupB<'a> {
    db: &'a TransactionDb,
    sup_values: Vec<i64>,
    closed: bool,
}
impl ModelBuilder for SupB<'_> {
    fn build<S: StateManager>(&self, s: &mut Solver<S>) -> (Vec<VarId>, Option<VarId>) {
        let items = fim::add_item_vars(s, self.db);
        let sup = s.add_int_var(Domain::from_values(&self.sup_values));
        if self.closed {
            fim::post_cover_closure(s, &items, sup, self.db).unwrap();
        } else {
            fim::post_cover_size(s, &items, sup, self.db).unwrap();
        }
        (items, Some(sup))
    }
}

fn bf_sup_in(db: &TransactionDb, values: &[i64], closed: bool) -> Vec<Sol> {
    let all = if closed {
        bf_cover_closure(db, 0, usize::MAX)
    } else {
        bf_cover_size(db, 0, usize::MAX)
    };
    all.into_iter()
        .filter(|(_, s)| values.contains(&s.unwrap()))
        .collect()
}

fn check_all(db: &TransactionDb, minsup: usize) {
    assert_eq!(
        run_everywhere(db, &FimB(db, minsup)),
        bf_frequent(db, minsup)
    );
    assert_eq!(
        run_everywhere(db, &ClosedB(db, minsup)),
        bf_closed(db, minsup)
    );
    let n = db.n_trans();
    let range: Vec<i64> = (minsup as i64..=n as i64).collect();
    if !range.is_empty() {
        for closed in [false, true] {
            let b = SupB {
                db,
                sup_values: range.clone(),
                closed,
            };
            assert_eq!(run_everywhere(db, &b), bf_sup_in(db, &range, closed));
        }
    }
}

#[test]
fn fixtures_every_minsup() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        for minsup in 0..=db.n_trans() + 1 {
            check_all(&db, minsup);
        }
    }
}

#[test]
fn fixtures_support_windows_and_holes() {
    for name in ["contextPasquier99.txt", "test.txt"] {
        let db = fixture(name);
        let n = db.n_trans() as i64;
        let doms: Vec<Vec<i64>> = vec![
            vec![2],
            vec![1, 3],
            vec![0, 2, 4],
            (2..=3).collect(),
            vec![n],
            vec![0],
        ];
        for d in doms {
            for closed in [false, true] {
                let b = SupB {
                    db: &db,
                    sup_values: d.clone(),
                    closed,
                };
                assert_eq!(
                    run_everywhere(&db, &b),
                    bf_sup_in(&db, &d, closed),
                    "{name} {d:?} closed={closed}"
                );
            }
        }
    }
}

/// One variable used for two items is rejected by every FIM-family
/// constraint (it would let ClosedFim accept a non-closed itemset).
#[test]
fn duplicate_item_variables_rejected() {
    let db = TransactionDb::new(vec![vec![1, 2, 3], vec![1]]).unwrap();
    let mut s = Solver::<yanju_core::TrailingStateManager>::new();
    let e = s.add_int_var(Domain::from_range(0, 1));
    let x = s.add_int_var(Domain::from_range(0, 1));
    let y = s.add_int_var(Domain::from_range(0, 1));
    let sup = s.add_int_var(Domain::from_range(0, 2));
    let items = vec![e, x, x, y];
    assert!(fim::post_fim(&mut s, &items, 1, &db).is_err());
    assert!(fim::post_closed_fim(&mut s, &items, 1, &db).is_err());
    assert!(fim::post_cover_size(&mut s, &items, sup, &db).is_err());
    assert!(fim::post_cover_closure(&mut s, &items, sup, &db).is_err());
}

/// Epsilon-only and empty databases.
#[test]
fn degenerate_databases() {
    let empty = TransactionDb::new(vec![]).unwrap();
    assert_eq!(empty.n_items(), 1);
    check_all(&empty, 0);
    check_all(&empty, 1);
    let blank = TransactionDb::with_n_items(vec![vec![], vec![]], Some(3)).unwrap();
    for minsup in 0..=3 {
        check_all(&blank, minsup);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn random_small_databases(db in tdb(7, 12), frac in 0.0f64..1.1) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_all(&db, minsup);
    }

    /// More than 64 transactions: several words, word removal from the
    /// sparse index, residual supports.
    #[test]
    fn random_multiword_databases(db in tdb(5, 150), frac in 0.0f64..0.8) {
        let minsup = (frac * db.n_trans() as f64) as usize;
        check_all(&db, minsup);
    }

    #[test]
    fn random_support_domains(
        db in tdb(6, 10),
        mask in proptest::collection::vec(any::<bool>(), 11),
        closed in any::<bool>(),
    ) {
        let values: Vec<i64> = (0..=db.n_trans() as i64).filter(|&v| mask[v as usize]).collect();
        prop_assume!(!values.is_empty());
        let b = SupB { db: &db, sup_values: values.clone(), closed };
        prop_assert_eq!(run_everywhere(&db, &b), bf_sup_in(&db, &values, closed));
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Zdc and the discriminative score functions: reference values, exact
//! solution-set parity of `Zdc` alone over every `(p, n)` grid point, and a
//! discriminative itemset model (two CoverSize on the positive / negative
//! parts + Zdc, maximise the score) against the brute-force optimum.

mod fim_common;

use fim_common::*;
use proptest::prelude::*;
use yanju_core::{
    CopyingStateManager, Domain, SearchControl, SolveStatus, Solver, StateManager,
    TrailingStateManager, VarId,
};
use yanju_mining::data::{Format, TransactionDb};
use yanju_mining::fim::{self, Chi2, Fisher, Gini, InfGain, Scaled, Zdc, ZdcFunction};
use yanju_propagators::WeightedSum;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn score_function_reference_values() {
    // Perfect separation of 5 positives / 5 negatives.
    assert!(close(Chi2.eval(5, 0, 5, 5), 10.0));
    assert!(close(Chi2.eval(0, 5, 5, 5), 10.0));
    assert!(close(InfGain.eval(5, 0, 5, 5), std::f64::consts::LN_2));
    assert!(close(Gini.eval(5, 0, 5, 5), 0.5));
    assert_eq!(Fisher.eval(5, 0, 5, 5), f64::INFINITY);
    // On the diagonal every score is zero.
    for f in [&Chi2 as &dyn ZdcFunction, &InfGain, &Gini, &Fisher] {
        assert!(f.eval(2, 2, 5, 5).abs() < 1e-12);
        assert!(f.eval(0, 0, 5, 5).abs() < 1e-12);
        assert!(f.eval(5, 5, 5, 5).abs() < 1e-12);
        assert!(f.eval(3, 6, 5, 10).abs() < 1e-12);
    }
    // A 2x2 table: chi2 = N (ad - bc)^2 / ((a+b)(c+d)(a+c)(b+d)).
    let (a, b, c, d) = (3.0, 1.0, 2.0, 6.0); // p=3 of 5, n=1 of 7
    let chi2 = 12.0 * (a * d - b * c) * (a * d - b * c) / ((a + b) * (c + d) * (a + c) * (b + d));
    assert!(close(Chi2.eval(3, 1, 5, 7), chi2));
    // Fisher: between / within class scatter.
    let fisher = {
        let (p, n, np, nn) = (3.0f64, 1.0f64, 5.0f64, 7.0f64);
        let mu = (p + n) / (np + nn);
        let (mp, mn) = (p / np, n / nn);
        (p * (mp - mu).powi(2) + n * (mn - mu).powi(2)) / ((p - np * mp * mp) + (n - nn * mn * mn))
    };
    assert!(close(Fisher.eval(3, 1, 5, 7), fisher));
    let s = Scaled {
        f: Chi2,
        scale: 100.0,
    };
    assert!(close(s.eval(3, 1, 5, 7), 100.0 * chi2));
    let wracc = |p: i64, n: i64, np: i64, nn: i64| p as f64 / np as f64 - n as f64 / nn as f64;
    assert!(close(wracc.eval(5, 0, 5, 5), 1.0));
}

#[test]
fn zdc_rejects_empty_classes() {
    use yanju_core::{PropId, VarId};
    assert!(Zdc::<TrailingStateManager, _>::new(
        PropId(0),
        VarId(0),
        VarId(1),
        0,
        3,
        Chi2,
        VarId(2)
    )
    .is_err());
    assert!(Zdc::<TrailingStateManager, _>::new(
        PropId(0),
        VarId(0),
        VarId(1),
        3,
        0,
        Chi2,
        VarId(2)
    )
    .is_err());
}

#[derive(Clone, Copy, Debug)]
enum F {
    Chi2,
    InfGain,
    Gini,
    Fisher,
}

/// Evaluate a [`Scaled`] built-in score.
#[derive(Clone, Copy, Debug)]
struct Score(F, f64);

impl ZdcFunction for Score {
    fn eval(&self, p: i64, n: i64, np: i64, nn: i64) -> f64 {
        let v = match self.0 {
            F::Chi2 => Chi2.eval(p, n, np, nn),
            F::InfGain => InfGain.eval(p, n, np, nn),
            F::Gini => Gini.eval(p, n, np, nn),
            F::Fisher => Fisher.eval(p, n, np, nn),
        };
        v * self.1
    }
}

fn floor_score(f: &Score, p: i64, n: i64, np: i64, nn: i64) -> Option<i64> {
    let v = f.eval(p, n, np, nn);
    (!v.is_nan()).then(|| v.floor() as i64)
}

/// All `(p, n, score)` solutions of `Zdc` alone.
#[allow(clippy::too_many_arguments)]
fn zdc_solutions<S: StateManager + Default>(
    algo: Algo,
    np: i64,
    nn: i64,
    p_dom: (i64, i64),
    n_dom: (i64, i64),
    s_dom: (i64, i64),
    f: Score,
) -> Vec<(i64, i64, i64)> {
    let mut s = solver::<S>(algo);
    let p = s.add_int_var(Domain::from_range(p_dom.0, p_dom.1));
    let n = s.add_int_var(Domain::from_range(n_dom.0, n_dom.1));
    let sc = s.add_int_var(Domain::from_range(s_dom.0, s_dom.1));
    fim::post_zdc(&mut s, p, n, np as usize, nn as usize, f, sc).unwrap();
    let mut out = Vec::new();
    s.solve_all_with(|st| {
        out.push((
            st.get_int_var(p).min(),
            st.get_int_var(n).min(),
            st.get_int_var(sc).min(),
        ));
        SearchControl::Continue
    });
    out.sort();
    out
}

fn check_zdc_grid(
    np: i64,
    nn: i64,
    p_dom: (i64, i64),
    n_dom: (i64, i64),
    s_dom: (i64, i64),
    f: Score,
) {
    let mut expected = Vec::new();
    for p in p_dom.0..=p_dom.1 {
        for n in n_dom.0..=n_dom.1 {
            if let Some(v) = floor_score(&f, p, n, np, nn) {
                if v >= s_dom.0 && v <= s_dom.1 {
                    expected.push((p, n, v));
                }
            }
        }
    }
    for algo in ALGOS {
        let t = zdc_solutions::<TrailingStateManager>(algo, np, nn, p_dom, n_dom, s_dom, f);
        assert_eq!(
            t, expected,
            "Trailing {algo:?} {f:?} np={np} nn={nn} {p_dom:?} {n_dom:?} {s_dom:?}"
        );
        let c = zdc_solutions::<CopyingStateManager>(algo, np, nn, p_dom, n_dom, s_dom, f);
        assert_eq!(c, expected, "Copying {algo:?}");
    }
}

#[test]
fn zdc_grid_examples() {
    for f in [F::Chi2, F::InfGain, F::Gini, F::Fisher] {
        for scale in [1.0, 10.0, 1000.0] {
            let sf = Score(f, scale);
            let top = (0..=6)
                .flat_map(|p| (0..=6).map(move |n| (p, n)))
                .filter_map(|(p, n)| floor_score(&sf, p, n, 6, 6))
                .filter(|&v| v < i64::MAX)
                .max()
                .unwrap();
            for lo in [0, 1, top / 3, top / 2, top, top + 1] {
                check_zdc_grid(6, 6, (0, 6), (0, 6), (lo, top.max(lo) + 2), sf);
            }
        }
    }
}

fn score_strategy() -> impl Strategy<Value = Score> {
    (
        prop_oneof![
            Just(F::Chi2),
            Just(F::InfGain),
            Just(F::Gini),
            Just(F::Fisher)
        ],
        prop_oneof![Just(1.0), Just(7.0), Just(100.0), Just(1000.0)],
    )
        .prop_map(|(f, s)| Score(f, s))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Zdc keeps exactly the grid points whose floored score is in the
    /// score domain, for random class sizes, sub-boxes and score windows.
    #[test]
    fn zdc_exact_on_random_boxes(
        np in 1i64..9, nn in 1i64..9,
        a in 0i64..9, b in 0i64..9, c in 0i64..9, d in 0i64..9,
        f in score_strategy(),
        lo_frac in 0.0f64..1.2, width in 0i64..2000,
    ) {
        let p_dom = (a.min(b).min(np), a.max(b).min(np));
        let n_dom = (c.min(d).min(nn), c.max(d).min(nn));
        let top = (0..=np)
            .flat_map(|p| (0..=nn).map(move |n| (p, n)))
            .filter_map(|(p, n)| floor_score(&f, p, n, np, nn))
            .filter(|&v| v < i64::MAX)
            .max()
            .unwrap_or(0);
        let lo = (lo_frac * top as f64) as i64;
        check_zdc_grid(np, nn, p_dom, n_dom, (lo, lo + width), f);
    }
}

// ---- discriminative itemset mining ----

/// Upper bound of `floor(f)` over the grid (finite values only).
fn grid_top(f: &Score, np: i64, nn: i64) -> i64 {
    (0..=np)
        .flat_map(|p| (0..=nn).map(move |n| (p, n)))
        .filter_map(|(p, n)| floor_score(f, p, n, np, nn))
        .filter(|&v| v < i64::MAX)
        .max()
        .unwrap_or(0)
}

/// Maximise `floor(f(p, n))` over itemsets with `p` = support in the
/// positive part and `n` in the negative part; returns the optimum.
fn solve_discriminative<S: StateManager + Default>(
    algo: Algo,
    branching: Branching,
    db: &TransactionDb,
    f: Score,
) -> Option<i64> {
    let (pos, neg) = db.split_by_label().unwrap();
    let (np, nn) = (pos.n_trans() as i64, neg.n_trans() as i64);
    let mut s = solver::<S>(algo);
    let items = fim::add_item_vars(&mut s, db);
    let p = s.add_int_var(Domain::from_range(0, np));
    let n = s.add_int_var(Domain::from_range(0, nn));
    let top = grid_top(&f, np, nn);
    let score = s.add_int_var(Domain::from_range(0, top));
    let neg_score = s.add_int_var(Domain::from_range(-top, 0));
    fim::post_cover_size(&mut s, &items, p, &pos).unwrap();
    fim::post_cover_size(&mut s, &items, n, &neg).unwrap();
    fim::post_zdc(&mut s, p, n, np as usize, nn as usize, f, score).unwrap();
    let id = s.next_prop_id();
    s.add_constraint(WeightedSum::new(id, vec![score, neg_score], vec![1, 1], 0));
    if branching == Branching::SupportOrder {
        s.set_branching(StaticOrder {
            order: fim::support_order_vars(&items, db),
        });
    }
    let r = s.minimize(neg_score);
    match r.status {
        SolveStatus::Sat => Some(-r.objective_value.unwrap()),
        SolveStatus::Unsat => None,
        st => panic!("unexpected status {st:?}"),
    }
}

fn brute_force_discriminative(db: &TransactionDb, f: &Score) -> Option<i64> {
    let (pos, neg) = db.split_by_label().unwrap();
    let (np, nn) = (pos.n_trans() as i64, neg.n_trans() as i64);
    let sp = all_supports(&pos);
    let sn = all_supports(&neg);
    let top = grid_top(f, np, nn);
    sp.iter()
        .filter_map(|(k, &p)| floor_score(f, p as i64, sn[k] as i64, np, nn))
        .filter(|&v| (0..=top).contains(&v))
        .max()
}

fn check_discriminative(db: &TransactionDb, f: Score) {
    let expected = brute_force_discriminative(db, &f);
    for algo in ALGOS {
        for br in [Branching::Default, Branching::SupportOrder] {
            let t = solve_discriminative::<TrailingStateManager>(algo, br, db, f);
            assert_eq!(t, expected, "Trailing {algo:?} {br:?} {f:?}");
            let c = solve_discriminative::<CopyingStateManager>(algo, br, db, f);
            assert_eq!(c, expected, "Copying {algo:?} {br:?} {f:?}");
        }
    }
}

/// OscaR `data/fim/withlabels/test.txt`.
#[test]
fn discriminative_on_labelled_fixture() {
    let db = Format::TdbWithLabel
        .read_str("1 2 4 1\n2 3 4 0\n1 2 4 1\n1 2 3 4 1\n2 3 0\n")
        .unwrap()
        .into_transactions()
        .unwrap();
    assert_eq!(db.labels(), Some(&[1, 0, 1, 1, 0][..]));
    for f in [F::Chi2, F::InfGain, F::Gini, F::Fisher] {
        for scale in [1.0, 100.0, 1000.0] {
            check_discriminative(&db, Score(f, scale));
        }
    }
    // {1} (or {1, 2}, {1, 4}, ...) covers all positives and no negative.
    assert_eq!(
        solve_discriminative::<TrailingStateManager>(
            Algo::Default,
            Branching::Default,
            &db,
            Score(F::Chi2, 1.0)
        ),
        Some(5)
    );
}

fn labelled_tdb() -> impl Strategy<Value = TransactionDb> {
    (2usize..=7, 2usize..=14).prop_flat_map(|(n_items, n_trans)| {
        (
            proptest::collection::vec(
                proptest::collection::vec(any::<bool>(), n_items - 1),
                n_trans,
            ),
            proptest::collection::vec(any::<bool>(), n_trans),
        )
            .prop_filter("both classes present", |(_, l)| {
                l.contains(&true) && l.contains(&false)
            })
            .prop_map(move |(rows, labels)| {
                let raw: Vec<Vec<u32>> = rows
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .enumerate()
                            .filter(|&(_, b)| b)
                            .map(|(i, _)| i as u32 + 1)
                            .collect()
                    })
                    .collect();
                TransactionDb::with_n_items(raw, Some(n_items))
                    .unwrap()
                    .with_labels(labels.into_iter().map(i32::from).collect())
                    .unwrap()
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn discriminative_matches_brute_force(db in labelled_tdb(), f in score_strategy()) {
        check_discriminative(&db, f);
    }
}

/// Every itemset with `floor(chi2) >= t` (enumeration, not optimisation).
#[test]
fn discriminative_enumeration_with_threshold() {
    let db = Format::TdbWithLabel
        .read_str("1 2 4 1\n2 3 4 0\n1 2 4 1\n1 2 3 4 1\n2 3 0\n1 3 0\n4 1\n")
        .unwrap()
        .into_transactions()
        .unwrap();
    let (pos, neg) = db.split_by_label().unwrap();
    let (np, nn) = (pos.n_trans() as i64, neg.n_trans() as i64);
    let f = Score(F::Chi2, 10.0);
    for t in [0, 5, 10, 20, 40] {
        let sp = all_supports(&pos);
        let sn = all_supports(&neg);
        let expected: Vec<Vec<u32>> = sp
            .iter()
            .filter(|(k, &p)| floor_score(&f, p as i64, sn[*k] as i64, np, nn).unwrap() >= t)
            .map(|(k, _)| k.clone())
            .collect();
        let build = |s: &mut Solver<TrailingStateManager>| -> (Vec<VarId>, Option<VarId>) {
            let items = fim::add_item_vars(s, &db);
            let p = s.add_int_var(Domain::from_range(0, np));
            let n = s.add_int_var(Domain::from_range(0, nn));
            let score = s.add_int_var(Domain::from_range(t, 1000));
            fim::post_cover_size(s, &items, p, &pos).unwrap();
            fim::post_cover_size(s, &items, n, &neg).unwrap();
            fim::post_zdc(s, p, n, np as usize, nn as usize, f, score).unwrap();
            (items, None)
        };
        for algo in ALGOS {
            let got = enumerate(algo, Branching::SupportOrder, &db, &build);
            let got: Vec<Vec<u32>> = got.into_iter().map(|(k, _)| k).collect();
            assert_eq!(got, expected, "t={t} {algo:?}");
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Learned binary decision trees: prediction, error, OscaR's string format
//! (`Display` / `FromStr`) and OscaR's `Validation`.

use crate::data::LabeledBinaryDb;
use crate::MiningError;
use std::fmt;
use std::str::FromStr;

/// Class of a leaf whose transactions are split evenly (OscaR prints `2`,
/// "undetermined").
pub const TIE: u8 = 2;

/// A binary decision tree over the features (item ids `>= 1`) of a
/// [`LabeledBinaryDb`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionTree {
    /// Split on `feature` (an item id): rows containing it go to `present`,
    /// the others to `absent`.
    Node {
        feature: u32,
        present: Box<DecisionTree>,
        absent: Box<DecisionTree>,
    },
    /// `class`: 0, 1, or [`TIE`] (as many rows of each class reached the
    /// leaf when it was learned); `error`: training rows of the other class.
    Leaf { class: u8, error: usize },
}

impl DecisionTree {
    /// The leaf of a node holding `n_pos` rows of class 1 and `n_neg` of
    /// class 0 (OscaR `leafString`): majority class, [`TIE`] on equality,
    /// error `min(n_pos, n_neg)`.
    pub fn leaf(n_pos: usize, n_neg: usize) -> Self {
        let class = match n_neg.cmp(&n_pos) {
            std::cmp::Ordering::Equal => TIE,
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Less => 1,
        };
        DecisionTree::Leaf {
            class,
            error: n_pos.min(n_neg),
        }
    }

    /// The leaf reached by `row` (sorted or not; items of the row).
    fn reach(&self, row: &[u32]) -> &DecisionTree {
        let mut t = self;
        while let DecisionTree::Node {
            feature,
            present,
            absent,
        } = t
        {
            t = if row.contains(feature) {
                present
            } else {
                absent
            };
        }
        t
    }

    /// Class of the leaf reached by `row`, as stored (0, 1 or [`TIE`];
    /// OscaR `classify`).
    pub fn classify(&self, row: &[u32]) -> u8 {
        match self.reach(row) {
            DecisionTree::Leaf { class, .. } => *class,
            DecisionTree::Node { .. } => unreachable!(),
        }
    }

    /// Predicted class of `row` (0 or 1): the leaf's class, a [`TIE`] leaf
    /// predicting 0.
    pub fn predict(&self, row: &[u32]) -> u8 {
        match self.classify(row) {
            1 => 1,
            _ => 0,
        }
    }

    /// Rows of `db` whose [`predict`](Self::predict)ion differs from their
    /// label. On the training database of a learned tree this equals the
    /// learned error (a tie leaf misclassifies half of its rows either way).
    pub fn error_on(&self, db: &LabeledBinaryDb) -> usize {
        db.rows()
            .iter()
            .zip(db.labels())
            .filter(|(r, &l)| self.predict(r) != l)
            .count()
    }

    /// Sum of the stored leaf errors (the training error of a learned tree).
    pub fn error(&self) -> usize {
        match self {
            DecisionTree::Leaf { error, .. } => *error,
            DecisionTree::Node {
                present, absent, ..
            } => present.error() + absent.error(),
        }
    }

    /// Number of split levels (0 for a single leaf).
    pub fn depth(&self) -> usize {
        match self {
            DecisionTree::Leaf { .. } => 0,
            DecisionTree::Node {
                present, absent, ..
            } => 1 + present.depth().max(absent.depth()),
        }
    }

    /// Number of leaves.
    pub fn n_leaves(&self) -> usize {
        match self {
            DecisionTree::Leaf { .. } => 1,
            DecisionTree::Node {
                present, absent, ..
            } => present.n_leaves() + absent.n_leaves(),
        }
    }

    /// OscaR's `Validation.validate` over `db`: a row is well classified
    /// if its leaf has its class **or is a [`TIE`] leaf** (OscaR counts
    /// undetermined leaves as correct, unlike [`error_on`](Self::error_on)).
    pub fn validate(&self, db: &LabeledBinaryDb) -> ValidationReport {
        let good = db
            .rows()
            .iter()
            .zip(db.labels())
            .filter(|(r, &l)| {
                let c = self.classify(r);
                c == TIE || c == l
            })
            .count();
        let size = db.n_trans();
        ValidationReport {
            test_error: size - good,
            test_size: size,
            test_accuracy: if size == 0 {
                f64::NAN
            } else {
                good as f64 / size as f64
            },
        }
    }
}

/// Result of [`DecisionTree::validate`] (OscaR prints `TestError`,
/// `TestSize`, `TestAccuracy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValidationReport {
    pub test_error: usize,
    pub test_size: usize,
    /// `(size - error) / size` (NaN for an empty database).
    pub test_accuracy: f64,
}

/// OscaR's tree syntax: `<Tree> ::= <Class>:<Error> | <Feature>(<Tree>,<Tree>)`
/// where `<Feature>` is **zero-based** (item id − 1) and the first subtree
/// is the "feature present" branch, e.g. `2(1:0,0:3)`.
impl fmt::Display for DecisionTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecisionTree::Leaf { class, error } => write!(f, "{class}:{error}"),
            DecisionTree::Node {
                feature,
                present,
                absent,
                // Feature 0 is not a valid split: printed as `-1`, which the parser
                // rejects, rather than wrapping.
            } => write!(f, "{}({present},{absent})", i64::from(*feature) - 1),
        }
    }
}

/// Parses OscaR's tree syntax (see the `Display` impl; port of the parser
/// of OscaR's `Validation`). Leaf classes must be 0, 1 or 2.
impl FromStr for DecisionTree {
    type Err = MiningError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let b = s.trim().as_bytes();
        let mut pos = 0;
        let t = parse_tree(b, &mut pos, 0)?;
        if pos != b.len() {
            return Err(bad_tree(pos, "trailing characters"));
        }
        Ok(t)
    }
}

fn bad_tree(pos: usize, msg: &str) -> MiningError {
    MiningError::Parse {
        format: "decision tree",
        line: 1,
        msg: format!("column {}: {msg}", pos + 1),
    }
}

fn parse_int(b: &[u8], pos: &mut usize) -> Result<u64, MiningError> {
    let start = *pos;
    while *pos < b.len() && b[*pos].is_ascii_digit() {
        *pos += 1;
    }
    std::str::from_utf8(&b[start..*pos])
        .ok()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| bad_tree(start, "expected a number"))
}

fn expect(b: &[u8], pos: &mut usize, c: u8) -> Result<(), MiningError> {
    if b.get(*pos) == Some(&c) {
        *pos += 1;
        Ok(())
    } else {
        Err(bad_tree(*pos, &format!("expected '{}'", c as char)))
    }
}

/// Nesting limit of the parser (a tree deeper than this is certainly not a
/// learned tree; keeps the recursion bounded on hostile input).
const MAX_PARSE_DEPTH: usize = 512;

fn parse_tree(b: &[u8], pos: &mut usize, depth: usize) -> Result<DecisionTree, MiningError> {
    if depth > MAX_PARSE_DEPTH {
        return Err(bad_tree(*pos, "tree too deep"));
    }
    let start = *pos;
    let v = parse_int(b, pos)?;
    match b.get(*pos) {
        Some(b':') => {
            *pos += 1;
            let error = parse_int(b, pos)?;
            let class = u8::try_from(v)
                .ok()
                .filter(|&c| c <= TIE)
                .ok_or_else(|| bad_tree(start, "leaf class must be 0, 1 or 2"))?;
            let error =
                usize::try_from(error).map_err(|_| bad_tree(start, "leaf error too large"))?;
            Ok(DecisionTree::Leaf { class, error })
        }
        Some(b'(') => {
            *pos += 1;
            let feature = v
                .checked_add(1)
                .and_then(|f| u32::try_from(f).ok())
                .filter(|&f| f <= crate::data::MAX_ITEM_ID)
                .ok_or_else(|| bad_tree(start, "feature id too large"))?;
            let present = parse_tree(b, pos, depth + 1)?;
            expect(b, pos, b',')?;
            let absent = parse_tree(b, pos, depth + 1)?;
            expect(b, pos, b')')?;
            Ok(DecisionTree::Node {
                feature,
                present: Box::new(present),
                absent: Box::new(absent),
            })
        }
        _ => Err(bad_tree(*pos, "expected ':' or '('")),
    }
}

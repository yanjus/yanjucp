// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{check_item, resolve_n_items, TransactionDb};
use crate::MiningError;

/// Binary-feature classification data (decision-tree part). Features are items
/// `1..n_items`; labels are 0 (negative, OscaR "M") or 1 (positive, "P").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabeledBinaryDb {
    rows: Vec<Box<[u32]>>,
    labels: Vec<u8>,
    n_items: usize,
}

impl LabeledBinaryDb {
    /// `n_items = max(max item + 1, n_items)` when given. Rows are sorted and deduplicated.
    pub fn new(
        rows: Vec<Vec<u32>>,
        labels: Vec<u8>,
        n_items: Option<usize>,
    ) -> Result<Self, MiningError> {
        if rows.len() != labels.len() {
            return Err(MiningError::InvalidParameter(format!(
                "{} labels for {} rows",
                labels.len(),
                rows.len()
            )));
        }
        if labels.iter().any(|&l| l > 1) {
            return Err(MiningError::InvalidParameter(
                "class labels must be 0 or 1".into(),
            ));
        }
        let mut out = Vec::with_capacity(rows.len());
        for mut r in rows {
            for &i in &r {
                check_item(i)?;
            }
            r.sort_unstable();
            r.dedup();
            out.push(r.into_boxed_slice());
        }
        let n = resolve_n_items(out.iter().flat_map(|r| r.iter()), None)?;
        let n_items = n.max(n_items.unwrap_or(0));
        Ok(Self {
            rows: out,
            labels,
            n_items,
        })
    }

    /// `max feature + 1` (or the declared width + 1).
    pub fn n_items(&self) -> usize {
        self.n_items
    }
    /// Number of binary features (`n_items - 1`).
    pub fn n_features(&self) -> usize {
        self.n_items - 1
    }
    pub fn n_trans(&self) -> usize {
        self.rows.len()
    }
    /// Transactions of class 1 (`nbTransP`).
    pub fn n_pos(&self) -> usize {
        self.labels.iter().filter(|&&l| l == 1).count()
    }
    /// Transactions of class 0 (`nbTransM`).
    pub fn n_neg(&self) -> usize {
        self.labels.iter().filter(|&&l| l == 0).count()
    }
    /// `min(n_pos, n_neg)`: trivial upper bound on the misclassification error.
    pub fn error_ub(&self) -> usize {
        self.n_pos().min(self.n_neg())
    }
    pub fn rows(&self) -> &[Box<[u32]>] {
        &self.rows
    }
    pub fn labels(&self) -> &[u8] {
        &self.labels
    }
    pub fn density(&self) -> f64 {
        let cells = self.rows.len() * self.n_features();
        if cells == 0 {
            return 0.0;
        }
        self.rows.iter().map(|r| r.len()).sum::<usize>() as f64 / cells as f64
    }

    /// Per-item bitset cover over the transactions of class `label` only
    /// (OscaR `dataM` for 0 / `dataP` for 1); bit `k` is the k-th transaction
    /// of that class. One entry per item id (`len == n_items`), `ceil(n_class / 64)` words each.
    pub fn class_cover_bitsets(&self, label: u8) -> Vec<Vec<u64>> {
        let n = self.labels.iter().filter(|&&l| l == label).count();
        let mut v = vec![vec![0u64; n.div_ceil(64)]; self.n_items];
        let mut k = 0;
        for (r, &l) in self.rows.iter().zip(&self.labels) {
            if l != label {
                continue;
            }
            for &i in r.iter() {
                v[i as usize][k / 64] |= 1 << (k % 64);
            }
            k += 1;
        }
        v
    }

    /// As a [`TransactionDb`] with labels (`n_items` preserved).
    pub fn to_transaction_db(&self) -> Result<TransactionDb, MiningError> {
        TransactionDb::with_n_items(
            self.rows.iter().map(|r| r.to_vec()).collect(),
            Some(self.n_items),
        )?
        .with_labels(self.labels.iter().map(|&l| l as i32).collect())
    }
}

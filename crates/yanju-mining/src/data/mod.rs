// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Typed databases, vocabulary, OscaR file formats and preprocessing.
//!
//! Conventions (inherited from OscaR): item `0` is epsilon, real items are
//! `1..n_items` and `n_items = max_item_id + 1`. Numeric formats keep item
//! ids as written in the file (identity vocabulary).
//!
//! - [`TransactionDb`]: itemset databases (FIM), optional class labels.
//! - [`SequenceDb`]: sequence databases (SPM), optional timestamps, plus the
//!   helper tables of OscaR's `DatasetUtils`.
//! - [`EventSequence`]: one long sequence (FEM), optional timestamps.
//! - [`ItemsetSeqDb`]: sequences of itemsets (SPADE language).
//! - [`LabeledBinaryDb`]: binary-feature classification data (trees).
//! - [`Format`] / [`Dataset`]: readers, writers and format detection.

mod events;
mod format;
mod isdb;
mod labeled;
mod sdb;
mod tdb;
mod vocab;

pub use events::EventSequence;
pub use format::{Dataset, DatasetKind, Format};
pub use isdb::ItemsetSeqDb;
pub use labeled::LabeledBinaryDb;
pub use sdb::{SequenceDb, SpmTables};
pub use tdb::{ItemOrder, Reindex, TransactionDb};
pub use vocab::Vocabulary;

use crate::MiningError;

/// Largest accepted item id. Guards against allocating tables sized by an
/// untrusted id read from a file.
pub const MAX_ITEM_ID: u32 = 10_000_000;

/// OscaR's minimum-support rule: a value in `(0, 1)` is a fraction of
/// `total` (rounded up), anything else is truncated to an absolute count.
pub fn absolute_minsup(minsup: f64, total: usize) -> usize {
    if minsup.is_nan() || minsup <= 0.0 {
        0
    } else if minsup < 1.0 {
        (minsup * total as f64).ceil() as usize
    } else {
        minsup as usize
    }
}

/// Ids `1..sup.len()` (ascending) with `sup[id] >= minsup`.
pub(crate) fn frequent_ids(sup: &[usize], minsup: usize) -> Vec<u32> {
    (1..sup.len() as u32)
        .filter(|&i| sup[i as usize] >= minsup)
        .collect()
}

pub(crate) fn check_item(item: u32) -> Result<(), MiningError> {
    if item == 0 {
        Err(MiningError::InvalidParameter(
            "item 0 is reserved for epsilon; items start at 1".into(),
        ))
    } else if item > MAX_ITEM_ID {
        Err(MiningError::InvalidParameter(format!(
            "item id {item} exceeds the maximum {MAX_ITEM_ID}"
        )))
    } else {
        Ok(())
    }
}

/// `max item + 1` (1 when there are no items), checked against `declared`.
pub(crate) fn resolve_n_items<'a>(
    items: impl Iterator<Item = &'a u32>,
    declared: Option<usize>,
) -> Result<usize, MiningError> {
    let n = items.copied().max().map_or(1, |m| m as usize + 1);
    match declared {
        Some(d) if d < n => Err(MiningError::InvalidParameter(format!(
            "n_items {d} is smaller than max item + 1 = {n}"
        ))),
        Some(d) => Ok(d),
        None => Ok(n),
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use std::borrow::Cow;
use std::collections::HashMap;

/// Maps external string tokens to dense item ids and back.
///
/// The default (identity) vocabulary names item `i` as `"i"` and parses
/// numeric tokens back unchanged. Named vocabularies (from file headers or
/// token mode) store `names[id]`; slot 0 is epsilon (`"eps."`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vocabulary {
    names: Vec<String>,
    index: HashMap<String, u32>,
}

impl Vocabulary {
    /// Numeric ids as written.
    pub fn identity() -> Self {
        Self::default()
    }

    /// Named vocabulary holding only epsilon; fill with [`intern`](Self::intern).
    pub fn with_epsilon() -> Self {
        Self::from_names(vec!["eps.".to_string()])
    }

    /// `names[id]` is the name of item `id` (duplicates: first one wins on lookup).
    pub fn from_names(names: Vec<String>) -> Self {
        let mut index = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            index.entry(n.clone()).or_insert(i as u32);
        }
        Self { names, index }
    }

    pub fn is_identity(&self) -> bool {
        self.names.is_empty()
    }

    /// Number of named ids (0 for the identity vocabulary).
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Id of `token`, adding it as a new item if unknown (switches an
    /// identity vocabulary to named mode).
    pub fn intern(&mut self, token: &str) -> u32 {
        if self.names.is_empty() {
            self.names.push("eps.".to_string());
            self.index.insert("eps.".to_string(), 0);
        }
        if let Some(&id) = self.index.get(token) {
            return id;
        }
        let id = self.names.len() as u32;
        self.names.push(token.to_string());
        self.index.insert(token.to_string(), id);
        id
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        if self.is_identity() {
            token.parse().ok()
        } else {
            self.index.get(token).copied()
        }
    }

    pub fn name(&self, id: u32) -> Cow<'_, str> {
        match self.names.get(id as usize) {
            Some(n) => Cow::Borrowed(n),
            None => Cow::Owned(id.to_string()),
        }
    }

    pub fn pattern_to_string(&self, pattern: &[u32], sep: &str) -> String {
        pattern
            .iter()
            .map(|&i| self.name(i))
            .collect::<Vec<_>>()
            .join(sep)
    }

    /// Vocabulary of a reindexed database: new id `k` gets the old name `new_to_old[k]`.
    pub(crate) fn remap(&self, new_to_old: &[u32]) -> Self {
        Self::from_names(
            new_to_old
                .iter()
                .map(|&o| self.name(o).into_owned())
                .collect(),
        )
    }
}

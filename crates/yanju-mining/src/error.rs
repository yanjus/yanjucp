// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Error type of yanju-mining (data loading and model building; never used on
//! the propagation hot path, which reports `PropagResult::Failure`).

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MiningError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{format} parse error at line {line}: {msg}")]
    Parse {
        format: &'static str,
        line: usize,
        msg: String,
    },
    #[error("cannot detect the format of {0}")]
    UnknownFormat(String),
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}

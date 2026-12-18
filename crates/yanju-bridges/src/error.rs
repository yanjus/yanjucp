// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bridge error enum (specs.md Feature 4 edge cases).

use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BridgeError {
    #[error("JVM not found: {0}")]
    JvmNotFound(String),
    #[error("Gecode version mismatch: expected {expected}, found {found}")]
    GecodeVersionMismatch { expected: String, found: String },
    #[error("constraint `{constraint}` is not supported by backend `{backend}`")]
    UnsupportedFeature { constraint: String, backend: String },
    #[error("bridge timed out after {0} ms")]
    BridgeTimeout(u64),
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error("model exceeds resource limit: {0}")]
    ResourceLimit(String),
    #[error("backend `{0}` is unavailable (native bridge not implemented or not built)")]
    Unavailable(String),
    #[error("panic across the FFI/worker boundary: {0}")]
    FfiPanic(String),
    #[error("too many timed-out workers still running ({0}); refusing new timed runs")]
    WorkerLimit(usize),
    #[error("bridge not ready: {0}")]
    NotReady(String),
}

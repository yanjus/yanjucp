// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Load and solve plumbing shared by the out-of-process bridges (the JVM
//! glue runner of [`crate::jvm`] and the Gecode shim of `gecode.rs`): both
//! encode the model with [`crate::textproto`] on load and get a
//! [`Decoded`] result back from one external run per solve.

use crate::backend::Backend;
use crate::error::BridgeError;
use crate::model::{CpModel, ModelLimits};
use crate::textproto::{self, Decoded};
use std::sync::Arc;
use yanju_core::{SolveConfig, SolveResult};

/// A model checked against the limits and the backend, in the text format.
#[derive(Debug)]
pub(crate) struct Loaded {
    #[cfg_attr(all(not(gecode_shim), not(feature = "jvm-bridge")), allow(dead_code))]
    pub text: Arc<str>,
    #[cfg_attr(all(not(gecode_shim), not(feature = "jvm-bridge")), allow(dead_code))]
    pub n_vars: usize,
    pub objective: Option<u32>,
}

impl Loaded {
    /// Check `model` against `limits` and `backend`'s capability table, then
    /// encode it (heuristic `InputOrder` when the model names none).
    pub fn encode(
        model: &CpModel,
        backend: Backend,
        limits: &ModelLimits,
    ) -> Result<Self, BridgeError> {
        model.check_limits(limits)?;
        backend.validate_model(model)?;
        let h = model.search.heuristic.as_deref().unwrap_or("InputOrder");
        Ok(Loaded {
            text: textproto::encode_model(model, h)?.into(),
            n_vars: model.vars.len(),
            objective: model.objective.as_ref().map(|o| o.var),
        })
    }
}

/// One external solver run on the loaded model.
pub(crate) trait ShimCall {
    /// The loaded model, if any.
    fn loaded_model(&self) -> Option<&Loaded>;

    /// One run: `max_solutions` <= 0 means all (enumeration, or optimise to
    /// the end). Returns the decoded result and the wall time in ms.
    fn call(&self, cfg: &SolveConfig, max_solutions: i64) -> Result<(Decoded, u64), BridgeError>;

    fn loaded(&self) -> Result<&Loaded, BridgeError> {
        self.loaded_model()
            .ok_or_else(|| BridgeError::NotReady("no model loaded".into()))
    }

    /// First solution, or the optimum when the model has an objective.
    fn run_first(&self, cfg: &SolveConfig) -> Result<SolveResult, BridgeError> {
        let obj = self.loaded()?.objective;
        let (d, ms) = self.call(cfg, if obj.is_none() { 1 } else { 0 })?;
        Ok(d.into_result(obj, ms))
    }

    /// Every solution (at most `max + 1`), models without an objective only.
    fn run_all(
        &self,
        cfg: &SolveConfig,
        max: Option<usize>,
    ) -> Result<(Vec<Vec<i64>>, SolveResult), BridgeError> {
        if self.loaded()?.objective.is_some() {
            return Err(BridgeError::InvalidModel(
                "solve_all does not support an objective".into(),
            ));
        }
        let cap = max.map_or(0, |m| i64::try_from(m).unwrap_or(i64::MAX - 1) + 1);
        let (mut d, ms) = self.call(cfg, cap)?;
        // `into_result` reads the last solution only: move the others out.
        let all = std::mem::take(&mut d.solutions);
        d.solutions.extend(all.last().cloned());
        Ok((all, d.into_result(None, ms)))
    }
}

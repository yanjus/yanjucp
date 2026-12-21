// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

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
        model.check_limits_lowered(limits)?;
        backend.validate_model(model)?;
        let model = &*model.lower_binary();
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pred(w: i64) -> CpModel {
        let j = format!(
            r#"{{"vars":[{{"name":"x","min":0,"max":{w}}},{{"name":"y","min":0,"max":{w}}}],
            "constraints":[{{"kind":"BinaryPredicate","vars":[0,1],"params":[0,1,0]}}],
            "search":{{"branching":[]}}}}"#
        );
        serde_json::from_str(&j).unwrap()
    }

    /// 2^26 hull pairs pass `max_binary_pairs` but not the table limits.
    #[test]
    fn predicate_lowering_is_charged_before_it_is_built() {
        let m = pred(8191);
        let lim = ModelLimits::default();
        assert!(m.check_limits(&lim).is_ok(), "native path: pairs only");
        assert!(matches!(
            Loaded::encode(&m, Backend::Gecode, &lim),
            Err(BridgeError::ResourceLimit(_))
        ));
        assert!(matches!(
            m.check_limits_lowered(&lim),
            Err(BridgeError::ResourceLimit(_))
        ));
    }

    /// Entries are charged at 2 per tuple, tuples at 1.
    #[test]
    fn predicate_lowering_boundaries() {
        let m = pred(3); // 16 pairs
        let at = |t, e| ModelLimits {
            max_table_tuples: t,
            max_constraint_entries: e,
            ..ModelLimits::default()
        };
        assert!(m.check_limits_lowered(&at(16, 34)).is_ok());
        assert!(m.check_limits_lowered(&at(15, 34)).is_err());
        assert!(m.check_limits_lowered(&at(16, 33)).is_err());
    }

    #[test]
    fn small_predicate_still_lowers() {
        let l = Loaded::encode(&pred(3), Backend::Gecode, &ModelLimits::default()).unwrap();
        assert_eq!(l.n_vars, 2);
        let low = pred(3);
        assert_eq!(low.lower_binary().constraints[0].params.len(), 2 * 12);
    }
}

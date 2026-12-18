// YAnJu CP Solver (Yet ANother JUstified) - yanju-extensions
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-extensions: ML-guided propagators, heuristics, and data-mining extractors.
//! See specs.md § Feature 9 — CP×Learning Extension Points.
//! Unit tests: #[cfg(test)] at bottom.

use yanju_core::{
    state::StateManager,
    variables::VariableStore,
    PropagResult, {BranchingHeuristic, Decision, Propagator},
};
use yanju_trace::Tracer;

// ---- ML Propagator -------------------------------------------------------

/// A propagator that uses an ML model to guide pruning decisions.
/// The model receives the current variable domains and predicts which values
/// to prune, subject to soundness verification.
pub trait MLModel: Send + Sync {
    /// Given domain sizes, return a list of (var_idx, value) pairs to remove.
    fn predict_prunings(&self, domain_sizes: &[usize]) -> Vec<(usize, i64)>;
}

/// Wraps an ML model as a Propagator.
/// Safety contract: model predictions are SUGGESTIONS only; the propagator
/// must verify each removal does not violate soundness before applying it.
pub struct MLPropagator<S: StateManager, M: MLModel> {
    pub model: M,
    pub id: yanju_core::variables::PropId,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager, M: MLModel> MLPropagator<S, M> {
    pub fn new(_model: M, _id: yanju_core::variables::PropId) -> Self {
        // TODO: initialise fields
        todo!("implement MLPropagator::new")
    }
}

impl<S: StateManager, M: MLModel + 'static> Propagator<S> for MLPropagator<S, M> {
    fn propagate(&mut self, _sm: &mut S, _store: &mut VariableStore<S>) -> PropagResult {
        // TODO:
        //   1. collect domain sizes
        //   2. call self.model.predict_prunings(...)
        //   3. for each (var, val): verify soundness, then store.remove_value(var, val, sm)
        //   4. return Changed / NoChange / Failure appropriately
        todo!("implement MLPropagator::propagate")
    }
    fn name(&self) -> &'static str {
        "MLPropagator"
    }
    fn id(&self) -> yanju_core::variables::PropId {
        self.id
    }
}

// ---- ML Heuristic -------------------------------------------------------

/// A branching heuristic driven by an ML model.
pub trait BranchingModel: Send + Sync {
    /// Given domain sizes and degrees, return the index of the variable to branch on.
    fn select_variable(&self, domain_sizes: &[usize], degrees: &[usize]) -> Option<usize>;
}

pub struct MLHeuristic<S: StateManager, M: BranchingModel> {
    pub model: M,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager, M: BranchingModel> MLHeuristic<S, M> {
    pub fn new(_model: M) -> Self {
        // TODO
        todo!("implement MLHeuristic::new")
    }
}

impl<S: StateManager, M: BranchingModel> BranchingHeuristic<S> for MLHeuristic<S, M> {
    fn next_decision(&mut self, _vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        // TODO:
        //   1. collect domain sizes and degrees
        //   2. call self.model.select_variable(...)
        //   3. if None, return None
        //   4. else return Decision::assign(var_id, min_value)
        todo!("implement MLHeuristic::next_decision")
    }
}

// ---- Data Mining Extractor -----------------------------------------------

/// Extracts structural features from a trace for data-mining / ML training.
pub struct DataMiningExtractor {
    tracer: std::sync::Arc<std::sync::Mutex<Tracer>>,
}

impl DataMiningExtractor {
    pub fn new(_tracer: std::sync::Arc<std::sync::Mutex<Tracer>>) -> Self {
        // TODO
        todo!("implement DataMiningExtractor::new")
    }

    /// The tracer whose events [`DataMiningExtractor::extract_features`] reads.
    pub fn tracer(&self) -> &std::sync::Arc<std::sync::Mutex<Tracer>> {
        &self.tracer
    }

    /// Extract a feature vector from the events accumulated so far.
    /// Returns one f64 per feature dimension (see specs.md § Feature 9).
    pub fn extract_features(&self) -> Vec<f64> {
        // TODO: drain tracer events, compute aggregates (pruning rate, search depth stats, etc.)
        todo!("implement DataMiningExtractor::extract_features")
    }
}

// ---- Reinforcement Learner -----------------------------------------------

/// Online RL agent that updates the ML model after each solution/failure.
pub struct ReinforcementLearner<M: BranchingModel> {
    pub model: M,
    pub learning_rate: f64,
}

impl<M: BranchingModel> ReinforcementLearner<M> {
    pub fn new(_model: M, _learning_rate: f64) -> Self {
        // TODO
        todo!("implement ReinforcementLearner::new")
    }

    /// Call after a solution is found (positive reward).
    pub fn reward(&mut self, _decisions: &[(usize, i64)]) {
        // TODO: update model weights using the given decision trace
        todo!("implement ReinforcementLearner::reward")
    }

    /// Call after a failure (negative reward).
    pub fn penalise(&mut self, _decisions: &[(usize, i64)]) {
        // TODO: update model weights using the given decision trace
        todo!("implement ReinforcementLearner::penalise")
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // A trivial no-op ML model for testing.
    struct NoOpModel;

    impl MLModel for NoOpModel {
        fn predict_prunings(&self, _domain_sizes: &[usize]) -> Vec<(usize, i64)> {
            vec![] // no predictions
        }
    }

    struct NoOpBranchingModel;

    impl BranchingModel for NoOpBranchingModel {
        fn select_variable(&self, domain_sizes: &[usize], _degrees: &[usize]) -> Option<usize> {
            // Always pick first unfixed variable (domain_size > 1)
            domain_sizes.iter().position(|&s| s > 1)
        }
    }

    #[test]
    fn test_ml_wrappers_fit_the_core_traits() {
        // Compile-time check only: the wrappers are usable as a propagator
        // and a branching heuristic (their bodies are extension points).
        type Sm = yanju_core::state::TrailingStateManager;
        fn is_propagator<P: Propagator<Sm>>() {}
        fn is_heuristic<H: BranchingHeuristic<Sm>>() {}
        is_propagator::<MLPropagator<Sm, NoOpModel>>();
        is_heuristic::<MLHeuristic<Sm, NoOpBranchingModel>>();
    }

    #[test]
    fn test_no_op_branching_model_selects_first_unfixed() {
        // The NoOpBranchingModel itself is not todo!, test it directly.
        let m = NoOpBranchingModel;
        let domains = vec![1, 1, 3, 1]; // only index 2 is unfixed
        assert_eq!(m.select_variable(&domains, &[0; 4]), Some(2));
    }

    #[test]
    fn test_no_op_branching_model_returns_none_when_all_fixed() {
        let m = NoOpBranchingModel;
        let domains = vec![1, 1, 1];
        assert_eq!(m.select_variable(&domains, &[0; 3]), None);
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The engines renamed from `Ac3` / `Ac2001` / `Ac4` / `Ac6` (specs.md
//! Feature 2): new type and module names, and `inspired_by()` values.
//!
//! Assumed API: `inspired_by(&self) -> &'static str` is an inherent method on
//! each engine (not a `ConsistencyAlgorithm` trait method).

use yanju_core::state::{CopyingStateManager, TrailingStateManager};
use yanju_propagators::prop_counter_lifo::PropCounterLifo as ModPropCounterLifo;
use yanju_propagators::prop_cyclic_sweep::PropCyclicSweep as ModPropCyclicSweep;
use yanju_propagators::prop_fifo::PropFifo as ModPropFifo;
use yanju_propagators::var_fifo_stamped::VarFifoStamped as ModVarFifoStamped;
use yanju_propagators::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};

#[test]
fn test_inspired_by_values() {
    assert_eq!(
        PropFifo::<TrailingStateManager>::new().inspired_by(),
        "AC-3"
    );
    assert_eq!(
        VarFifoStamped::<TrailingStateManager>::new().inspired_by(),
        "AC-2001"
    );
    assert_eq!(
        PropCounterLifo::<TrailingStateManager>::new().inspired_by(),
        "AC-4"
    );
    assert_eq!(
        PropCyclicSweep::<TrailingStateManager>::new().inspired_by(),
        "AC-6"
    );
}

#[test]
fn test_inspired_by_is_state_manager_independent() {
    assert_eq!(PropFifo::<CopyingStateManager>::new().inspired_by(), "AC-3");
    assert_eq!(
        VarFifoStamped::<CopyingStateManager>::new().inspired_by(),
        "AC-2001"
    );
    assert_eq!(
        PropCounterLifo::<CopyingStateManager>::new().inspired_by(),
        "AC-4"
    );
    assert_eq!(
        PropCyclicSweep::<CopyingStateManager>::new().inspired_by(),
        "AC-6"
    );
}

#[test]
fn test_engine_module_paths_match_crate_root_names() {
    // The module files are prop_fifo.rs, var_fifo_stamped.rs,
    // prop_counter_lifo.rs and prop_cyclic_sweep.rs; the types are re-exported
    // at the crate root under the same names.
    let a: ModPropFifo<TrailingStateManager> = PropFifo::new();
    let b: ModVarFifoStamped<TrailingStateManager> = VarFifoStamped::new();
    let c: ModPropCounterLifo<TrailingStateManager> = PropCounterLifo::new();
    let d: ModPropCyclicSweep<TrailingStateManager> = PropCyclicSweep::new();
    assert_eq!(a.inspired_by(), "AC-3");
    assert_eq!(b.inspired_by(), "AC-2001");
    assert_eq!(c.inspired_by(), "AC-4");
    assert_eq!(d.inspired_by(), "AC-6");
}

#[test]
fn test_engines_are_consistency_algorithms() {
    use yanju_core::{solver::Solver, ConsistencyAlgorithm};
    fn takes<S: yanju_core::state::StateManager, A: ConsistencyAlgorithm<S>>(_: &A) {}
    takes::<TrailingStateManager, _>(&PropFifo::<TrailingStateManager>::new());
    takes::<TrailingStateManager, _>(&VarFifoStamped::<TrailingStateManager>::new());
    takes::<TrailingStateManager, _>(&PropCounterLifo::<TrailingStateManager>::new());
    takes::<TrailingStateManager, _>(&PropCyclicSweep::<TrailingStateManager>::new());
    // Each engine can be installed on a solver.
    let mut s = Solver::<TrailingStateManager>::new();
    s.add_property(PropFifo::new());
    s.add_property(VarFifoStamped::new());
    s.add_property(PropCounterLifo::new());
    s.add_property(PropCyclicSweep::new());
}

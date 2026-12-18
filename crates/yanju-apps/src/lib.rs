// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-apps: application-specific constraint libraries for VRP, Routing, Scheduling.
//! See specs.md § Feature 5: Application Libraries.

pub mod cvrp;
mod cvrp_seqvar;
pub mod error;
mod model_util;
pub mod routing;
pub mod scheduling;
pub mod tour;
pub mod vrp;
mod vrp_lns;

pub use cvrp::{
    LnsOptions, SolutionViolation, VrpSolution, VrpSolveOptions, DEFAULT_LNS_NODE_BUDGET,
};
pub use error::SolveError;
pub use routing::{RoutingModel, RoutingViolation};
pub use scheduling::{SchedModel, SchedViolation, Schedule};
pub use tour::Route;
pub use vrp::{PropertyViolation, VrpModel};

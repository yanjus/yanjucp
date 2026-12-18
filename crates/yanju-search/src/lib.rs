// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-search: branching heuristics and search strategies.
//! See specs.md § Feature 3: Pluggable Search.

pub mod and_or;
pub mod heuristics;
pub mod lns;
pub mod seqvar;
pub mod static_order;
pub mod strategies;
mod util;

pub use and_or::{and_or_search, AndOrConfig, AndOrProblem, AndOrResult, AndOrStats, Expansion};
pub use heuristics::{DomDeg, DomWDeg, FirstFail, ImpactBased, RandomVal, RandomVar, SplitMix64};
pub use lns::{LnsContext, LnsNeighbourhood, Neighbourhood};
pub use seqvar::{SeqCheapestInsertion, SeqFirstFail, SeqRoutingInsertion};
pub use static_order::{StaticOrder, ValueOrder};
pub use strategies::{DfsStrategy, LnsStrategy, PortfolioSolver, RestartStrategy};

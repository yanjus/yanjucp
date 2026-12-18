// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Helpers shared by the integration tests: proptest generators of
//! databases and time options ([`gen`]) and brute-force oracles
//! ([`oracle`]). Each generator reproduces the strategy of the tests that
//! use it exactly, so their `.proptest-regressions` seeds keep their
//! meaning.
#![allow(dead_code)]

pub mod gen;
pub mod oracle;

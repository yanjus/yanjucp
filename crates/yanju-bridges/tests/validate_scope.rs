// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `validate` checks repeated scope variables of the GAC kinds in
//! O(n log n), not O(n^2).

use std::time::{Duration, Instant};
use yanju_bridges::model::{ConstraintSpec, CpModel, SearchSpec, VarSpec};
use yanju_bridges::BridgeError;

fn model(scope: Vec<u32>, n: usize) -> CpModel {
    CpModel {
        vars: (0..n)
            .map(|i| VarSpec {
                name: format!("x{i}"),
                min: 0,
                max: 1,
            })
            .collect(),
        constraints: vec![ConstraintSpec {
            kind: "GacNegativeTable".into(),
            params: vec![0; 1 + scope.len()],
            vars: scope,
        }],
        objective: None,
        search: SearchSpec::default(),
    }
}

#[test]
fn large_scope_repeat_check_is_fast() {
    let n = 100_000u32;
    let ok = model((0..n).collect(), n as usize);
    let mut dup: Vec<u32> = (0..n).collect();
    *dup.last_mut().unwrap() = 0;
    let bad = model(dup, n as usize);
    let t = Instant::now();
    assert!(ok.validate().is_ok());
    assert!(matches!(bad.validate(), Err(BridgeError::InvalidModel(_))));
    assert!(
        t.elapsed() < Duration::from_millis(500),
        "{:?}",
        t.elapsed()
    );
}

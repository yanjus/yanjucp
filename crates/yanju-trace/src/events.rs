// YAnJu CP Solver (Yet ANother JUstified) - yanju-trace
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Trace event definitions.
//! See specs.md § Feature 6 — Tracing system.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use yanju_core::{domain::PropagResult, variables::VarId};

/// A single trace event emitted during search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TraceEvent {
    /// A variable's domain was pruned (value removed).
    DomainPruned {
        var: VarId,
        value: i64,
        /// Step counter at time of event
        step: u64,
    },

    /// A variable was assigned a value.
    VarAssigned { var: VarId, value: i64, step: u64 },

    /// A variable's minimum was updated (update_min called).
    MinUpdated {
        var: VarId,
        old_min: i64,
        new_min: i64,
        step: u64,
    },

    /// A variable's maximum was updated (update_max called).
    MaxUpdated {
        var: VarId,
        old_max: i64,
        new_max: i64,
        step: u64,
    },

    /// A propagation call started.
    /// `propagator_name` is usually a static name (no allocation per event);
    /// it serialises exactly like a `String`.
    PropagationStarted {
        propagator_name: Cow<'static, str>,
        step: u64,
    },

    /// A propagation call finished with the given result.
    PropagationFinished {
        propagator_name: Cow<'static, str>,
        result: PropagResultTag,
        step: u64,
    },

    /// Search descended to a new depth (push/branching decision).
    SearchPush {
        depth: u32,
        decision_var: VarId,
        decision_value: i64,
        step: u64,
    },

    /// Search backtracked (pop).
    SearchPop { depth: u32, step: u64 },

    /// A complete solution was found.
    SolutionFound {
        step: u64,
        /// Current objective value, if any.
        objective: Option<i64>,
    },

    /// A solver-state snapshot was stored.
    SnapshotTaken {
        snapshot_id: u64,
        depth: u32,
        step: u64,
    },

    /// A snapshot could not be taken (e.g. allocation failure) and was skipped.
    SnapshotSkipped {
        depth: u32,
        reason: String,
        step: u64,
    },

    // NOTE: the variants below must stay after the 11 above (the base event
    // set of `.cptrace` v1/v2), so the bincode indices of those never change
    // and files using only the base set still decode.
    /// A search call (`solve`, `solve_all`, `minimize`, ...) started. Replay
    /// resets to the root state here, so a trace spanning several calls replays
    /// as one stream.
    SearchStarted { step: u64 },

    /// A search call ended; `status` is the `Debug` form of its `SolveStatus`.
    SearchEnded { step: u64, status: String },

    /// Search descended with a removal decision `decision_var != decision_value`
    /// (typically the refutation of an earlier `SearchPush`). Same replay
    /// semantics as `SearchPush`; only the decision kind differs.
    SearchPushRemove {
        depth: u32,
        decision_var: VarId,
        decision_value: i64,
        step: u64,
    },
}

/// Serializable tag for [`PropagResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PropagResultTag {
    Changed,
    NoChange,
    Failure,
}

impl From<PropagResult> for PropagResultTag {
    fn from(r: PropagResult) -> Self {
        match r {
            PropagResult::Changed => PropagResultTag::Changed,
            PropagResult::NoChange => PropagResultTag::NoChange,
            PropagResult::Failure => PropagResultTag::Failure,
        }
    }
}

/// `match $event { <every variant> { $step, .. } => $body }`: the single
/// list of variants for the accessors of the embedded step counter.
macro_rules! with_step {
    ($event:expr, $step:ident => $body:expr) => {
        match $event {
            TraceEvent::DomainPruned { $step, .. }
            | TraceEvent::VarAssigned { $step, .. }
            | TraceEvent::MinUpdated { $step, .. }
            | TraceEvent::MaxUpdated { $step, .. }
            | TraceEvent::PropagationStarted { $step, .. }
            | TraceEvent::PropagationFinished { $step, .. }
            | TraceEvent::SearchPush { $step, .. }
            | TraceEvent::SearchPop { $step, .. }
            | TraceEvent::SolutionFound { $step, .. }
            | TraceEvent::SnapshotTaken { $step, .. }
            | TraceEvent::SnapshotSkipped { $step, .. }
            | TraceEvent::SearchStarted { $step, .. }
            | TraceEvent::SearchEnded { $step, .. }
            | TraceEvent::SearchPushRemove { $step, .. } => $body,
        }
    };
}

impl TraceEvent {
    /// Return the step counter embedded in this event.
    pub fn step(&self) -> u64 {
        with_step!(self, step => *step)
    }

    /// Overwrite the embedded step counter.
    pub fn set_step(&mut self, new_step: u64) {
        with_step!(self, step => *step = new_step)
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_event_step_returns_correct_step() {
        let ev = TraceEvent::DomainPruned {
            var: VarId(0),
            value: 5,
            step: 42,
        };
        assert_eq!(ev.step(), 42);

        let ev2 = TraceEvent::SolutionFound {
            step: 100,
            objective: Some(-3),
        };
        assert_eq!(ev2.step(), 100);
    }

    #[test]
    fn test_trace_event_serialization_roundtrip() {
        let ev = TraceEvent::SearchPush {
            depth: 3,
            decision_var: VarId(2),
            decision_value: 7,
            step: 55,
        };
        let encoded = bincode::serialize(&ev).expect("serialize failed");
        let decoded: TraceEvent = bincode::deserialize(&encoded).expect("deserialize failed");
        assert_eq!(ev, decoded);
    }

    #[test]
    fn test_all_event_variants_have_step() {
        let events = vec![
            TraceEvent::DomainPruned {
                var: VarId(0),
                value: 1,
                step: 1,
            },
            TraceEvent::VarAssigned {
                var: VarId(0),
                value: 1,
                step: 2,
            },
            TraceEvent::MinUpdated {
                var: VarId(0),
                old_min: 0,
                new_min: 1,
                step: 3,
            },
            TraceEvent::MaxUpdated {
                var: VarId(0),
                old_max: 10,
                new_max: 9,
                step: 4,
            },
            TraceEvent::PropagationStarted {
                propagator_name: "test".into(),
                step: 5,
            },
            TraceEvent::PropagationFinished {
                propagator_name: "test".into(),
                result: PropagResultTag::Changed,
                step: 6,
            },
            TraceEvent::SearchPush {
                depth: 1,
                decision_var: VarId(0),
                decision_value: 0,
                step: 7,
            },
            TraceEvent::SearchPop { depth: 0, step: 8 },
            TraceEvent::SolutionFound {
                step: 9,
                objective: None,
            },
        ];
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.step(), (i + 1) as u64, "event {:?} step mismatch", ev);
        }
    }
}

// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Small helpers shared by the propagators of this crate.

/// Fold a domain-operation result into `changed`; return `Failure` early.
macro_rules! try_prop {
    ($r:expr, $changed:ident) => {
        match $r {
            ::yanju_core::PropagResult::Failure => return ::yanju_core::PropagResult::Failure,
            ::yanju_core::PropagResult::Changed => $changed = true,
            ::yanju_core::PropagResult::NoChange => {}
        }
    };
}
pub(crate) use try_prop;

/// The `name`, `id`, `scope` and `is_idempotent` methods of a `Propagator`
/// whose id is the field `id`, with the scope read from the given field
/// path. Without `idempotent:`, `is_idempotent` is left to the impl.
macro_rules! prop_common {
    ($name:literal, scope: $($field:ident).+, idempotent: $idem:literal) => {
        $crate::util::prop_common!($name, scope: $($field).+);
        fn is_idempotent(&self) -> bool {
            $idem
        }
    };
    ($name:literal, scope: $($field:ident).+) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn id(&self) -> ::yanju_core::PropId {
            self.id
        }
        fn scope(&self) -> &[::yanju_core::VarId] {
            &self.$($field).+
        }
    };
}
pub(crate) use prop_common;

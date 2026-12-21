// YAnJu CP Solver (Yet ANother JUstified) - yanju-py
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exception classes and the `BridgeError` mapping (specs.md Feature 11).
//!
//! The classes are built with `type(...)` so that `InvalidModelError` can have
//! two bases (`YanjuError` and `ValueError`), which `create_exception!` cannot.

use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use std::sync::OnceLock;
use yanju_bridges::BridgeError;

struct Exceptions {
    invalid_model: Py<PyType>,
    unsupported: Py<PyType>,
    resource_limit: Py<PyType>,
    unavailable: Py<PyType>,
    solver: Py<PyType>,
}

static EXC: OnceLock<Exceptions> = OnceLock::new();

/// Create the exception classes and add them to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let make = |name: &str, bases: Vec<Bound<'_, PyAny>>, doc: &str| -> PyResult<Py<PyType>> {
        let dict = PyDict::new(py);
        dict.set_item("__module__", "yanju")?;
        dict.set_item("__doc__", doc)?;
        let ty = py
            .get_type::<PyType>()
            .call1((name, PyTuple::new(py, bases)?, dict))?;
        m.add(name, &ty)?;
        Ok(ty.cast_into::<PyType>()?.unbind())
    };
    let base = make(
        "YanjuError",
        vec![py.get_type::<PyException>().into_any()],
        "Base class of every error raised by yanju.",
    )?;
    let sub = |name: &str, doc: &str, extra: Option<Bound<'_, PyAny>>| {
        let mut bases = vec![base.bind(py).clone().into_any()];
        bases.extend(extra);
        make(name, bases, doc)
    };
    let invalid_model = sub(
        "InvalidModelError",
        "The model is malformed (also a ValueError).",
        Some(py.get_type::<PyValueError>().into_any()),
    )?;
    let unsupported = sub(
        "UnsupportedFeatureError",
        "A constraint kind or heuristic is not supported; attributes `constraint` and `backend`.",
        None,
    )?;
    let resource_limit = sub(
        "ResourceLimitError",
        "The model exceeds a resource limit.",
        None,
    )?;
    let unavailable = sub(
        "UnavailableError",
        "The requested backend is unavailable.",
        None,
    )?;
    let solver = sub(
        "SolverError",
        "The solver failed (for example a panic).",
        None,
    )?;
    let _ = EXC.set(Exceptions {
        invalid_model,
        unsupported,
        resource_limit,
        unavailable,
        solver,
    });
    Ok(())
}

/// Map a `BridgeError` to the Python exception of the spec table; the message is
/// the display string.
pub fn to_py(py: Python<'_>, e: BridgeError) -> PyErr {
    let Some(x) = EXC.get() else {
        return PyValueError::new_err(e.to_string());
    };
    let msg = e.to_string();
    let (ty, attrs) = match e {
        BridgeError::InvalidModel(_) => (&x.invalid_model, None),
        BridgeError::UnsupportedFeature {
            constraint,
            backend,
        } => (&x.unsupported, Some((constraint, backend))),
        BridgeError::ResourceLimit(_) => (&x.resource_limit, None),
        BridgeError::Unavailable(_) => (&x.unavailable, None),
        _ => (&x.solver, None),
    };
    let build = || -> PyResult<PyErr> {
        let exc = ty.bind(py).call1((msg.as_str(),))?;
        if let Some((constraint, backend)) = attrs {
            exc.setattr("constraint", constraint)?;
            exc.setattr("backend", backend)?;
        }
        Ok(PyErr::from_value(exc))
    };
    build().unwrap_or_else(|err| err)
}

/// `InvalidModelError(msg)`.
pub fn invalid(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    to_py(py, BridgeError::InvalidModel(msg.into()))
}

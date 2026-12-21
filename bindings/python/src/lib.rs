// YAnJu CP Solver (Yet ANother JUstified) - yanju-py
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Python bindings of the YAnJu CP solver: the native module `yanju._yanju`
//! (specs.md Feature 11). The public API is the pure-Python package `yanju`,
//! which re-exports these classes and adds the typed constraint helpers.
//!
//! The crate has no hand-written `unsafe`; the PyO3 macros generate the FFI glue.

#![deny(unsafe_code)]

mod errors;
mod run;

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyIndexError, PyLookupError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple, PyType};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use yanju_bridges::backend::{Backend, ALL_KINDS};
use yanju_bridges::model::{KNOWN_CONSISTENCY, KNOWN_ENGINES, KNOWN_HEURISTICS};
use yanju_bridges::{
    BridgeError, ConstraintSpec, CpModel, ModelLimits, NativeBackend, ObjectiveSpec, SolverBackend,
    VarSpec,
};
use yanju_core::solver::SolveStats;
use yanju_core::{SolveConfig, SolveStatus};

use errors::{invalid, to_py};
use run::{caught, run_search};

/// Process-wide model identity counter (`IntVar`s remember their model).
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

fn new_model_id() -> u64 {
    NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed)
}

/// A variable of a `Model` (immutable).
#[pyclass(frozen, eq, hash, module = "yanju._yanju")]
struct IntVar {
    model_id: u64,
    #[pyo3(get)]
    index: u32,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    min: i64,
    #[pyo3(get)]
    max: i64,
}

impl PartialEq for IntVar {
    fn eq(&self, o: &Self) -> bool {
        (self.model_id, self.index) == (o.model_id, o.index)
    }
}

impl std::hash::Hash for IntVar {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (self.model_id, self.index).hash(h)
    }
}

#[pymethods]
impl IntVar {
    fn __index__(&self) -> u32 {
        self.index
    }
    fn __copy__(slf: &Bound<'_, Self>) -> Py<Self> {
        slf.clone().unbind()
    }
    /// Itself, except inside `Model.__deepcopy__`, which registers the new
    /// model in the memo so that its variables are remapped.
    fn __deepcopy__(slf: &Bound<'_, Self>, memo: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let v = slf.get();
        let found = memo.call_method1("get", (remap_key(v.model_id), py.None()))?;
        if let Ok(new) = found.cast::<Model>() {
            let n = new.try_borrow()?;
            if let Some(nv) = int_var_of(n.id, &n.cp, v.index as usize) {
                return Py::new(py, nv);
            }
        }
        Ok(slf.clone().unbind())
    }
    fn __repr__(&self) -> String {
        format!("IntVar({}, [{}, {}])", self.name, self.min, self.max)
    }
}

/// Deepcopy-memo key under which `Model.__deepcopy__` registers the new model.
fn remap_key(old_model_id: u64) -> i128 {
    -1 - i128::from(old_model_id)
}

/// An integer argument: any `__index__` object, but not a `bool`.
fn int<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<T> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("expected an integer, got bool"));
    }
    obj.extract().map_err(Into::into)
}

/// An optional integer argument (`None` stays `None`).
fn opt_int<'py, T: FromPyObjectOwned<'py>>(obj: Option<&Bound<'py, PyAny>>) -> PyResult<Option<T>> {
    obj.filter(|o| !o.is_none()).map(int).transpose()
}

/// The index of a variable argument: an `IntVar` of model `id` or an integer.
fn var_index(obj: &Bound<'_, PyAny>, id: u64, n_vars: usize) -> PyResult<u32> {
    if let Ok(v) = obj.cast::<IntVar>() {
        let v = v.get();
        if v.model_id != id {
            return Err(PyValueError::new_err(format!(
                "variable `{}` belongs to another model",
                v.name
            )));
        }
        return Ok(v.index);
    }
    let i: u32 = int(obj)?;
    if i as usize >= n_vars {
        return Err(invalid(
            obj.py(),
            format!("variable index {i} out of range (model has {n_vars} variables)"),
        ));
    }
    Ok(i)
}

fn var_indices(it: &Bound<'_, PyAny>, id: u64, n_vars: usize) -> PyResult<Vec<u32>> {
    it.try_iter()?.map(|x| var_index(&x?, id, n_vars)).collect()
}

fn ints(it: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<i64>> {
    it.map_or(Ok(vec![]), |it| it.try_iter()?.map(|x| int(&x?)).collect())
}

/// `ModelLimits` from the `limits` argument: `None`, `"unlimited"` or a dict.
fn parse_limits(arg: Option<&Bound<'_, PyAny>>) -> PyResult<ModelLimits> {
    let mut l = ModelLimits::default();
    let Some(arg) = arg.filter(|a| !a.is_none()) else {
        return Ok(l);
    };
    if let Ok(s) = arg.cast::<PyString>() {
        return match s.to_str()? {
            "unlimited" => Ok(ModelLimits::UNLIMITED),
            other => Err(PyValueError::new_err(format!(
                "unknown limits preset `{other}` (use \"unlimited\", None or a dict)"
            ))),
        };
    }
    let Ok(d) = arg.cast::<PyDict>() else {
        return Err(PyTypeError::new_err(
            "limits must be None, \"unlimited\" or a dict",
        ));
    };
    for (k, v) in d.iter() {
        let name: String = k
            .extract()
            .map_err(|_| PyTypeError::new_err("limit names must be str"))?;
        if v.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "limit `{name}` must be an int, not bool"
            )));
        }
        // Any `__index__` object (TypeError otherwise), as an exact int.
        let v = v.py().import("operator")?.call_method1("index", (v,))?;
        if v.lt(0)? {
            return Err(PyValueError::new_err(format!(
                "limit `{name}` must not be negative"
            )));
        }
        let n: u128 = v.extract()?;
        let size = usize::try_from(n).unwrap_or(usize::MAX);
        match name.as_str() {
            "max_vars" => l.max_vars = size,
            "max_total_domain_bits" => l.max_total_domain_bits = n,
            "max_constraints" => l.max_constraints = size,
            "max_table_tuples" => l.max_table_tuples = size,
            "max_constraint_entries" => l.max_constraint_entries = size,
            "max_gac_alldiff_values" => l.max_gac_alldiff_values = n,
            "max_binary_pairs" => l.max_binary_pairs = n,
            _ => return Err(PyValueError::new_err(format!("unknown limit `{name}`"))),
        }
    }
    Ok(l)
}

fn status_str(s: SolveStatus) -> &'static str {
    match s {
        SolveStatus::Sat => "sat",
        SolveStatus::Unsat => "unsat",
        SolveStatus::Timeout => "timeout",
        SolveStatus::Unknown => "unknown",
    }
}

fn stats_dict<'py>(py: Python<'py>, s: &SolveStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("nodes", s.nodes)?;
    d.set_item("backtracks", s.backtracks)?;
    d.set_item("solutions_found", s.solutions_found)?;
    d.set_item("wall_time_ms", s.wall_time_ms)?;
    d.set_item("propagation_calls", s.propagation_calls)?;
    d.set_item("interrupted", s.interrupted)?;
    Ok(d)
}

/// Result of `Model.solve`.
#[pyclass(frozen, module = "yanju._yanju")]
struct SolveResult {
    model_id: u64,
    names: Vec<String>,
    #[pyo3(get)]
    status: &'static str,
    /// The values as a Python tuple, built once.
    values: Option<Py<PyTuple>>,
    raw: Option<Vec<i64>>,
    #[pyo3(get)]
    objective: Option<i64>,
    #[pyo3(get)]
    is_optimal: bool,
    stats: SolveStats,
}

#[pymethods]
impl SolveResult {
    #[getter]
    fn values(&self, py: Python<'_>) -> Option<Py<PyTuple>> {
        self.values.as_ref().map(|l| l.clone_ref(py))
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        stats_dict(py, &self.stats)
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<i64> {
        let values = self
            .raw
            .as_ref()
            .ok_or_else(|| PyLookupError::new_err("the result has no solution"))?;
        let i: Option<usize> = if let Ok(v) = key.cast::<IntVar>() {
            let v = v.get();
            if v.model_id != self.model_id {
                return Err(PyValueError::new_err(format!(
                    "variable `{}` belongs to another model",
                    v.name
                )));
            }
            Some(v.index as usize)
        } else {
            // Any integer size is an index (out of range is an IndexError).
            match int::<i64>(key) {
                Ok(i) => usize::try_from(i).ok(),
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyOverflowError>(key.py()) => None,
                Err(e) => return Err(e),
            }
        };
        i.and_then(|i| values.get(i).copied())
            .ok_or_else(|| PyIndexError::new_err("variable index out of range"))
    }

    /// Variable name -> value (a later duplicate name wins).
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (n, v) in self.names.iter().zip(self.raw.iter().flatten()) {
            d.set_item(n, v)?;
        }
        Ok(d)
    }

    fn __repr__(&self) -> String {
        match self.objective {
            Some(o) => format!("SolveResult(status='{}', objective={o})", self.status),
            None => format!("SolveResult(status='{}')", self.status),
        }
    }
}

/// Result of `Model.solve_all`.
#[pyclass(frozen, module = "yanju._yanju")]
struct AllSolutions {
    /// The solutions as a Python tuple of tuples, built once.
    solutions: Py<PyTuple>,
    #[pyo3(get)]
    status: &'static str,
    #[pyo3(get)]
    truncated: bool,
    stats: SolveStats,
}

#[pymethods]
impl AllSolutions {
    #[getter]
    fn solutions(&self, py: Python<'_>) -> Py<PyTuple> {
        self.solutions.clone_ref(py)
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        stats_dict(py, &self.stats)
    }

    /// `max_solutions` was not reached and the search ran to the end.
    #[getter]
    fn complete(&self) -> bool {
        !self.truncated && !self.stats.interrupted
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.solutions.bind(py).len()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.solutions.bind(py).try_iter().map(|i| i.into_any())
    }

    /// An index (any integer size) or a slice, as for a tuple.
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if key.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("indices must be integers, not bool"));
        }
        self.solutions.bind(py).as_any().get_item(key)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "AllSolutions({} solutions, status='{}', complete={})",
            self.__len__(py),
            self.status,
            self.complete()
        )
    }
}

/// A constraint model (the `CpModel` IR) built from Python.
#[pyclass(subclass, module = "yanju._yanju")]
struct Model {
    cp: CpModel,
    id: u64,
}

/// Check `cp` structurally, against the native capability table and `limits`.
fn check(py: Python<'_>, cp: &CpModel, limits: &ModelLimits) -> PyResult<()> {
    Backend::Native
        .validate_model(cp)
        .and_then(|()| cp.check_limits(limits))
        .map_err(|e| to_py(py, e))
}

fn int_var_of(id: u64, cp: &CpModel, i: usize) -> Option<IntVar> {
    let v = cp.vars.get(i)?;
    Some(IntVar {
        model_id: id,
        index: u32::try_from(i).ok()?,
        name: v.name.clone(),
        min: v.min,
        max: v.max,
    })
}

fn config(
    time_limit_ms: Option<&Bound<'_, PyAny>>,
    node_limit: Option<&Bound<'_, PyAny>>,
) -> PyResult<SolveConfig> {
    Ok(SolveConfig {
        time_limit_ms: opt_int(time_limit_ms)?,
        node_limit: opt_int(node_limit)?,
        ..SolveConfig::default()
    })
}

impl Model {
    /// Short read access; a conflict (re-entrant call) is an error, never a panic.
    fn read<'py>(slf: &Bound<'py, Self>) -> PyResult<PyRef<'py, Self>> {
        Ok(slf.try_borrow()?)
    }

    fn head(slf: &Bound<'_, Self>) -> PyResult<(u64, usize)> {
        let m = Self::read(slf)?;
        Ok((m.id, m.cp.vars.len()))
    }

    fn push_var(&mut self, py: Python<'_>, name: String, min: i64, max: i64) -> PyResult<IntVar> {
        if min > max {
            return Err(invalid(
                py,
                format!("variable `{name}`: min {min} > max {max}"),
            ));
        }
        self.cp
            .vars
            .try_reserve(1)
            .map_err(|_| PyMemoryError::new_err("out of memory"))?;
        self.cp.vars.push(VarSpec { name, min, max });
        Ok(int_var_of(self.id, &self.cp, self.cp.vars.len() - 1).expect("just pushed"))
    }

    /// A fresh instance of `cls` made with `cls.__new__(cls)` (no `__init__`)
    /// holding `cp`.
    fn new_like<'py>(cls: &Bound<'py, PyType>, cp: CpModel) -> PyResult<Bound<'py, Self>> {
        let obj = cls.getattr("__new__")?.call1((cls,))?.cast_into::<Self>()?;
        obj.try_borrow_mut()?.cp = cp;
        Ok(obj)
    }

    /// `new_like` plus the instance `__dict__` of `slf` (deep copied with `memo`).
    /// `IntVar`s of `slf` become the same-index `IntVar`s of the copy: directly
    /// for a shallow copy, anywhere in the dict (through the memo) for a deep one.
    fn copy_of<'py>(
        slf: &Bound<'py, Self>,
        memo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let (cp, id) = {
            let m = Self::read(slf)?;
            (m.cp.clone(), m.id)
        };
        let new = Self::new_like(&slf.get_type(), cp)?;
        if let Ok(d) = slf.getattr("__dict__") {
            let d = match memo {
                Some(memo) => {
                    memo.set_item(slf.as_ptr() as usize, &new)?;
                    memo.set_item(remap_key(id), &new)?;
                    py.import("copy")?.call_method1("deepcopy", (d, memo))?
                }
                None => {
                    let d = d.call_method0("copy")?.cast_into::<PyDict>()?;
                    let n = new.try_borrow()?;
                    let remap = |v: &Bound<'py, PyAny>| -> Option<Bound<'py, PyAny>> {
                        let v = v.cast::<IntVar>().ok()?.get();
                        let nv = int_var_of(n.id, &n.cp, v.index as usize)?;
                        (v.model_id == id)
                            .then(|| Bound::new(py, nv).ok().map(Bound::into_any))
                            .flatten()
                    };
                    for (k, v) in d.iter() {
                        // A direct attribute: an IntVar, or a flat list / tuple of them.
                        let new_v = if let Some(nv) = remap(&v) {
                            Some(nv)
                        } else if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
                            let items: Vec<_> = v
                                .try_iter()?
                                .map(|x| x.map(|x| remap(&x).unwrap_or(x)))
                                .collect::<PyResult<_>>()?;
                            let changed = v
                                .try_iter()?
                                .zip(&items)
                                .any(|(o, n)| o.is_ok_and(|o| !o.is(n)));
                            match (changed, v.is_instance_of::<PyList>()) {
                                (false, _) => None,
                                (true, true) => Some(PyList::new(py, items)?.into_any()),
                                (true, false) => Some(PyTuple::new(py, items)?.into_any()),
                            }
                        } else {
                            None
                        };
                        if let Some(nv) = new_v {
                            d.set_item(k, nv)?;
                        }
                    }
                    d.into_any()
                }
            };
            new.getattr("__dict__")?.call_method1("update", (d,))?;
        }
        Ok(new)
    }

    /// Validate, check limits, clone the model and load it into a native
    /// backend with a fresh cancel flag (all while holding the GIL).
    fn build(
        py: Python<'_>,
        cp: &CpModel,
        limits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(NativeBackend, Arc<AtomicBool>)> {
        let limits = parse_limits(limits)?;
        check(py, cp, &limits)?;
        let flag = Arc::new(AtomicBool::new(false));
        let mut b = NativeBackend::new().with_limits(limits);
        b.set_cancel_flag(Some(flag.clone()));
        caught(|| b.load_model(cp)).map_err(|e| to_py(py, e))?;
        Ok((b, flag))
    }

    fn set_objective(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>, minimize: bool) -> PyResult<()> {
        let (id, n) = Self::head(slf)?;
        let var = var_index(x, id, n)?;
        slf.try_borrow_mut()?.cp.objective = Some(ObjectiveSpec { var, minimize });
        Ok(())
    }
}

#[pymethods]
impl Model {
    /// Constructor arguments are accepted and ignored, so subclasses may define
    /// their own `__init__`.
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Model {
            cp: CpModel::default(),
            id: new_model_id(),
        }
    }

    #[pyo3(signature = (min, max, name=None))]
    fn int_var(
        &mut self,
        py: Python<'_>,
        min: &Bound<'_, PyAny>,
        max: &Bound<'_, PyAny>,
        name: Option<String>,
    ) -> PyResult<IntVar> {
        let name = name.unwrap_or_else(|| format!("x{}", self.cp.vars.len()));
        self.push_var(py, name, int(min)?, int(max)?)
    }

    #[pyo3(signature = (name=None))]
    fn bool_var(&mut self, py: Python<'_>, name: Option<String>) -> PyResult<IntVar> {
        self.push_var(
            py,
            name.unwrap_or_else(|| format!("x{}", self.cp.vars.len())),
            0,
            1,
        )
    }

    #[pyo3(signature = (n, min, max, prefix="x"))]
    fn int_vars(
        &mut self,
        py: Python<'_>,
        n: &Bound<'_, PyAny>,
        min: &Bound<'_, PyAny>,
        max: &Bound<'_, PyAny>,
        prefix: &str,
    ) -> PyResult<Vec<IntVar>> {
        let (n, min, max): (usize, i64, i64) = (int(n)?, int(min)?, int(max)?);
        let room = (u32::MAX as usize).saturating_sub(self.cp.vars.len());
        if n > room {
            return Err(PyValueError::new_err(format!(
                "int_vars: {n} variables would exceed the {} variable limit of the IR",
                u32::MAX
            )));
        }
        let mut out = Vec::new();
        out.try_reserve(n)
            .map_err(|_| PyMemoryError::new_err("out of memory"))?;
        self.cp
            .vars
            .try_reserve(n)
            .map_err(|_| PyMemoryError::new_err("out of memory"))?;
        for i in 0..n {
            out.push(self.push_var(py, format!("{prefix}{i}"), min, max)?);
        }
        Ok(out)
    }

    /// Append a constraint as is (the generic escape hatch for every IR kind).
    #[pyo3(signature = (kind, vars, params=None))]
    fn add(
        slf: &Bound<'_, Self>,
        kind: &str,
        vars: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (id, n) = Self::head(slf)?;
        let vars = var_indices(vars, id, n)?;
        let params = ints(params)?;
        slf.try_borrow_mut()?.cp.constraints.push(ConstraintSpec {
            kind: kind.to_string(),
            vars,
            params,
        });
        Ok(())
    }

    fn minimize(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::set_objective(slf, x, true)
    }

    fn maximize(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::set_objective(slf, x, false)
    }

    fn clear_objective(&mut self) {
        self.cp.objective = None;
    }

    #[pyo3(signature = (heuristic=None, consistency=None, engine=None, branching=None))]
    fn set_search(
        slf: &Bound<'_, Self>,
        heuristic: Option<String>,
        consistency: Option<String>,
        engine: Option<String>,
        branching: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (id, n) = Self::head(slf)?;
        let branching = branching.map_or(Ok(vec![]), |b| var_indices(b, id, n))?;
        let mut m = slf.try_borrow_mut()?;
        let s = &mut m.cp.search;
        (s.heuristic, s.consistency, s.engine, s.branching) =
            (heuristic, consistency, engine, branching);
        Ok(())
    }

    #[getter]
    fn num_vars(&self) -> usize {
        self.cp.vars.len()
    }

    #[getter]
    fn num_constraints(&self) -> usize {
        self.cp.constraints.len()
    }

    #[getter]
    fn vars(&self) -> Vec<IntVar> {
        (0..self.cp.vars.len())
            .filter_map(|i| int_var_of(self.id, &self.cp, i))
            .collect()
    }

    #[getter]
    fn objective(&self, py: Python<'_>) -> PyResult<Option<(IntVar, &'static str)>> {
        let Some(o) = self.cp.objective.as_ref() else {
            return Ok(None);
        };
        let dir = if o.minimize { "min" } else { "max" };
        let v = int_var_of(self.id, &self.cp, o.var as usize)
            .ok_or_else(|| invalid(py, format!("objective variable {} out of range", o.var)))?;
        Ok(Some((v, dir)))
    }

    #[pyo3(signature = (limits=None))]
    fn validate(&self, py: Python<'_>, limits: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        check(py, &self.cp, &parse_limits(limits)?)
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        serde_json::to_string(&self.cp)
            .map_err(|e| to_py(py, BridgeError::InvalidModel(e.to_string())))
    }

    #[classmethod]
    fn from_json<'py>(cls: &Bound<'py, PyType>, s: &str) -> PyResult<Bound<'py, Self>> {
        let cp: CpModel = serde_json::from_str(s)
            .map_err(|e| invalid(cls.py(), format!("invalid model JSON: {e}")))?;
        Self::new_like(cls, cp)
    }

    fn copy<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Self::copy_of(slf, None)
    }

    fn __copy__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Self::copy_of(slf, None)
    }

    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        Self::copy_of(slf, Some(memo))
    }

    fn __repr__(&self) -> String {
        let obj = match &self.cp.objective {
            None => String::new(),
            Some(o) => format!(
                ", objective={} {}",
                if o.minimize { "min" } else { "max" },
                self.cp.vars.get(o.var as usize).map_or("?", |v| &v.name)
            ),
        };
        format!(
            "Model(vars={}, constraints={}{obj})",
            self.cp.vars.len(),
            self.cp.constraints.len()
        )
    }

    #[pyo3(signature = (*, time_limit_ms=None, node_limit=None, limits=None))]
    fn solve(
        slf: &Bound<'_, Self>,
        time_limit_ms: Option<&Bound<'_, PyAny>>,
        node_limit: Option<&Bound<'_, PyAny>>,
        limits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<SolveResult> {
        let py = slf.py();
        let config = config(time_limit_ms, node_limit)?;
        // Snapshot under a short borrow: the search never holds the model.
        let (cp, id) = {
            let m = Self::read(slf)?;
            (m.cp.clone(), m.id)
        };
        let (backend, flag) = Self::build(py, &cp, limits)?;
        let r = run_search(py, backend, &flag, |b| b.solve(&config))?;
        let n = cp.vars.len();
        let raw = r.solution.map(|s| {
            (0..n)
                .map(|i| s[&yanju_core::VarId(i as u32)])
                .collect::<Vec<_>>()
        });
        Ok(SolveResult {
            model_id: id,
            names: cp.vars.iter().map(|v| v.name.clone()).collect(),
            status: status_str(r.status),
            is_optimal: cp.objective.is_some() && raw.is_some() && !r.stats.interrupted,
            values: raw
                .as_ref()
                .map(|v| PyTuple::new(py, v))
                .transpose()?
                .map(Bound::unbind),
            raw,
            objective: r.objective_value,
            stats: r.stats,
        })
    }

    #[pyo3(signature = (*, max_solutions=None, time_limit_ms=None, node_limit=None, limits=None))]
    fn solve_all(
        slf: &Bound<'_, Self>,
        max_solutions: Option<&Bound<'_, PyAny>>,
        time_limit_ms: Option<&Bound<'_, PyAny>>,
        node_limit: Option<&Bound<'_, PyAny>>,
        limits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<AllSolutions> {
        let py = slf.py();
        let max_solutions: Option<usize> = opt_int(max_solutions)?;
        if max_solutions == Some(0) {
            return Err(PyValueError::new_err("max_solutions must be at least 1"));
        }
        let config = config(time_limit_ms, node_limit)?;
        let cp = Self::read(slf)?.cp.clone();
        if cp.objective.is_some() {
            return Err(invalid(py, "solve_all does not support an objective"));
        }
        let (backend, flag) = Self::build(py, &cp, limits)?;
        let (mut solutions, r) = run_search(py, backend, &flag, |b| {
            b.solve_all_limited(&config, max_solutions)
        })?;
        let truncated = max_solutions.is_some_and(|m| solutions.len() > m);
        if let Some(m) = max_solutions {
            solutions.truncate(m);
        }
        Ok(AllSolutions {
            solutions: PyTuple::new(
                py,
                solutions
                    .iter()
                    .map(|s| PyTuple::new(py, s))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .unbind(),
            status: status_str(r.status),
            truncated,
            stats: r.stats,
        })
    }
}

/// Test hook, not API: panic, to obtain the interpreter's `PanicException` class.
#[pyfunction]
fn _panic_for_tests() {
    panic!("yanju test panic");
}

fn strs<'py>(py: Python<'py>, v: &[&str]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, v)
}

#[pymodule]
fn _yanju(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<Model>()?;
    m.add_class::<IntVar>()?;
    m.add_class::<SolveResult>()?;
    m.add_class::<AllSolutions>()?;
    m.add_function(wrap_pyfunction!(_panic_for_tests, m)?)?;
    errors::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("KINDS", strs(py, ALL_KINDS)?)?;
    m.add("HEURISTICS", strs(py, KNOWN_HEURISTICS)?)?;
    m.add("CONSISTENCIES", strs(py, KNOWN_CONSISTENCY)?)?;
    m.add("ENGINES", strs(py, KNOWN_ENGINES)?)?;
    Ok(())
}

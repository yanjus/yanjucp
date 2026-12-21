# YAnJu CP Solver (Yet ANother JUstified) - yanju-py
# Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
# ICTEAM, UCLouvain
# SPDX-License-Identifier: Apache-2.0
"""Python bindings of the YAnJu constraint solver (native backend).

Build a :class:`Model`, call :meth:`Model.solve` or :meth:`Model.solve_all`.
The typed helpers below are thin wrappers over :meth:`Model.add`; the layout of
every constraint kind is described in ``docs/user/web-ui.md`` (Constraint kinds).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, SupportsIndex, Union

from . import _yanju
from ._yanju import (
    CONSISTENCIES,
    ENGINES,
    HEURISTICS,
    KINDS,
    AllSolutions,
    IntVar,
    InvalidModelError,
    ResourceLimitError,
    SolveResult,
    SolverError,
    UnavailableError,
    UnsupportedFeatureError,
    YanjuError,
    __version__,
)

__all__ = [
    "AllSolutions",
    "CONSISTENCIES",
    "ENGINES",
    "HEURISTICS",
    "IntVar",
    "InvalidModelError",
    "KINDS",
    "Model",
    "ResourceLimitError",
    "SolveResult",
    "SolverError",
    "UnavailableError",
    "UnsupportedFeatureError",
    "YanjuError",
    "__version__",
]

Var = Union[IntVar, SupportsIndex]
Vars = Iterable[Var]


_ALGOS = {"AC3": 1, "AC4": 2, "AC6": 3, "AC2001": 4}
_GAC_ALGOS = {"CT": 0, "GAC3": 1, "GAC2001": 2, "GACSCHEMA": 3, "STR2": 4}
_OPS = {"==": 0, "!=": 1, "<": 2, "<=": 3, "|-|==": 4, "|-|!=": 5}


def _algo_code(algo: Optional[str]) -> int:
    """``None`` -> 0 (the model default), else the code of the named algorithm."""
    if algo is None:
        return 0
    name = str(algo).replace("-", "").replace("_", "").upper()
    if name not in _ALGOS:
        raise ValueError(f"unknown algo {algo!r} (known: {', '.join(_ALGOS)})")
    return _ALGOS[name]


def _gac_code(algo: Optional[str]) -> int:
    """``None`` -> 0 (Compact-Table), else the code of the named algorithm."""
    if algo is None:
        return 0
    name = str(algo).replace("-", "").replace("_", "").upper()
    if name not in _GAC_ALGOS:
        raise ValueError(f"unknown algo {algo!r} (known: {', '.join(_GAC_ALGOS)})")
    return _GAC_ALGOS[name]


def _flat_pairs(pairs: Iterable[Sequence[int]]) -> list[int]:
    flat: list[int] = []
    for p in pairs:
        p = list(p)
        if len(p) != 2:
            raise ValueError(f"pair of length {len(p)}, expected 2")
        flat += p
    return flat


def _check_len(what: str, a: Sequence, b: Sequence, other: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"{what}: {len(a)} entries for {len(b)} {other}")


class Model(_yanju.Model):
    """A constraint model: variables, constraints, an optional objective."""

    __slots__ = ()

    # ---- global constraints -------------------------------------------------

    def all_different(self, xs: Vars, level: str = "value") -> None:
        """All ``xs`` take pairwise different values (``level``: "value" or "domain")."""
        if level not in ("value", "domain"):
            raise ValueError(f"level must be 'value' or 'domain', not {level!r}")
        self.add("AllDifferent", xs, [0 if level == "value" else 1])

    def element(self, array: Iterable[int], index: Var, result: Var) -> None:
        """``result = array[index]`` (0-based)."""
        self.add("Element", [index, result], array)

    def table(self, xs: Vars, tuples: Iterable[Sequence[int]]) -> None:
        """``xs`` equals one of the allowed ``tuples``."""
        xs = list(xs)
        self.add("Table", xs, self._flat_tuples(xs, tuples))

    def negative_table(self, xs: Vars, tuples: Iterable[Sequence[int]]) -> None:
        """``xs`` equals none of the forbidden ``tuples``."""
        xs = list(xs)
        self.add("NegativeTable", xs, self._flat_tuples(xs, tuples))

    @staticmethod
    def _flat_tuples(xs: list, tuples: Iterable[Sequence[int]]) -> list[int]:
        flat: list[int] = []
        for t in tuples:
            t = list(t)
            if len(t) != len(xs):
                raise ValueError(f"tuple of length {len(t)} for {len(xs)} variables")
            flat += t
        return flat

    def circuit(self, succ: Vars) -> None:
        """``succ`` is a single Hamiltonian circuit (successor array)."""
        self.add("Circuit", succ)

    def cumulative(
        self,
        starts: Vars,
        durations: Sequence[int],
        demands: Sequence[int],
        capacity: int,
    ) -> None:
        """Tasks with fixed durations and demands never exceed ``capacity``."""
        starts = list(starts)
        _check_len("cumulative durations", durations, starts, "starts")
        _check_len("cumulative demands", demands, starts, "starts")
        self.add("Cumulative", starts, [capacity, *durations, *demands])

    def disjunctive(self, starts: Vars, durations: Sequence[int]) -> None:
        """Tasks with fixed durations do not overlap."""
        starts = list(starts)
        _check_len("disjunctive durations", durations, starts, "starts")
        self.add("Disjunctive", starts, durations)

    # ---- arithmetic ---------------------------------------------------------

    def linear(self, coeffs: Sequence[int], xs: Vars, rhs: int) -> None:
        """``sum(coeffs[i] * xs[i]) == rhs``."""
        xs = list(xs)
        _check_len("linear coeffs", coeffs, xs, "variables")
        self.add("Linear", xs, [*coeffs, rhs])

    def sum(self, xs: Vars, rhs: int = 0) -> None:
        """``sum(xs) == rhs``."""
        self.add("Sum", xs, [rhs])

    def sliding_sequence(
        self, xs: Vars, q: int, lo: int, hi: int, values: Iterable[int]
    ) -> None:
        """Every window of ``q`` consecutive ``xs`` has between ``lo`` and ``hi`` entries in ``values``."""
        self.add("SlidingSequence", xs, [q, lo, hi, *values])

    def less_or_equal(self, x: Var, y: Var, c: int = 0) -> None:
        """``x <= y + c``."""
        self.add("LessOrEqual", [x, y], [c])

    def equal(self, x: Var, y: Var, c: int = 0) -> None:
        """``x == y + c``."""
        self.add("Equal", [x, y], [c])

    def not_equal(self, x: Var, y: Var, c: int = 0) -> None:
        """``x != y + c``."""
        self.add("NotEqual", [x, y], [c])

    def absolute(self, x: Var, y: Var) -> None:
        """``y == abs(x)``."""
        self.add("Absolute", [x, y])

    def mul(self, x: Var, y: Var, z: Var) -> None:
        """``z == x * y``."""
        self.add("Mul", [x, y, z])

    def maximum(self, xs: Vars, y: Var) -> None:
        """``y == max(xs)``."""
        self.add("Maximum", [*xs, y])

    def minimum(self, xs: Vars, y: Var) -> None:
        """``y == min(xs)``."""
        self.add("Minimum", [*xs, y])

    # ---- reified and Boolean ------------------------------------------------

    def is_equal(self, b: Var, x: Var, c: int) -> None:
        """``b == 1`` iff ``x == c`` (``b`` is 0 or 1)."""
        self.add("IsEqual", [b, x], [c])

    def is_less_or_equal(self, b: Var, x: Var, c: int) -> None:
        """``b == 1`` iff ``x <= c``."""
        self.add("IsLessOrEqual", [b, x], [c])

    def is_equal_var(self, b: Var, x: Var, y: Var) -> None:
        """``b == 1`` iff ``x == y``."""
        self.add("IsEqualVar", [b, x, y])

    def is_less_or_equal_var(self, b: Var, x: Var, y: Var) -> None:
        """``b == 1`` iff ``x <= y``."""
        self.add("IsLessOrEqualVar", [b, x, y])

    def or_(self, bs: Vars) -> None:
        """At least one of the Booleans ``bs`` is 1."""
        self.add("Or", bs)

    def is_or(self, b: Var, bs: Vars) -> None:
        """``b == 1`` iff one of the Booleans ``bs`` is 1."""
        self.add("IsOr", [b, *bs])

    # ---- structured ---------------------------------------------------------

    def element_2d(
        self, matrix: Sequence[Sequence[int]], i: Var, j: Var, z: Var
    ) -> None:
        """``z == matrix[i][j]``."""
        rows = [list(r) for r in matrix]
        cols = len(rows[0]) if rows else 0
        if any(len(r) != cols for r in rows):
            raise ValueError("element_2d: ragged matrix")
        self.add("Element2D", [i, j, z], [len(rows), cols, *(v for r in rows for v in r)])

    def lex_leq(self, xs: Vars, ys: Vars) -> None:
        """``xs`` is lexicographically at most ``ys``."""
        xs, ys = list(xs), list(ys)
        _check_len("lex_leq", xs, ys, "ys")
        self.add("LexLeq", [*xs, *ys])

    def inverse(self, f: Vars, g: Vars) -> None:
        """``f[i] == j`` iff ``g[j] == i`` (0-based)."""
        self.add("Inverse", [*f, *g])

    def regular(
        self,
        xs: Vars,
        n_states: int,
        initial: int,
        accepting: Iterable[int],
        transitions: Iterable[Sequence[int]],
    ) -> None:
        """``xs`` is accepted by the automaton; ``transitions`` are ``(from, symbol, to)``."""
        accepting = list(accepting)
        flat: list[int] = []
        for t in transitions:
            t = list(t)
            if len(t) != 3:
                raise ValueError(f"transition {t} is not (from, symbol, to)")
            flat += t
        self.add("Regular", xs, [n_states, initial, len(accepting), *accepting, *flat])

    def bin_packing(self, items: Vars, sizes: Sequence[int], loads: Vars) -> None:
        """Item ``i`` goes to bin ``items[i]``; ``loads[b]`` is the total size in bin ``b``."""
        items = list(items)
        _check_len("bin_packing sizes", sizes, items, "items")
        self.add("BinPacking", [*items, *loads], sizes)

    # ---- binary relations (textbook arc consistency) ------------------------

    def binary_table(
        self, x: Var, y: Var, pairs: Iterable[Sequence[int]], algo: Optional[str] = None
    ) -> None:
        """``(x, y)`` is one of the allowed ``pairs``. ``algo``: "AC3", "AC4", "AC6",
        "AC2001", or ``None`` for the model default (``set_search(consistency=)``)."""
        self.add("BinaryTable", [x, y], [_algo_code(algo), *_flat_pairs(pairs)])

    def binary_negative_table(
        self, x: Var, y: Var, pairs: Iterable[Sequence[int]], algo: Optional[str] = None
    ) -> None:
        """``(x, y)`` is none of the forbidden ``pairs`` (``algo`` as for ``binary_table``)."""
        self.add("BinaryNegativeTable", [x, y], [_algo_code(algo), *_flat_pairs(pairs)])

    def binary_predicate(
        self, x: Var, y: Var, op: str, k: int = 0, algo: Optional[str] = None
    ) -> None:
        """``x op y + k`` for ``op`` in ``==``, ``!=``, ``<``, ``<=``; ``|x - y| op k`` for
        ``|-|==`` and ``|-|!=`` (``algo`` as for ``binary_table``)."""
        if op not in _OPS:
            raise ValueError(f"unknown op {op!r} (known: {', '.join(_OPS)})")
        self.add("BinaryPredicate", [x, y], [_algo_code(algo), _OPS[op], k])

    # ---- n-ary generalised arc consistency ----------------------------------

    def gac_table(
        self, xs: Vars, tuples: Iterable[Sequence[int]], algo: Optional[str] = None
    ) -> None:
        """``xs`` equals one of the allowed ``tuples``. ``algo``: "CT" (Compact-Table,
        the default), "GAC3", "GAC2001", "GACSCHEMA" or "STR2"."""
        xs = list(xs)
        self.add("GacTable", xs, [_gac_code(algo), *self._flat_tuples(xs, tuples)])

    def gac_negative_table(
        self, xs: Vars, tuples: Iterable[Sequence[int]], algo: Optional[str] = None
    ) -> None:
        """``xs`` equals none of the forbidden ``tuples``. ``algo`` as for ``gac_table``
        ("STR2" is STR-N here; "GACSCHEMA" is refused by ``validate``)."""
        xs = list(xs)
        self.add("GacNegativeTable", xs, [_gac_code(algo), *self._flat_tuples(xs, tuples)])

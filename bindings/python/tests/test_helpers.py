"""Typed helpers: produced ConstraintSpec and brute-force semantics.

Each case gives the variable domains, the helper call, the expected JSON
(kind, vars, params) and an independent Python predicate implementing the
meaning documented in docs/user/web-ui.md ("Constraint kinds").
"""

import itertools
import json

import pytest

import yanju
from _support import brute_force, last_constraint
from yanju import Model

B = (0, 1)


def _circuit_ok(s):
    n = len(s)
    if any(not 0 <= v < n for v in s):
        return False
    seen, cur = set(), 0
    for _ in range(n):
        if cur in seen:
            return False
        seen.add(cur)
        cur = s[cur]
    return cur == 0 and len(seen) == n


def _cumulative_ok(starts, durs, reqs, cap):
    horizon = max(s + d for s, d in zip(starts, durs)) + 1
    for t in range(min(starts), horizon):
        used = sum(r for s, d, r in zip(starts, durs, reqs) if s <= t < s + d)
        if used > cap:
            return False
    return True


def _disjunctive_ok(starts, durs):
    for i, j in itertools.combinations(range(len(starts)), 2):
        if not (starts[i] + durs[i] <= starts[j] or starts[j] + durs[j] <= starts[i]):
            return False
    return True


def _sliding_ok(xs, q, lo, hi, vals):
    for i in range(len(xs) - q + 1):
        c = sum(1 for v in xs[i : i + q] if v in vals)
        if not lo <= c <= hi:
            return False
    return True


def _nfa_accepts(word, initial, accepting, trans):
    cur = {initial}
    for sym in word:
        cur = {t for (f, s, t) in trans if f in cur and s == sym}
    return bool(cur & set(accepting))


def _lex_leq(xs, ys):
    return tuple(xs) <= tuple(ys)


MATRIX = [[1, 4, 2], [0, 3, 5]]
NO11 = [(0, 0, 0), (0, 1, 1), (1, 0, 0)]  # no two consecutive 1s
NFA = [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 0, 2), (1, 1, 2)]  # ends with 1 x
TUPLES = [(0, 1, 2), (1, 1, 0), (2, 0, 2)]

# name -> (domains, call(m, xs), (kind, vars, params), predicate(values))
CASES = {
    "all_different_default": (
        [(0, 2)] * 3,
        lambda m, x: m.all_different(x),
        ("AllDifferent", [0, 1, 2], [0]),
        lambda v: len(set(v)) == 3,
    ),
    "element": (
        [(0, 3), (0, 9)],
        lambda m, x: m.element([5, 7, 9, 2], x[0], x[1]),
        ("Element", [0, 1], [5, 7, 9, 2]),
        lambda v: 0 <= v[0] < 4 and v[1] == [5, 7, 9, 2][v[0]],
    ),
    "table": (
        [(0, 2)] * 3,
        lambda m, x: m.table(x, TUPLES),
        ("Table", [0, 1, 2], [0, 1, 2, 1, 1, 0, 2, 0, 2]),
        lambda v: tuple(v) in set(TUPLES),
    ),
    "table_empty_is_false": (
        [(0, 1)] * 2,
        lambda m, x: m.table(x, []),
        ("Table", [0, 1], []),
        lambda v: False,
    ),
    "negative_table": (
        [(0, 2)] * 3,
        lambda m, x: m.negative_table(x, TUPLES),
        ("NegativeTable", [0, 1, 2], [0, 1, 2, 1, 1, 0, 2, 0, 2]),
        lambda v: tuple(v) not in set(TUPLES),
    ),
    "circuit": (
        [(0, 2)] * 3,
        lambda m, x: m.circuit(x),
        ("Circuit", [0, 1, 2], []),
        lambda v: _circuit_ok(v),
    ),
    "cumulative": (
        [(0, 3)] * 3,
        lambda m, x: m.cumulative(x, [2, 1, 2], [1, 2, 1], 2),
        ("Cumulative", [0, 1, 2], [2, 2, 1, 2, 1, 2, 1]),
        lambda v: _cumulative_ok(v, [2, 1, 2], [1, 2, 1], 2),
    ),
    "disjunctive": (
        [(0, 4)] * 3,
        lambda m, x: m.disjunctive(x, [2, 1, 2]),
        ("Disjunctive", [0, 1, 2], [2, 1, 2]),
        lambda v: _disjunctive_ok(v, [2, 1, 2]),
    ),
    "linear": (
        [(0, 3), (-2, 2), (0, 3)],
        lambda m, x: m.linear([2, -3, 1], x, 4),
        ("Linear", [0, 1, 2], [2, -3, 1, 4]),
        lambda v: 2 * v[0] - 3 * v[1] + v[2] == 4,
    ),
    "sum_with_rhs": (
        [(0, 3)] * 3,
        lambda m, x: m.sum(x, 4),
        ("Sum", [0, 1, 2], [4]),
        lambda v: sum(v) == 4,
    ),
    "sliding_sequence": (
        [(0, 2)] * 4,
        lambda m, x: m.sliding_sequence(x, 3, 1, 2, [0, 2]),
        ("SlidingSequence", [0, 1, 2, 3], [3, 1, 2, 0, 2]),
        lambda v: _sliding_ok(v, 3, 1, 2, {0, 2}),
    ),
    "less_or_equal_default": (
        [(0, 3)] * 2,
        lambda m, x: m.less_or_equal(x[0], x[1]),
        ("LessOrEqual", [0, 1], None),  # [] or [0]
        lambda v: v[0] <= v[1],
    ),
    "less_or_equal_offset": (
        [(0, 3)] * 2,
        lambda m, x: m.less_or_equal(x[0], x[1], 1),
        ("LessOrEqual", [0, 1], [1]),
        lambda v: v[0] <= v[1] + 1,
    ),
    "equal_default": (
        [(0, 3)] * 2,
        lambda m, x: m.equal(x[0], x[1]),
        ("Equal", [0, 1], None),
        lambda v: v[0] == v[1],
    ),
    "equal_offset": (
        [(0, 3)] * 2,
        lambda m, x: m.equal(x[0], x[1], -2),
        ("Equal", [0, 1], [-2]),
        lambda v: v[0] == v[1] - 2,
    ),
    "not_equal_default": (
        [(0, 3)] * 2,
        lambda m, x: m.not_equal(x[0], x[1]),
        ("NotEqual", [0, 1], None),
        lambda v: v[0] != v[1],
    ),
    "not_equal_offset": (
        [(0, 3)] * 2,
        lambda m, x: m.not_equal(x[0], x[1], 1),
        ("NotEqual", [0, 1], [1]),
        lambda v: v[0] != v[1] + 1,
    ),
    "absolute": (
        [(-3, 3), (0, 4)],
        lambda m, x: m.absolute(x[0], x[1]),
        ("Absolute", [0, 1], []),
        lambda v: v[1] == abs(v[0]),
    ),
    "mul": (
        [(-2, 2), (-2, 2), (-4, 4)],
        lambda m, x: m.mul(x[0], x[1], x[2]),
        ("Mul", [0, 1, 2], []),
        lambda v: v[2] == v[0] * v[1],
    ),
    "maximum": (
        [(0, 3)] * 4,
        lambda m, x: m.maximum(x[:3], x[3]),
        ("Maximum", [0, 1, 2, 3], []),
        lambda v: v[3] == max(v[:3]),
    ),
    "minimum": (
        [(0, 3)] * 4,
        lambda m, x: m.minimum(x[:3], x[3]),
        ("Minimum", [0, 1, 2, 3], []),
        lambda v: v[3] == min(v[:3]),
    ),
    "is_equal": (
        [B, (0, 4)],
        lambda m, x: m.is_equal(x[0], x[1], 2),
        ("IsEqual", [0, 1], [2]),
        lambda v: v[0] == (1 if v[1] == 2 else 0),
    ),
    "is_less_or_equal": (
        [B, (0, 4)],
        lambda m, x: m.is_less_or_equal(x[0], x[1], 2),
        ("IsLessOrEqual", [0, 1], [2]),
        lambda v: v[0] == (1 if v[1] <= 2 else 0),
    ),
    "is_equal_var": (
        [B, (0, 3), (0, 3)],
        lambda m, x: m.is_equal_var(x[0], x[1], x[2]),
        ("IsEqualVar", [0, 1, 2], []),
        lambda v: v[0] == (1 if v[1] == v[2] else 0),
    ),
    "is_less_or_equal_var": (
        [B, (0, 3), (0, 3)],
        lambda m, x: m.is_less_or_equal_var(x[0], x[1], x[2]),
        ("IsLessOrEqualVar", [0, 1, 2], []),
        lambda v: v[0] == (1 if v[1] <= v[2] else 0),
    ),
    "or_": (
        [B] * 3,
        lambda m, x: m.or_(x),
        ("Or", [0, 1, 2], []),
        lambda v: any(v),
    ),
    "is_or": (
        [B] * 4,
        lambda m, x: m.is_or(x[0], x[1:]),
        ("IsOr", [0, 1, 2, 3], []),
        lambda v: v[0] == (1 if any(v[1:]) else 0),
    ),
    "element_2d": (
        [(0, 1), (0, 2), (0, 5)],
        lambda m, x: m.element_2d(MATRIX, x[0], x[1], x[2]),
        ("Element2D", [0, 1, 2], [2, 3, 1, 4, 2, 0, 3, 5]),
        lambda v: v[2] == MATRIX[v[0]][v[1]],
    ),
    "lex_leq": (
        [B] * 4,
        lambda m, x: m.lex_leq(x[:2], x[2:]),
        ("LexLeq", [0, 1, 2, 3], []),
        lambda v: _lex_leq(v[:2], v[2:]),
    ),
    "inverse": (
        [(0, 2)] * 6,
        lambda m, x: m.inverse(x[:3], x[3:]),
        ("Inverse", [0, 1, 2, 3, 4, 5], []),
        lambda v: all(
            (v[i] == j) == (v[3 + j] == i) for i in range(3) for j in range(3)
        ),
    ),
    "regular_dfa": (
        [B] * 4,
        lambda m, x: m.regular(x, 2, 0, [0, 1], NO11),
        ("Regular", [0, 1, 2, 3], [2, 0, 2, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0]),
        lambda v: _nfa_accepts(v, 0, [0, 1], NO11),
    ),
    "regular_nfa_generator_transitions": (
        [B] * 4,
        lambda m, x: m.regular(x, 3, 0, [2], iter(NFA)),
        ("Regular", [0, 1, 2, 3], [3, 0, 1, 2] + [c for t in NFA for c in t]),
        lambda v: _nfa_accepts(v, 0, [2], NFA),
    ),
    "bin_packing": (
        [(0, 1)] * 3 + [(0, 6)] * 2,
        lambda m, x: m.bin_packing(x[:3], [2, 3, 4], x[3:]),
        ("BinPacking", [0, 1, 2, 3, 4], [2, 3, 4]),
        lambda v: all(
            v[3 + b] == sum(s for i, s in enumerate([2, 3, 4]) if v[i] == b)
            for b in range(2)
        ),
    ),
    "binary_table": (
        [(0, 2)] * 2,
        lambda m, x: m.binary_table(x[0], x[1], [(0, 1), (1, 2), (2, 0)], algo="AC4"),
        ("BinaryTable", [0, 1], [2, 0, 1, 1, 2, 2, 0]),
        lambda v: tuple(v) in {(0, 1), (1, 2), (2, 0)},
    ),
    "binary_negative_table": (
        [(0, 2)] * 2,
        lambda m, x: m.binary_negative_table(x[0], x[1], [(0, 1), (1, 2)]),
        ("BinaryNegativeTable", [0, 1], [0, 0, 1, 1, 2]),
        lambda v: tuple(v) not in {(0, 1), (1, 2)},
    ),
    "binary_predicate": (
        [(0, 3)] * 2,
        lambda m, x: m.binary_predicate(x[0], x[1], "|-|!=", 1),
        ("BinaryPredicate", [0, 1], [0, 5, 1]),
        lambda v: abs(v[0] - v[1]) != 1,
    ),
    "gac_table": (
        [(0, 3)] * 3,
        lambda m, x: m.gac_table(x, [(0, 1, 2), (2, 2, 0)], algo="GAC3"),
        ("GacTable", [0, 1, 2], [1, 0, 1, 2, 2, 2, 0]),
        lambda v: tuple(v) in {(0, 1, 2), (2, 2, 0)},
    ),
    "gac_negative_table": (
        [(0, 3)] * 3,
        lambda m, x: m.gac_negative_table(x, [(0, 1, 2)]),
        ("GacNegativeTable", [0, 1, 2], [0, 0, 1, 2]),
        lambda v: tuple(v) != (0, 1, 2),
    ),
}


def test_cases_cover_every_helper_name():
    helpers = {
        "all_different", "element", "table", "negative_table", "circuit",
        "cumulative", "disjunctive", "linear", "sum", "sliding_sequence",
        "less_or_equal", "equal", "not_equal", "absolute", "mul", "maximum",
        "minimum", "is_equal", "is_less_or_equal", "is_equal_var",
        "is_less_or_equal_var", "or_", "is_or", "element_2d", "lex_leq",
        "inverse", "regular", "bin_packing", "binary_table",
        "binary_negative_table", "binary_predicate", "gac_table",
        "gac_negative_table",
    }  # fmt: skip
    assert len(helpers) == 33
    for h in helpers:
        assert callable(getattr(Model, h)), h
        assert any(c.startswith(h) for c in CASES), h


def _build(name):
    doms, call, _, _ = CASES[name]
    m = Model()
    xs = [m.int_var(lo, hi) for lo, hi in doms]
    call(m, xs)
    return m, xs


@pytest.mark.parametrize("name", sorted(CASES))
def test_helper_produces_expected_constraint_spec(name):
    _, _, (kind, vs, params), _ = CASES[name]
    m, _ = _build(name)
    assert m.num_constraints == 1
    c = last_constraint(m)
    assert c["kind"] == kind
    assert c["vars"] == vs
    if params is None:
        # SPEC: default offset may be serialised as [] or [0] ("[] or [c] (default 0)").
        assert c["params"] in ([], [0])
    elif kind == "AllDifferent":
        assert c["params"] in ([], [0])
    else:
        assert c["params"] == params


@pytest.mark.parametrize("name", sorted(CASES))
def test_helper_validates(name):
    m, _ = _build(name)
    m.validate()


@pytest.mark.parametrize("name", sorted(CASES))
def test_helper_solutions_match_brute_force(name):
    doms, _, _, pred = CASES[name]
    m, _ = _build(name)
    res = m.solve_all()
    assert res.complete
    got = [tuple(s) for s in res.solutions]
    assert len(got) == len(set(got)), "duplicate solutions"
    assert set(got) == brute_force(doms, pred)


def test_brute_force_sets_are_not_trivially_empty_or_full():
    # Guards the oracle itself: most cases must discriminate.
    for name, (doms, _, _, pred) in CASES.items():
        sols = brute_force(doms, pred)
        total = 1
        for lo, hi in doms:
            total *= hi - lo + 1
        if name != "table_empty_is_false":
            assert 0 < len(sols) < total, name


def test_helpers_return_none():
    m = Model()
    x, y = m.int_vars(2, 0, 3)
    assert m.less_or_equal(x, y) is None
    assert m.add("Or", [x]) is None


def test_helpers_accept_int_indices_and_intvars_mixed():
    m = Model()
    x, y, z = m.int_vars(3, 0, 3)
    m.mul(x, 1, z)
    m.linear([1, 1], [0, y], 2)
    cs = json.loads(m.to_json())["constraints"]
    assert cs[0]["vars"] == [0, 1, 2]
    assert cs[1]["vars"] == [0, 1]


# ---- all_different levels -------------------------------------------------


def test_all_different_level_value_params_zero():
    m = Model()
    xs = m.int_vars(3, 0, 2)
    m.all_different(xs, level="value")
    assert last_constraint(m)["params"] == [0]


def test_all_different_level_domain_params_one():
    m = Model()
    xs = m.int_vars(3, 0, 2)
    m.all_different(xs, level="domain")
    c = last_constraint(m)
    assert c["kind"] == "AllDifferent" and c["params"] == [1]


def test_all_different_domain_level_same_solutions_as_value_level():
    sols = []
    for level in ("value", "domain"):
        m = Model()
        xs = m.int_vars(3, 0, 3)
        m.all_different(xs, level=level)
        sols.append({tuple(s) for s in m.solve_all().solutions})
    assert sols[0] == sols[1]
    assert len(sols[0]) == 24


# ---- local argument errors -> ValueError ---------------------------------


def _vars(n, lo=0, hi=3):
    m = Model()
    return m, m.int_vars(n, lo, hi)


def test_cumulative_durations_length_mismatch_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.cumulative(xs, [1, 2], [1, 1, 1], 2)


def test_cumulative_demands_length_mismatch_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.cumulative(xs, [1, 2, 1], [1, 1], 2)


def test_disjunctive_durations_length_mismatch_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.disjunctive(xs, [1, 2])


def test_linear_coeffs_length_mismatch_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.linear([1, 2], xs, 3)


def test_table_tuple_wrong_length_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.table(xs, [(0, 1)])
    with pytest.raises(ValueError):
        m.table(xs, [(0, 1, 2), (0, 1, 2, 3)])


def test_negative_table_tuple_wrong_length_raises_value_error():
    m, xs = _vars(2)
    with pytest.raises(ValueError):
        m.negative_table(xs, [(0, 1, 2)])


def test_lex_leq_length_mismatch_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.lex_leq(xs[:2], xs[2:])


def test_element_2d_ragged_matrix_raises_value_error():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.element_2d([[1, 2], [3]], xs[0], xs[1], xs[2])


def test_bin_packing_sizes_length_mismatch_raises_value_error():
    # SPEC: not listed explicitly among local errors, but len(sizes) must equal
    # len(items) for the IR to be well formed; the helper sees both lists.
    m, xs = _vars(4)
    with pytest.raises(ValueError):
        m.bin_packing(xs[:3], [1, 2], xs[3:])


def test_failed_helper_adds_no_constraint():
    m, xs = _vars(3)
    with pytest.raises(ValueError):
        m.disjunctive(xs, [1])
    assert m.num_constraints == 0


def test_helper_with_foreign_var_raises_value_error():
    m1, m2 = Model(), Model()
    x = m1.int_var(0, 1)
    z = m2.int_var(0, 1)
    with pytest.raises(ValueError):
        m1.less_or_equal(x, z)


def test_sum_default_rhs_zero_semantics():
    m = Model()
    xs = m.int_vars(2, -2, 2)
    m.sum(xs)
    c = last_constraint(m)
    # SPEC: Sum params are "[] (rhs 0) or [rhs]"; the helper default may emit either.
    assert c["params"] in ([], [0])
    assert {tuple(s) for s in m.solve_all().solutions} == brute_force(
        [(-2, 2)] * 2, lambda v: sum(v) == 0
    )


def test_all_different_single_variable_is_valid():
    m = Model()
    xs = m.int_vars(1, 0, 2)
    m.all_different(xs)
    assert len(m.solve_all()) == 3


def test_helpers_compose_in_one_model():
    # Sudoku-like 3x3 latin square via helpers; 12 squares.
    m = Model()
    g = [m.int_vars(3, 0, 2, prefix=f"r{r}_") for r in range(3)]
    for r in range(3):
        m.all_different(g[r])
        m.all_different([g[i][r] for i in range(3)])
    assert len(m.solve_all()) == 12
    assert yanju.KINDS  # sanity

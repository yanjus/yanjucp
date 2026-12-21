"""n-ary table helpers `gac_table` / `gac_negative_table` and the `ArcNetwork` engine.

Spec: specs.md Feature 11 (helpers `gac_table(xs, tuples, algo=None)`,
`gac_negative_table(xs, tuples, algo=None)`, the algo names `"CT"`, `"GAC3"`,
`"GAC2001"`, `"GACSCHEMA"`, `"STR2"`, `None` = `"CT"`; `yanju.ENGINES`) and
Feature 4 (the `GacTable` / `GacNegativeTable` layouts `[algo, t1.., ..]` of
length `1 + k * arity`, codes 0..=4, code 3 refused for the negative table).

Written before the implementation: these fail until it lands.
"""

import json
import itertools

import pytest

import yanju
from _support import brute_force, last_constraint
from yanju import InvalidModelError, Model

ALGO_CODES = {None: 0, "CT": 0, "GAC3": 1, "GAC2001": 2, "GACSCHEMA": 3, "STR2": 4}
POSITIVE_ALGOS = [None, "CT", "GAC3", "GAC2001", "GACSCHEMA", "STR2"]
NEGATIVE_ALGOS = [None, "CT", "GAC3", "GAC2001", "STR2"]  # GACSCHEMA is refused
ENGINE_NAMES = {
    "Queue", "Simple", "Event", "PropFifo", "VarFifoStamped",
    "PropCounterLifo", "PropCyclicSweep", "ArcNetwork",
}  # fmt: skip

TUPLES = [(0, 1, 2), (2, 2, 0), (3, 3, 3), (1, 0, 1)]
ALL3 = set(itertools.product(range(4), repeat=3))


def _xs(m, arity, lo=0, hi=3):
    return [m.int_var(lo, hi) for _ in range(arity)]


def _flat(tuples):
    return [v for t in tuples for v in t]


def queens_arc(n, algo=None):
    """n-queens with `binary_predicate` (`q_i != q_j`, `|q_i - q_j| != j - i`)."""
    m = Model()
    xs = m.int_vars(n, 0, n - 1, prefix="q")
    for i in range(n):
        for j in range(i + 1, n):
            m.binary_predicate(xs[i], xs[j], "!=", 0, algo=algo)
            m.binary_predicate(xs[i], xs[j], "|-|!=", j - i, algo=algo)
    return m, xs


# ---- registry -------------------------------------------------------------------


def test_kinds_include_the_two_gac_kinds():
    assert "GacTable" in yanju.KINDS
    assert "GacNegativeTable" in yanju.KINDS
    assert len(yanju.KINDS) == 33


def test_engines_include_arc_network_and_have_eight_names():
    assert "ArcNetwork" in yanju.ENGINES
    assert set(yanju.ENGINES) == ENGINE_NAMES
    assert len(yanju.ENGINES) == 8


# ---- layouts and codes ----------------------------------------------------------


def test_gac_table_default_algo_is_compact_table_code_zero():
    m = Model()
    xs = _xs(m, 3)
    m.gac_table(xs, [(0, 1, 2)])
    c = last_constraint(m)
    assert c["kind"] == "GacTable"
    assert c["vars"] == [0, 1, 2]
    assert c["params"] == [0, 0, 1, 2]


def test_gac_negative_table_layout():
    m = Model()
    xs = _xs(m, 3)
    m.gac_negative_table(xs, [(0, 1, 2), (3, 3, 3)], algo="GAC2001")
    c = last_constraint(m)
    assert c["kind"] == "GacNegativeTable"
    assert c["params"] == [2, 0, 1, 2, 3, 3, 3]


@pytest.mark.parametrize("algo", POSITIVE_ALGOS)
def test_gac_table_algo_names_map_to_codes(algo):
    m = Model()
    xs = _xs(m, 3)
    m.gac_table(xs, TUPLES, algo=algo)
    assert last_constraint(m)["params"][0] == ALGO_CODES[algo]


@pytest.mark.parametrize("arity", [2, 3, 4])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_gac_layout_length_is_one_plus_k_times_arity(arity, k):
    m = Model()
    xs = _xs(m, arity)
    tuples = [tuple([i % 4] * arity) for i in range(k)]
    m.gac_table(xs, tuples, algo="STR2")
    params = last_constraint(m)["params"]
    assert len(params) == 1 + k * arity
    assert params[0] == 4
    assert params[1:] == _flat(tuples)


def test_algo_names_are_case_insensitive_and_ignore_separators():
    for name, code in [("gac-2001", 2), ("Gac3", 1), ("str2", 4), ("gacschema", 3)]:
        m = Model()
        xs = _xs(m, 3)
        m.gac_table(xs, [], algo=name)
        assert last_constraint(m)["params"] == [code], name


def test_unknown_algo_is_value_error():
    for bad in ["AC3", "GAC4", "CTX", ""]:
        m = Model()
        xs = _xs(m, 3)
        with pytest.raises(ValueError):
            m.gac_table(xs, TUPLES, algo=bad)
        with pytest.raises(ValueError):
            m.gac_negative_table(xs, TUPLES, algo=bad)


def test_negative_table_with_gacschema_is_invalid_model_on_validate():
    m = Model()
    xs = _xs(m, 3)
    m.gac_negative_table(xs, TUPLES, algo="GACSCHEMA")  # accepted by the helper
    with pytest.raises(InvalidModelError):
        m.validate()
    with pytest.raises(InvalidModelError):
        m.solve()


def test_positive_table_with_gacschema_is_valid():
    m = Model()
    xs = _xs(m, 3)
    m.gac_table(xs, TUPLES, algo="GACSCHEMA")
    m.validate()


def test_wrong_tuple_length_is_value_error_for_both_helpers():
    m = Model()
    xs = _xs(m, 3)
    with pytest.raises(ValueError):
        m.gac_table(xs, [(0, 1)])
    with pytest.raises(ValueError):
        m.gac_negative_table(xs, [(0, 1, 2, 3)])


def test_fewer_than_two_variables_is_rejected():
    m = Model()
    x = m.int_var(0, 3)
    try:
        m.gac_table([x], [(0,)])
    except ValueError:
        return  # rejected when added
    with pytest.raises(InvalidModelError):
        m.validate()


def test_same_variable_twice_is_reported_by_validate_not_by_add():
    m = Model()
    x = m.int_var(0, 3)
    y = m.int_var(0, 3)
    m.gac_table([x, x, y], [(0, 0, 1)])
    with pytest.raises(InvalidModelError):
        m.validate()


def test_foreign_intvar_raises_value_error():
    other = Model()
    foreign = other.int_var(0, 3)
    m = Model()
    x = m.int_var(0, 3)
    y = m.int_var(0, 3)
    with pytest.raises(ValueError):
        m.gac_table([x, foreign], [(0, 0)])
    assert m.num_constraints == 0
    m.gac_table([x, y], [(0, 0)])
    assert m.num_constraints == 1


# ---- solutions against brute force ----------------------------------------------


@pytest.mark.parametrize("algo", POSITIVE_ALGOS)
def test_gac_table_solutions_match_brute_force_every_algo(algo):
    m = Model()
    xs = _xs(m, 3)
    m.gac_table(xs, TUPLES, algo=algo)
    res = m.solve_all()
    assert res.complete
    got = [tuple(s) for s in res.solutions]
    assert len(got) == len(set(got)), "duplicate solutions"
    assert set(got) == set(TUPLES)


@pytest.mark.parametrize("algo", NEGATIVE_ALGOS)
def test_gac_negative_table_solutions_match_brute_force_every_algo(algo):
    m = Model()
    xs = _xs(m, 3)
    m.gac_negative_table(xs, TUPLES, algo=algo)
    res = m.solve_all()
    assert res.complete
    got = [tuple(s) for s in res.solutions]
    assert len(got) == len(set(got)), "duplicate solutions"
    assert set(got) == ALL3 - set(TUPLES)


@pytest.mark.parametrize("algo", POSITIVE_ALGOS)
def test_gac_table_arity_four_matches_brute_force(algo):
    tuples = [(0, 1, 2, 3), (3, 3, 0, 0), (1, 1, 1, 1)]
    m = Model()
    xs = _xs(m, 4, 0, 3)
    m.gac_table(xs, tuples, algo=algo)
    want = set(itertools.product(range(4), repeat=4)) & set(tuples)
    assert set(tuple(s) for s in m.solve_all().solutions) == want


def test_empty_tables_for_every_algo():
    for algo in POSITIVE_ALGOS:
        m = Model()
        xs = _xs(m, 3)
        m.gac_table(xs, [], algo=algo)
        assert len(m.solve_all().solutions) == 0, algo
    for algo in NEGATIVE_ALGOS:
        m = Model()
        xs = _xs(m, 3)
        m.gac_negative_table(xs, [], algo=algo)
        assert len(m.solve_all().solutions) == 64, algo


def test_gac_table_json_keeps_the_layout_and_the_solutions():
    m = Model()
    xs = _xs(m, 3)
    m.gac_table(xs, TUPLES, algo="STR2")
    before = set(tuple(s) for s in m.solve_all().solutions)
    doc = json.loads(m.to_json())
    kinds = [c["kind"] for c in doc["constraints"]]
    assert kinds == ["GacTable"]
    assert doc["constraints"][0]["params"][0] == 4
    assert before == set(TUPLES)


# ---- ArcNetwork engine ----------------------------------------------------------


@pytest.mark.parametrize("engine", ["ArcNetwork", "arc-network", "ARC_NETWORK"])
def test_arc_network_engine_names_are_accepted(engine):
    m, _ = queens_arc(6)
    m.set_search(engine=engine)
    m.validate()
    assert len(m.solve_all()) == 4


def test_arc_network_is_written_to_json():
    m, _ = queens_arc(4)
    m.set_search(engine="ArcNetwork")
    assert json.loads(m.to_json())["search"]["engine"] == "ArcNetwork"


@pytest.mark.parametrize("algo", [None, "AC3", "AC4", "AC6", "AC2001"])
def test_arc_network_queens_eight_has_92_solutions_for_every_algo(algo):
    m, _ = queens_arc(8, algo=algo)
    m.set_search(engine="ArcNetwork")
    assert len(m.solve_all()) == 92


def test_arc_network_with_a_gac_table_matches_the_default_engine():
    def build(engine):
        m = Model()
        xs = _xs(m, 3)
        m.gac_table(xs, TUPLES, algo="GAC2001")
        m.gac_negative_table(xs, [(0, 1, 2)], algo="GAC3")
        m.set_search(engine=engine)
        return set(tuple(s) for s in m.solve_all().solutions)

    # (0, 1, 2) is in the positive table and forbidden by the negative one.
    want = set(TUPLES) - {(0, 1, 2)}
    assert build("ArcNetwork") == build("Queue") == want

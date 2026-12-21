"""Binary relation helpers, engine names and `set_search(engine=...)`.

Spec: specs.md Feature 11 (helpers `binary_table`, `binary_negative_table`,
`binary_predicate`; `yanju.ENGINES`; `set_search`) and Feature 4 (the
`BinaryTable` / `BinaryNegativeTable` / `BinaryPredicate` layouts and codes).
Written before the implementation: these fail until it lands.
"""

import json

import pytest

import yanju
from _support import brute_force, last_constraint
from yanju import InvalidModelError, Model

ALGO_CODES = {None: 0, "AC3": 1, "AC4": 2, "AC6": 3, "AC2001": 4}
OP_CODES = {"==": 0, "!=": 1, "<": 2, "<=": 3, "|-|==": 4, "|-|!=": 5}
ENGINE_NAMES = {
    "Queue",
    "Simple",
    "Event",
    "PropFifo",
    "VarFifoStamped",
    "PropCounterLifo",
    "PropCyclicSweep",
    "ArcNetwork",
}


def queens_binary(n, algo=None):
    """n-queens with `binary_predicate`: `q_i != q_j` and `|q_i - q_j| != j - i`."""
    m = Model()
    xs = m.int_vars(n, 0, n - 1, prefix="q")
    for i in range(n):
        for j in range(i + 1, n):
            m.binary_predicate(xs[i], xs[j], "!=", 0, algo=algo)
            m.binary_predicate(xs[i], xs[j], "|-|!=", j - i, algo=algo)
    return m, xs


# ---- layouts --------------------------------------------------------------------


def test_binary_table_layout_default_algo_is_zero():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_table(x, y, [(0, 1), (2, 3)])
    c = last_constraint(m)
    assert c == {"kind": "BinaryTable", "vars": [0, 1], "params": [0, 0, 1, 2, 3]}


def test_binary_negative_table_layout():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_negative_table(x, y, [(3, 3)])
    c = last_constraint(m)
    assert c == {"kind": "BinaryNegativeTable", "vars": [0, 1], "params": [0, 3, 3]}


def test_binary_table_empty_pairs_is_valid_with_algo_code_only():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_table(x, y, [])
    assert last_constraint(m)["params"] == [0]
    m.validate()


@pytest.mark.parametrize("algo", sorted(ALGO_CODES, key=str))
def test_algo_names_map_to_codes(algo):
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_table(x, y, [(0, 0)], algo=algo)
    assert last_constraint(m)["params"][0] == ALGO_CODES[algo]
    m.validate()


def test_algo_names_are_case_insensitive_and_ignore_separators():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_table(x, y, [(0, 0)], algo="ac-3")
    m.binary_negative_table(x, y, [(0, 0)], algo="ac_2001")
    m.binary_predicate(x, y, "<", 1, algo="Ac4")
    params = [json.loads(m.to_json())["constraints"][i]["params"][0] for i in range(3)]
    assert params == [1, 4, 2]


@pytest.mark.parametrize("op", sorted(OP_CODES))
def test_predicate_ops_map_to_codes(op):
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_predicate(x, y, op, 2)
    assert last_constraint(m)["params"] == [0, OP_CODES[op], 2]
    assert last_constraint(m)["kind"] == "BinaryPredicate"


def test_predicate_k_defaults_to_zero_and_is_written_explicitly():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_predicate(x, y, "==")
    assert last_constraint(m)["params"] == [0, 0, 0]


def test_predicate_keyword_arguments():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_predicate(x, y, op="<=", k=-1, algo="AC6")
    assert last_constraint(m)["params"] == [3, 3, -1]


def test_pairs_may_be_tuples_or_lists():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    m.binary_table(x, y, [(0, 1), [2, 3]])
    assert last_constraint(m)["params"] == [0, 0, 1, 2, 3]


# ---- argument errors -> ValueError (nothing is added) -----------------------------


def test_unknown_algo_is_value_error():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    for call in (
        lambda: m.binary_table(x, y, [], algo="AC5"),
        lambda: m.binary_negative_table(x, y, [], algo="ac7"),
        lambda: m.binary_predicate(x, y, "==", 0, algo="bogus"),
    ):
        with pytest.raises(ValueError):
            call()
    assert m.num_constraints == 0


def test_unknown_op_is_value_error():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    for op in ("=", "<>", ">", "|-|<", "", "==="):
        with pytest.raises(ValueError):
            m.binary_predicate(x, y, op, 0)
    assert m.num_constraints == 0


@pytest.mark.parametrize("pair", [(0,), (0, 1, 2), [], [1, 2, 3]])
def test_pair_of_wrong_length_is_value_error(pair):
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    with pytest.raises(ValueError):
        m.binary_table(x, y, [(0, 1), pair])
    with pytest.raises(ValueError):
        m.binary_negative_table(x, y, [pair])
    assert m.num_constraints == 0


def test_bool_for_an_integer_argument_is_type_error():
    m = Model()
    x, y = m.int_var(0, 3), m.int_var(0, 3)
    with pytest.raises(TypeError):
        m.binary_predicate(x, y, "==", True)
    with pytest.raises(TypeError):
        m.binary_table(x, y, [(True, 1)])


def test_intvar_of_another_model_is_value_error():
    m1, m2 = Model(), Model()
    x = m1.int_var(0, 3)
    y = m2.int_var(0, 3)
    with pytest.raises(ValueError):
        m1.binary_table(x, y, [(0, 0)])


def test_same_variable_twice_is_reported_by_validate_not_by_add():
    m = Model()
    x = m.int_var(0, 3)
    m.binary_predicate(x, x, "!=", 0)  # add does not judge the shape
    with pytest.raises(InvalidModelError):
        m.validate()


def test_binary_helpers_validate_and_solve_brute_force():
    m = Model()
    x, y = m.int_var(0, 2), m.int_var(0, 2)
    m.binary_table(x, y, [(0, 1), (1, 2), (2, 0)], algo="AC3")
    m.validate()
    sols = {tuple(s) for s in m.solve_all().solutions}
    assert sols == brute_force([(0, 2), (0, 2)], lambda t: t in {(0, 1), (1, 2), (2, 0)})


# ---- engines ----------------------------------------------------------------------


def test_engines_constant_is_the_documented_tuple():
    assert isinstance(yanju.ENGINES, tuple)
    assert all(isinstance(e, str) for e in yanju.ENGINES)
    assert len(yanju.ENGINES) == 8
    assert set(yanju.ENGINES) == ENGINE_NAMES


@pytest.mark.parametrize("engine", sorted(ENGINE_NAMES))
def test_every_engine_solves_queens_six(engine):
    m, _ = queens_binary(6)
    m.set_search(engine=engine)
    m.validate()
    assert len(m.solve_all()) == 4


@pytest.mark.parametrize("engine", ["prop-fifo", "PROP_FIFO", "var_fifo_stamped", "queue"])
def test_engine_names_are_normalised(engine):
    m, _ = queens_binary(4)
    m.set_search(engine=engine)
    m.validate()
    assert len(m.solve_all()) == 2


def test_set_search_engine_is_written_to_json():
    m, _ = queens_binary(4)
    m.set_search(engine="PropCyclicSweep", consistency="AC6")
    search = json.loads(m.to_json())["search"]
    assert search["engine"] == "PropCyclicSweep"
    assert search["consistency"] == "AC6"


def test_unknown_engine_is_invalid_model_on_validate_and_solve():
    m, _ = queens_binary(4)
    m.set_search(engine="Ac3")
    with pytest.raises(InvalidModelError):
        m.validate()
    with pytest.raises(InvalidModelError):
        m.solve()


def test_old_engine_name_ac3_is_not_an_engine_any_more():
    assert "AC3" not in yanju.ENGINES
    assert "Ac3" not in yanju.ENGINES


def test_consistency_is_the_model_default_for_binary_algo_zero():
    for name in yanju.CONSISTENCIES:
        m, _ = queens_binary(6)
        m.set_search(consistency=name)
        assert len(m.solve_all()) == 4, name


# ---- n-queens with the binary helpers ---------------------------------------------


@pytest.mark.parametrize("algo", [None, "AC3", "AC4", "AC6", "AC2001"])
def test_queens_eight_has_92_solutions_for_every_algo(algo):
    m, _ = queens_binary(8, algo=algo)
    assert len(m.solve_all()) == 92


@pytest.mark.parametrize("engine", sorted(ENGINE_NAMES))
def test_queens_eight_has_92_solutions_for_every_engine(engine):
    m, _ = queens_binary(8, algo="AC6")
    m.set_search(engine=engine)
    assert len(m.solve_all()) == 92


# ---- JSON round trip --------------------------------------------------------------


def test_binary_model_json_round_trip_is_exact():
    m, xs = queens_binary(5, algo="AC4")
    m.binary_table(xs[0], xs[1], [(0, 1), (2, 3)], algo="AC2001")
    m.binary_negative_table(xs[2], xs[3], [(4, 4)])
    m.set_search(engine="VarFifoStamped", consistency="AC3", heuristic="FirstFail")
    s = m.to_json()
    assert Model.from_json(s).to_json() == s
    assert set(json.loads(s)["search"]) >= {"engine", "consistency"}


def test_binary_model_json_round_trip_solves_the_same():
    m, _ = queens_binary(6, algo="AC2001")
    m.set_search(engine="PropCounterLifo")
    m2 = Model.from_json(m.to_json())
    assert len(m2.solve_all()) == 4

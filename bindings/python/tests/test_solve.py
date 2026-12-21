"""solve(), solve_all(), SolveResult, AllSolutions."""

import pytest

import yanju
from _support import nqueens, pigeonhole
from yanju import InvalidModelError, Model

STAT_KEYS = {
    "nodes",
    "backtracks",
    "solutions_found",
    "wall_time_ms",
    "propagation_calls",
    "interrupted",
}


def _min_model():
    """x != y, x + y = 7, z = 2x + y, minimise z  (optimum 9 at [2, 5, 9])."""
    m = Model()
    x = m.int_var(0, 5, "x")
    y = m.int_var(0, 5, "y")
    z = m.int_var(0, 10, "z")
    m.all_different([x, y])
    m.linear([1, 1], [x, y], 7)
    m.linear([2, 1, -1], [x, y, z], 0)
    return m, x, y, z


# ---- n-queens ----------------------------------------------------------------


def test_nqueens_6_has_4_solutions():
    m, _ = nqueens(6)
    res = m.solve_all()
    assert len(res) == 4
    assert res.complete and not res.truncated
    assert res.status == "sat"


def test_nqueens_8_has_92_solutions():
    m, _ = nqueens(8)
    res = m.solve_all()
    assert len(res) == 92
    assert len({tuple(s) for s in res.solutions}) == 92


def test_nqueens_solutions_are_valid_placements():
    m, _ = nqueens(6)
    for s in m.solve_all():
        assert sorted(s) == list(range(6))
        assert all(abs(s[i] - s[j]) != j - i for i in range(6) for j in range(i + 1, 6))


def test_nqueens_single_solve_is_sat_and_valid():
    m, xs = nqueens(8)
    r = m.solve()
    assert r.status == "sat"
    assert len(r.values) == 8
    assert sorted(r.values) == list(range(8))
    assert r.objective is None
    assert r.is_optimal is False


# ---- optimisation ------------------------------------------------------------


def test_minimisation_known_optimum():
    m, x, y, z = _min_model()
    m.minimize(z)
    r = m.solve()
    assert r.status == "sat"
    assert r.objective == 9
    assert r.values == (2, 5, 9)
    assert r.is_optimal is True
    assert r.stats["interrupted"] is False


def test_maximisation_known_optimum():
    m, x, y, z = _min_model()
    m.maximize(z)
    r = m.solve()
    assert r.status == "sat"
    assert r.objective == 10
    assert r.values == (3, 4, 10)
    assert r.is_optimal is True


def test_objective_value_equals_objective_variable_value():
    m, x, y, z = _min_model()
    m.minimize(z)
    r = m.solve()
    assert r[z] == r.objective


def test_is_optimal_false_without_objective():
    m, *_ = _min_model()
    r = m.solve()
    assert r.status == "sat"
    assert r.objective is None
    assert r.is_optimal is False


def test_clear_objective_then_solve_has_no_objective():
    m, x, y, z = _min_model()
    m.minimize(z)
    m.clear_objective()
    assert m.solve().objective is None


# ---- unsat ---------------------------------------------------------------------


def test_unsat_model_status_and_values():
    m, xs = pigeonhole(4, 3)
    r = m.solve()
    assert r.status == "unsat"
    assert r.values is None
    assert r.objective is None
    assert r.is_optimal is False


def test_unsat_result_index_raises_lookup_error():
    m, xs = pigeonhole(4, 3)
    r = m.solve()
    with pytest.raises(LookupError):
        r[xs[0]]
    with pytest.raises(LookupError):
        r[0]


def test_unsat_solve_all_is_empty_and_complete():
    m, _ = pigeonhole(4, 3)
    res = m.solve_all()
    assert len(res) == 0
    assert res.solutions == ()
    assert res.complete is True
    assert res.truncated is False


# ---- limits --------------------------------------------------------------------


def test_node_limit_one_stops_hard_model():
    m, _ = pigeonhole(10, 9)
    r = m.solve(node_limit=1)
    # Feature 1: a node limit gives "unknown"; "sat" is tolerated only if flagged interrupted.
    assert r.status == "unknown" or (r.status == "sat" and r.stats["interrupted"])
    assert r.stats["nodes"] <= 1


def test_node_limit_one_on_nqueens_never_claims_unsat():
    m, _ = nqueens(12)
    r = m.solve(node_limit=1)
    assert r.status in ("unknown", "sat")
    if r.status == "sat":
        assert r.stats["interrupted"]


def test_time_limit_zero_gives_timeout():
    m, _ = nqueens(8)
    r = m.solve(time_limit_ms=0)
    assert r.status == "timeout"
    assert r.values is None


def test_time_limit_zero_solve_all_not_complete():
    m, _ = nqueens(8)
    res = m.solve_all(time_limit_ms=0)
    assert res.complete is False


def test_generous_limits_do_not_change_result():
    m, _ = nqueens(6)
    res = m.solve_all(time_limit_ms=60_000, node_limit=10**9)
    assert len(res) == 4 and res.complete


def test_node_limit_solve_all_not_complete():
    m, _ = nqueens(8)
    res = m.solve_all(node_limit=5)
    assert res.complete is False
    assert len(res) < 92


# ---- result API ----------------------------------------------------------------


def test_stats_dict_has_exact_keys():
    m, _ = nqueens(6)
    r = m.solve()
    assert set(r.stats) == STAT_KEYS
    assert isinstance(r.stats["interrupted"], bool)
    for k in STAT_KEYS - {"interrupted"}:
        assert isinstance(r.stats[k], int) and r.stats[k] >= 0


def test_all_solutions_stats_has_exact_keys():
    m, _ = nqueens(6)
    res = m.solve_all()
    assert set(res.stats) == STAT_KEYS
    assert res.stats["solutions_found"] >= 4


def test_result_index_by_intvar_and_int():
    m, x, y, z = _min_model()
    m.minimize(z)
    r = m.solve()
    assert r[x] == 2 and r[y] == 5 and r[z] == 9
    assert r[0] == 2 and r[1] == 5 and r[2] == 9


def test_result_index_out_of_range_raises_index_error():
    m, x, y, z = _min_model()
    r = m.solve()
    with pytest.raises(IndexError):
        r[3]
    with pytest.raises(IndexError):
        r[10**6]


def test_as_dict_maps_names_to_values():
    m, x, y, z = _min_model()
    m.minimize(z)
    assert m.solve().as_dict() == {"x": 2, "y": 5, "z": 9}


def test_as_dict_later_duplicate_name_wins():
    m = Model()
    m.int_var(1, 1, "a")
    m.int_var(2, 2, "a")
    assert m.solve().as_dict() == {"a": 2}


def test_result_repr_mentions_status_and_objective():
    m, x, y, z = _min_model()
    m.minimize(z)
    r = repr(m.solve())
    assert "sat" in r and "9" in r


def test_values_are_python_ints():
    m, _ = nqueens(6)
    r = m.solve()
    assert all(type(v) is int for v in r.values)
    assert r.stats["nodes"] > 0


def test_solve_is_keyword_only():
    m, _ = nqueens(6)
    with pytest.raises(TypeError):
        m.solve(1000)
    with pytest.raises(TypeError):
        m.solve_all(10)


def test_solve_does_not_mutate_model():
    m, x, y, z = _min_model()
    m.minimize(z)
    before = m.to_json()
    m.solve()
    assert m.to_json() == before
    assert m.solve().values == (2, 5, 9)


def test_solve_with_each_heuristic_and_consistency():
    for h in yanju.HEURISTICS:
        m, _ = nqueens(6)
        m.set_search(heuristic=h)
        m.validate()
        assert len(m.solve_all()) == 4, h
    for c in yanju.CONSISTENCIES:
        m, _ = nqueens(6)
        m.set_search(consistency=c)
        assert len(m.solve_all()) == 4, c


def test_branching_set_search_solves():
    m, xs = nqueens(6)
    m.set_search(branching=list(reversed(xs)))
    assert len(m.solve_all()) == 4


# ---- empty model ---------------------------------------------------------------


def test_empty_model_solve_is_sat_with_empty_values():
    r = Model().solve()
    assert r.status == "sat"
    assert r.values == ()


def test_empty_model_solve_all_gives_exactly_one_empty_solution():
    res = Model().solve_all()
    assert len(res) == 1
    assert res.solutions == ((),)
    assert res.complete


# ---- solve_all -------------------------------------------------------------------


def test_solve_all_max_solutions_truncates():
    m, _ = nqueens(8)
    res = m.solve_all(max_solutions=10)
    assert len(res) == 10
    assert res.truncated is True
    assert res.complete is False


def test_solve_all_max_solutions_equal_to_count_is_not_truncated():
    m, _ = nqueens(6)
    res = m.solve_all(max_solutions=4)
    assert len(res) == 4
    assert res.truncated is False
    assert res.complete is True


def test_solve_all_max_solutions_above_count_is_complete():
    m, _ = nqueens(6)
    res = m.solve_all(max_solutions=100)
    assert len(res) == 4 and res.complete and not res.truncated


def test_solve_all_max_solutions_one():
    m, _ = nqueens(6)
    res = m.solve_all(max_solutions=1)
    assert len(res) == 1 and res.truncated and not res.complete


def test_solve_all_truncated_solutions_are_distinct_and_valid():
    m, _ = nqueens(8)
    res = m.solve_all(max_solutions=5)
    assert len({tuple(s) for s in res.solutions}) == 5
    for s in res.solutions:
        assert sorted(s) == list(range(8))


def test_solve_all_complete_true_when_exhausted():
    m, _ = nqueens(6)
    res = m.solve_all()
    assert res.complete is True and res.truncated is False


def test_solve_all_max_solutions_zero_raises_value_error():
    m, _ = nqueens(6)
    with pytest.raises(ValueError):
        m.solve_all(max_solutions=0)


def test_solve_all_with_objective_raises_invalid_model():
    m, x, y, z = _min_model()
    m.minimize(z)
    with pytest.raises(InvalidModelError):
        m.solve_all()


def test_solve_all_after_clear_objective_works():
    m, x, y, z = _min_model()
    m.minimize(z)
    m.clear_objective()
    assert {tuple(s) for s in m.solve_all()} == {(2, 5, 9), (3, 4, 10)}


def test_all_solutions_sequence_protocol():
    m, _ = nqueens(6)
    res = m.solve_all()
    assert len(res) == len(res.solutions) == 4
    assert tuple(iter(res)) == res.solutions
    assert res[0] == res.solutions[0]
    assert res[-1] == res.solutions[-1]
    with pytest.raises(IndexError):
        res[4]
    assert tuple(tuple(s) for s in res) == res.solutions


def test_all_solutions_status_sat_when_found():
    m, _ = nqueens(6)
    assert m.solve_all().status == "sat"

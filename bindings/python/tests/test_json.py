"""JSON round trip, from_json errors, copy semantics, web-example parity."""

import copy
import json

import pytest

import yanju
from _support import WEB_EXAMPLE_MODEL, nqueens, web_example_json
from yanju import InvalidModelError, Model, UnsupportedFeatureError


def _rich_model():
    m = Model()
    xs = m.int_vars(4, 0, 3, prefix="v")
    b = m.bool_var("b")
    m.all_different(xs, level="domain")
    m.table(xs[:2], [(0, 1), (2, 3)])
    m.is_equal(b, xs[0], 1)
    m.cumulative(xs[:2], [1, 2], [1, 1], 2)
    m.set_search(heuristic="DomWDeg", consistency="AC6", branching=[xs[2], xs[0]])
    m.minimize(xs[3])
    return m


def test_round_trip_is_exact():
    m = _rich_model()
    s = m.to_json()
    assert Model.from_json(s).to_json() == s


def test_round_trip_empty_model():
    s = Model().to_json()
    assert Model.from_json(s).to_json() == s


def test_to_json_is_valid_json_text():
    d = json.loads(_rich_model().to_json())
    assert set(d) >= {"vars", "constraints", "search"}


def test_from_json_restores_structure():
    m2 = Model.from_json(_rich_model().to_json())
    assert m2.num_vars == 5 and m2.num_constraints == 4
    assert [v.name for v in m2.vars] == ["v0", "v1", "v2", "v3", "b"]
    obj = m2.objective
    assert obj[0].index == 3 and obj[1] == "min"


def test_from_json_unknown_extra_fields_are_ignored():
    d = json.loads(web_example_json())
    d["extra"] = {"a": 1}
    d["vars"][0]["color"] = "red"
    d["constraints"][0]["note"] = "hi"
    d["search"]["whatever"] = 3
    m = Model.from_json(json.dumps(d))
    assert m.num_vars == 3 and m.num_constraints == 3
    assert m.solve().objective == 9


def test_from_json_missing_objective_ok():
    d = json.loads(web_example_json())
    del d["objective"]
    m = Model.from_json(json.dumps(d))
    assert m.objective is None
    assert len(m.solve_all()) == 2


def test_from_json_null_objective_ok():
    m = Model.from_json(web_example_json(objective=None))
    assert m.objective is None


def test_from_json_missing_consistency_ok():
    d = json.loads(web_example_json())
    del d["search"]["consistency"]
    Model.from_json(json.dumps(d)).validate()


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "{not json",
        "[]",
        "null",
        "42",
        '{"vars": 5, "constraints": [], "search": {"branching": []}}',
        '{"constraints": [], "search": {"branching": []}}',  # missing vars
        '{"vars": [{"name": "x", "min": "a", "max": 1}], "constraints": [], '
        '"search": {"branching": []}}',
        '{"vars": [], "constraints": [{"kind": "Or", "vars": [-1], "params": []}], '
        '"search": {"branching": []}}',
    ],
)
def test_from_json_malformed_raises_invalid_model_error(bad):
    with pytest.raises(InvalidModelError):
        Model.from_json(bad)


def test_from_json_non_string_argument_raises_type_error():
    # SPEC: unspecified for non-str input; the PyO3 argument conversion gives TypeError.
    with pytest.raises(TypeError):
        Model.from_json(123)


def test_from_json_is_a_classmethod_returning_model():
    assert isinstance(Model.from_json(Model().to_json()), Model)


def test_from_json_not_validated_until_used():
    d = json.loads(web_example_json())
    d["constraints"][0]["vars"] = [99]  # out of range
    m = Model.from_json(json.dumps(d))  # must not raise
    with pytest.raises(InvalidModelError):
        m.validate()
    with pytest.raises(InvalidModelError):
        m.solve()


def test_from_json_unknown_kind_succeeds_then_solve_unsupported():
    d = json.loads(web_example_json())
    d["constraints"].append({"kind": "Bogus", "vars": [0], "params": []})
    m = Model.from_json(json.dumps(d))
    assert m.num_constraints == 4
    with pytest.raises(UnsupportedFeatureError):
        m.validate()
    with pytest.raises(UnsupportedFeatureError):
        m.solve()


# ---- web example parity ----------------------------------------------------------


def test_web_example_parity_optimum_through_from_json():
    m = Model.from_json(web_example_json())
    r = m.solve()
    assert r.status == "sat"
    assert r.objective == 9
    assert r.values == (2, 5, 9)
    assert r.is_optimal is True


def test_web_example_parity_all_solutions_without_objective():
    # docs/user/web-ui.md: "objective": null + all_solutions -> [[2,5,9],[3,4,10]]
    m = Model.from_json(web_example_json(objective=None))
    res = m.solve_all()
    assert sorted(res.solutions) == [(2, 5, 9), (3, 4, 10)]
    assert res.complete


def test_web_example_maximise_parity():
    d = json.loads(web_example_json())
    d["objective"]["minimize"] = False
    r = Model.from_json(json.dumps(d)).solve()
    assert r.objective == 10


def test_web_example_python_built_equals_from_json_solutions():
    m = Model()
    x = m.int_var(0, 5, "x")
    y = m.int_var(0, 5, "y")
    z = m.int_var(0, 10, "z")
    m.all_different([x, y])
    m.linear([1, 1], [x, y], 7)
    m.linear([2, 1, -1], [x, y, z], 0)
    ref = Model.from_json(web_example_json(objective=None))
    assert sorted(m.solve_all().solutions) == sorted(ref.solve_all().solutions)


def test_python_model_json_matches_web_example_fields():
    m = Model()
    x = m.int_var(0, 5, "x")
    y = m.int_var(0, 5, "y")
    z = m.int_var(0, 10, "z")
    m.all_different([x, y])
    m.linear([1, 1], [x, y], 7)
    m.linear([2, 1, -1], [x, y, z], 0)
    m.minimize(z)
    d = json.loads(m.to_json())
    assert d["vars"] == WEB_EXAMPLE_MODEL["vars"]
    assert d["objective"] == WEB_EXAMPLE_MODEL["objective"]
    assert [c["kind"] for c in d["constraints"]] == ["AllDifferent", "Linear", "Linear"]
    assert d["constraints"][1] == WEB_EXAMPLE_MODEL["constraints"][1]
    assert d["constraints"][2] == WEB_EXAMPLE_MODEL["constraints"][2]


def test_nqueens_json_round_trip_solves_same():
    m, _ = nqueens(6)
    m2 = Model.from_json(m.to_json())
    assert sorted(m.solve_all().solutions) == sorted(m2.solve_all().solutions)


# ---- identity / copy -----------------------------------------------------------------


def test_from_json_gives_fresh_model_identity():
    m = Model()
    x = m.int_var(0, 3)
    m2 = Model.from_json(m.to_json())
    with pytest.raises(ValueError):
        m2.add("Or", [x])
    assert m2.vars[0] != x


def test_copy_method_gives_fresh_model_identity():
    m = Model()
    x = m.int_var(0, 3)
    c = m.copy()
    assert c.vars[0] != x
    with pytest.raises(ValueError):
        c.add("Or", [x])
    c.add("Or", [c.vars[0]])


def test_copy_is_independent():
    m = Model()
    xs = m.int_vars(2, 0, 3)
    m.less_or_equal(xs[0], xs[1])
    c = m.copy()
    c.int_var(0, 1)
    c.not_equal(c.vars[0], c.vars[1])
    c.minimize(c.vars[0])
    assert (m.num_vars, m.num_constraints, m.objective) == (2, 1, None)
    assert (c.num_vars, c.num_constraints) == (3, 2)
    assert m.to_json() != c.to_json()


def test_copy_preserves_json():
    m = _rich_model()
    assert m.copy().to_json() == m.to_json()


@pytest.mark.parametrize("fn", [copy.copy, copy.deepcopy])
def test_copy_module_support_is_independent(fn):
    m = _rich_model()
    c = fn(m)
    assert isinstance(c, Model)
    assert c.to_json() == m.to_json()
    c.clear_objective()
    c.int_var(0, 1)
    assert m.objective is not None
    assert m.num_vars == 5
    assert c.vars[0] != m.vars[0]


def test_copy_of_copy_chain_all_distinct_identities():
    m = Model()
    m.int_var(0, 1)
    ids = {m.vars[0], m.copy().vars[0], Model.from_json(m.to_json()).vars[0]}
    assert len(ids) == 3


def test_original_intvar_still_usable_with_original_after_copy():
    m = Model()
    x = m.int_var(0, 3)
    m.copy()
    m.add("Or", [x])
    assert m.num_constraints == 1

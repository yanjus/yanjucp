"""Model building, IntVar, add() argument conversion."""

import json

import pytest

import yanju
from yanju import IntVar, InvalidModelError, Model


def test_int_var_default_name_is_x_index():
    m = Model()
    a = m.int_var(0, 5)
    b = m.int_var(-3, 3)
    assert (a.name, b.name) == ("x0", "x1")
    assert (a.index, b.index) == (0, 1)


def test_int_var_explicit_name_and_bounds():
    m = Model()
    v = m.int_var(-2, 7, "foo")
    assert (v.name, v.min, v.max, v.index) == ("foo", -2, 7, 0)


def test_int_var_min_greater_than_max_raises_invalid_model():
    m = Model()
    with pytest.raises(InvalidModelError):
        m.int_var(3, 2)
    assert m.num_vars == 0


def test_int_var_single_value_domain_ok():
    m = Model()
    v = m.int_var(4, 4)
    assert (v.min, v.max) == (4, 4)


def test_bool_var_is_zero_one():
    m = Model()
    b = m.bool_var()
    c = m.bool_var("flag")
    assert (b.min, b.max, b.name) == (0, 1, "x0")
    assert (c.min, c.max, c.name) == (0, 1, "flag")


def test_int_vars_default_prefix_names():
    m = Model()
    xs = m.int_vars(3, 0, 9)
    assert [v.name for v in xs] == ["x0", "x1", "x2"]
    assert [v.index for v in xs] == [0, 1, 2]
    assert all((v.min, v.max) == (0, 9) for v in xs)


def test_int_vars_prefix_names_start_at_zero_even_after_other_vars():
    m = Model()
    m.int_var(0, 1, "first")
    ys = m.int_vars(2, 0, 3, prefix="y")
    assert [v.name for v in ys] == ["y0", "y1"]
    assert [v.index for v in ys] == [1, 2]


def test_int_vars_zero_gives_empty_list():
    m = Model()
    assert m.int_vars(0, 0, 1) == []
    assert m.num_vars == 0


def test_int_vars_min_greater_than_max_raises():
    with pytest.raises(InvalidModelError):
        Model().int_vars(2, 5, 1)


def test_counts_and_vars_property():
    m = Model()
    assert (m.num_vars, m.num_constraints) == (0, 0)
    xs = m.int_vars(3, 0, 2)
    m.all_different(xs)
    m.sum(xs, 3)
    assert (m.num_vars, m.num_constraints) == (3, 2)
    assert m.vars == xs
    assert isinstance(m.vars, list)


def test_vars_returns_intvar_instances():
    m = Model()
    m.int_vars(2, 0, 1)
    assert all(isinstance(v, IntVar) for v in m.vars)


def test_objective_property_lifecycle():
    m = Model()
    x, y = m.int_vars(2, 0, 5)
    assert m.objective is None
    m.minimize(x)
    assert m.objective == (x, "min")
    m.maximize(y)
    assert m.objective == (y, "max")
    m.clear_objective()
    assert m.objective is None


def test_objective_accepts_int_index():
    m = Model()
    m.int_vars(2, 0, 5)
    m.minimize(1)
    obj = m.objective
    assert obj[0].index == 1 and obj[1] == "min"


def test_objective_foreign_var_raises_value_error():
    m1, m2 = Model(), Model()
    m1.int_var(0, 1)
    z = m2.int_var(0, 1)
    with pytest.raises(ValueError):
        m1.minimize(z)


def test_intvar_is_immutable():
    m = Model()
    v = m.int_var(0, 1)
    for attr in ("index", "name", "min", "max"):
        with pytest.raises(AttributeError):
            setattr(v, attr, 5)


def test_intvar_dunder_index_returns_index():
    m = Model()
    m.int_var(0, 1)
    v = m.int_var(0, 1)
    assert v.__index__() == 1
    assert [10, 20, 30][v] == 20
    import operator

    assert operator.index(v) == 1


def test_intvar_equality_and_hash_by_model_and_index():
    m = Model()
    a = m.int_var(0, 3)
    m.int_var(0, 3)
    assert m.vars[0] == a
    assert hash(m.vars[0]) == hash(a)
    assert a != m.vars[1]
    assert len({a, m.vars[0], m.vars[1]}) == 2


def test_intvar_same_index_other_model_not_equal():
    m1, m2 = Model(), Model()
    a = m1.int_var(0, 3)
    b = m2.int_var(0, 3)
    assert a != b
    assert len({a, b}) == 2


def test_intvar_repr_shape():
    m = Model()
    v = m.int_var(0, 5, "foo")
    r = repr(v)
    # SPEC: "`IntVar(name, [min, max])`"; whether the name is quoted is unspecified.
    assert r.startswith("IntVar(") and r.endswith(")")
    assert "foo" in r and "[0, 5]" in r


def test_model_repr_shows_counts_and_objective():
    m = Model()
    xs = m.int_vars(7, 0, 3)
    m.all_different(xs)
    r = repr(m)
    assert "Model" in r and "7" in r and "1" in r
    m.maximize(xs[0])
    r2 = repr(m)
    assert r2 != r
    assert "max" in r2.lower()


def test_add_accepts_intvars_and_int_indices_mixed():
    m = Model()
    x, y = m.int_vars(2, 0, 3)
    m.add("LessOrEqual", [x, 1], [0])
    m.add("LessOrEqual", [0, y])
    cs = json.loads(m.to_json())["constraints"]
    assert cs[0] == {"kind": "LessOrEqual", "vars": [0, 1], "params": [0]}
    assert cs[1] == {"kind": "LessOrEqual", "vars": [0, 1], "params": []}


def test_add_default_params_is_empty():
    m = Model()
    xs = m.int_vars(2, 0, 3)
    m.add("AllDifferent", xs)
    assert json.loads(m.to_json())["constraints"][0]["params"] == []


def test_add_accepts_tuple_and_generator_args():
    m = Model()
    xs = m.int_vars(3, 0, 3)
    m.add("Sum", tuple(xs), (4,))
    m.add("Sum", (v for v in xs), (p for p in [5]))
    cs = json.loads(m.to_json())["constraints"]
    assert cs[0]["params"] == [4] and cs[1]["params"] == [5]
    assert cs[1]["vars"] == [0, 1, 2]


def test_add_foreign_intvar_raises_value_error():
    m1, m2 = Model(), Model()
    m1.int_var(0, 1)
    z = m2.int_var(0, 1)
    with pytest.raises(ValueError):
        m1.add("Or", [z])
    assert m1.num_constraints == 0


def test_add_foreign_intvar_even_with_valid_index_value():
    m1, m2 = Model(), Model()
    m1.int_var(0, 1)
    z = m2.int_var(0, 1)  # index 0 exists in m1 as well
    with pytest.raises(ValueError):
        m1.add("Or", [z])


@pytest.mark.parametrize("bad", ["x", 1.5, None, [0], object()])
def test_add_bad_var_type_raises_type_error(bad):
    m = Model()
    m.int_var(0, 1)
    with pytest.raises(TypeError):
        m.add("Or", [bad])


def test_add_out_of_range_index_raises_invalid_model_at_add():
    m = Model()
    m.int_var(0, 1)
    with pytest.raises(InvalidModelError):
        m.add("Or", [5])
    assert m.num_constraints == 0


def test_add_param_overflow_raises_overflow_error():
    m = Model()
    x = m.int_var(0, 1)
    with pytest.raises(OverflowError):
        m.add("Sum", [x], [2**63])
    with pytest.raises(OverflowError):
        m.add("Sum", [x], [-(2**63) - 1])


def test_add_param_i64_extremes_accepted():
    m = Model()
    x = m.int_var(0, 1)
    m.add("Sum", [x], [2**63 - 1])
    m.add("Sum", [x], [-(2**63)])
    assert m.num_constraints == 2


def test_add_index_beyond_u32_raises_overflow_error():
    m = Model()
    m.int_var(0, 1)
    with pytest.raises(OverflowError):
        m.add("Or", [2**32])


def test_int_var_bounds_overflow_raise_overflow_error():
    m = Model()
    with pytest.raises(OverflowError):
        m.int_var(0, 2**63)
    with pytest.raises(OverflowError):
        m.int_var(-(2**63) - 1, 0)


def test_models_do_not_share_state():
    a, b = Model(), Model()
    a.int_var(0, 1)
    assert b.num_vars == 0


def test_set_search_appears_in_json():
    m = Model()
    xs = m.int_vars(2, 0, 3)
    m.set_search(heuristic="DomDeg", consistency="AC4", branching=[xs[1]])
    s = json.loads(m.to_json())["search"]
    assert s["heuristic"] == "DomDeg"
    assert s["consistency"] == "AC4"
    assert s["branching"] == [1]


def test_set_search_defaults_leave_search_empty():
    m = Model()
    m.int_var(0, 1)
    m.set_search()
    s = json.loads(m.to_json())["search"]
    assert s["heuristic"] is None
    assert s["branching"] == []
    assert s.get("consistency") is None


def test_to_json_structure_of_vars_and_objective():
    m = Model()
    x = m.int_var(1, 4, "a")
    m.int_var(-1, 1, "b")
    m.minimize(x)
    d = json.loads(m.to_json())
    assert d["vars"] == [
        {"name": "a", "min": 1, "max": 4},
        {"name": "b", "min": -1, "max": 1},
    ]
    assert d["constraints"] == []
    assert d["objective"] == {"var": 0, "minimize": True}
    m.maximize(1)
    assert json.loads(m.to_json())["objective"] == {"var": 1, "minimize": False}
    m.clear_objective()
    assert json.loads(m.to_json()).get("objective") is None

"""Exception hierarchy, BridgeError mapping, limits handling."""

import json

import pytest

import yanju
from yanju import (
    InvalidModelError,
    Model,
    ResourceLimitError,
    SolverError,
    UnavailableError,
    UnsupportedFeatureError,
    YanjuError,
)


def _two_var_model():
    m = Model()
    x, y = m.int_vars(2, 0, 3)
    m.less_or_equal(x, y)
    return m


# ---- hierarchy -----------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        InvalidModelError,
        UnsupportedFeatureError,
        ResourceLimitError,
        UnavailableError,
        SolverError,
    ],
)
def test_every_exception_subclasses_yanju_error(exc):
    assert issubclass(exc, YanjuError)


def test_yanju_error_is_exception():
    assert issubclass(YanjuError, Exception)


def test_invalid_model_error_is_also_value_error():
    assert issubclass(InvalidModelError, ValueError)


def test_other_errors_are_not_value_error():
    for exc in (UnsupportedFeatureError, ResourceLimitError, UnavailableError, SolverError):
        assert not issubclass(exc, ValueError)


def test_exceptions_exported_from_package_root():
    for name in (
        "YanjuError", "InvalidModelError", "UnsupportedFeatureError",
        "ResourceLimitError", "UnavailableError", "SolverError",
    ):  # fmt: skip
        assert hasattr(yanju, name)


# ---- UnsupportedFeature ---------------------------------------------------------


def test_add_unknown_kind_succeeds_then_validate_raises_unsupported():
    m = Model()
    x = m.int_var(0, 1)
    m.add("Bogus", [x])  # add does not validate the kind
    assert m.num_constraints == 1
    with pytest.raises(UnsupportedFeatureError):
        m.validate()


def test_unsupported_feature_error_attributes():
    m = Model()
    x = m.int_var(0, 1)
    m.add("Bogus", [x])
    with pytest.raises(UnsupportedFeatureError) as ei:
        m.validate()
    assert ei.value.constraint == "Bogus"
    assert ei.value.backend == "native"
    assert "Bogus" in str(ei.value)


def test_unsupported_feature_raised_by_solve_and_solve_all():
    m = Model()
    x = m.int_var(0, 1)
    m.add("Bogus", [x])
    with pytest.raises(UnsupportedFeatureError):
        m.solve()
    with pytest.raises(UnsupportedFeatureError):
        m.solve_all()


def test_sequence_var_kind_is_unsupported_on_native():
    # docs/user/web-ui.md: SequenceVar passes structural validation but is rejected.
    m = Model()
    x = m.int_var(0, 1)
    m.add("SequenceVar", [x])
    with pytest.raises(UnsupportedFeatureError):
        m.validate()


# ---- shape errors ------------------------------------------------------------------


def _bad_shape_model():
    m = Model()
    x = m.int_var(0, 3)
    m.add("Element", [x], [1, 2])  # Element needs exactly 2 vars
    return m


def test_shape_error_not_raised_by_add():
    m = _bad_shape_model()
    assert m.num_constraints == 1


def test_shape_error_raises_invalid_model_at_validate():
    with pytest.raises(InvalidModelError):
        _bad_shape_model().validate()


def test_shape_error_raises_invalid_model_at_solve():
    with pytest.raises(InvalidModelError):
        _bad_shape_model().solve()
    with pytest.raises(InvalidModelError):
        _bad_shape_model().solve_all()


def test_shape_error_message_is_non_empty():
    with pytest.raises(InvalidModelError) as ei:
        _bad_shape_model().validate()
    assert str(ei.value)


def test_invalid_model_caught_as_value_error():
    with pytest.raises(ValueError):
        _bad_shape_model().solve()


def test_bad_param_shape_cumulative_via_add():
    m = Model()
    xs = m.int_vars(2, 0, 3)
    m.add("Cumulative", xs, [2, 1])  # too few params
    with pytest.raises(InvalidModelError):
        m.validate()


def test_valid_model_validate_returns_none():
    assert _two_var_model().validate() is None


# ---- search spec names -------------------------------------------------------------


def test_unknown_heuristic_rejected_at_validate_not_set_search():
    m = _two_var_model()
    m.set_search(heuristic="NoSuchHeuristic")
    with pytest.raises(InvalidModelError):
        m.validate()
    with pytest.raises(InvalidModelError):
        m.solve()


def test_unknown_consistency_rejected_at_validate():
    m = _two_var_model()
    m.set_search(consistency="AC99")
    with pytest.raises(InvalidModelError):
        m.validate()


def test_set_search_can_be_repaired():
    m = _two_var_model()
    m.set_search(heuristic="Nope")
    m.set_search(heuristic="FirstFail")
    m.validate()


# ---- limits --------------------------------------------------------------------------


def test_max_vars_limit_raises_resource_limit_error():
    m = _two_var_model()
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_vars": 1})
    with pytest.raises(ResourceLimitError):
        m.solve(limits={"max_vars": 1})
    with pytest.raises(ResourceLimitError):
        m.solve_all(limits={"max_vars": 1})


def test_limit_at_exact_size_is_ok():
    m = _two_var_model()
    m.validate(limits={"max_vars": 2})
    assert m.solve(limits={"max_vars": 2}).status == "sat"


def test_other_limit_fields_are_recognised():
    m = _two_var_model()
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_constraints": 0})
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_total_domain_bits": 3})
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_constraint_entries": 1})
    m2 = Model()
    xs = m2.int_vars(2, 0, 2)
    m2.table(xs, [(0, 1), (1, 2)])
    with pytest.raises(ResourceLimitError):
        m2.validate(limits={"max_table_tuples": 1})
    m3 = Model()
    m3.all_different(m3.int_vars(3, 0, 2), level="domain")
    with pytest.raises(ResourceLimitError):
        m3.validate(limits={"max_gac_alldiff_values": 1})


def test_max_binary_pairs_limit():
    m = Model()
    x, y = m.int_vars(2, 0, 3)
    m.binary_predicate(x, y, "!=")  # 4 * 4 = 16 hull pairs
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_binary_pairs": 15})
    m.validate(limits={"max_binary_pairs": 16})
    with pytest.raises(ValueError):
        m.validate(limits={"max_binary_pairs": -1})
    with pytest.raises(TypeError):
        m.validate(limits={"max_binary_pairs": True})
    m.validate(limits={"max_binary_pairs": 2**100})


def test_limits_unlimited_string_works():
    m = _two_var_model()
    m.validate(limits="unlimited")
    assert m.solve(limits="unlimited").status == "sat"


def test_limits_none_uses_defaults():
    m = _two_var_model()
    m.validate(limits=None)
    assert m.solve(limits=None).status == "sat"


def test_default_limits_reject_huge_domain():
    m = Model()
    m.int_var(0, 2**40)
    with pytest.raises(ResourceLimitError):
        m.validate()


def test_unlimited_accepts_model_default_limits_reject_vars():
    m = Model()
    m.int_vars(3, 0, 1)
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_vars": 2})
    m.validate(limits="unlimited")


def test_empty_limits_dict_means_defaults():
    m = _two_var_model()
    m.validate(limits={})


def test_unknown_limit_key_raises_value_error():
    m = _two_var_model()
    with pytest.raises(ValueError):
        m.validate(limits={"max_banana": 1})
    with pytest.raises(ValueError):
        m.solve(limits={"max_banana": 1})


def test_negative_limit_raises_value_error():
    m = _two_var_model()
    with pytest.raises(ValueError):
        m.validate(limits={"max_vars": -1})
    with pytest.raises(ValueError):
        m.solve(limits={"max_constraints": -5})


def test_unknown_limits_string_is_rejected():
    # SPEC: only the string "unlimited" is documented; the exception type for
    # any other string is unspecified, so accept ValueError or TypeError.
    m = _two_var_model()
    with pytest.raises((ValueError, TypeError)):
        m.validate(limits="loose")


def test_resource_limit_error_not_raised_for_small_model_by_default():
    _two_var_model().solve()


# ---- ordering of errors -----------------------------------------------------------------


def test_errors_raised_before_any_search_start():
    # Validation errors are synchronous and fast even for a hopeless model.
    m = _bad_shape_model()
    m.int_vars(1, 0, 10**6)
    with pytest.raises(InvalidModelError):
        m.solve(time_limit_ms=10_000)


def test_error_message_is_display_string_of_bridge_error():
    m = _two_var_model()
    with pytest.raises(ResourceLimitError) as ei:
        m.validate(limits={"max_vars": 1})
    msg = str(ei.value).lower()
    assert "limit" in msg  # "model exceeds resource limit: ..."


def test_solver_error_and_unavailable_are_constructible():
    # No reachable path triggers them on the native backend; check the classes only.
    assert isinstance(SolverError("x"), YanjuError)
    assert isinstance(UnavailableError("x"), YanjuError)

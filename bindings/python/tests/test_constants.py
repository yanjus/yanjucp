"""Module-level constants."""

import yanju


def test_kinds_has_33_entries():
    assert isinstance(yanju.KINDS, tuple)
    assert len(yanju.KINDS) == 33
    assert len(set(yanju.KINDS)) == 33


def test_kinds_contains_known_names():
    for k in ("AllDifferent", "BinPacking", "Element2D", "LexLeq", "Regular",
              "SlidingSequence", "IsLessOrEqualVar", "Cumulative"):  # fmt: skip
        assert k in yanju.KINDS


def test_kinds_exact_set_from_docs():
    assert set(yanju.KINDS) == {
        "AllDifferent", "Element", "Table", "NegativeTable", "Circuit",
        "Cumulative", "Disjunctive", "Linear", "Sum", "SlidingSequence",
        "LessOrEqual", "Equal", "NotEqual", "Absolute", "Mul", "Maximum",
        "Minimum", "IsEqual", "IsLessOrEqual", "IsEqualVar", "IsLessOrEqualVar",
        "Or", "IsOr", "Element2D", "LexLeq", "Inverse", "Regular", "BinPacking",
        "BinaryTable", "BinaryNegativeTable", "BinaryPredicate",
        "GacTable", "GacNegativeTable",
    }  # fmt: skip


def test_every_kind_accepted_by_add_and_not_unsupported():
    # A kind in KINDS must never be reported as unsupported (shape errors are fine).
    m = yanju.Model()
    x = m.int_var(0, 1)
    for k in yanju.KINDS:
        m2 = yanju.Model()
        v = m2.int_var(0, 1)
        m2.add(k, [v])
        try:
            m2.validate()
        except yanju.UnsupportedFeatureError:
            raise AssertionError(f"{k} reported unsupported")
        except yanju.InvalidModelError:
            pass
    assert x is not None


def test_heuristics_non_empty_tuple_of_str():
    assert isinstance(yanju.HEURISTICS, tuple) and yanju.HEURISTICS
    assert all(isinstance(h, str) for h in yanju.HEURISTICS)
    assert "FirstFail" in yanju.HEURISTICS and "InputOrder" in yanju.HEURISTICS


def test_consistencies_non_empty_tuple_of_str():
    assert isinstance(yanju.CONSISTENCIES, tuple) and yanju.CONSISTENCIES
    assert all(isinstance(c, str) for c in yanju.CONSISTENCIES)
    assert "AC3" in yanju.CONSISTENCIES


def test_version_is_str():
    assert isinstance(yanju.__version__, str) and yanju.__version__
    assert yanju.__version__[0].isdigit()


def test_public_names_exist():
    for n in ("Model", "IntVar", "SolveResult", "AllSolutions"):
        assert hasattr(yanju, n)


def test_engines_is_tuple_of_the_eight_names():
    assert isinstance(yanju.ENGINES, tuple)
    assert set(yanju.ENGINES) == {
        "Queue", "Simple", "Event", "PropFifo", "VarFifoStamped",
        "PropCounterLifo", "PropCyclicSweep", "ArcNetwork",
    }  # fmt: skip
    assert len(yanju.ENGINES) == 8


def test_binary_kinds_are_in_kinds():
    for k in ("BinaryTable", "BinaryNegativeTable", "BinaryPredicate"):
        assert k in yanju.KINDS

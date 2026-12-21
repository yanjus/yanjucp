"""Regression tests for the challenger review of the bindings (spec: Feature 11)."""

import copy
import subprocess
import sys
import textwrap
import threading
import time

import pytest

import yanju
from _support import pigeonhole
from yanju import InvalidModelError, Model, ResourceLimitError

BAD_OBJECTIVE = (
    '{"vars":[],"constraints":[],"search":{"branching":[]},'
    '"objective":{"var":5,"minimize":true}}'
)


class Idx:
    """A non-int object with __index__ (stands in for numpy integers)."""

    def __init__(self, v):
        self.v = v

    def __index__(self):
        return self.v


# ---- M1: a PanicException raised by a signal handler must not hang the solve -------

_M1_SCRIPT = textwrap.dedent(
    """
    import os, signal, sys, threading, time
    import yanju
    from yanju import _yanju

    try:
        _yanju._panic_for_tests()
    except BaseException as e:
        Panic = type(e)
    assert not issubclass(Panic, Exception)

    m = yanju.Model()
    xs = m.int_vars(16, 0, 14)
    for i in range(16):
        for j in range(i + 1, 16):
            m.not_equal(xs[i], xs[j])

    def handler(sig, frame):
        raise Panic("from handler")

    signal.signal(signal.SIGUSR1, handler)
    threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGUSR1)).start()
    # Second chance: if the first solve is not cancelled the process is stuck
    # and the parent's timeout reports it.
    t0 = time.monotonic()
    try:
        m.solve()
    except BaseException as e:
        print("raised", type(e).__name__)
    print("elapsed_ok", time.monotonic() - t0 < 5)
    # The process and the model are still usable afterwards.
    print("after", m.solve(node_limit=10).status)
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGUSR1")
def test_signal_handler_panic_exception_cancels_the_search():
    p = subprocess.run(
        [sys.executable, "-c", _M1_SCRIPT], capture_output=True, text=True, timeout=60
    )
    assert "raised PanicException" in p.stdout, (p.stdout, p.stderr)
    assert "elapsed_ok True" in p.stdout
    assert "after unknown" in p.stdout


# ---- M2: mutating the model during a solve --------------------------------------------


def test_mutation_during_solve_from_another_thread_succeeds():
    m, _ = pigeonhole(13, 12)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", m.solve(time_limit_ms=1200)))
    t.start()
    time.sleep(0.3)
    n, k = m.num_vars, m.num_constraints
    v = m.int_var(0, 1)
    m.add("Sum", [v], [0])
    m.minimize(v)
    m.clear_objective()
    m.set_search(heuristic="FirstFail")
    assert m.to_json()
    t.join()
    assert (m.num_vars, m.num_constraints) == (n + 1, k + 1)
    r = out["r"]
    assert r.status == "timeout"  # the solve ran on its own clone


def test_mutation_from_signal_handler_during_solve():
    if not hasattr(__import__("signal"), "SIGUSR1"):
        pytest.skip("needs SIGUSR1")
    import os
    import signal

    m, _ = pigeonhole(13, 12)
    got = []

    def handler(sig, frame):
        m.add("Sum", [0], [0])
        got.append(m.num_constraints)

    old = signal.signal(signal.SIGUSR1, handler)
    try:
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGUSR1)).start()
        r = m.solve(time_limit_ms=1000)
    finally:
        signal.signal(signal.SIGUSR1, old)
    assert r.status == "timeout" and got


# ---- M3: unvalidated model with a bad objective index ---------------------------------


def test_bad_objective_index_repr_and_accessor_do_not_panic():
    m = Model.from_json(BAD_OBJECTIVE)
    assert "?" in repr(m)
    with pytest.raises(InvalidModelError):
        m.objective
    with pytest.raises(InvalidModelError):
        m.solve()


# ---- m2: int_vars bounds ---------------------------------------------------------------


def test_int_vars_huge_n_is_value_error_and_adds_nothing():
    m = Model()
    for n in (1 << 40, 2**32):
        with pytest.raises(ValueError):
            m.int_vars(n, 0, 1)
    assert m.num_vars == 0
    m.int_vars(100_000, 0, 1)
    assert len(m.int_vars(1, 0, 1)) == 1  # not capped by the default max_vars
    assert m.num_vars == 100_001


def test_values_and_solutions_are_immutable_tuples():
    m = Model()
    m.int_vars(2, 0, 1)
    r = m.solve()
    assert isinstance(r.values, tuple) and r.values == tuple(r.as_dict().values())
    s = m.solve_all()
    assert isinstance(s.solutions, tuple)
    assert all(isinstance(x, tuple) for x in s.solutions)
    with pytest.raises(TypeError):
        r.values[0] = 5


def test_limits_values_accept_index_objects_but_not_bool():
    m = Model()
    m.int_vars(3, 0, 1)
    m.validate(limits={"max_vars": Idx(3)})
    with pytest.raises(ResourceLimitError):
        m.validate(limits={"max_vars": Idx(2)})
    with pytest.raises(TypeError):
        m.validate(limits={"max_vars": 1.5})


# ---- R1: copies remap stored IntVars -------------------------------------------------


class Queens(Model):
    def __init__(self, n=4):
        super().__init__()
        self.xs = self.int_vars(n, 0, n - 1)
        self.nested = {"grid": [self.xs[:2], self.xs[2:]]}


@pytest.mark.parametrize("how", [Queens.copy, copy.copy, copy.deepcopy])
def test_copy_remaps_stored_intvars_to_the_copy(how):
    q = Queens()
    c = how(q)
    assert type(c) is Queens and c is not q
    assert all(a.index == b.index and a != b for a, b in zip(q.xs, c.xs))
    c.all_different(c.xs)  # usable with the copy (a foreign var would raise)
    assert len(c.solve_all()) == 24
    assert q.num_constraints == 0
    with pytest.raises(ValueError):
        q.add("AllDifferent", c.xs)


def test_deepcopy_remaps_nested_containers_and_shallow_does_not():
    q = Queens()
    d = copy.deepcopy(q)
    d.add("AllDifferent", [v for row in d.nested["grid"] for v in row])
    assert d.nested["grid"][0][0] == d.xs[0] and d.nested is not q.nested
    sh = copy.copy(q)
    assert sh.nested is q.nested  # shallow: only direct attributes are remapped


def test_intvar_copy_and_deepcopy_return_self():
    v = Model().int_var(0, 1)
    assert copy.copy(v) is v and copy.deepcopy(v) is v
    assert copy.deepcopy([v])[0] is v


def test_all_solutions_rejects_bool_index():
    m = Model()
    m.int_var(0, 1)
    with pytest.raises(TypeError):
        m.solve_all()[True]


# ---- m3: subclasses and copies ---------------------------------------------------------


class Sub(Model):
    def __init__(self, tag, extra=None):
        super().__init__()
        self.tag = tag
        self.extra = extra if extra is not None else []
        self.inits = getattr(self, "inits", 0) + 1


def test_model_constructor_accepts_and_ignores_arguments():
    assert Model(1, 2, a=3).num_vars == 0
    assert Sub("t").tag == "t"


def test_copy_keeps_subclass_and_instance_dict_without_calling_init():
    s = Sub("t", ["a"])
    s.int_var(0, 3)
    c = s.copy()
    assert type(c) is Sub and c.tag == "t" and c.extra == ["a"]
    assert c.inits == 1  # __init__ ran once (for s), not for the copy
    assert c.extra is s.extra  # shallow
    assert c.to_json() == s.to_json() and c.vars[0] != s.vars[0]


def test_copy_copy_shallow_and_deepcopy_deep():
    s = Sub("t", ["a"])
    sh = copy.copy(s)
    dp = copy.deepcopy(s)
    assert sh.extra is s.extra
    assert dp.extra == ["a"] and dp.extra is not s.extra
    assert type(sh) is Sub and type(dp) is Sub


def test_from_json_on_subclass_does_not_call_init():
    c = Sub.from_json(Model().to_json())
    assert type(c) is Sub and not hasattr(c, "tag")


# ---- m4: cached lists, slices, IndexError ----------------------------------------------


def test_values_and_solutions_are_built_once():
    m = Model()
    m.int_vars(3, 0, 1)
    r = m.solve()
    assert r.values is r.values
    s = m.solve_all()
    assert s.solutions is s.solutions
    assert s[0] is s.solutions[0]


def test_all_solutions_slices_and_index_errors():
    m = Model()
    m.int_vars(3, 0, 1)
    s = m.solve_all()
    assert len(s) == 8
    assert s[2:4] == s.solutions[2:4]
    assert s[::-1] == s.solutions[::-1]
    assert isinstance(s[1:3], tuple)
    with pytest.raises(TypeError):
        s[True]
    for bad in (8, -9, 2**70, -(2**70)):
        with pytest.raises(IndexError):
            s[bad]


def test_solve_result_huge_index_is_index_error():
    m = Model()
    m.int_var(0, 1)
    r = m.solve()
    with pytest.raises(IndexError):
        r[2**70]


def test_truncated_solutions_found_is_max_plus_one():
    m = Model()
    m.int_vars(3, 0, 1)
    s = m.solve_all(max_solutions=3)
    assert s.truncated and s.stats["solutions_found"] == 4


# ---- m6: solve_all with an objective --------------------------------------------------


def test_solve_all_with_objective_fails_fast_on_hard_model():
    m, xs = pigeonhole(13, 12)
    m.minimize(xs[0])
    t = time.monotonic()
    with pytest.raises(InvalidModelError):
        m.solve_all()
    assert time.monotonic() - t < 1.0


# ---- bool rejection and __index__ objects ----------------------------------------------


def _model2():
    m = Model()
    m.int_vars(2, 0, 3)
    return m


def test_bool_is_rejected_wherever_an_integer_is_expected():
    m = _model2()
    with pytest.raises(TypeError):
        m.add("Or", [True])
    with pytest.raises(TypeError):
        m.add("Sum", [0], [True])
    with pytest.raises(TypeError):
        m.int_var(False, 3)
    with pytest.raises(TypeError):
        m.int_var(0, True)
    with pytest.raises(TypeError):
        m.int_vars(True, 0, 1)
    with pytest.raises(TypeError):
        m.minimize(True)
    with pytest.raises(TypeError):
        m.set_search(branching=[True])
    with pytest.raises(TypeError):
        m.validate(limits={"max_vars": True})
    with pytest.raises(TypeError):
        m.solve(time_limit_ms=True)
    with pytest.raises(TypeError):
        m.solve(node_limit=True)
    with pytest.raises(TypeError):
        m.solve_all(max_solutions=True)
    with pytest.raises(TypeError):
        m.solve()[True]
    assert m.num_vars == 2 and m.num_constraints == 0


def test_index_objects_are_accepted_as_integers():
    m = Model()
    m.int_vars(3, 0, 3)
    m.add("NotEqual", [Idx(0), Idx(1)], [Idx(0)])
    m.add("Sum", [Idx(2)], [Idx(3)])
    m.minimize(Idx(1))
    v = m.int_var(Idx(0), Idx(2))
    assert (v.min, v.max) == (0, 2)
    assert m.objective[0].index == 1
    r = m.solve(time_limit_ms=Idx(5000), node_limit=Idx(10**6))
    assert r[Idx(2)] == 3
    assert len(m.int_vars(Idx(2), 0, 1)) == 2


def test_float_is_still_a_type_error():
    m = _model2()
    with pytest.raises(TypeError):
        m.add("Or", [1.0])
    with pytest.raises(TypeError):
        m.int_var(0.5, 2)

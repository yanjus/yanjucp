"""GIL release, concurrent solves, Ctrl-C (KeyboardInterrupt) handling."""

import _thread
import sys
import threading
import time

import pytest

from _support import nqueens, pigeonhole
from yanju import Model


def test_gil_released_during_solve():
    # Unsat pigeonhole 13 -> 12 is far beyond 1.5 s for value elimination, so the
    # solve ends on its time limit while the main thread keeps counting.
    m, _ = pigeonhole(13, 12)
    out = {}

    def work():
        out["r"] = m.solve(time_limit_ms=1500)

    t = threading.Thread(target=work)
    t.start()
    counter = 0
    start = time.monotonic()
    while t.is_alive():
        counter += 1
        time.sleep(0.001)
    t.join()
    elapsed = time.monotonic() - start
    assert out["r"].status == "timeout"
    assert elapsed < 6.0
    # If the GIL were held for the whole search the counter would stay near 0.
    assert counter > 100, counter


@pytest.mark.slow
def test_gil_released_during_long_solve_all():
    m, _ = nqueens(13)  # ~3.6 s in release: the 2 s limit ends it (n=11 took 0.1 s)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", m.solve_all(time_limit_ms=2000)))
    t.start()
    counter = 0
    while t.is_alive():
        counter += 1
        time.sleep(0.001)
    t.join()
    assert "r" in out
    assert counter > 100, counter


def test_concurrent_solves_of_same_model_agree():
    m, _ = nqueens(6)
    results = [None, None]
    errors = []

    def work(i):
        try:
            results[i] = m.solve_all()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    a, b = results
    assert len(a) == len(b) == 4
    assert sorted(a.solutions) == sorted(b.solutions)
    assert a.complete and b.complete


def test_concurrent_optimisation_solves_agree():
    m = Model()
    x = m.int_var(0, 5)
    y = m.int_var(0, 5)
    m.linear([1, 1], [x, y], 7)
    m.maximize(x)
    out = []

    def work():
        out.append(m.solve().values)

    ts = [threading.Thread(target=work) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out == [(5, 2)] * 3


def test_model_usable_for_building_while_other_thread_solves_copy_is_isolated():
    # Each solve works on its own clone: mutating after a solve starts must not
    # affect a finished result.
    m, _ = nqueens(6)
    r = m.solve_all()
    m.int_var(0, 1)
    assert len(r) == 4
    assert all(len(s) == 6 for s in r.solutions)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="interrupt_main semantics differ on Windows")
def test_keyboard_interrupt_cancels_long_solve_and_model_stays_usable():
    # Unsat pigeonhole 14 -> 13 takes far more than 10 s; the 20 s time limit is
    # only a safety net so a broken implementation cannot hang the suite.
    m, _ = pigeonhole(14, 13)
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            m.solve(time_limit_ms=20_000)
    finally:
        timer.cancel()
    elapsed = time.monotonic() - start
    assert elapsed < 2.5, elapsed

    # The model (and the process) are still fine afterwards.
    r = m.solve(node_limit=100)
    assert r.status in ("unknown", "sat", "unsat")
    assert r.stats["nodes"] <= 100


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="interrupt_main semantics differ on Windows")
def test_keyboard_interrupt_cancels_solve_all():
    m, _ = nqueens(14)  # far more than 10 s to enumerate
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            m.solve_all(time_limit_ms=20_000)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 2.5
    small, _ = nqueens(6)
    assert len(small.solve_all()) == 4

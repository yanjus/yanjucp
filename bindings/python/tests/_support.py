"""Shared helpers for the yanju test suite (no logic taken from the package)."""

import itertools
import json

import yanju

# The worked example of docs/user/web-ui.md: x != y, x + y = 7, z = 2x + y, min z.
WEB_EXAMPLE_MODEL = {
    "vars": [
        {"name": "x", "min": 0, "max": 5},
        {"name": "y", "min": 0, "max": 5},
        {"name": "z", "min": 0, "max": 10},
    ],
    "constraints": [
        {"kind": "AllDifferent", "vars": [0, 1], "params": []},
        {"kind": "Linear", "vars": [0, 1], "params": [1, 1, 7]},
        {"kind": "Linear", "vars": [0, 1, 2], "params": [2, 1, -1, 0]},
    ],
    "objective": {"var": 2, "minimize": True},
    "search": {"branching": [], "heuristic": "FirstFail", "consistency": "AC3"},
}


def web_example_json(**overrides):
    d = json.loads(json.dumps(WEB_EXAMPLE_MODEL))
    d.update(overrides)
    return json.dumps(d)


def nqueens(n):
    m = yanju.Model()
    xs = m.int_vars(n, 0, n - 1, prefix="q")
    m.all_different(xs)
    for i in range(n):
        for j in range(i + 1, n):
            m.not_equal(xs[i], xs[j], j - i)
            m.not_equal(xs[i], xs[j], i - j)
    return m, xs


def pigeonhole(pigeons, holes):
    """UNSAT (pigeons > holes) and exponentially hard.

    Pairwise NotEqual, not AllDifferent: the native AllDifferent refutes the
    pigeonhole principle at the root (1 node), so it would not be hard.
    """
    m = yanju.Model()
    xs = m.int_vars(pigeons, 0, holes - 1)
    for i in range(pigeons):
        for j in range(i + 1, pigeons):
            m.not_equal(xs[i], xs[j])
    return m, xs


def constraints_of(m):
    return json.loads(m.to_json())["constraints"]


def last_constraint(m):
    return constraints_of(m)[-1]


def brute_force(domains, pred):
    """All assignments over inclusive (lo, hi) domains satisfying `pred`."""
    ranges = [range(lo, hi + 1) for lo, hi in domains]
    return {t for t in itertools.product(*ranges) if pred(t)}

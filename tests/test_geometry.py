import math

import numpy as np

from nestcut.cuts import overkill
from nestcut.engine import _ray_gap, overlap_lengths
from nestcut.geometry import affine, affine_prim, compose, move_prim, prim_length


def ray_gap_brute(V, S):
    """Reference: every point against every segment."""
    best = np.inf
    for vx, vy in V:
        for x0, y0, x1, y1 in S:
            if abs(y1 - y0) <= 1e-12 or not (min(y0, y1) <= vy <= max(y0, y1)):
                continue
            d = vx - (x0 + (vy - y0) * (1.0 / (y1 - y0)) * (x1 - x0))
            if d > -1e-7:
                best = min(best, d)
    return best


def test_ray_gap_matches_brute_force():
    rng = np.random.default_rng(1)
    for t in range(300):
        V = np.round(rng.uniform(0, 30, (rng.integers(1, 25), 2)), int(rng.integers(0, 3)))
        S = np.round(rng.uniform(0, 30, (rng.integers(1, 30), 4)), int(rng.integers(0, 3)))
        if t % 4 == 0:
            S[:, 3] = S[:, 1]                       # horizontal segments are never hit
        assert _ray_gap(V, S) == ray_gap_brute(V, S)


def test_ray_gap_simple_wall():
    V = np.array([[10.0, 5.0]])
    S = np.array([[2.0, 0.0, 2.0, 10.0]])            # vertical wall at x = 2
    assert _ray_gap(V, S) == 8.0
    assert _ray_gap(V, np.zeros((0, 4))) == np.inf


def test_overlap_lengths_shared_and_near():
    P = np.array([[0.0, 0.0, 10.0, 0.0]])
    S = np.array([[5.0, 0.0, 20.0, 0.0],             # coincides for 5 mm
                  [0.0, 0.2, 10.0, 0.2]])            # parallel 0.2 mm away for 10 mm
    shared, near = overlap_lengths(P, S, gap=0.3)
    assert math.isclose(shared, 5.0)
    assert math.isclose(near, 10.0)


def test_overkill_merges_collinear_and_concentric():
    prims = [("L", 0, 0, 10, 0), ("L", 5, 0, 15, 0), ("L", 15, 0, 20, 0),
             ("A", 0, 0, 5, 0.0, math.pi), ("A", 0, 0, 5, math.pi, 2 * math.pi)]
    out = overkill(prims)
    lines = [p for p in out if p[0] == "L"]
    assert len(lines) == 1 and math.isclose(prim_length(lines[0]), 20.0)
    assert [p[0] for p in out if p[0] != "L"] == ["C"]


def test_affine_prim_agrees_with_move_prim():
    p = ("A", 3.0, 4.0, 2.0, 0.3, 1.9)
    for deg in (0.0, 90.0, 33.0):
        for flip in (False, True):
            a = affine_prim(p, affine(deg, flip, 7.0, -2.0))
            b = move_prim(p, deg, 7.0, -2.0, flip)
            assert np.allclose(a[1:], b[1:])


def test_compose_order():
    M = compose(affine(0, False, 5, 0), affine(90))       # rotate first, then shift
    assert np.allclose(M @ [1.0, 0.0, 1.0], [5.0, 1.0])

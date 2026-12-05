"""Primitives, grid snapping, flattening and affine transforms.

A primitive is a tuple: ("L", x1, y1, x2, y2), ("C", cx, cy, r) or
("A", cx, cy, r, a0, a1) with angles in radians, counter-clockwise from a0 to a1.
"""
from __future__ import annotations

import math
import re

import numpy as np
import shapely

TAU = 2 * math.pi



# ==================================================================================================
# 1. DXF import and part extraction
# ==================================================================================================
GRID = 1e-3          # mm, everything lives on this grid
ARC_TOL = 0.01       # mm, chord sagitta when flattening curves
SKIP_LAYER = re.compile(r"^(aux|mecha|dim|defpoints|ref|note|text|anno)", re.I)


def snap(v):
    return np.round(np.asarray(v, dtype=float) / GRID) * GRID




# --------------------------------------------------------------------------- flatten
def arc_steps(r, sweep):
    if r <= ARC_TOL:
        return max(4, int(math.ceil(sweep / (math.pi / 4))))
    step = 2 * math.acos(1 - ARC_TOL / r)
    return max(2, int(math.ceil(sweep / step)))


def prim_points(p):
    """Flattened polyline of a primitive (unsnapped)."""
    if p[0] == "L":
        return np.array([[p[1], p[2]], [p[3], p[4]]])
    if p[0] == "C":
        n = max(8, arc_steps(p[3], TAU))
        a = np.linspace(0, TAU, n + 1)
    else:
        sweep = (p[5] - p[4]) % TAU or TAU
        n = arc_steps(p[3], sweep)
        a = p[4] + np.linspace(0, sweep, n + 1)
    return np.column_stack([p[1] + p[3] * np.cos(a), p[2] + p[3] * np.sin(a)])


def _key(a, b):
    ka = (int(round(a[0] / GRID)), int(round(a[1] / GRID)))
    kb = (int(round(b[0] / GRID)), int(round(b[1] / GRID)))
    return (ka, kb) if ka <= kb else (kb, ka)



# --------------------------------------------------------------------------- transforms
def rot_matrix(deg):
    deg = deg % 360
    exact = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}
    if round(deg, 9) in exact:
        c, s = exact[round(deg, 9)]
    else:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]], dtype=float)


def affine(deg=0.0, flip=False, dx=0.0, dy=0.0):
    """2x3 matrix: mirror about the y axis (optional), rotate, translate."""
    R = rot_matrix(deg)
    if flip:
        R = R * (-1.0, 1.0)
    return np.hstack([R, [[dx], [dy]]])


def compose(M2, M1):
    """Matrix of 'M1 first, then M2'."""
    return np.hstack([M2[:, :2] @ M1[:, :2], (M2[:, :2] @ M1[:, 2] + M2[:, 2])[:, None]])


def affine_prim(p, M):
    flip = np.linalg.det(M[:, :2]) < 0
    ang = math.atan2(-M[1, 0], -M[0, 0]) if flip else math.atan2(M[1, 0], M[0, 0])

    def pt(x, y):
        return M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]

    if p[0] == "L":
        return ("L", *pt(p[1], p[2]), *pt(p[3], p[4]))
    cx, cy = pt(p[1], p[2])
    if p[0] == "C":
        return ("C", cx, cy, p[3])
    a0, a1 = (math.pi - p[5], math.pi - p[4]) if flip else (p[4], p[5])
    return ("A", cx, cy, p[3], (a0 + ang) % TAU, (a1 + ang) % TAU)


def affine_poly(poly, M):
    return shapely.transform(poly, lambda c: c @ M[:, :2].T + M[:, 2])


def move_prim(p, deg, dx, dy, flip=False):
    """Mirror about the y axis (optional), rotate about the origin, then translate."""
    R = rot_matrix(deg)

    def pt(x, y):
        if flip:
            x = -x
        return R[0, 0] * x + R[0, 1] * y + dx, R[1, 0] * x + R[1, 1] * y + dy

    if p[0] == "L":
        return ("L", *pt(p[1], p[2]), *pt(p[3], p[4]))
    cx, cy = pt(p[1], p[2])
    if p[0] == "C":
        return ("C", cx, cy, p[3])
    a0, a1 = p[4], p[5]
    if flip:
        a0, a1 = math.pi - a1, math.pi - a0
    r = math.radians(deg)
    return ("A", cx, cy, p[3], (a0 + r) % TAU, (a1 + r) % TAU)



def prim_length(p):
    if p[0] == "L":
        return math.hypot(p[3] - p[1], p[4] - p[2])
    if p[0] == "C":
        return TAU * p[3]
    return p[3] * ((p[5] - p[4]) % TAU or TAU)

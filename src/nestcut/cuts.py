"""Overkill: merging duplicated and overlapping cuts into maximal lines and arcs."""
from __future__ import annotations

import math

import numpy as np

from .engine import DTOL
from .geometry import TAU, prim_length


def _merge_intervals(iv, tol):
    iv = sorted(iv)
    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overkill(prims, tol=DTOL):
    """Remove duplicated / overlapping cuts: collinear lines are merged into maximal
    segments, arcs on the same circle into maximal arcs."""
    lines = np.array([p[1:] for p in prims if p[0] == "L" and prim_length(p) > 1e-9], dtype=float).reshape(-1, 4)
    out = []
    if len(lines):
        d = lines[:, 2:] - lines[:, :2]
        ln = np.hypot(d[:, 0], d[:, 1])
        th = np.arctan2(d[:, 1], d[:, 0]) % math.pi
        th[th > math.pi - 5e-5] -= math.pi
        order = np.argsort(th)
        groups, start = [], 0
        for k in range(1, len(order) + 1):
            if k == len(order) or th[order[k]] - th[order[k - 1]] > 1e-4:
                groups.append(order[start:k])
                start = k
        for g in groups:
            left = g[np.argsort(-ln[g])]
            while len(left):
                ref = left[0]
                p0 = lines[ref, :2]
                u = d[ref] / ln[ref]
                rel0 = lines[left, :2] - p0
                rel1 = lines[left, 2:] - p0
                c0 = u[0] * rel0[:, 1] - u[1] * rel0[:, 0]
                c1 = u[0] * rel1[:, 1] - u[1] * rel1[:, 0]
                on = (np.abs(c0) < tol) & (np.abs(c1) < tol)
                t0 = rel0[on] @ u
                t1 = rel1[on] @ u
                for a, b in _merge_intervals(list(zip(np.minimum(t0, t1), np.maximum(t0, t1))), tol):
                    out.append(("L", *(p0 + a * u), *(p0 + b * u)))
                left = left[~on]
    circles = {}
    for p in prims:
        if p[0] in "AC" and p[3] > 1e-9:
            key = (round(p[1] / (2 * tol)), round(p[2] / (2 * tol)), round(p[3] / (2 * tol)))
            circles.setdefault(key, []).append(p)
    for group in circles.values():
        cx, cy, r = group[0][1:4]
        if any(p[0] == "C" for p in group):
            out.append(("C", cx, cy, r))
            continue
        iv = []
        for p in group:
            a0 = p[4] % TAU
            sweep = (p[5] - p[4]) % TAU or TAU
            iv.append((a0, a0 + sweep))
        atol = tol / r
        merged = _merge_intervals(iv, atol)
        if len(merged) > 1 and merged[0][0] + TAU <= merged[-1][1] + atol:       # wraps around zero
            merged[-1][1] = max(merged[-1][1], merged[0][1] + TAU)
            merged.pop(0)
        for a, b in merged:
            if b - a >= TAU - atol:
                out.append(("C", cx, cy, r))
            else:
                out.append(("A", cx, cy, r, a % TAU, b % TAU))
    return out
